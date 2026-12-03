"""Per-round state for the lifecycle (0)..(4) defined in
`_specs/background-submission-validation.md`.

A `Round` is constructed once, at the start of each Submission phase
(step 0), and is immutable thereafter. Both background workers (download +
eval) anchor on the same `Round`.
"""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable, NamedTuple

from connito.shared.app_logging import structlog
from connito.shared.cycle import BITTENSOR_BLOCK_TIME_SECONDS
from connito.shared.telemetry import (
    VALIDATOR_ROUND_FREEZE_RETRIES_TOTAL,
    VALIDATOR_ROUNDS_SKIPPED_TOTAL,
    set_round_progress,
)

if TYPE_CHECKING:
    from connito.shared.checkpoints import ChainCheckpoint
    from connito.validator.aggregator import MinerScoreAggregator
    from connito.validator.cohort_state import CohortState

logger = structlog.get_logger(__name__)


def select_baseline_uid(
    scores: dict[int, float],
    prior_avg_scores: dict[int, float],
    top_n: int = 3,
) -> int | None:
    """The UID the round's baseline is published from, or None if no miner
    beat this round's baseline.

    Only a miner with a positive score this round qualifies: the baseline
    scores 0 by construction (its raw score minus itself), and a miner the
    c4 isolation gate failed scores -inf.

    Preferred: the best-ranked *proven* miner that submitted this round.
    Proven means the top-`top_n` by track record, matching the count that
    scores points each round (`_RANK_TO_SCORE`).

    Fallback: if none of them submitted, this round's best submission by
    score. A miner whose single top-3 placing has nearly aged out should
    not outrank a fresh measurement on the validator's own held-out data —
    the baseline is a starting model, not a reward.

    UID breaks a total tie so two validators never disagree.

    Module-level because `cleanup_non_top_submissions` and
    `publish_round_baseline` must rank identically — the file has to survive
    until finalize, and only the scored miners are candidates.
    """
    scores = {uid: score for uid, score in scores.items() if score > 0.0}
    if not scores:
        return None
    proven = {
        uid for uid, _ in
        sorted(prior_avg_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]
    }
    submitted = {uid: score for uid, score in scores.items() if uid in proven}
    if submitted:
        return min(submitted, key=lambda uid: (-prior_avg_scores[uid], -scores[uid], uid))
    return min(scores, key=lambda uid: (-scores[uid], uid))



class RosterEntry(NamedTuple):
    """Lightweight (uid, hotkey) pair yielded by Round iteration helpers."""
    uid: int
    hotkey: str


@dataclass
class Round:
    """Immutable snapshot of round K's inputs + mutable per-worker state.

    The frozen pieces are written once by `Round.freeze` and never changed.
    The mutable pieces (downloaded_pool, scored_uids, failed_uids,
    weights_submitted) are guarded by an internal lock and are updated by
    the workers.

    `background_uids` is the whole roster in evaluation order: A -> B -> C,
    is every other miner with a chain checkpoint this cycle. `uid_to_hotkey`
    covers the union, so workers don't need to hold a metagraph reference
    to translate a UID back to a hotkey.
    """

    round_id: int
    seed: str
    validator_miner_assignment: dict[str, list[str]]
    background_uids: tuple[int, ...]
    uid_to_hotkey: dict[int, str]
    # The expert shard the round is scored against: the pretrained backbone
    # plus this file *is* the base model. None with no model loaded (the
    # background workers off): nothing evaluates the round.
    base_shard: Path | None
    # On-chain Submission phase block range for this round. bg-download uses
    # it to gate `find_submission_for_hotkey` reuse — without this filter, a stale
    # .pt left over from a previous cycle would short-circuit the fresh
    # fetch and get published into downloaded_pool, but `gather_validation_job`
    # would silently reject it because its block falls outside the window.
    submission_block_range: tuple[int, int] | None = None
    # Per-uid `ChainCheckpoint` snapshot captured at freeze time so the eval
    # path can run `validate(expected)` (signature, residual spec, NaN/Inf
    # scan, hash) without re-issuing chain RPCs.
    uid_to_chain_checkpoint: dict[int, "ChainCheckpoint"] = field(default_factory=dict)
    # Per-uid average score over the aggregator's rolling window, snapshotted
    # at freeze. Already fetched to order the eval queue; kept because it is
    # the only stable ranking available all round — the live aggregator holds
    # this round's *raw scores* until finalize replaces them with rank scores,
    # so a mid-round average mixes incompatible units.
    prior_avg_scores: dict[int, float] = field(default_factory=dict)
    # The cycle this round belongs to, as the cycle API numbers them. Carried
    # so publishing can name artifacts the way the dashboard does; `round_id`
    # is a block and the two are not interchangeable.
    cycle_index: int | None = None

    # Mutable, lock-guarded
    downloaded_pool: dict[int, Path] = field(default_factory=dict)
    scored_uids: set[int] = field(default_factory=set)
    # Per-uid score recorded by `mark_scored`. Scoped to *this round*
    # only — kept here so cleanup ranking does not have to read the
    # global `MinerScoreAggregator` (which mixes in scores from prior
    # rounds and would let history pull a non-top-this-round miner into
    # the keep set).
    scores: dict[int, float] = field(default_factory=dict)
    # Per-uid raw evaluation loss, recorded by `mark_scored` alongside the
    # score. Journaled so a mid-round restart doesn't lose the cycle's
    # losses — `validator_miner_val_loss` is emitted at eval time and is
    # not derivable from `scores` (the score adds the c4 and gate-usage terms).
    val_losses: dict[int, float] = field(default_factory=dict)
    claimed_uids: set[int] = field(default_factory=set)
    failed_uids: set[int] = field(default_factory=set)
    # UIDs the miner is at fault for: explicit validation failures
    # (hash/signature/expert_group/NaN-Inf/no_chain_commit), a committed
    # HF checkpoint that is no longer publicly retrievable (repo deleted/
    # private/gated — confirmed by an unauthenticated probe), or freeze-time
    # invalid checkpoints. These get score=0 in the aggregator at finalize.
    # `failed_uids ⊃ validation_failed_uids` — operational failures
    # (timeout/OOM/exception/network-layer download failure) are in
    # `failed_uids` only and intentionally receive *no* aggregator entry,
    # so the miner keeps its prior EMA. The validator's lack of
    # compute/bandwidth must not dock a miner's reward.
    validation_failed_uids: set[int] = field(default_factory=set)
    # Freeze-time invalid-checkpoint penalties. Hotkey map is captured
    # alongside because these UIDs may not appear in `uid_to_hotkey`
    # (which only covers roster miners with a valid checkpoint).
    freeze_zero_uids: set[int] = field(default_factory=set)
    freeze_zero_hotkeys: dict[int, str] = field(default_factory=dict)
    weights_submitted: bool = False
    # Set by bg-eval when this round's baseline is the 100.0 fallback: every
    # miner then "beats" it, so no winner is published.
    baseline_fallback: bool = False
    # Set by `finalize_round_scores` under `_lock`, atomically with its score
    # snapshot. After it the `mark_*` methods are no-ops: the eval window flag
    # only stops the worker picking up *new* miners, so the one already on the
    # GPU lands after finalize has read the scores and written the ranks.
    finalized: bool = False
    # Last live lifecycle step this round reached (set by run.py alongside
    # the VALIDATOR_ROUND_LIFECYCLE_STEP gauge: 0 freeze / 3 eval-window). Persisted to the journal so startup recovery can
    # restore the round-level gauges that only the live loop writes.
    lifecycle_step: int = 0

    # Round-group construction scheme (gated by
    # `config.evaluation.enable_round_group_construction`). All default
    # to `()` / 0 so the legacy code path leaves them empty and downstream
    # consumers can branch on `bool(weight_group_1)` without a separate
    # feature-flag check. Wired in PR 3.
    weight_group_1: tuple[int, ...] = ()
    weight_group_2: tuple[int, ...] = ()
    validation_group_a: tuple[int, ...] = ()
    validation_group_b: tuple[int, ...] = ()
    validation_group_c: tuple[int, ...] = ()
    cohort_epoch: int = 0
    # Transient — the (possibly newly advanced) cohort state for this
    # round. The caller in run.py reads this off and persists it after
    # `Round.freeze` returns. `None` when the feature flag is off.
    cohort_state: "CohortState | None" = field(default=None, repr=False, compare=False)

    # Per-round journal: every `mark_scored / mark_failed /
    # mark_validation_failed` writes the round's mutation state to
    # `journal_path`. Survives a kill before `finalize_round_scores` so
    # bg-eval work isn't lost; also kept post-finalize as an audit log.
    # Defaults `None` so legacy fixtures and tests that build `Round`
    # directly (without `Round.freeze`) keep working.
    journal_path: "Path | None" = field(default=None, repr=False, compare=False)

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    # ---------------- Construction ----------------
    BG_TOP_SCORED_PREPEND_COUNT: int = 5

    @classmethod
    def freeze(
        cls,
        *,
        config,
        subtensor,
        metagraph,
        base_shard: Path | None,
        round_id: int | None = None,
        submission_block_range: tuple[int, int] | None = None,
        last_evaluated: dict[int, datetime] | None = None,
        prior_avg_scores: dict[int, float] | None = None,
        cycle_index: int | None = None,
        cycle_length: int | None = None,
        cohort_state: "CohortState | None" = None,
        score_aggregator: "MinerScoreAggregator | None" = None,
        checkpoint_path: "Path | None" = None,
        advance_cohort: bool = True,
        deadline: float | None = None,
    ) -> "Round":
        """Build a Round at Submission-phase start.

        Caller pre-fetches `metagraph` (sync or async, depending on the
        validator's subtensor type) and passes it in so this method has
        no opinion on the connection model. Captures the metagraph
        incentive snapshot, and records the baseline shard the round is
        scored against — a path, because the backbone is frozen so the base
        is reproducible from it.
        """
        from connito.shared.chain import get_chain_commits
        from connito.shared.cycle import (
            get_combined_validator_seed,
            get_validator_miner_assignment,
            get_validator_seed_from_commit,
        )

        # Fetch head-block chain commits ONCE and pass to both helpers; they
        # would otherwise each issue a duplicate `get_all_commitments` +
        # `metagraph()` pair against the archive endpoint, serialized through
        # the global subtensor lock. Same for the metagraph already passed in
        # by the caller — `get_validator_miner_assignment` reuses it instead
        # of re-fetching head-block state.
        commits = get_chain_commits(config, subtensor, deadline=deadline)
        seed = get_combined_validator_seed(config, subtensor, commits=commits)
        assignment_result = get_validator_miner_assignment(
            config, subtensor, commits=commits, metagraph=metagraph, deadline=deadline,
        )
        assignment = assignment_result.assignment
        my_assignment_set = set(assignment.get(config.chain.hotkey_ss58, []))

        hotkey_to_uid = {hk: uid for uid, hk in enumerate(metagraph.hotkeys)}

        # `miners_with_checkpoint` is already incentive-ranked. Walk it once,
        # separating this validator's assignment slice (which leads the roster)
        # from everyone else with a checkpoint.
        assigned: list[int] = []
        background: list[int] = []
        uid_to_hotkey: dict[int, str] = {}
        uid_to_chain_checkpoint: dict[int, "ChainCheckpoint"] = {}
        chain_checkpoints_by_hotkey = getattr(
            assignment_result, "chain_checkpoints_by_hotkey", {}
        ) or {}
        assigned_with_valid_ckpt: set[str] = set()
        for hk in assignment_result.miners_with_checkpoint:
            uid = hotkey_to_uid.get(hk)
            if uid is None:
                logger.warning("Round.freeze: hotkey not in metagraph; skipping", hotkey=hk[:6])
                continue
            uid_to_hotkey[uid] = hk
            ckpt = chain_checkpoints_by_hotkey.get(hk)
            if ckpt is not None:
                uid_to_chain_checkpoint[uid] = ckpt
            if ckpt is not None and ckpt.hf_repo_id and ckpt.hf_revision:
                assigned_with_valid_ckpt.add(hk)

            (assigned if hk in my_assignment_set else background).append(uid)

        rid = int(round_id) if round_id is not None else int(subtensor.block)

        # Freeze-time penalty: every metagraph neuron that lacks a valid
        # chain checkpoint this round is recorded here so
        # `finalize_round_scores` can stamp it with score=0 in the
        # aggregator at end of round. Catching it on the main thread
        # also covers miners with no commit at all — those never appear
        # in `miners_with_checkpoint` and would otherwise be invisible
        # to the eval workers entirely.
        freeze_zero_uids: set[int] = set()
        freeze_zero_hotkeys: dict[int, str] = {}
        for hk in metagraph.hotkeys:
            if hk in assigned_with_valid_ckpt:
                continue
            uid = hotkey_to_uid.get(hk)
            if uid is None:
                continue
            freeze_zero_uids.add(uid)
            freeze_zero_hotkeys[uid] = hk
        if freeze_zero_uids:
            logger.info(
                "Round.freeze: invalid chain checkpoints — will record score=0 at finalize",
                round_id=rid,
                count=len(freeze_zero_uids),
                uids=sorted(freeze_zero_uids),
            )

        # Legacy fallback ordering (used only when
        # `config.evaluation.enable_round_group_construction = False`):
        # background = top-N by prior avg score, then staleness tail.
        # The chain-weight prepend that used to live here is now covered
        # by the round-group scheme's chain-set Group 1/2 read in
        # `connito.validator.round_groups.read_chain_set_top_k`.
        EPOCH = datetime.min.replace(tzinfo=timezone.utc)
        last_eval_map = last_evaluated or {}
        prior_scores = prior_avg_scores or {}

        bg_set = set(background)
        placed: set[int] = set(assigned)

        # (b) Top-N by prior-round avg score. Random tiebreak.
        scored_candidates = sorted(
            (
                (uid, prior_scores.get(uid, 0.0))
                for uid in bg_set
                if prior_scores.get(uid, 0.0) > 0.0 and uid not in placed
            ),
            key=lambda kv: (-kv[1], random.random()),
        )
        score_prepend_uids = [
            uid for uid, _ in scored_candidates[: cls.BG_TOP_SCORED_PREPEND_COUNT]
        ]
        placed.update(score_prepend_uids)

        # (c) Staleness tail — every remaining UID, oldest evaluation
        # first. Random tiebreak on equal staleness (e.g. all
        # never-evaluated UIDs share the EPOCH key).
        stale_tail = sorted(
            (uid for uid in background if uid not in placed),
            key=lambda uid: (last_eval_map.get(uid, EPOCH), random.random()),
        )

        # The assignment slice leads the roster; nothing holds it back.
        background_uids = tuple([
            *assigned,
            *score_prepend_uids,
            *stale_tail,
        ])

        logger.info(
            "Round.freeze: bg score prepend",
            round_id=rid,
            count=len(score_prepend_uids),
            uids=list(score_prepend_uids),
        )
        logger.info(
            "Round.freeze: bg staleness tail",
            round_id=rid,
            count=len(stale_tail),
            uids=list(stale_tail),
        )

        # Round-group construction overlay (spec:
        # _specs/round-group-construction-scheme.md). When enabled, the
        # cohort advances at every 8th cycle, and the validation roster
        # for this round is replaced by Group A + B + C in that order.
        # The legacy ordering just computed above is the
        # fallback path used by every test fixture and validator that has
        # not opted into the new scheme yet.
        new_cohort_state: "CohortState | None" = None
        new_weight_group_1: tuple[int, ...] = ()
        new_weight_group_2: tuple[int, ...] = ()
        new_validation_a: tuple[int, ...] = ()
        new_validation_b: tuple[int, ...] = ()
        new_validation_c: tuple[int, ...] = ()
        new_cohort_epoch = 0
        flag_enabled = bool(getattr(
            getattr(config, "evaluation", None),
            "enable_round_group_construction",
            False,
        ))
        effective_cycle_length = cycle_length
        effective_cycle_index = cycle_index
        if effective_cycle_index is None and effective_cycle_length:
            effective_cycle_index = rid // int(effective_cycle_length)

        if flag_enabled:
            from connito.validator import round_groups

            if effective_cycle_index is None or not effective_cycle_length:
                logger.warning(
                    "Round.freeze: round-group flag on but cycle_index/cycle_length missing; "
                    "falling back to legacy roster construction",
                    round_id=rid,
                )
            else:
                expert_group = str(getattr(getattr(config, "task", None), "exp", None).group_id) \
                    if getattr(getattr(config, "task", None), "exp", None) is not None else ""
                qualified_validator_uids = [
                    hotkey_to_uid[hk]
                    for hk in assignment.keys()
                    if hk in hotkey_to_uid
                ]
                # `maybe_advance_cohort` always re-runs the election (see its
                # docstring). On a resume the on-disk state is already this
                # round's, so re-electing would build a different A/B/C roster
                # than the round actually ran with.
                if not advance_cohort and cohort_state is not None:
                    new_cohort_state = cohort_state
                else:
                    # Validator seeds for the seeded
                    # `assign_miners_to_validators` partitions used to
                    # construct Group C.
                    validator_seeds = get_validator_seed_from_commit(config, commits)
                    new_cohort_state = round_groups.maybe_advance_cohort(
                        cycle_index=int(effective_cycle_index),
                        round_id=rid,
                        cycle_length=int(effective_cycle_length),
                        current_state=cohort_state,
                        score_aggregator=score_aggregator,
                        metagraph=metagraph,
                        qualified_validator_uids=qualified_validator_uids,
                        validator_seeds=validator_seeds,
                        all_miner_hotkeys=list(assignment_result.miners_with_checkpoint),
                        my_hotkey=config.chain.hotkey_ss58,
                        hotkey_to_uid=hotkey_to_uid,
                        expert_group=expert_group,
                        cfg=config.evaluation,
                    )

                new_weight_group_1 = new_cohort_state.weight_group_1
                new_weight_group_2 = new_cohort_state.weight_group_2
                new_validation_a = new_cohort_state.validation_group_a
                new_validation_b = new_cohort_state.validation_group_b
                new_validation_c = new_cohort_state.validation_group_c
                new_cohort_epoch = new_cohort_state.cohort_epoch

                # Override the legacy ordering with the cohort validation
                # roster: A -> B -> C, so the workers reach the consensus tier
                # first. Every miner runs through the same background path.
                background_uids = round_groups.full_validation_roster(
                    new_cohort_state
                )

                # Tail: every miner with a chain checkpoint that did not
                # land in this round's A/B/C roster or the prev-round
                # A/B carry-over tier. Appended to background_uids
                # (after the consensus + carry-over tiers) so it still
                # gets downloaded + evaluated when there is spare
                # capacity. Ordered staleness-first (longest-since-last
                # evaluated), random tiebreak so equal-staleness UIDs
                # rotate naturally across cycles.
                abc_set = (
                    set(new_validation_a)
                    | set(new_validation_b)
                    | set(new_validation_c)
                )
                cohort_set = abc_set

                # Carry-over: re-evaluate last round's Group A and B in
                # this round's background. Within a cohort epoch A/B
                # are unchanged, so this dedupes to a no-op. At a
                # cohort boundary the input `cohort_state` still holds
                # the *previous* epoch's groups (advancement happens
                # inside `maybe_advance_cohort` above and returns a new
                # object), so those UIDs get one more eval pass before
                # rotating out — the handoff does not drop their scores.
                prev_ab_pool: list[int] = []
                if cohort_state is not None:
                    _seen_prev: set[int] = set()
                    for uid in (
                        *cohort_state.validation_group_a,
                        *cohort_state.validation_group_b,
                    ):
                        if uid in cohort_set or uid in _seen_prev:
                            continue
                        _seen_prev.add(uid)
                        prev_ab_pool.append(uid)
                prev_ab_set = set(prev_ab_pool)

                tail_pool: list[int] = []
                _seen_tail: set[int] = set()
                for uid in (*assigned, *background):
                    if (
                        uid in cohort_set
                        or uid in prev_ab_set
                        or uid in _seen_tail
                    ):
                        continue
                    _seen_tail.add(uid)
                    tail_pool.append(uid)
                tail_pool.sort(
                    key=lambda u: (last_eval_map.get(u, EPOCH), random.random())
                )
                if prev_ab_pool or tail_pool:
                    background_uids = tuple([
                        *background_uids,
                        *prev_ab_pool,
                        *tail_pool,
                    ])

                # Make sure every UID in the new roster has a hotkey
                # entry — Group A and B may include UIDs outside this
                # validator's assignment slice that the earlier loop
                # didn't see.
                for uid in background_uids:
                    if uid in uid_to_hotkey:
                        continue
                    if 0 <= uid < len(metagraph.hotkeys):
                        uid_to_hotkey[uid] = metagraph.hotkeys[uid]

                logger.info(
                    "Round.freeze: round-group overlay applied",
                    round_id=rid,
                    cohort_epoch=new_cohort_epoch,
                    cycle_index=int(effective_cycle_index),
                    validation_group_a=list(new_validation_a),
                    validation_group_b=list(new_validation_b),
                    validation_group_c=list(new_validation_c),
                    background_uids=list(background_uids),
                    prev_ab_carryover=list(prev_ab_pool),
                    tail_uids=list(tail_pool),
                    weight_group_1=list(new_weight_group_1),
                    weight_group_2=list(new_weight_group_2),
                )

        # Emitted here, not at the top: the cohort path below replaces
        # `background_uids` wholesale and backfills `uid_to_hotkey`, so a log
        # placed before it reported the pre-cohort roster. That is the number
        # used to verify evaluation coverage, so it has to be the final one.
        logger.info(
            "Round.freeze: roster locked",
            round_id=rid,
            roster_size=len(background_uids),
            hotkey_count=len(uid_to_hotkey),
            base_shard=str(base_shard),
        )

        # Resolve the journal location. If `checkpoint_path` is provided
        # we mirror the aggregator's checkpoint dir; otherwise leave
        # `journal_path=None` and the round skips journaling (used by
        # legacy tests that construct rounds directly without
        # `Round.freeze`).
        resolved_journal_path: "Path | None" = None
        if checkpoint_path is not None:
            from connito.validator import round_journal as _rj
            resolved_journal_path = _rj.journal_path_for(checkpoint_path, rid)

        new_round = cls(
            round_id=rid,
            seed=seed,
            validator_miner_assignment=assignment,
            background_uids=background_uids,
            uid_to_hotkey=uid_to_hotkey,
            base_shard=base_shard,
            submission_block_range=submission_block_range,
            uid_to_chain_checkpoint=uid_to_chain_checkpoint,
            prior_avg_scores=dict(prior_scores),
            cycle_index=int(effective_cycle_index) if effective_cycle_index is not None else None,
            freeze_zero_uids=freeze_zero_uids,
            freeze_zero_hotkeys=freeze_zero_hotkeys,
            weight_group_1=new_weight_group_1,
            weight_group_2=new_weight_group_2,
            validation_group_a=new_validation_a,
            validation_group_b=new_validation_b,
            validation_group_c=new_validation_c,
            cohort_epoch=new_cohort_epoch,
            cohort_state=new_cohort_state,
            journal_path=resolved_journal_path,
        )

        # Initial journal write — captures `freeze_zero_*` and the
        # uid→hotkey map so the recovery pass has the full set of
        # `finalize_round_scores` inputs even if nothing else mutates.
        if resolved_journal_path is not None:
            try:
                new_round._persist_journal()
            except Exception as e:
                logger.warning(
                    "Round.freeze: initial journal write failed",
                    error=str(e), round_id=rid, path=str(resolved_journal_path),
                )

        return new_round

    # ---------------- Claim / score helpers ----------------
    def claim_for_eval(self, uid: int) -> bool:
        with self._lock:
            if (
                uid in self.claimed_uids
                or uid in self.scored_uids
                or uid in self.failed_uids
            ):
                return False
            self.claimed_uids.add(uid)
            return True

    def release_claim(self, uid: int) -> None:
        with self._lock:
            self.claimed_uids.discard(uid)

    def _journal_snapshot_locked(self) -> dict | None:
        """Build the journal payload while holding `self._lock`. Returns
        `None` if journaling is not configured (legacy/test rounds).
        Caller must persist the snapshot OUTSIDE the lock so disk IO
        does not block other workers.
        """
        if self.journal_path is None:
            return None
        from connito.validator.round_journal import commit_map_from_checkpoints

        return {
            "round_id": self.round_id,
            "uid_to_hotkey": dict(self.uid_to_hotkey),
            "scores": dict(self.scores),
            "scored_uids": tuple(sorted(self.scored_uids)),
            "failed_uids": tuple(sorted(self.failed_uids)),
            "validation_failed_uids": tuple(sorted(self.validation_failed_uids)),
            "freeze_zero_uids": tuple(sorted(self.freeze_zero_uids)),
            "freeze_zero_hotkeys": dict(self.freeze_zero_hotkeys),
            "uid_to_commit": commit_map_from_checkpoints(self.uid_to_chain_checkpoint),
            "uid_to_val_loss": dict(self.val_losses),
            "roster_size": len(self.background_uids),
            "lifecycle_step": int(self.lifecycle_step),
            "seed": str(self.seed),
            "base_shard": "" if self.base_shard is None else str(self.base_shard),
            "baseline_fallback": self.baseline_fallback,
            "finalized": False,
        }

    def _persist_journal(self) -> None:
        """Snapshot + write the journal atomically.

        Two-phase: take the snapshot under `self._lock`, then release
        the lock before writing to disk so concurrent eval threads are
        not blocked on IO. Any IO failure logs a warning and returns —
        a journal failure must never abort an evaluation.
        """
        if self.journal_path is None:
            return
        with self._lock:
            payload = self._journal_snapshot_locked()
        if payload is None:
            return
        try:
            from connito.validator import round_journal as _rj
            _rj.write_atomic(
                self.journal_path,
                _rj.RoundJournal(**payload),
            )
        except Exception as e:
            logger.warning(
                "Round: journal write failed",
                error=str(e), round_id=self.round_id, path=str(self.journal_path),
            )

    def _drop_late(self, uid: int, kind: str) -> bool:
        """True when `finalized` is set, meaning the caller must not record
        `uid`: finalize has already snapshotted the scores and written the
        ranks, so a later mutation would be invisible to the chain yet would
        reopen the journal. Call under `_lock` — finalize sets the flag there.
        """
        if not self.finalized:
            return False
        self.claimed_uids.discard(uid)
        logger.warning(
            "Round: dropping late result for finalized round",
            uid=uid, round_id=self.round_id, kind=kind,
        )
        return True

    def mark_scored(
        self, uid: int, score: float = 0.0, val_loss: float | None = None
    ) -> None:
        """Record a successful evaluation. `score` is this-round's score
        (the task gain less the c4 and gate-usage penalties, less the
        base's own, from `evaluate_one_miner`); it is stored
        in `self.scores` so per-round ranking — used by post-eval
        submission cleanup — never has to consult the global aggregator.

        `val_loss` is the raw evaluation loss. It is recorded purely so the
        journal can carry it: `validator_miner_val_loss` is published at
        eval time and cannot be reconstructed from `score`, which also
        carries the c4 and gate-usage terms. Optional so existing callers and
        test fixtures keep working.

        Also writes the per-round journal, so a kill before
        `finalize_round_scores` runs does not lose the evaluation: startup
        recovery replays the journal through finalize. The write happens
        OUTSIDE `self._lock` to avoid blocking other workers on disk IO.
        """
        score_f = float(score)
        with self._lock:
            if self._drop_late(uid, "scored"):
                return
            self.scored_uids.add(uid)
            self.scores[uid] = score_f
            if val_loss is not None:
                self.val_losses[uid] = float(val_loss)
            self.claimed_uids.discard(uid)
        self._persist_journal()

    def top_scored_ranked_this_round(self, top_k: int) -> list[tuple[int, float]]:
        """Top-`top_k` `(uid, score)` by *this round's* score, best first.

        Returns every scored UID when fewer than `top_k` have been scored.
        The submission archive needs the ordering to name its files by rank;
        the cleanup path only needs membership, so it takes the set below.
        """
        if top_k <= 0:
            return []
        with self._lock:
            ranked = sorted(
                self.scores.items(),
                key=lambda kv: (kv[1], -kv[0]),  # score desc, uid asc as tiebreak
                reverse=True,
            )
            return ranked[:top_k]

    def top_scored_uids_this_round(self, top_k: int) -> set[int]:
        """Top-`top_k` UIDs by *this round's* score, unordered."""
        return {uid for uid, _ in self.top_scored_ranked_this_round(top_k)}

    def baseline_winner_uid(self) -> int | None:
        """The UID `publish_round_baseline` would pick if the round finalized
        now, so cleanup can retain its file. Delegates to
        `select_baseline_uid` — the same call publish makes — because two
        parallel rankings drift: ranking the whole roster here while publish
        ranked only the scored miners retained a miner that was never
        evaluated and pruned the one publish selected.
        """
        with self._lock:
            if self.baseline_fallback:
                return None
            return select_baseline_uid(self.scores, self.prior_avg_scores)

    def mark_failed(self, uid: int) -> None:
        """Mark a UID as failed for operational reasons (download timeout,
        eval timeout, OOM, unexpected exception). Lands in `failed_uids`
        only; finalize will *not* write a score=0 for it — the miner's
        prior EMA is preserved.
        """
        with self._lock:
            if self._drop_late(uid, "failed"):
                return
            self.failed_uids.add(uid)
            self.claimed_uids.discard(uid)
        self._persist_journal()

    def mark_validation_failed(self, uid: int) -> None:
        """Mark a UID as failed through the miner's own fault: an off-spec
        on-disk submission (hash/signature/residual-spec/NaN-Inf mismatch
        detected by `validate_miner_submission`) or a committed HF
        checkpoint that is confirmed not publicly retrievable (repo
        deleted/private/gated). Lands in both `failed_uids` and
        `validation_failed_uids`; finalize records score=0 for it.
        """
        with self._lock:
            if self._drop_late(uid, "validation_failed"):
                return
            self.failed_uids.add(uid)
            self.validation_failed_uids.add(uid)
            self.claimed_uids.discard(uid)
        self._persist_journal()

    def publish_download(self, uid: int, path: Path) -> bool:
        with self._lock:
            if uid in self.scored_uids:
                return False
            self.downloaded_pool[uid] = path
            return True

    def pop_downloaded(self, uid: int) -> Path | None:
        with self._lock:
            return self.downloaded_pool.pop(uid, None)

    def has_downloaded(self, uid: int) -> bool:
        with self._lock:
            return uid in self.downloaded_pool

    def downloaded_pending_eval_count(self) -> int:
        """Number of UIDs whose checkpoint has been downloaded but is not
        yet picked up by an eval worker (claimed/scored/failed). Used by
        bg-download to backpressure: when this rises above the configured
        cap, downloads pause until bg-eval has drained the queue.
        """
        with self._lock:
            return sum(
                1 for uid in self.downloaded_pool
                if uid not in self.scored_uids
                and uid not in self.claimed_uids
                and uid not in self.failed_uids
            )

    def processed_uids_snapshot(self) -> tuple[set[int], set[int]]:
        """Lock-protected snapshot of (scored_uids, failed_uids) for callers
        that need a consistent view across both sets in the same instant.
        """
        with self._lock:
            return set(self.scored_uids), set(self.failed_uids)

    # ---------------- Iteration helpers ----------------
    @property
    def roster(self) -> tuple[RosterEntry, ...]:
        """The round's miners in evaluation order."""
        return tuple(
            RosterEntry(uid=uid, hotkey=self.uid_to_hotkey[uid])
            for uid in self.background_uids
        )

    def next_for_download(self) -> Iterable[RosterEntry]:
        """Yield roster UIDs in priority order (A -> B -> C, then carry-over,
        then staleness tail) that are not yet downloaded, scored, or claimed.
        Re-checks state each iteration so pause/resume stays correct."""
        for uid in self.background_uids:
            with self._lock:
                if (
                    uid in self.scored_uids
                    or uid in self.failed_uids
                    or uid in self.downloaded_pool
                    or uid in self.claimed_uids
                ):
                    continue
            yield RosterEntry(uid=uid, hotkey=self.uid_to_hotkey[uid])

    def next_for_eval(self) -> Iterable[RosterEntry]:
        """Yield (uid, hotkey) for every miner whose checkpoint is downloaded
        and not yet scored/claimed/failed, in roster order."""
        with self._lock:
            candidates = {
                u for u in self.downloaded_pool
                if u not in self.scored_uids
                and u not in self.claimed_uids
                and u not in self.failed_uids
            }
        for uid in self.background_uids:
            if uid in candidates:
                yield RosterEntry(uid=uid, hotkey=self.uid_to_hotkey[uid])

    def stats(self) -> dict[str, int]:
        roster_size = len(self.background_uids)
        with self._lock:
            return {
                "roster": roster_size,
                "scored": len(self.scored_uids),
                "failed": len(self.failed_uids),
                "downloaded": len(self.downloaded_pool),
                "claimed": len(self.claimed_uids),
                "pending": roster_size - len(self.scored_uids) - len(self.failed_uids),
            }

    def publish_progress(self) -> None:
        """Publish this round's progress counters (scored / failed / pending)
        to Prometheus.

        Called from every path that advances the round — once at freeze and
        after each evaluation — so the counters move as soon as evaluation
        starts.

        `stats()` takes `self._lock`, so callers must NOT hold it. Every call
        site is outside the lock (the `mark_*` helpers release it before
        returning). Best-effort: `set_round_progress` swallows telemetry
        errors so this can never affect scoring.
        """
        stats = self.stats()
        set_round_progress(
            self.round_id,
            scored=stats["scored"],
            failed=stats["failed"],
            pending=stats["pending"],
        )


@dataclass
class RoundRef:
    """Mutable holder for the workers to follow as the main loop swaps rounds.

    Workers re-read `current` on every iteration so a swap takes effect
    without restarting the thread. The finished round is deliberately not
    retained — nothing reads a finished round back.
    """

    current: Round | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def swap(self, new_current: Round) -> Round | None:
        with self._lock:
            old = self.current
            self.current = new_current
            return old


def _count(*counters) -> None:
    try:
        for counter in counters:
            counter.inc()
    except Exception as e:
        logger.debug("freeze telemetry failed", error=str(e))


class FrozenRound(NamedTuple):
    new_round: Round
    metagraph: object


def freeze_before_deadline(
    fetch_metagraph: Callable[[], object], *, deadline: float, **freeze_kwargs,
) -> FrozenRound | None:
    """Fetch the metagraph and freeze until it works or `deadline` (time.monotonic()) passes; None means skip.

    The deadline also ends chain-read retries inside an attempt, but not a single hung RPC.
    """
    round_id = freeze_kwargs.get("round_id")
    attempt = 0
    while True:
        try:
            metagraph = fetch_metagraph()
            frozen = FrozenRound(Round.freeze(metagraph=metagraph, deadline=deadline, **freeze_kwargs), metagraph)
        except Exception as e:
            attempt += 1
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.error("round skipped: freeze failed", round_id=round_id, attempts=attempt,
                             error=str(e), exc_info=True)
                _count(VALIDATOR_ROUNDS_SKIPPED_TOTAL)
                return None
            logger.warning("Round freeze failed; retrying", round_id=round_id, attempt=attempt, error=str(e))
            _count(VALIDATOR_ROUND_FREEZE_RETRIES_TOTAL)
            time.sleep(min(BITTENSOR_BLOCK_TIME_SECONDS, remaining))
            continue
        if time.monotonic() > deadline:
            # Using it would run Validate late; the next cycle freezes on time.
            logger.error("round skipped: freeze finished after Submission", round_id=round_id, attempts=attempt + 1)
            _count(VALIDATOR_ROUNDS_SKIPPED_TOTAL)
            return None
        return frozen
