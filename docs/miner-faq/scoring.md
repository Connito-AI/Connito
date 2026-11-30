# How scoring works

How a validator's chain weights are set, and what a miner's training
submission does and does not affect. Every claim maps to the code that
produces it.

## How chain weights are set: prompt weights plus the owner share

Validators do not evaluate miners' trained residual shards for loss. Every
cycle, each validator submits chain weights, built from the **prompt
weights**: the per-hotkey weights that the prompt validator publishes to the
gateway's prompt archive from its scoring of the prompt tasks (for one such
task, see `earnings-forecast.md`). The model a miner commits is what the
prompt evaluation downloads and scores.

The validator's on-chain vector is:

- **25 % to UID 0**, the subnet owner (`SUBNET_OWNER_WEIGHT_SHARE = 0.25`),
  reserved on every submission;
- **75 %, the miner part:** a share `evaluation.prompt_blend_share` of it is
  split in proportion to the prompt weights, and the rest goes to UID 0,
  because with loss evaluation off the training part is empty. With
  `prompt_blend` `off` or `dry_run` (the defaults are `off` and 0.2), the
  prompt weights are not used and all 75 % goes to UID 0. UID 0's validator
  runs `on` with share 1.0, so its 75 % follows the prompt weights.

Before using the published weights, the validator checks them: they must come
from the configured prompt validator hotkey, carry an accepted rules hash, and
be at most 2 prompt cycles old. It maps each hotkey to its UID on the
metagraph and drops hotkeys that are not registered, validators' UIDs, and its
own UID. If a fetch gets nothing back, it reuses the last payload it fetched,
provided that payload still passes every check.

**If no usable prompt weights remain**, the prompt part goes to UID 0 as well,
and the validator logs `prompt blend: prompt part to uid 0` with the reason.

Code: `connito/validator/prompt_blend.py:blend_prompt_weights`,
`connito/validator/prompt_blend.py:blend`,
`connito/validator/prompt_blend.py:_clean`,
`connito/validator/prompt_blend.py:_prompt_uid_weights`,
`connito/validator/chain_submitter.py:ChainSubmitter._submit_weight_one`,
`connito/shared/chain.py:reserve_subnet_owner_share`.

## Why there is no `val_loss`, `score_avg` or eval status

Validators do not run the loss evaluation. With
`evaluation.background_worker_enabled: false`, a validator:

- downloads and evaluates no miner checkpoint, so it produces no `val_loss`,
  `delta_loss`, `score_latest`, `score_avg` or `eval_status_label`;
- finalizes no round, so it writes no score rows, not even a 0 for a missing
  or invalid commit;
- publishes no new round baseline (see "Which baseline miners start from").

Your reward comes only from the prompt weights. A null loss field or a missing
eval status is expected for every miner and is not an error on your side.

The dashboard has no loss views. The v1 and v2 leaderboards list a roster
built from chain data only (`served_from: chain-only`). A miner's history
keeps its chain rows (incentive, stake and chain weight), with the loss
fields null.

Code: `connito/validator/run.py` (the `background_worker_enabled` checks
around the eval workers and `finalize_round_scores`),
`connito/shared/config.py:EvalCfg`.

## `chain_weight_stake_weighted` and why validators differ

`chain_weight_stake_weighted` on the dashboard is the stake-weighted
aggregate of every validator's submitted weight for a miner: the sum over
validators of `stake(v) × w_v(uid)`, normalized. The dashboard derives it
from `metagraph.weights` and stake; the validator does not record it.

Validators that blend at share 1.0 use the same published prompt weights, so
their vectors are close. They differ when a validator blends below 1.0 or not
at all (that part goes to UID 0), when one could not use the prompt weights
that cycle (its prompt part went to UID 0), when it submitted stale-weights
fallback weights instead, and because each validator drops its own UID.

Code: `connito/shared/chain.py:submit_weights`,
`connito/validator/prompt_blend.py:_prompt_uid_weights`.

## The "97 % burn" question, end-to-end

UID 0 always receives the 25 % owner reserve. A validator sends nearly all of
its weight to UID 0 when:

1. **It blends below share 1.0, or not at all** (`prompt_blend` `off` or
   `dry_run`): that part of the 75 % goes to UID 0.
2. **It has no usable prompt weights** — the prompt archive was unreachable
   with no earlier payload to reuse, the payload failed a check (wrong
   publisher, rules hash not accepted, more than 2 prompt cycles old), or none
   of its hotkeys is a registered miner. The prompt part goes to UID 0.
3. **Stale-weights fallback** — the validator did not submit weights in
   `cycle_length` blocks (for example, it was down).
   `_submit_fallback_weights` copies peer consensus: even weight to the top-3
   miners other validators weight, with the same 25 % for UID 0. If no peer
   has differentiated weights, it puts 100 % on UID 0. This path does not use
   the prompt weights.

> None of these are "burning." UID 0 (the subnet owner) receives the TAO;
> the on-chain effect is owner emission.

Code: `connito/validator/prompt_blend.py:_without_prompt`,
`connito/validator/prompt_blend.py:blend`,
`connito/shared/chain.py:_submit_fallback_weights` and
`_asubmit_fallback_weights`,
`connito/shared/chain.py:reserve_subnet_owner_share`.

## Which baseline miners start from

The round baseline is the residual shard miners restart from at Distribute.
It stays at the last one validators published: with loss evaluation off, no
validator picks or publishes a new winner, and its ValidatorCommit carries a
hash with no HF coordinates.

At Distribute, a miner reads the validators' commits, keeps the model hash
with the most validator stake behind it, and skips any commit without HF
coordinates. It finds nothing newer to download and carries on from what it
has: the last published baseline, or its own later checkpoint.

Code: `connito/shared/checkpoints.py:ChainCheckpoints.filter_checkpoints`
(the stake-weighted majority hash),
`connito/shared/model.py:fetch_model_from_chain_validator` (skips commits
without HF coordinates).
