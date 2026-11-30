# Miner FAQ

The most common questions miners ask, with answers grounded in code. Each
entry ends with a `Code:` pointer; longer answers link to a dedicated doc.

## Why is the subnet "burning" 97 % of emission?

**Short answer:** It's not a burn. Every weight submission reserves **25 %**
for UID 0 (the subnet owner, `SUBNET_OWNER_WEIGHT_SHARE`); the other 75 % is
split in proportion to the prompt weights that the prompt validator
publishes. When a validator has no usable prompt weights (unreachable, too
old, from the wrong publisher, or naming no registered miner), that 75 % goes
to UID 0 too. UID 0 receives the TAO; nothing is destroyed. See `scoring.md`
for the long version.

Code: `connito/validator/prompt_blend.py:blend_prompt_weights`,
`connito/shared/chain.py:reserve_subnet_owner_share`.

## Why is my `val_loss` null and `delta_loss` Unknown?

**Short answer:** validators do not run the loss evaluation. They download
and evaluate no miner checkpoint, so every miner has a null `val_loss`,
`delta_loss`, `score_latest` and `score_avg`, and no `eval_status_label`. No
round is finalized, so no score rows are written, not even a 0.

What still applies:

- **Weights are prompt-based.** Each validator gives 25 % to UID 0 (the
  subnet owner) and splits 75 % in proportion to the prompt weights that the
  prompt validator publishes.
- **The baseline stays at the last published one.** No new round winner is
  published, so Distribute finds nothing newer to download.
- **The dashboard's loss views are gone.** The leaderboards list a roster
  built from chain data only (`served_from: chain-only`); your history keeps
  incentive, stake and chain weight, with the loss fields null.

See `scoring.md` for details.

Code: `connito/validator/run.py` (the `background_worker_enabled` checks),
`connito/validator/prompt_blend.py:blend_prompt_weights`.

## Which task am I on, and how is that assigned?

**The task is served by the subnet owner, not chosen by you.** At startup, and
again at each Distribute, your miner asks the owner's phase service which task
is active, downloads that task's bundle (hash-checked) into
`expert_groups/<name>/`, and loads it. The current task is
`exp_pmc_residual`:

```yaml
task:
  expert_group_name: exp_pmc_residual   # fallback when the API is unreachable
```

The task's `config.yaml` defines its `group_id` (9), its datasets, and its
residual settings (K, A, τ). The chain commit you write in MinerCommit2
carries the active task's `group_id`; a stock miner does this automatically.

There is **no self-selection**. The entire subnet runs one task at a time.
When the owner switches tasks, miners and validators that follow the API
switch together.

Code: `connito/shared/config.py:TaskCfg`,
`connito/shared/task_sync.py:sync_active_task`,
`connito/shared/cycle.py:get_miners_from_commit`,
`expert_groups/exp_pmc_residual/config.yaml`.

## How do I commit a checkpoint correctly?

Stock miner does this for you in `connito/miner/model_io.py:commit_worker`.
The sequence:

1. **MinerCommit1:** `_prepare_checkpoint_for_commit` picks
   `select_best_checkpoint(config.ckpt.checkpoint_path)` and signs the
   `model_hash` with the miner's hotkey. `commit_status` writes
   `SignedModelHashChainCommit(signed_model_hash=...)` to chain.
2. **MinerCommit2:** `_upload_checkpoint_to_hf_safe` uploads
   `model_expgroup_{group_id}.safetensors` from the checkpoint dir to HF and
   captures the revision SHA. Then `_commit_model_hash` writes
   `MinerChainCommit(expert_group, model_hash, global_ver, hf_repo_id,
   hf_revision)` to chain, with `hf_revision` truncated to 7 chars.

The filename **must** be `model_expgroup_{group_id}.safetensors`. A `.pt`
file is refused.

A commit is "valid" when:

- `signature_verified` (signed by the miner's hotkey);
- the shard is **exactly the task's residual**: the residual expert and router
  keys for all 40 layers, at the protocol shapes and dtypes (experts bf16,
  router fp32), nothing else, all finite, every expert trained;
- `hash_verified` (downloaded file hashes to the committed `model_hash`).

Code: `connito/miner/model_io.py:commit_worker`,
`connito/shared/checkpoints.py:ModelCheckpoint.validate`,
`connito/shared/checkpoint_helper.py:verify_residual_shard`.

## Why is validator RT / Yuma / Rizzo / Owner showing different weights?

Every validator splits its 75 % miner share by the same published prompt
weights, so their submissions are close. They differ when one validator
could not use the prompt weights that cycle (its 75 % went to UID 0), when
it submitted stale-weights fallback weights, and because each validator
drops its own UID.

**Yuma consensus** is the chain's *stake-weighted aggregation* of every
validator's submission. It will not match any single validator exactly —
that's the point.

Code: `connito/shared/chain.py:submit_weights`,
`connito/validator/prompt_blend.py:_prompt_uid_weights`.

## What is the cycle, and what does each phase mean for me?

See `phases.md` for the full walkthrough. Short version:

- **Distribute** — download the round baseline (a residual shard), if
  validators published one newer than what you have. The baseline stays at
  the last published one.
- **Train** — train the residual experts on top of the frozen base. This is
  the bulk of the cycle.
- **MinerCommit1** — sign your shard's hash; commit the signature to chain.
- **MinerCommit2** — upload your shard to HF; commit `(hash, repo,
  revision)` to chain.
- **Submission, Validate** — validators do not download or score your
  residual. You are idle.
- **Merge** — nothing is merged; validators are idle too.
- **ValidatorCommit1/2** — validators commit a hash with no HF
  coordinates, so there is no new baseline to pull.

The phase lengths are served by the owner phase service at
`cycle-api.connito.ai`, the single source of truth for the current phase. Ask
`GET /get_phase` rather than computing them from local config.

Code: `connito/shared/cycle.py:PhaseManager`,
`connito/shared/cycle.py:wait_till`.

## How is `chain_weight_stake_weighted` computed?

The validator emits a per-miner weight `w_v(uid)` on chain via
`set_weights`. The chain (and the dashboard) computes:

```
chain_weight_stake_weighted(uid) = sum over v of stake(v) * w_v(uid)
                                   / sum over v of stake(v)
```

where `v` ranges over all weight-setting validators. The dashboard then
normalizes across miners. Each `w_v` is 25 % to UID 0 plus 75 % split by the
prompt weights; see `scoring.md`.

Code: `connito/shared/chain.py:submit_weights`,
`connito/validator/chain_submitter.py:ChainSubmitter._submit_weight_one`.

## Why do newly registered miners sometimes get rewards without a HF repo?

Chain weights do not depend on your HF repo. Each validator splits its 75 %
miner share by the prompt weights that the prompt validator publishes, keyed
by hotkey. A hotkey in those weights that is registered on the metagraph gets
weight at its UID; nothing about its training submission is checked.

Code: `connito/validator/prompt_blend.py:_prompt_uid_weights`.

## What does each `eval_status_label` mean and how do I fix it?

Validators do not evaluate miner checkpoints, so they set no
`eval_status_label` for any miner. A missing status needs no action. Chain
weights come from the prompt weights: 25 % to UID 0 (the subnet owner) and
75 % in proportion to the prompt validator's published weights. See
`scoring.md`.

Code: `connito/validator/run.py` (the `background_worker_enabled` checks).

## How big a GPU do I need?

**One 48 GB GPU** (RTX A6000, L40S or larger). The miner holds the whole base
model, `Qwen/Qwen3.6-35B-A3B`, with its routed experts stored in fp8, and
trains only the small residual experts beside it. Measured at the defaults
(sequence length 4096, `local_par.micro_batch_size` 2 ×
`gradient_accumulation_steps` 2):

- RTX A6000: peak 39.5 GiB allocated / 41.2 GiB reserved over a 300-step run;
  39.53 GiB / 39.8–40.0 GiB reserved for the miners in a full rehearsal.
- L40S (44.4 GiB usable): the measured floor. Micro-batch 2 fits.
- A 24 GB or 40 GB card is too small.

You also need about 100 GB of free disk for the 67 GiB (72 GB) checkpoint, a
host with about 62 GB of RAM or more, an NVIDIA driver ≥ 570, and a Python
with its headers (`Python.h`). The model must sit on **one** GPU; it cannot
be split across several.

If you're getting OOM during Train, lower `local_par.micro_batch_size` (to 1)
and raise `local_par.gradient_accumulation_steps` to keep 4 rows per
optimizer step. Don't reduce `sequence_length`: it is locked at the task's
4096.

Code: `connito/shared/config.py:ParallelismCfg`,
`expert_groups/exp_pmc_residual/config.yaml`. Details in `miner-config.md`,
"Hardware and environment".

## Should I upload `.safetensors` or `.pt`?

**`.safetensors`, and only `.safetensors`.** The residual check reads the
shard's header with `safe_open` and refuses any other file, including a
`.pt`. A `.pt` is a Python pickle, which can run code on load, so it is never
loaded.

The stock miner writes `model_expgroup_{group_id}.safetensors` with
`save_residual_shard` and uploads only that file, so a stock miner is
automatically correct. If you use a custom upload script, upload exactly that
file and name.

Validators publish the round baseline in the same format, and the miner
downloads `model_expgroup_{group_id}.safetensors` from them.

Code: `connito/shared/checkpoint_helper.py:verify_residual_shard`,
`connito/shared/helper.py:expert_group_shard_name`,
`connito/miner/model_io.py:_upload_checkpoint_to_hf_safe`.

## How long does it take a new miner to earn rewards?

There is no score history to build up. Each validator splits its 75 % miner
share by the prompt weights that the prompt validator publishes, so a miner
earns from the first cycle in which its registered hotkey has prompt weight
and the published weights are at most 2 prompt cycles old.

Code: `connito/validator/prompt_blend.py:_prompt_uid_weights`.

## Are validators using `gemini-3.1-flash-lite` for anything?

Not in this repository's validator code: there is no LLM-API call path in
`connito/validator/`, which only fetches the prompt validator's published
weights. The Discord support bot uses Gemini, but that is a separate process
outside this repository and does not influence chain weights.

This question was tagged as "unrelated" in the original prompt, so we'll
leave the bot's own model choice as a deployment decision rather than a
scoring concern.

## What if I want to run several miners from one machine?

The subnet runs one task at a time, and every miner trains that task's
residual. Running two miners means two miner processes, two HF repos, and two
hotkeys — they look like two separate miners to the subnet.

Each miner needs its own 48 GB GPU: the base model must sit on one GPU, and
two miners cannot share one. Point both at the same Hugging Face cache so the
67 GiB checkpoint is stored once.

Code: `connito/shared/config.py:TaskCfg`.

## What does a miner train, and what is in the shard?

The base model, `Qwen/Qwen3.6-35B-A3B` at revision
`995ad96eacd98c81ed38be0c5b274b04031597b0`, is **frozen**. Miners train small
**residual experts** that sit beside each of its 40 MoE blocks and add to the
block's output:

    h = h_base(x) + Σ_j q_j(x) · E_j(x),   q_j = sigmoid((sigmoid(w_j · x) − A) / τ)

- `E_j` is a SwiGLU MLP (2048 → 512 → 2048); `w_j` is its router row. The gate
  `q_j` decides per token how much the expert adds.
- K experts per block, threshold A and temperature τ come from the task
  (`exp_pmc_residual`: K = 1, A = 0.8, τ = 0.05).
- A fresh residual has `down_proj` = 0, so it starts exactly at the base.
- The loss is next-token cross-entropy over every labelled token: task rows
  (pmc) and c4 replay rows, which keep the residual quiet on general text.
  There is no auxiliary loss.

**The shard** (`model_expgroup_9.safetensors` for this task) holds, for every
layer L in 0–39 and expert j in 0..K−1:

- `model.layers.{L}.mlp.residual_experts.{j}.{gate,up,down}_proj.weight`, bf16;
- `model.layers.{L}.mlp.residual_router.weight`, [K, 2048], fp32.

At K = 1 that is 160 tensors, about 252 MB. Nothing else is allowed in the
file.

Code: `connito/shared/modeling/residual.py:install_residual_experts`,
`connito/shared/modeling/residual.py:residual_shapes`,
`connito/shared/evaluate.py:chunked_lm_loss`.

## Can I split the model over several GPUs?

**No. Load the base model onto one GPU.** On a 6× RTX A6000 host, Qwen loaded
with transformers `device_map="auto"` over three GPUs returned wrong logits
with no error or warning: loss 12.42 on a test sentence instead of 2.04, every
run. Two GPUs happened to give the right answer, but the suspected cause
(unsynchronised cross-device kernel launches and logits copy) would affect any
split, so no split is trusted.

So the loader refuses a model spread over more than one device, with
`the base model is split over devices [...]. Load it onto one GPU`. A single
48 GB card holds the whole model with its routed experts in fp8.

If you have several GPUs, run one miner per GPU (each with its own hotkey and
HF repo), or pin the miner to one GPU with `CUDA_VISIBLE_DEVICES`.
`local_par.world_size > 1` is not part of the supported miner profile.

Code: `connito/shared/modeling/mycelia.py:get_base_model` (the split check),
`connito/shared/config.py:ParallelismCfg`.

## Known issues in the reference miner

The stock miner is a reference implementation. These are known:

1. **The same training data every round.** The train stream restarts at every
   `setup_training`, and all one-GPU miners read rank 0's slice. See
   `miner-config.md`, "Vary your training data every round".
2. **Skipped micro-batches.** With the stock data stream, 13–28% of
   micro-batches in the rehearsal logged `Non-finite loss detected, skipping
   batch` and were skipped. With shuffled data none were. 50 such batches in a
   row stop training with a `FloatingPointError`.
3. **An extra model load at the first round.** A miner starting from its own
   fresh residual loads the model (about 125 s on an A6000), then reloads it
   once more at the first inner step (56–61 s): it starts with no checkpoint
   recorded (`current_model_meta` is None), and the resync check in the
   training loop reloads whenever that is None. Starting from a published
   winner took 77–107 s with no reload.
4. **A `TypeError` on Ctrl-C.** On shutdown, a failure inside the cleanup path
   is logged through a standard-library logger with a keyword argument it
   doesn't accept (`connito/miner/train_helper.py:76`), so a `TypeError`
   traceback can follow the real error. The process still stops.

Code: `connito/miner/train.py:train_worker`,
`connito/miner/train_helper.py`, `connito/shared/model.py:get_model_from_checkpoint`.
