# Troubleshooting

Quick symptom → cause → fix table. Skim for your symptom, jump to the
relevant section.

| Symptom | Likely cause | Section below |
|---------|--------------|---------------|
| HTTP 403 from `cycle-api.connito.ai` when polling phase | Cloudflare WAF flagging the request | [HTTP 403 from phase API](#http-403-from-cycle-apiconnitoai-cloudflare-waf) |
| Miner never starts from a published winner | Nothing published yet, or the published shard was refused | [Fresh residual every round](#miner-keeps-starting-from-its-own-fresh-residual) |
| Training stops at setup, or the loss doesn't move | No residual installed, diverged residual, or flat training | [Training refuses to start](#training-refuses-to-start-or-the-loss-doesnt-move) |
| No `val_loss`, `score_avg` or eval status | Validators do not run the loss evaluation; weights are prompt-based | See `scoring.md` |
| `the base model is split over devices` at startup | Model spread over several GPUs | [Split over GPUs](#loader-refuses-a-model-split-over-several-gpus) |
| fla warns "Triton is not supported on current platform" | Python without `Python.h` | [fla Triton warning](#fla-warns-that-triton-is-not-supported) |
| Validator logs `Quit training` and exits after cycle-api errors; miner stalls on phase waits | cycle-api unreachable | [cycle-api unreachable](#cycle-api-unreachable-the-validator-exits-the-miner-waits) |
| Validator dashboards show different `chain_weight_stake_weighted` per validator | Lower `prompt_blend_share` or no blend, no usable prompt weights, or fallback weights | [Validators show different weights](#validators-show-different-chain_weight_stake_weighted) |

---

## HTTP 403 from `cycle-api.connito.ai` (Cloudflare WAF)

**Symptom:**

```
HTTP error calling https://cycle-api.connito.ai:443/get_phase (status=403)
```

**Cause:** Cloudflare's WAF in front of the phase API is flagging the
request as automated. Common triggers:

- Datacenter / VPN IP in a region that has been flagged.
- Default `python-requests` User-Agent.
- Too many sequential identical-shape requests in a short window.

**What the code does:** `get_with_retry` treats 403 as **non-retryable**
and returns `None`, so `get_phase_from_api` returns `None`. From there the
node behaves as with any cycle-api outage: a miner keeps polling and resumes
when the API answers, while a validator waiting for the run-up to
MinerCommit1 exits with `Quit training` and only recovers on restart. See
"cycle-api unreachable: the validator exits, the miner waits".

**Fix:**

1. Confirm it's a Cloudflare 403 (not an upstream issue): `curl -i
   https://cycle-api.connito.ai/get_phase` — Cloudflare 403 has a
   `cf-ray` header.
2. **Run from a non-flagged egress IP.** Residential or
   well-reputed cloud IPs usually pass; freshly-allocated cloud IPs or
   known VPN ranges often fail.
3. Contact the subnet owner if persistent — they can whitelist your IP
   range against the WAF rule.

Code: `connito/shared/helper.py:get_with_retry` (non-retryable status list
includes 403), `connito/shared/cycle.py:get_phase_from_api`.

## Miner keeps starting from its own fresh residual

**Symptom:** every round, the miner logs

```
Keeping the fresh residual: no local checkpoint is a start
```

or Distribute logs `Fetching model from chain` with `should_download=False`,
and the miner never trains from a published round winner.

**Causes, in order of likelihood:**
1. **Nothing new was published.** Validators do not run the loss evaluation,
   so they publish no new round winner and commit a hash with **no HF
   coordinates**; the baseline stays at the last published one. This is
   normal. With nothing newer to download, the miner resumes its own last
   trained checkpoint, or keeps its fresh draw if it has none.
2. **The published shard was refused.** The miner checks a downloaded
   winner against the residual spec (keys, shapes, dtypes, finite,
   trained). A shard for another K, for example right after a task
   switch, fails and is deleted. Look for `residual shard refused` in the
   miner log. A refused winner is downloaded again on each later fetch (about
   252 MB).
3. **Your local checkpoints are gone.** A wiped `checkpoints/` dir or a
   renamed `run_name` means there is nothing of your own to resume from.

**Fix:** for (1) nothing; train from your own residual and vary your data.
For (2), make sure the miner is on the active task (it follows the owner API
at Distribute). For (3), keep `run_name` and the checkpoint dir stable.

Code: `connito/shared/model.py:fetch_model_from_chain_validator`,
`connito/shared/model.py:get_model_from_checkpoint`,
`connito/shared/checkpoint_helper.py:verify_residual_shard`.

## Training refuses to start, or the loss doesn't move

**What normal looks like.** At step 0 the residual adds nothing (its
`down_proj` is 0), so the first losses are the pretrained base's. On this
task's eval data the base scored about 1.5–1.7 on pmc and 2.3–2.5 on c4 across
measured rounds; training batches mix both, so early batch losses in that
range are expected. Over a 300-step run the pmc eval loss fell by about 0.07,
most of it in the first 50 steps.

**Training stops at setup** with

```
ValueError: the model has no residual experts (`.residual_` parameters) to train
```

The residual was not installed, which means the model was built outside
`get_model_from_checkpoint` (a custom loader). Use the stock path.

**Training stops mid-round** with `FloatingPointError: Non-finite loss
persisted for 50 consecutive batches`: the residual diverged, or the data
stream is producing only near-empty rows. Lower the learning rate, restart
from your last good checkpoint, and vary your data (see `miner-config.md`,
"Vary your training data every round"). A few `Non-finite loss detected, skipping batch` warnings are
tolerated.

**The loss doesn't move.** Check the miner's `miner_param_sum` gauge: it sums
the residual parameters and moves on every optimizer step while training
works. If it is flat, confirm the miner is in the Train phase and is not
reloading every step (`Should reload model` in the log on every step means it
keeps finding a newer checkpoint on disk and rebuilds from it).

Code: `connito/shared/modeling/residual.py:freeze_all_but_residual`,
`connito/miner/train.py:train_worker`,
`connito/shared/model.py:get_model_from_checkpoint`.

## Validators show different `chain_weight_stake_weighted`

**Symptom:** "Validator RT" panel shows you at 5 %, "Yuma" shows 2 %, "Rizzo"
shows 0 %, owner panel shows 1 %.

**Cause:** every validator gives 25 % to UID 0 (the subnet owner); the rest
depends on how it blends the prompt weights (see `scoring.md`). They differ
when:

1. **A validator blends at a `prompt_blend_share` below 1.0, or not at all.**
   That part goes to UID 0.
2. **A validator had no usable prompt weights that cycle** (unreachable, more
   than 2 prompt cycles old, wrong publisher or rules hash). Its prompt part
   went to UID 0; its log reads `prompt blend: prompt part to uid 0`.
3. **A validator submitted stale-weights fallback weights** (it had not set
   weights for `cycle_length` blocks). These copy peer consensus and do not
   use the prompt weights.
4. **Each validator drops its own UID** from the prompt weights.

**Yuma consensus is the *aggregated* row:** the chain's stake-weighted
consensus across all validators' submitted weights. It doesn't match any
single validator's view; that's what it's for.

Code: `connito/validator/prompt_blend.py:blend_prompt_weights`,
`connito/shared/chain.py:_submit_fallback_weights`.

## Loader refuses a model split over several GPUs

**Symptom:** the miner or validator stops at startup with

```
the base model is split over devices [...]. Load it onto one GPU: split over several GPUs (transformers device_map), Qwen gives wrong outputs.
```

**Cause:** the base model ended up on more than one device, for example
because something loaded it with transformers `device_map="auto"` on a
multi-GPU host. That is refused on purpose: split over three GPUs, Qwen
returned wrong logits with no error (loss 12.42 instead of 2.04 on a test
sentence), and two GPUs only happened to be right.

**Fix:** run on one 48 GB GPU. On a multi-GPU host, pin the process to one
GPU with `CUDA_VISIBLE_DEVICES=<n>`, and run one miner per GPU, each with its
own hotkey.

Code: `connito/shared/modeling/mycelia.py:get_base_model`.

## fla warns that Triton is not supported

**Symptom:** at startup or at the first training step:

```
Triton is not supported on current platform, roll back to CPU
```

Training then runs, but falls back to a slower path.

**Cause:** the model's Gated DeltaNet layers run on flash-linear-attention
(fla) Triton kernels, which compile a small C launcher at first use. Without
the Python headers (`Python.h`), the compile fails, and fla only warns and
falls back. A system Python without its `-dev` package is the usual cause.

**Fix:** build the environment on a Python that ships its headers. A
uv-managed Python does; `--managed-python` makes uv use it even when a system
Python 3.10 exists (on Ubuntu 22.04, `uv venv -p 3.10` alone can pick the
system one, which has no headers):

```bash
uv venv --seed --managed-python -p 3.10 .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

On a uv release without `--managed-python`, run `uv python install 3.10`
first and pass `--python-preference only-managed` instead.

On a distribution Python, install its development package (for example
`python3.10-dev`) instead. Also check the NVIDIA driver is 570 or newer.

Code: `requirements.txt` (`flash-linear-attention`).

## cycle-api unreachable: the validator exits, the miner waits

Both roles ask the owner's phase service (`cycle-api.connito.ai`) where the
cycle is. When it stops answering (timeouts, or a 403 from its firewall),
each request is retried with backoff (`cycle.api_retries` 5,
`cycle.api_timeout_sec` 10, `cycle.api_backoff_sec` 2, so up to about two
minutes per request on timeouts), then given up. What happens next differs.

**Validator: exits, and recovers on restart.** Most of `wait_till`'s callers
wait for a phase to *start*, and those keep polling. But the validator's two
waits that end a few blocks *before* MinerCommit1 (15 and 5 blocks before;
the first one covers most of Train) stop after a failed poll with no phase
to report, and the validator then crashes on it. The log reads:

```
Network error calling https://cycle-api.connito.ai:443/..., will retry
wait_till: loop exited but phase_response is None for phase 'MinerCommit1' (block_offset=-15)
Quit training
AttributeError: 'NoneType' object has no attribute 'phase_name'
```

The process shuts its workers down and exits with a non-zero code. Under the operator
compose file (`restart: unless-stopped`) Docker restarts the container; it
boots in about 70 s. While the API is still down, the restarted validator
reaches the same wait and exits again, so expect a restart loop that ends once
the API answers. Two test validators crashed this way during a cycle-api
outage.

**Miner: waits, then carries on.** Every phase wait in the miner (Distribute,
MinerCommit1, MinerCommit2) waits for a phase to start, so it keeps polling
every few blocks and logging the network errors, and continues when the API
answers. Training already under way keeps running, but each optimizer step
also polls for the active task, logs `Owner API unreachable — staying on the
current task`, and can wait up to about two minutes for that poll while the
API times out. A miner whose commit phases fall inside the outage misses that
round's commits.

**What to do:** nothing on your side if the API is down for everyone (check
`curl -i https://cycle-api.connito.ai/get_phase` from another network). If
only your host gets a 403, see "HTTP 403 from `cycle-api.connito.ai`". Run the
validator under the compose file, or another supervisor that restarts it on
any exit.

Code: `connito/shared/cycle.py:wait_till`, `connito/shared/cycle.py:should_act`,
`connito/shared/helper.py:get_with_retry`, `connito/validator/run.py` (the
"Quit training" handler), `connito/shared/task_sync.py:sync_active_task`.
