# `eval_status_label` reference

## No eval status is set

Validators do not download or evaluate miners' trained residual shards, so
they set no `eval_status_label` (the `validator_miner_eval_status` gauge) and
produce no `val_loss`, `score_latest` or `score_avg`. A missing eval status is
expected for every miner and needs no action.

Chain weights come from the prompt weights that the prompt validator
publishes: each validator gives 25 % to UID 0 (the subnet owner) and splits
75 % in proportion to the prompt weights. See `scoring.md`, "How chain weights
are set: prompt weights plus the owner share".

The labels and their codes are still defined in
`connito/shared/telemetry.py:EVAL_STATUS_CODES`, but no validator with
`evaluation.background_worker_enabled: false` sets them.

Code: `connito/validator/run.py` (the `background_worker_enabled` checks),
`connito/validator/prompt_blend.py:blend_prompt_weights`.
