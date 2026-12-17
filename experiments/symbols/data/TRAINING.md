# V3: one-symbol policy

Local supervised QLoRA of Qwen3-0.6B (cached MLX 4-bit export), with V2 synthetic application snapshots and task labels preserved. Replaced the JSON serialization objective with one uppercase offered slot A–E or X to abstain. This is offline supervised learning, not online RL and not an action execution policy. Protected/negated/read-vs-effect requests still need independent controls. Single-token validity does not establish semantic accuracy.

```sh
python3 convert.py /path/to/pinned-v2-data data
sh run-local.sh /path/to/mlx/python /path/to/local/model data adapters 256
python3 summarize_training.py train.log training_metrics.json --expected-iters 256
python3 record.py
```

Holdout is independently authored, never loaded by this runner. Primary call protocol and any token-masked diagnostic must be reported separately. Equal 256-microbatch budget and QLoRA hyperparameters as V2; same semantic examples, but a changed system prompt and target representation. This does not isolate only JSON punctuation as the cause of any change. The validation points are sampled batches, not a paired accuracy measure. No model export or shipment.
