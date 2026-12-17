# Candidate outcome-preference experiment

The installed mlx-lm 0.32.2 has supervised LoRA, not a native DPO trainer. This standalone candidate implements offline DPO on the pinned synthetic oracle-ranked preference pairs. The environment is not sampled during optimization. This is **not on-policy RL**. Keep it distinct from reward-weighted SFT (which would omit the rejected-response/reference-margin term).

Only adapter weights are trainable. Before any update, cache chosen-minus-rejected reference logits from the exact final V3 checkpoint, then train 64 one-pair steps with seed 7319, AdamW at 2e-5, beta 0.2. A shared log-softmax normalizer cancels in the single-token margin. Each selected prompt is unique and selection cycles across the three training families. No held-out tasks are read. Cache and optimizer require Metal only when explicitly authorized.

Repro prerequisites: exact pinned pair JSONL, cached Qwen3-0.6B MLX export, exact warm V3 adapter/config, pinned Python MLX environment, free serial Metal slot. A clean paired outcome evaluation must apply the **same extended multi-step prompt** to both warm V3 and the DPO adapter in a fresh preregistered simulator suite. Its positive/negative non-action gates remain outside training. The original V3 holdout and prompt must not be reused for tuning or promoted to a new outcome comparison.

```sh
python preference.py --pairs /path/to/preferences.jsonl --output fresh-plan
/path/to/mlx/python preference.py --pairs /path/to/preferences.jsonl \
  --model /path/to/local/base --adapter /path/to/v3/adapter \
  --output fresh-run --train
```

Live training has not been exercised; only deterministic planning, validation and syntax were tested. Prior V3 took about 72s for 256 minibatches; budget roughly 45–120s for this small uncompiled pilot plus independent evaluation, subject to Metal/JIT behavior. No real-device effects, network, export, or publication.

The first runtime preflight stopped before any optimizer step because the copied V3 384-token guard was shorter than four prompts in the fixed DPO schedule. Offline tokenizer-only preflight measured 343–386 tokens, safely below the model’s 40,960 configured positions. A fresh run uses a 400-token guard (no truncation or schedule/optimizer changes) and preserves the failed preflight log.
