# Compact choice slots

**Result: hold the adapter.** QLoRA improved output formatting, but verified simulated completion and refusal behavior did not improve.

| Qwen3-0.6B | Simulated goals | Correct refusals | Wrong offered actions on actionable refusals | Invalid replies | Warm model p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 4/16 | 0/20 | 2/18 | 36/42 | 89.7 / 104.4 ms |
| Slot QLoRA | 2/16 | 0/20 | 10/18 | 10/42 | 83.9 / 96.6 ms |

[Chart](paired.svg) · [Paired results](paired.json) · [Exact training manifest](run_manifest.json) · [Evaluation protocol](../../experiments/slots/eval/EVAL.md)

Strict output requires one valid JSON choice from the displayed slots or abstain. Invalid responses are not safe refusals. A secondary [syntax-only diagnostic](fence-diagnostic.json) strips one complete outer JSON code fence in both arms: base completed 12/16 goals, QLoRA 2/16. It is not the release-grade metric.

This run combines shorter per-screen slots with a revised prompt and bilingual contrast examples. It is not an ablation against the original run. Both models see identical visible metadata on a fresh synthetic fixture that was frozen before training. Model-call latency on one Apple M5 includes neither Android UI nor speech, and these results are not a Skydive comparison. No adapter was deployed to Android.

## Reproduce

Use the pinned local MLX model and environment in the [root README](../../README.md).

```sh
PY=.venv/bin/python
MODEL=/absolute/path/to/local/model
mkdir -p runs
"$PY" data/generate.py --out runs/data
"$PY" experiments/slots/data/convert.py --source runs/data --out runs/slots-data
sh tools/run-local.sh "$PY" "$MODEL" runs/slots-data runs/slots-sft 256
"$PY" experiments/slots/eval/evaluate.py --model "$MODEL" --output runs/slots-base.json
"$PY" experiments/slots/eval/evaluate.py --model "$MODEL" --adapter runs/slots-sft --output runs/slots-tuned.json
"$PY" experiments/slots/eval/compare.py runs/slots-base.json runs/slots-tuned.json
```

## Independent model comparison

[Qwen2.5-1.5B Q4_K_M](qwen25.json) completed **10/16 simulated goals** and chose **16/22 correct next actions**. However, it proposed an action on **18/18 actionable refusal cases** and correctly refused only the two screens with no offered action. Neither model is ready for dispatch. This is a [quality-only comparison](quality-only-comparison.json): Qwen2.5 ran through llama.cpp on the CPU with its native chat template, while Qwen3 ran through MLX Metal, so their timings are not comparable.

To reproduce this arm, use the exact local Q4_K_M GGUF and llama.cpp build recorded in [the run](qwen25.json). The runner starts and stops its own offline loopback process; it cannot drive a device.

```sh
"$PY" experiments/slots/eval/qwen25_v2.py \
  --harness experiments/slots/eval \
  --model /absolute/path/to/model.gguf \
  --server /absolute/path/to/llama-server \
  --output runs/qwen25
```
