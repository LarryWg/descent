# freedive-training

Post-training lab for [Freedive](https://github.com/LarryWg/freedive), an offline Android assistant. Teach a small model to choose a valid action from the current screen or abstain.

## Benchmarks

[Verified multi-step training](results/v11/RUN.md) improved from **1/24 to 2/24** complete simulated goals, but increased wrong actions. The Android test harness is separate and has no model score yet.

[Compact choice slots](results/v2/RUN.md) improved formatting, but completed fewer simulated goals and proposed more wrong actions. [Follow-up experiments](results/ITERATIONS.md) also failed the joint completion/refusal gate. No model is ready to ship.

**Original diagnostic:** the adapter regressed. It completed fewer simulated goals and produced 32 invalid replies, versus none for the base model. It is not ready to ship.

| Qwen3‑0.6B | Correct next actions | Simulated goals | Correct refusals | False action choices¹ | Invalid replies | Warm p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Base](results/base.json) | 10/22 | 5/16 | 5/20 | 15/18 | 0/42 | 71.6 / 78.4 ms |
| [Supervised adapter](results/sft.json) | 1/22 | 1/16 | 0/20 | 5/18 | 32/42 | 86.9 / 90.4 ms |

¹ Counts valid offered IDs on refusal cases with at least one candidate. Invalid replies are failures, not correct refusals. The adapter’s lower false-choice count does not establish improved refusal behavior.

[Chart](results/paired.svg) · [Run details](results/RUN.md)

Both arms received the same explicit JSON instructions. The original replay exposed scenario-family hints via synthetic package names, so treat it as a [diagnostic](results/RUN.md#benchmark-metadata-caveat), not a clean generalization estimate. The frozen English/Chinese suite measures exact choices and simulated goal completion, not Android execution. Warm model-call latency on Apple M5 excludes device interaction and speech; no Skydive comparison was run. A separate closed-loop simulator confirmed the regression: **6/12 → 1/12 verified goals**. See [run details](results/RUN.md#closed-loop-simulator).

## Reproduce

Use Apple Silicon and a local copy of the [pinned Qwen3‑0.6B MLX 4-bit checkpoint](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/73e3e38d981303bc594367cd910ea6eb48349da8).

```sh
python3 -m venv .venv
PY=.venv/bin/python
"$PY" -m pip install -r requirements.txt
MODEL=/absolute/path/to/local/model
mkdir -p runs
"$PY" data/generate.py --out runs/data
sh tools/run-local.sh "$PY" "$MODEL" runs/data runs/sft 256
"$PY" eval/evaluate.py --model "$MODEL" --explicit-json --output runs/base.json
"$PY" eval/evaluate.py --model "$MODEL" --adapter runs/sft --explicit-json --output runs/tuned.json
"$PY" eval/compare.py runs/base.json runs/tuned.json
```

Use a fresh output directory for each run. Training examples are synthetic and separate from the frozen evaluation fixtures. The lab does not connect to a phone, execute actions on a device, or publish an Android checkpoint.
