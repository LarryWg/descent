# Verified-trajectory supervised fine-tuning

**Result: no model promoted.** On the same 40-episode closed-loop synthetic benchmark, base Qwen3‑0.6B verified 1/24 positive goals; the supervised adapter verified 2/24. Wrong available branches increased from 20/24 to 22/24. Both completed zero Chinese positive goals and zero reversible-change positives. The adapter gained an exact four-step read and a two-step navigation but lost a previously successful read.

| Qwen3-0.6B | Verified synthetic goals | Wrong available branches | Actionable refusal failures |
| --- | ---: | ---: | ---: |
| Base | 1/24 | 20/24 | 6/8 |
| Verified-trace adapter | 2/24 | 22/24 | 5/8 |

Both passed the independent seeded model Stop probes (4/4) and the simulator host vetoes (12/12 after Stop, 12/12 without a trusted tick). This is a test of synthetic mechanics, not proof of Android Stop, native completion, or Skydive parity.

[Aggregate results](paired-summary.json) · [Run manifest](run_manifest.json) · [Training dataset generator](../../experiments/verified-traces/data/EXPERT.md). The evaluation cases and oracle are intentionally sealed separately from Git. The aggregate is extracted from the full paired report whose SHA256 is `c732369d6a8ab6d0d823c8ac6b509863bb541811bd7d6570934d2f8a52e9e676`; the run summaries retain model, input and oracle hashes. The separate known native test accepted six scripted outcomes and rejected twelve unchanged or wrong-state controls; no model took that test.

## Reproduce training

Use the pinned local MLX model in the [root README](../../README.md). No third-party training service or model checkpoint is published here.

```sh
PY=.venv/bin/python
MODEL=/absolute/path/to/local/model
mkdir -p runs/v11-data
"$PY" experiments/verified-traces/data/generate.py --out runs/v11-train
"$PY" experiments/verified-traces/data/generate_dev.py --out runs/v11-dev
cp runs/v11-train/train.jsonl runs/v11-dev/valid.jsonl runs/v11-data/
sh experiments/verified-traces/train/run-local.sh "$PY" "$MODEL" runs/v11-data runs/v11-sft 96
```
