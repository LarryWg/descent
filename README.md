![Descent banner: a blue wireframe wave on a dark background](assets/descent-banner.svg)

# Descent

Descent is a desktop-first research project for an open-weight model that can read software interfaces and propose grounded actions. The first target is a small model that can point to the right control, annotate a screen, and help finish short desktop tasks. [Freedive](https://github.com/LarryWg/freedive) is a potential Android client, not a requirement for using the model.

**Status:** This repository contains training experiments and simulated evaluations. There is no released Descent checkpoint, verified desktop score, or measured cost comparison with Skydive.

## Design

- **Model:** A screenshot, a goal, and recent progress go in. A target, annotation, typed action proposal, or abstention comes out.
- **Runtime:** The client supplies the screen and checks that a proposal is current and allowed before doing anything. The model does not grant itself permission. Stop and cancellation belong to the client.
- **Desktop first:** Start with disposable Linux desktops and local browser fixtures. Reuse the weights on mobile only after checking runtime compatibility, unfamiliar touch layouts, memory, and latency on real phones.

## Evaluation

Compare the stock and post-trained models on the same held-out tasks and harness. Measure screenshot grounding separately from task completion, which requires checking the final app state. Report task success, median and p95 latency, wrong or stale proposals, and **total cost per verified success**, including failures and retries. A Skydive comparison needs matched tasks, a named tier, and a documented cost basis.

### Earlier experiments

These runs motivated the desktop-first design. They are not desktop or phone benchmarks.

- [Verified-trajectory SFT](results/v11/RUN.md) moved from 1/24 to 2/24 completed synthetic goals, but wrong branches increased. No model was promoted.
- [Compact action slots](results/v2/RUN.md) improved reply formatting but regressed on completion and wrong actions.
- [Original MLX baseline](results/RUN.md), [paired results](results/paired.svg), and [experiment log](results/ITERATIONS.md) record the other runs and their limitations. The original replay exposed scenario-family hints, so its scores are diagnostic only.

## Quick start

Run the existing replay-evaluator checks with Python 3:

```sh
python3 -m unittest discover -s tests -v
```

To reproduce the archived supervised experiment, use Apple Silicon and a local copy of the [pinned Qwen3-0.6B MLX 4-bit checkpoint](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/73e3e38d981303bc594367cd910ea6eb48349da8):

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

Use fresh output paths for each run. The reproduction uses synthetic data and does not interact with a device. See [data generation](data/DATA.md), [evaluation](eval/EVAL.md), and [run notes](results/RUN.md) for details.

## Contributing and licensing

Useful contributions include independently verified task checks, reproducible baseline runs, and failure cases from disposable test apps. Keep test cases separate from training data, and keep credentials, personal screenshots, and private traces out of commits.

A repository license has not been added yet. Check each upstream model and dataset's terms before reuse or redistribution. No Descent weights are distributed here.
