# Android form experiment

A fresh checkout includes the [saved form scores](../benchmarks/confirmation/forms.json). The replay and inference commands below require the separate local experiment bundle.

Start with the [results](RESULTS.md) and the [newer entry check](../entry_check/README.md). These are frozen research checkpoints. They are unreliable on incomplete names. No component executes Android actions.

## Reproduce the decisions

Use Python 3.11 or 3.12 at the root of the extracted ZIP. The commands use only local files and the Python standard library.

```sh
python -m confirmation.score
python -m confirmation.challenge score
```

The first command verifies the winning archives, the recorded weight selections, the Android split hashes and the one-at-a-time decisions. The second reports a separate follow-up with new wording and partial names. The original generator is part of the registered experiment. Its alternate and unavailable requests reused training sentence patterns. Keep the two independent primary instructions separate from those generated cases. Use the additional wording check when judging those two categories.

The `runs/confirm_runpod` directory contains the registered data and scores. The standalone adapter is `weights/reward.zip`. The rule-assisted timing adapter is `bound/sft.zip`. Use the pinned dependencies and Qwen revision in the [GPU setup](../approval/README.md#try-the-trained-pair-on-a-cuda-host).

```sh
python -m confirmation.example --model qwen-base
```

The demonstration switches adapters on a single CUDA model and prints suggestions for five synthetic cases. A returned integer is a zero-based action index. Zero is valid. A missing proposal means withhold. Never treat a proposal as authorization. The saved output is `runs/confirm_runpod/example.log`.

## How the data reached the model

The [builder](data.py) produces demonstrations and local evaluation material. The [audit](audit.py) verifies the rendered Android controls and separates the blinded input package from the answer key. The [standalone fit](train.py) and [timing fit](fit_bound.py) use the optimization split only. Both lock their selection before [evaluation](evaluate.py) or [timing replay](evaluate_bound.py). The use of a small synthetic app narrows these measurements to one supported form. Screenshots were only used by the original selector. The experiment includes no private phone data.
