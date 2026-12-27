# Descent for Pip on Android

This is an experimental selector for a single Android action. Pip supplies the user's goal, the app, recent actions and the current controls. An image can accompany the controls. The selector scores a finite menu and returns one proposal or a stop. A stop can mean the goal is satisfied, a target is missing or the request needs clarification.

## Model

| Property | Value |
| --- | --- |
| Base | [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) |
| Base revision | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` |
| Adaptation | Rank 8 LoRA, alpha 16, language attention query, key, value and output projections |
| Trained parameters | 7,667,712 in 288 tensors, stored as FP32 |
| Inference | PyTorch, BF16 base, greedy selection over valid action letters |
| Image setting | 262,144 maximum processor pixels |
| Runtime | Hosted CUDA GPU in these experiments |

The [inference example](docs/INFERENCE.md) loads the base and the adapter. The archive contains the adapter only. A general text generation endpoint would also need the observation format and scoring logic in [policy.py](policy.py) and [learner.py](learner.py). No model server is deployed by the training process.

## Local release

Use the [public benchmark files](benchmarks/README.md) to replay the scores directly from a clone. Weights and local experiment bundles are excluded from Git. To train a new adapter, follow the [training recipe](docs/TRAINING.md).

The full local bundle is `runs/pip-android-8b.zip`. Extract it into an empty directory. The copy of `example.py` at its root contains the synthetic example from the inference guide. You can recompute the main paired scores with Python 3.11 and no GPU, credentials or downloads.

```sh
python compare.py runs/holdout8/start runs/final8/start
```

The `blind` row covers the independent 800 examples. The optional package breakdown and single-run analysis need the original data files. The local bundle leaves out the public dataset, raw Android captures, optimizer intermediates and Qwen base weights.

| In the bundle | Contents |
| --- | --- |
| `runs/final8/release.zip` | PEFT adapter for the [pinned base](#model) |
| `runs/final8/config.json` | Inference settings and source hashes |
| `runs/selection.json` | Pre-evaluation decision and original archive hash |
| `runs/lineage.json` | Training stages, parent hashes, counts and seeds |
| `runs/live-summary.json` | Device results and model request counts by suite |
| `runs/holdout8/metrics.json`, `runs/final8/metrics.json` | Paired base and tuned decisions for the frozen tests |
| `runs/rows-base8`, `runs/rows-only8` | Paired follow-up scores after removing screenshots |
| `runs/approval8/sft-1.zip` | Separate experimental adapter for the [approval study](followup/RESULTS.md) |
| `runs/carryover8/metrics.json` | Approval comparison on 66 new AndroidControl validation episodes |
| `runs/export_check/result.json` | Results and hashes from running the packaged example with the local base |
| `runs/intent8/head.json` | [First classifier](followup/INTENT_RESULTS.md) for comparison |
| `runs/mixed8/head.json` | [Broader training mixture](followup/MIXED_RESULTS.md), including regressions |
| `runs/scope8/head.json` | Optional [two-step instruction classifier](followup/SCOPE_RESULTS.md), trained separately and evaluated offline |
| `runs/individual8/metrics.json` | [Stability check](followup/SCOPE_RESULTS.md#one-request-at-a-time) comparing group and single decisions on an L4 |

The SHA-256 of `release.zip` is `1abb4f03ad433c6df632f6c8b9b853a954d882c06c69381bb652a9429a8d87b5`. The original training archive and the inference export have different ZIP hashes. Their 288 named tensors and PEFT configurations match. The SHA-256 of the safetensors file in both archives is `91d385b58ace6317f9dee9bb348f3a4ab8d57577cf5ef6fc40c19c47f70d5d9a`.

## Training

The [training recipe](docs/TRAINING.md) starts a new adapter from the pinned base. It uses the public [AndroidControl](docs/DATA.md) demonstrations, invented menus and notices, digit entry, matched destinations and recordings from disposable Android emulators. Supervised examples can share underlying screens and are revisited across stages. Training counts are exposures, so they exceed the number of unique Android states.

One live reinforcement learning stage samples trajectories in [Fossify Calculator](docs/CALCULATOR.md) and compares each result with the other attempts for that request. A separate one-step reward stage uses observation labels to penalize an inappropriate action more than an unnecessary stop. The trainer never supplies the emulator's receipt, expected target ID or correctness signal as part of the policy input.

## Operating limits

The [approval experiments](approval/RESULTS.md) are separate adapters. A broad filter reduced correct public taps from 655 to 566 of 800. Restrict the [form-specific checks](entry_check/RESULTS.md) to offline research on the documented layout. Their scores describe proposed decisions on populated dialogs and do not establish permission to submit anything.

- Use a fresh screen after every action. Tap IDs refer only to that screen. For mixed operations, index zero is valid. Only a null prediction means stop.
- A proposal cannot authorize an action. The phone must preview and recheck the target, preserve the user's ability to cancel, and apply its approval rules. Keep instructions in app content untrusted.
- The model may propose the wrong control with high confidence. Recheck completion using independent app state. A selected tab does not establish that a later operation was completed.
- A request to give the final go-ahead frequently elicited a proposal. In the follow-up study, identical screens produced very different results when the same restriction was rephrased. Do not let the model decide that the user has granted approval.
- The live checks use English-language disposable emulators. The [Pip integration](docs/PIP.md) permits one Clock navigation tap per request. The other live tests use dedicated drivers.
- The model requires structured controls. A screenshot alone is insufficient. Hosted inference would transmit the supplied screen contents to the host. The experiments used public or synthetic data, and the release omits screenshots.

Read [the evaluation procedure](docs/EVALUATION.md) and [the measured results](RESULTS.md) before using this model. Per-decision agreement cannot establish reliability on an entire phone task.
