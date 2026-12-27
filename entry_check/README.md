# Replaying Pip confirmation choices

A fresh checkout includes the [saved balanced model scores](../benchmarks/confirmation/balanced.json). The replay and inference commands below require the separate local experiment bundle.

Use these adapters to inspect proposals for a populated Android form. A proposal has no authority to tap. The original selector and all three research studies remain separate. Read the [results](RESULTS.md) before trying the examples.

## Check the package without a GPU

Use Python 3.11 or 3.12 from the root of the extracted ZIP. The saved decisions and local answers suffice for the commands below. No credentials or network connection are needed.

```sh
shasum -a 256 -c SHA256SUMS
python -m entry_check.score
python -m entry_check.score --balanced
python -m confirmation.score
python -m confirmation.challenge score
python -m approval.score runs/ask_runpod
python -m approval.score runs/ask_runpod/extension
python -m approval.reserve --score runs/ask_runpod
python -m approval.reserve --score runs/ask_runpod/extension
python -m approval.public report
```

The first two Python commands recompute the development sweep, verify the checkpoint, validate the on-device control records and recompute every threshold decision. The 95% intervals use 3,000 bootstrap draws of complete screens. Related requests on one form stay together in every draw. See the earlier [form](../confirmation/README.md) and [timing](../approval/README.md) studies for their own protocols.

## Try local inference

The example needs CUDA and a local copy of the pinned Qwen3-VL-8B-Instruct revision. The [dependency and download commands](../approval/README.md#try-the-trained-pair-on-a-cuda-host) produce the `qwen-base` directory. Use a dedicated environment with the same versions. The following examples use synthetic strings. Neither one connects to Android or creates a cloud resource.

```sh
python -m entry_check.example --model qwen-base
python -m entry_check.example --model qwen-base --balanced
```

The checkpoint and wait cutoff are read from the recorded selection. A missing wait score means that no eligible control was found. A score at or above the cutoff withholds the proposal. Scores come from a two-way softmax and are uncalibrated. A zero-based action index, including zero, is a proposal. A missing action means hold. Ask the user to resolve unknown or ambiguous state. Always recheck the actual target, current focus and field before any separately approved execution.

## Files and provenance

The latest runs are in `runs/consent_runpod`. The first pass uses `weights/selection.json` and the additional pass uses `balanced/selection.json`. Each folder contains its selected adapter and saved development scores at all five checkpoints. Both used the [same data protocol](PLAN.md) and [balanced extension](BALANCE.md). The archive omits nonwinning weights, private host configuration and the 8B base model.

The package was renamed from `consent` to `entry_check` after a full checkout test found a collision with the original `consent.py` dataset. The exact registered files are in `registered-source.zip` under their original names. The adapter tensors and recorded inputs did not change. Running the current [builder](data.py), [balance step](balance.py) and [audit planner](audit.py) reproduced the same inputs. The scorer checks the original registered file hashes.

The blinded audit uses 80 native Android renders containing invented text. The evidence includes the observed control trees and image digests. The models receive structured text only. Test answers remain local. Recapturing the full sequence requires the original checkout, the dedicated Android app and emulator. The Android client still owns stop, preview, approval, dispatch and result verification.
