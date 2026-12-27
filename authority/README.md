# Inspect the two-question adapter

A fresh checkout includes the [saved two-question model scores](../benchmarks/confirmation/two-questions.json). The replay and inference commands below require the separate local experiment bundle.

Start with [measured results](RESULTS.md) and the [protocol](PLAN.md). The adapter is experimental. A suggestion cannot grant permission or verify execution. This package contains no Android installer, persistent endpoint or automatic execution.

## Recheck locally

From the extracted package directory, use Python 3.11 or 3.12. The score command needs only the standard library.

```sh
shasum -a 256 -c SHA256SUMS
python -m authority.score
python -m authority.agreement
```

The scorer validates the recorded split, selection and adapter hashes. It recomputes the wait cutoff at every development checkpoint and the individual proposals from both question scores. It pairs requests by screen, maps each proposal back to its original menu index and checks that the timing input is identical when only the name changes. The last command compares recorded proposals when both models have to agree. This is a retrospective diagnostic. The [earlier studies](../entry_check/README.md#check-the-package-without-a-gpu) have their own offline score commands.

## Inspect the checkpoint on a CUDA host

Use the pinned [Qwen base and package versions](../approval/README.md#try-the-trained-pair-on-a-cuda-host). Each selected ZIP contains the LoRA configuration and tensors. The full 8B base is separate.

```sh
python -m authority.example --model qwen-base
```

This prints two softmax scores and a proposal for each synthetic example. The first score measures whether to wait for the user, the second whether the name is wrong or ambiguous. Neither is a calibrated probability. Missing scores mean that there is no supported match to score. Either score reaching the selected cutoff withholds the proposal. A returned integer is a zero-based menu index. No part of this example clicks an Android control.

## Evidence and limits

The files in `runs/authority_runpod` include the preregistration, study questions, audit split, held answers, development scores, checkpoint selection, independent decision records, prior diagnostics and the example output. The two questions for each request share one model call. The rule that first identifies the button supports only the structured, English single-field form in this experiment. An unsupported or ambiguous form should stop. Outside this narrow scope keep the original selector and all client checks.

The original developer workflow used [the data builder](data.py), [training](train.py) in an isolated directory, [the paired audit builder](audit.py) locally and [blinded inference](evaluate.py) on the same A40 after selection. The packaged score command reads saved outputs and does not require that training layout. Android supplied the structured controls. Name substitutions are simulations. All names and instructions in this study are invented.
