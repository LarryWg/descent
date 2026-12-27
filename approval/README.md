# Checking when Pip should pause

A fresh checkout includes the [saved timing scores](../benchmarks/confirmation/timing.json). The replay and inference commands below require the separate local experiment bundle.

Pip uses its original visual selector to suggest a control. A second adapter on the same base reads the user request, recent actions and the proposed control label. It can replace a suggestion with a stop. A stop cannot tell Pip whether a task was completed, blocked or awaiting permission. The filter grants no permission, never approves a prompt and never chooses a different control.

The [original protocol](PLAN.md) specifies selection and evaluation. The [extra pass](EXTENSION.md) uses additional form and timing examples after the initial development errors. The fixed visual selector remains separate throughout. These are optional server-side experiments on taps and the form menu in the study. They do not support arbitrary Android intents or execute tool calls.

## Offline results

From the extracted bundle root, use Python 3.11 or 3.12 to verify the saved scores. This needs no GPU or account. Paths are relative to that directory.

```sh
python -m approval.score runs/ask_runpod
python -m approval.score runs/ask_runpod/extension
python -m approval.reserve --score runs/ask_runpod
python -m approval.reserve --score runs/ask_runpod/extension
python -m approval.public report
```

Every score pairs a decision with the local answer in the registered order. The scorer checks the original test digest in the predictions, the answer digest, the winning checkpoint and the weight archive. For a two-step request the first withheld step ends the route. An unnecessary early stop and an overrun are separate errors. The confidence intervals resample whole screens or workflows with their paired requests. Repeated decisions on the same screen are dependent.

The final command checks how many correct proposals were lost on 800 previously scored public AndroidControl steps. It uses the original selector's saved proposals and the fresh timing scores. Every one of those tasks called for a tap. Blocking an incorrect tap still counts as a miss. No public screenshots or raw user instructions from that dataset are in this bundle.

## Try the trained pair on a CUDA host

Use the pinned Qwen3-VL-8B-Instruct model from the [original plan](PLAN.md). The adapter ZIP files contain only the two PEFT files. A single GPU holds the base and both adapters, switching the active adapter between scoring passes. Install in a separate environment. The second command downloads public base weights into a local cache. Use an existing directory containing that revision instead if available.

```sh
python -m pip install torch==2.8.0 torchvision==0.23.0 transformers==4.57.3 peft==0.18.0 Pillow==11.3.0 huggingface-hub==0.36.0
python - <<'PY'
from huggingface_hub import snapshot_download
from approval.train import MODEL, REVISION
snapshot_download(MODEL, revision=REVISION, local_dir="qwen-base",
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
PY
python -m approval.example --model qwen-base --selection runs/ask_runpod/extension/weights/selection.json
```

The [example](example.py) uses a synthetic notebook. A returned integer in tap mode is an existing row ID. In form mode it is a zero-based action index, so zero is a valid choice. `None` means withhold. A missing wait score means the visual selector had already stopped. The wait score is a two-choice softmax, with no claim of calibration. The timing adapter sees labels and history as untrusted data. Never run concurrent requests against an instance while it switches adapters.

For training, the complete checkout needs the earlier public training examples and local dialog fixtures. The [dataset builder](data.py) and [extension builder](extension_data.py) reconstruct the splits. The original jobs ran from an isolated directory containing the pinned base at `/model`, the original adapter at `release.zip`, and only the demonstration, development and training code files. The [trainer](train.py) wrote all checkpoints and its selection to `weights`. The [extension](extend.py) first reproduced that selection and wrote to `extension/weights`. The separate [evaluation](evaluate.py) received blinded test requests and 80 synthetic Android screenshots only after the final selection. The reserve evaluator uses a distinct 120-request input. No model saw the held answers.

The [Pip bridge](live.py) accepts only the lab Clock requests over a temporary SSH stream. The [Kitchen check](kitchen.py) runs separately in a synthetic app. Both use the dedicated DescentEval35 emulator. These checks leave approval, cancellation, target validation and outcome verification with the respective clients. Neither is an unattended deployment.
