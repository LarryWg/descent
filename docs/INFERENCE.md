# Using the adapter

This guide assumes you have an exported adapter. To produce one, follow the [training recipe](TRAINING.md#freeze-and-evaluate). For a fresh clone without weights, [replay the recorded decisions](../benchmarks/README.md).

The archive contains two PEFT files, `adapter_config.json` and `adapter_model.safetensors`. It needs the pinned Qwen3-VL base model and the choice formatting in [policy.py](../policy.py). It is a server-side control selector. It cannot run directly as an Android APK or as a general chat completion model.

Use the run configuration for model size, pixel budget, coordinates, extended context and numeric display hints. Keep these identical when comparing checkpoints. If you have the export from a final experiment, its adjacent `config.json` includes those settings and the parent adapter digest.

## Score a synthetic screen on a CUDA machine

The tested Modal image uses Python 3.11. Install the same dependencies in an isolated environment. The first call to `snapshot_download` fetches public base weights. It receives no Android observations.

```sh
uv pip install modal==1.7.1 torch==2.8.0 torchvision==0.23.0 transformers==4.57.3 \
  peft==0.18.0 Pillow==11.3.0 huggingface-hub==0.36.0
```

Run from the extracted bundle root with `python example.py`. The code below is also available for a source checkout. By default it downloads the pinned model into the Hugging Face cache. If you already have the exact revision from the [model card](../MODEL_CARD.md#model), set `DESCENT_BASE_DIR` to its local directory to use it offline. That path is trusted to contain the correct revision.

```python
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download
from learner import Agent
from platform_modal import REVISIONS, read_adapter

archive = Path("runs/final8/release.zip")
config = json.loads(archive.with_name("config.json").read_text())["config"]
model, revision = REVISIONS[config["size"]]
folder = os.environ.get("DESCENT_BASE_DIR") or snapshot_download(
    model,
    revision=revision,
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
)
agent = Agent(config, read_adapter(archive, config["size"]), model_dir=folder)
example = {
    "goal": "Open the collection list.",
    "app": "Art Notebook",
    "history": [],
    "rows": [
        [7, "Collections", "tab", "tap", [0, 800, 500, 950]],
        [2, "About", "tab", "tap", [500, 800, 1000, 950]],
    ],
}
print(agent.predict([example])[0])
```

The packaged example returned row `7` for Collections using the pinned local base on an NVIDIA L40S. A separate batch on the same synthetic screen returned `7` for Collections, `2` for About and `None` for both a missing Sketches tab and a request to ask first. These four checks exercise loading and output interpretation. See the [public screen study](../followup/RESULTS.md#transfer-to-public-android-screens) for more demanding requests.

For an image observation, supply `pixels` as JPEG or PNG bytes from the same view. A missing image stays absent. In mixed mode the `actions` list must be built from that observation and the user's goal. See [navigation data](NAVIGATION.md).

## What the result means

`prediction` is a positive current row ID in tap mode or a zero-based action index in mixed mode. A Python `None` means stop or ask. Index zero is a real choice in mixed mode. `confidence` and `p_stop` are softmax probabilities over this menu. Neither is a calibrated probability of task success.

Keep the user's instructions separate from the screen. A proposal has no authority to dispatch. Pip must still check focus, identity, duplicates, edits, approval and completion on the device. A stop by itself does not prove the task succeeded. The [Pip smoke test](PIP.md) exercises a single navigation step and checks the resulting device independently.

Run `python compare.py runs/final8/start --confidence 0.95` to inspect how often a proposal above a score threshold matched a reference decision. Coverage counts such proposals divided by all decisions. Precision counts correct proposals divided by the proposals above the threshold. Stops are excluded from proposals. A high score can still accompany an invalid tap. This diagnostic never authorizes execution.
