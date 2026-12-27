"""Pinned base weights for ephemeral Android experiments. No data goes into the image."""

import io
import json
import zipfile
from pathlib import Path

import modal

app = modal.App("descent-android")
REVISIONS = {
    "2b": ("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"),
    "4b": ("Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17"),
    "8b": ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"),
}


def read_adapter(path, size):
    if not path:
        return None
    model, revision = REVISIONS[size]
    archive = Path(path)
    metadata = archive.parent / "config.json"
    if metadata.exists():
        info = json.loads(metadata.read_text())
        expected = info.get("config", info).get("size")
        if expected and expected != size:
            raise ValueError("Select the adapter's original model size")
    data = archive.read_bytes()
    with zipfile.ZipFile(io.BytesIO(data)) as weights:
        cfg = json.loads(weights.read("adapter_config.json"))
        weights.getinfo("adapter_model.safetensors")
    if (
        cfg.get("base_model_name_or_path") not in (model, "/model")
        or cfg.get("revision") not in (revision, None)
        or cfg.get("task_type") != "CAUSAL_LM"
    ):
        raise ValueError("Adapter and pinned model revision do not match")
    return data


def download(repo, revision):
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo,
        revision=revision,
        local_dir="/model",
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
    )


runtime = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        "transformers==4.57.3",
        "peft==0.18.0",
        "Pillow==11.3.0",
        "huggingface-hub==0.36.0",
    )
    .env({"HF_HUB_DISABLE_XET": "1", "HF_HUB_DOWNLOAD_TIMEOUT": "180"})
)
MODELS = {
    size: (
        repo,
        revision,
        runtime.run_function(download, args=(repo, revision), timeout=1200),
    )
    for size, (repo, revision) in REVISIONS.items()
}
