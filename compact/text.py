"""Encode short pieces of text once. Only use local model files."""

from hashlib import file_digest, sha256
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from compact.state import recent

MODEL = Path("local_device/minilm-l6")
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
WEIGHTS = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def texts(row):
    yield row["goal"]
    yield row["app"]
    yield from recent(row)
    for control in row["rows"]:
        yield control[1]
    for action in row.get("actions", []):
        if "type" in action:
            yield action["type"]


class Encoder:
    def __init__(self, device="cpu", folder=MODEL, expected=WEIGHTS):
        from transformers import AutoModel, AutoTokenizer

        if digest(folder / "model.safetensors") != expected:
            raise ValueError("Unexpected MiniLM checkpoint")
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.net = (
            AutoModel.from_pretrained(
                folder, local_files_only=True, use_safetensors=True
            )
            .eval()
            .to(device)
        )
        self.device = device

    @torch.inference_mode()
    def encode(self, items):
        inputs = self.tokenizer(
            items, padding=True, truncation=True, max_length=96, return_tensors="pt"
        ).to(self.device)
        hidden = self.net(**inputs).last_hidden_state
        mask = inputs.attention_mask.unsqueeze(-1)
        return F.normalize((hidden * mask).sum(1), dim=1).cpu()


def vocabulary(groups):
    items = {
        "",
        "Stop",
        "Wait",
        "Back",
        "scroll up",
        "scroll down",
        "scroll left",
        "scroll right",
        "scroll forward",
        "scroll backward",
    }
    for rows in groups.values():
        for row in rows:
            items.update(texts(row))
    return sorted(items, key=lambda s: (len(s), s))


def embeddings(items, device, folder=None, encoder=None):
    key = sha256((REVISION + repr(items)).encode()).hexdigest()
    path = folder / f"labels-{key}.safetensors" if folder else None
    if path and path.is_file():
        return load_file(path)["vectors"]
    encoder = encoder or Encoder(device)
    parts = []
    for i in range(0, len(items), 256):
        parts.append(encoder.encode(items[i : i + 256]))
        if len(items) > 8192 and i % 8192 == 0:
            print("Encoded", i, "of", len(items), flush=True)
    result = torch.cat(parts)
    if path:
        save_file({"vectors": result}, path)
    return result


if __name__ == "__main__":
    from compact.data import evaluation, training

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    enc = Encoder(device)
    print(device, "frozen", sum(p.numel() for p in enc.net.parameters()))
    for groups in (training(), evaluation()):
        vectors = embeddings(vocabulary(groups), device, Path("runs/compact"), enc)
        print(vectors.size(), "finite", torch.isfinite(vectors).all().item())
