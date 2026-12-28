"""Learn whether a request is actionable on more varied synthetic instructions."""

import argparse
import json
import math
import random
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from . import dialogue, intent, readout, requests
from .runtime import digest


class Interaction(nn.Module):
    """One extra attention block between the frozen tokens and the readout."""

    def __init__(self):
        super().__init__()
        self.incoming = nn.Linear(384, 128)
        self.qkv = nn.Linear(128, 3 * 128)
        self.blend = nn.Sequential(nn.Linear(128, 128), nn.Dropout(0.20))
        self.norm = nn.LayerNorm(128)
        self.pool = nn.Linear(128, 4)
        self.score = nn.Sequential(
            nn.Linear(512, 96), nn.GELU(), nn.Dropout(0.20), nn.Linear(96, 1)
        )

    def forward(self, hidden, mask):
        x = self.incoming(hidden)
        n, length, _ = x.shape
        q, k, v = (
            self.qkv(x).reshape(n, length, 3, 4, 32).permute(2, 0, 3, 1, 4).unbind(0)
        )
        affinities = q @ k.transpose(-1, -2) / math.sqrt(32)
        weights = affinities.masked_fill(mask[:, None, None, :] == 0, -1e4).softmax(-1)
        mixed = (weights @ v).transpose(1, 2).reshape(n, length, 128)
        x = self.norm(x + self.blend(mixed))
        blend = self.pool(x).masked_fill(mask.unsqueeze(-1) == 0, -1e4).softmax(1)
        return self.score((blend.transpose(1, 2) @ x).flatten(1)).flatten()


def build(name):
    if name == "interaction":
        return Interaction()
    return readout.Readout(name)


def plan():
    return {
        "original": readout.plan(),
        "files": {
            p.name: digest(p)
            for p in (Path(__file__), Path(dialogue.__file__), Path(requests.__file__))
        },
        "methods": ["attention", "interaction"],
        "seed": 511,
        "epochs": 6,
        "evaluation": "32 unseen families each with 32 matched commands and holds, plus 256 goal replacements",
    }


def split():
    train, dev = (dialogue.examples(s) for s in ("train", "dev"))
    reserved = {t.request for _, t in requests.pairs()}
    if reserved & (dict(train).keys() | dict(dev).keys()):
        raise ValueError("Reserved instruction appeared in development")
    known = {s.casefold() for s, _ in train}
    dev = [(s, y) for s, y in dev if s.casefold() not in known]
    return train, dev


def fit(dest, device):
    torch.set_num_threads(2)
    dest.mkdir(mode=0o700, parents=True)
    lock = dest / "plan.json"
    settings = plan()
    lock.write_text(json.dumps(settings, indent=2))
    train, dev = split()
    print("Training and development", len(train), len(dev), flush=True)
    tok = intent.tokenizer()
    encoder = intent.Hold().encoder.requires_grad_(False).eval().to(device)

    # Buckets reduce padding in the feature cache on machines with limited RAM.
    def buckets(encoder, rows):
        rows = sorted(rows, key=lambda r: len(r[0]))
        return [
            readout.vectors(encoder, tok, rows[i : i + 8192], device)
            for i in range(0, len(rows), 8192)
        ]

    data = buckets(encoder, train)
    validation = readout.vectors(encoder, tok, dev, device)
    del encoder
    reports = []
    for method in settings["methods"]:
        rng = random.Random(settings["seed"])
        torch.manual_seed(settings["seed"])
        head = build(method).to(device)
        lr = 0.0015 if method == "attention" else 0.0005
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
        for epoch in range(1, settings["epochs"] + 1):
            head.train()
            batches = []
            for number, block in enumerate(data):
                order = list(range(len(block[-1])))
                rng.shuffle(order)
                batches.extend(
                    (number, order[j : j + 128]) for j in range(0, len(order), 128)
                )
            rng.shuffle(batches)
            for number, indices in batches:
                x, mask, y = readout.batch(data[number], torch.tensor(indices), device)
                loss = nn.functional.binary_cross_entropy_with_logits(head(x, mask), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    head.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
            result = readout.validate(head, validation, device)
            path = dest / f"{method}-{epoch}.safetensors"
            save_file(
                {k: v.cpu().contiguous() for k, v in head.state_dict().items()},
                str(path),
            )
            result.update(
                epoch=epoch, method=method, file=path.name, sha256=digest(path)
            )
            reports.append(result)
            print(result, flush=True)
    spec = {
        "plan": digest(lock),
        "train": len(train),
        "dev": len(dev),
        "device": device,
        "results": reports,
        "winner": min(reports, key=readout.priority),
    }
    (dest / "selection.json").write_text(json.dumps(spec, indent=2))


def load(folder):
    spec = json.loads((folder / "selection.json").read_text())
    lock = folder / "plan.json"
    best = min(spec["results"], key=readout.priority)
    path = folder / best["file"]
    if (
        digest(lock) != spec["plan"]
        or json.loads(lock.read_text()) != plan()
        or best != spec["winner"]
        or digest(path) != best["sha256"]
    ):
        raise ValueError("Adaptation changed")
    net = build(best["method"])
    net.load_state_dict(load_file(str(path)))
    return readout.Language(net).eval(), best["threshold"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
    args = p.parse_args()
    fit(args.folder, args.device)
