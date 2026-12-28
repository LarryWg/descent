"""Learn a small decision head on frozen MiniLM tokens shared with Descent."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from . import intent, scope
from .runtime import digest

METHODS = ("tokens", "attention")


class Readout(nn.Module):
    def __init__(self, method):
        super().__init__()
        self.method = method
        self.project = nn.Sequential(nn.Linear(384, 128), nn.GELU(), nn.Dropout(0.20))
        if method == "tokens":
            self.score = nn.Linear(128, 1)
        elif method == "attention":
            self.pool = nn.Linear(128, 4)
            self.score = nn.Sequential(
                nn.Linear(4 * 128, 96), nn.GELU(), nn.Dropout(0.20), nn.Linear(96, 1)
            )
        else:
            raise ValueError("Unknown head")

    def forward(self, hidden, mask):
        x = self.project(hidden)
        if self.method == "tokens":
            scores = self.score(x).squeeze(-1).masked_fill(mask == 0, -1e4)
            return torch.logsumexp(scores, 1) - mask.sum(1).float().log()
        weights = self.pool(x).masked_fill(mask.unsqueeze(-1) == 0, -1e4).softmax(1)
        return self.score((weights.transpose(1, 2) @ x).flatten(1)).flatten()


class Language(nn.Module):
    def __init__(self, readout):
        super().__init__()
        self.encoder = intent.Hold().encoder
        self.head = readout

    def forward(self, ids, mask):
        return self.head(
            self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state, mask
        )


def plan():
    files = (
        Path(__file__),
        Path(scope.__file__),
        Path(scope.role_data.__file__),
        Path(scope.hold_data.__file__),
    )
    return {
        "source": {p.name: digest(p) for p in files},
        "language_source": intent.plan()["files"],
        "backbone": intent.WEIGHTS,
        "seed": 511,
        "epochs": 6,
        "methods": list(METHODS),
        "criterion": "Minimize four times missed holds plus false vetoes, then missed holds, then earlier epoch, then name.",
    }


@torch.no_grad()
def vectors(encoder, tok, rows, device):
    ids, mask, y = intent.dataset(tok, rows, "cpu")
    # Cache token vectors on the host, only one minibatch lives on the accelerator.
    x = torch.zeros((*ids.shape, 384), dtype=torch.float16)
    for i in range(0, len(y), 128):
        block = slice(i, i + 128)
        length = int(mask[block].sum(1).max())
        x[block, :length] = (
            encoder(
                input_ids=ids[block, :length].to(device),
                attention_mask=mask[block, :length].to(device),
            )
            .last_hidden_state.half()
            .cpu()
        )
        if i % 8192 == 0:
            print("Encoded", i, len(y), flush=True)
    return x, mask, y


def batch(data, indices, device):
    x, m, y = data
    mask = m[indices]
    length = int(mask.sum(1).max())
    return (
        x[indices, :length].to(device, dtype=torch.float32),
        mask[:, :length].to(device),
        y[indices].to(device),
    )


def priority(row):
    return row["cost"], row["missed"], row["epoch"], row["method"]


@torch.no_grad()
def validate(net, dev, device):
    net.eval()
    scores = []
    for i in range(0, len(dev[-1]), 128):
        x, m, _ = batch(dev, slice(i, i + 128), device)
        scores.append(net(x, m).sigmoid().cpu())
    probs = torch.cat(scores)
    if not torch.isfinite(probs).all():
        raise ValueError("Invalid probabilities")
    return min(
        (intent.report(probs.numpy(), dev[-1].numpy(), p / 100) for p in range(1, 100)),
        key=intent.priority,
    )


def fit(dest, device):
    torch.set_num_threads(3)
    dest.mkdir(mode=0o700, parents=True)
    start = time.monotonic()
    config = plan()
    lock = dest / "plan.json"
    lock.write_text(json.dumps(config, indent=2))
    tok = intent.tokenizer()
    encoder = intent.Hold().encoder.eval().requires_grad_(False).to(device)
    train_rows, dev_rows = scope.inputs("train"), scope.inputs("dev")
    if dict(train_rows).keys() & dict(dev_rows).keys():
        raise ValueError("Overlapping requests")
    train = vectors(encoder, tok, train_rows, device)
    dev = vectors(encoder, tok, dev_rows, device)
    del encoder
    results = []
    for method in METHODS:
        seed = config["seed"]
        rng = random.Random(seed)
        torch.manual_seed(seed)
        net = Readout(method).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.01)
        order = list(range(len(train_rows)))
        for epoch in range(config["epochs"]):
            rng.shuffle(order)
            net.train()
            for start_index in range(0, len(order), 128):
                pick = torch.tensor(order[start_index : start_index + 128])
                x, m, y = batch(train, pick, device)
                logits = net(x, m)
                loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
            row = validate(net, dev, device)
            row.update(
                method=method,
                epoch=epoch + 1,
                seconds=round(time.monotonic() - start, 1),
            )
            print(row, flush=True)
            path = dest / f"{method}-{epoch + 1}.safetensors"
            save_file(
                {k: v.contiguous().cpu() for k, v in net.state_dict().items()},
                str(path),
            )
            results.append({**row, "file": path.name, "sha256": digest(path)})
    best = min(results, key=priority)
    spec = {
        "plan": digest(lock),
        "results": results,
        "device": device,
        "winner": best,
        "train": len(train_rows),
        "dev": len(dev_rows),
    }
    (dest / "selection.json").write_text(json.dumps(spec, indent=2))


def load(folder):
    spec = json.loads((folder / "selection.json").read_text())
    lock = folder / "plan.json"
    best = min(spec["results"], key=priority)
    path = folder / best["file"]
    if (
        digest(lock) != spec["plan"]
        or json.loads(lock.read_text()) != plan()
        or best != spec["winner"]
        or digest(path) != best["sha256"]
    ):
        raise ValueError("Readout study changed")
    net = Readout(best["method"])
    net.load_state_dict(load_file(str(path)))
    return Language(net).eval(), best["threshold"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    fit(args.folder, args.device)
