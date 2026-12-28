"""Split off just the last MiniLM layer for the intent task."""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from . import adapt, intent, readout
from .runtime import digest


def plan():
    return {
        "adaptation": adapt.plan(),
        "source": digest(Path(__file__)),
        "epochs": 4,
        "seed": 511,
        "lr": 3e-5,
        "head_lr": 0.001,
        "criterion": "Minimize missed holds times four plus false vetoes, then misses, then epoch.",
    }


class Last(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block
        self.readout = readout.Readout("attention")

    def forward(self, hidden, mask):
        bias = (1.0 - mask[:, None, None, :].to(hidden.dtype)) * -1e4
        x = self.block(hidden, attention_mask=bias)[0]
        return self.readout(x, mask)


def construct():
    encoder = intent.Hold().encoder
    head = Last(encoder.encoder.layer.pop(-1))
    return encoder, head


def fit(folder, device):
    torch.set_num_threads(2)
    folder.mkdir(mode=0o700, parents=True)
    config = plan()
    lock = folder / "plan.json"
    lock.write_text(json.dumps(config, indent=2))
    torch.manual_seed(config["seed"])
    rng = random.Random(config["seed"])
    start = time.monotonic()
    encoder, head = construct()
    encoder.requires_grad_(False).eval().to(device)
    tokenizer = intent.tokenizer()
    train, dev = adapt.split()
    train.sort(key=lambda r: len(r[0]))
    data = [
        readout.vectors(encoder, tokenizer, train[j : j + 8192], device)
        for j in range(0, len(train), 8192)
    ]
    validation = readout.vectors(encoder, tokenizer, dev, device)
    del encoder
    head.to(device)
    opt = torch.optim.AdamW(
        [
            {"params": head.block.parameters(), "lr": config["lr"]},
            {"params": head.readout.parameters(), "lr": config["head_lr"]},
        ],
        weight_decay=0.01,
    )
    results = []
    for epoch in range(1, config["epochs"] + 1):
        head.train()
        batches = []
        for number, block in enumerate(data):
            order = list(range(len(block[-1])))
            rng.shuffle(order)
            batches.extend(
                (number, order[j : j + 128]) for j in range(0, len(order), 128)
            )
        rng.shuffle(batches)
        for i, (number, index) in enumerate(batches):
            x, mask, y = readout.batch(data[number], torch.tensor(index), device)
            loss = nn.functional.binary_cross_entropy_with_logits(head(x, mask), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if i % 128 == 0:
                print("Batch", epoch, i, round(time.monotonic() - start, 1), flush=True)
        row = readout.validate(head, validation, device)
        path = folder / f"layer-{epoch}.safetensors"
        save_file(
            {k: v.cpu().contiguous() for k, v in head.state_dict().items()}, str(path)
        )
        row.update(epoch=epoch, method="last", file=path.name, sha256=digest(path))
        results.append(row)
        print(row, flush=True)
    record = {
        "plan": digest(lock),
        "train": len(train),
        "dev": len(dev),
        "results": results,
        "winner": min(results, key=readout.priority),
    }
    (folder / "selection.json").write_text(json.dumps(record, indent=2))


def load(folder):
    lock = folder / "plan.json"
    spec = json.loads((folder / "selection.json").read_text())
    best = min(spec["results"], key=readout.priority)
    weights = folder / best["file"]
    if (
        spec["plan"] != digest(lock)
        or json.loads(lock.read_text()) != plan()
        or best != spec["winner"]
        or digest(weights) != best["sha256"]
    ):
        raise ValueError("Last layer changed")
    encoder, head = construct()
    head.load_state_dict(load_file(str(weights)))
    net = readout.Language(head)
    net.encoder = encoder
    return net.eval(), best["threshold"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = p.parse_args()
    fit(args.folder, args.device)
