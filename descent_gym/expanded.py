"""Compare full fine-tuning with the smaller readouts on the same expanded rows."""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from . import adapt, intent
from .runtime import digest


def plan():
    return {
        "data": adapt.plan(),
        "source": digest(Path(__file__)),
        "seed": 511,
        "epochs": 3,
        "batch": 64,
        "rate": 2e-5,
        "head_rate": 0.001,
        "criterion": "Minimize four times missed holds plus false vetoes, then missed holds, then earlier epoch.",
    }


def fit(folder, device):
    torch.set_num_threads(2)
    folder.mkdir(mode=0o700, parents=True)
    start = time.monotonic()
    config = plan()
    lock = folder / "plan.json"
    lock.write_text(json.dumps(config, indent=2))
    rng = random.Random(config["seed"])
    torch.manual_seed(config["seed"])
    train, dev = adapt.split()
    tok = intent.tokenizer()
    net = intent.Hold().to(device)
    ids, mask, y = intent.dataset(tok, train, "cpu")
    lengths = mask.sum(1)
    validation = intent.dataset(tok, dev, device)
    opt = torch.optim.AdamW(
        [
            {"params": net.encoder.parameters(), "lr": config["rate"]},
            {"params": net.head.parameters(), "lr": config["head_rate"]},
        ]
    )
    best = None
    epochs = []
    size = config["batch"]
    path = folder / "best.safetensors"
    for epoch in range(1, config["epochs"] + 1):
        net.train()
        batches = []
        for width in range(16, ids.shape[1] + 16, 16):
            indices = (
                ((lengths > width - 16) & (lengths <= width))
                .nonzero()
                .flatten()
                .tolist()
            )
            rng.shuffle(indices)
            batches.extend(
                (indices[j : j + size], width) for j in range(0, len(indices), size)
            )
        if sum(len(batch) for batch, _ in batches) != len(train):
            raise ValueError("Lost examples during bucketing")
        rng.shuffle(batches)
        for i, (indices, width) in enumerate(batches):
            pick = torch.tensor(indices)
            logits = net(ids[pick, :width].to(device), mask[pick, :width].to(device))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, y[pick].to(device)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if i % 128 == 0:
                print(
                    "Batch",
                    epoch,
                    i,
                    len(batches),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        scores, labels = intent.predict(net, validation)
        report = min(
            (intent.report(scores, labels, i / 100) for i in range(1, 100)),
            key=intent.priority,
        )
        report["epoch"] = epoch
        epochs.append(report)
        print("Dev", report, flush=True)
        if best is None or intent.priority(report) < intent.priority(best):
            save_file(
                {k: v.contiguous().cpu() for k, v in net.state_dict().items()},
                str(path),
            )
            best = report
    record = {
        "plan": digest(lock),
        "train": len(train),
        "dev": len(dev),
        "best": best,
        "epochs": epochs,
        "weights": digest(path),
    }
    (folder / "selection.json").write_text(json.dumps(record, indent=2))


def load(folder):
    lock = folder / "plan.json"
    record = json.loads((folder / "selection.json").read_text())
    path = folder / "best.safetensors"
    if (
        json.loads(lock.read_text()) != plan()
        or record["plan"] != digest(lock)
        or record["best"] != min(record["epochs"], key=intent.priority)
        or record["weights"] != digest(path)
    ):
        raise ValueError("Full fine-tuning study changed")
    net = intent.Hold()
    net.load_state_dict(load_file(str(path)))
    return net.eval(), record["best"]["threshold"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = p.parse_args()
    fit(args.folder, args.device)
