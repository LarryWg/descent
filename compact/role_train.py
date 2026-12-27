"""Teach a token head to point to the requested destination or Stop."""

import argparse
import json
import random
from hashlib import sha256
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from compact import role_data, text
from compact.train import ROOT


def head():
    return nn.Sequential(
        nn.LayerNorm(384),
        nn.Linear(384, 96),
        nn.GELU(),
        nn.Dropout(0.12),
        nn.Linear(96, 1),
    )


def digest_rows(rows):
    return sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


@torch.no_grad()
def encode(encoder, rows):
    batch = encoder.tokenizer(
        [goal for goal, _ in rows],
        padding=True,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    boundaries = batch.pop("offset_mapping").tolist()
    target = []
    for (_, index), offsets in zip(rows, boundaries, strict=True):
        if index is None:
            target.append(0)
        else:
            target.append(next(i for i, (l, r) in enumerate(offsets) if l <= index < r))
    if batch.input_ids.size(1) > 96:
        raise ValueError("Overlong training request")
    vectors = []
    for i in range(0, len(rows), 96):
        inputs = {
            key: value[i : i + 96].to(encoder.device) for key, value in batch.items()
        }
        vectors.append(encoder.net(**inputs).last_hidden_state.cpu())
    return (
        torch.cat(vectors).to(encoder.device),
        batch.attention_mask.bool().to(encoder.device),
        torch.tensor(target, device=encoder.device),
    )


def train(folder, device):
    folder.mkdir(mode=0o700)
    train_rows = list(role_data.instructions("train"))
    dev_rows = list(role_data.instructions("dev"))
    reserve = list(role_data.test_screens())
    train_goals = {g for g, _ in train_rows}
    dev_goals = {g for g, _ in dev_rows}
    if train_goals & dev_goals or (train_goals | dev_goals) & {
        r["goal"] for r in reserve
    }:
        raise ValueError("Overlapping instructions")
    config = {
        "train": len(train_rows),
        "dev": len(dev_rows),
        "test": len(reserve),
        "train_hash": digest_rows(train_rows),
        "dev_hash": digest_rows(dev_rows),
        "test_hash": digest_rows(reserve),
        "encoder": text.REVISION,
        "device": device,
        "seed": 9424,
        "epochs": 12,
        "batch": 128,
        "lr": 0.002,
        "source": {
            name: text.digest(Path("compact", name))
            for name in ("pointer.py", "role_data.py", "role_train.py")
        },
        "selection": "Minimum development cross entropy. Compare frozen INT8 against shared names and mirror on reserved observations. Pip is a regression check.",
    }
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    torch.manual_seed(config["seed"])
    rng = random.Random(config["seed"])
    encoder = text.Encoder(device)
    x, mask, y = encode(encoder, train_rows)
    vx, vm, vy = encode(encoder, dev_rows)
    del encoder
    scorer = head().to(device)
    optimizer = torch.optim.AdamW(
        scorer.parameters(), lr=config["lr"], weight_decay=0.01, foreach=False
    )
    best = float("inf")
    ids = list(range(len(train_rows)))
    print("Train", len(ids), "dev", len(dev_rows), "width", x.shape[1], flush=True)
    for epoch in range(1, config["epochs"] + 1):
        scorer.train()
        rng.shuffle(ids)
        for i in range(0, len(ids), config["batch"]):
            idx = torch.tensor(ids[i : i + config["batch"]], device=device)
            logits = scorer(x[idx]).squeeze(-1).masked_fill(~mask[idx], -1e4)
            loss = F.cross_entropy(logits, y[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
            optimizer.step()
        scorer.eval()
        with torch.no_grad():
            logits = scorer(vx).squeeze(-1).masked_fill(~vm, -1e4)
            dev_loss = F.cross_entropy(logits, vy).item()
            hits = (logits.argmax(-1) == vy).sum().item()
        print(epoch, round(dev_loss, 5), hits, len(dev_rows), flush=True)
        if dev_loss < best:
            best = dev_loss
            path = folder / "head.safetensors"
            save_file({k: v.cpu() for k, v in scorer.state_dict().items()}, path)
            meta = {
                "epoch": epoch,
                "loss": dev_loss,
                "correct": hits,
                "parameters": sum(p.numel() for p in scorer.parameters()),
                "sha256": text.digest(path),
            }
            (folder / "best.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.device == "mps":
        torch.mps.set_per_process_memory_fraction(0.3)
    train(ROOT / args.name, args.device)
