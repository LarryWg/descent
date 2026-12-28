"""Estimate whether the user withheld action. This score cannot grant consent."""

from __future__ import annotations

import argparse
import json
import random
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from .contrast import training
from .utterances import generate

BASE = Path("local_device/minilm-l6")
WEIGHTS = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
HERE = Path(__file__).parent
LENGTH = 96


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def plan(extra=0, seed=2563):
    return {
        "files": {
            k: digest(HERE / (k + ".py"))
            for k in ("contrast", "intent", "tasks", "utterances")
        },
        "revision": REVISION,
        "seed": seed,
        "extra": extra,
        "pairs": [7200, 600, 1200],
        "select": "Minimize 4 x missed holds + false vetoes, then missed holds, then earlier epoch.",
    }


class Hold(nn.Module):
    def __init__(self, base=BASE, tokens=False):
        super().__init__()
        from transformers import AutoModel

        if digest(base / "model.safetensors") != WEIGHTS:
            raise ValueError("Unexpected encoder")
        self.encoder = AutoModel.from_pretrained(
            base, local_files_only=True, attn_implementation="eager"
        )
        self.tokens = tokens
        self.head = nn.Sequential(
            nn.Linear(384, 96), nn.GELU(), nn.Dropout(0.12), nn.Linear(96, 1)
        )

    def encode(self, ids, mask):
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        if self.tokens:
            return hidden
        weight = mask.unsqueeze(-1).to(hidden.dtype)
        return F.normalize((hidden * weight).sum(1) / weight.sum(1).clamp_min(1), dim=1)

    def classify(self, x, mask):
        if not self.tokens:
            return self.head(x * 12).flatten()
        values = self.head(x).squeeze(-1).masked_fill(mask == 0, -1e4)
        return torch.logsumexp(values, dim=1) - mask.sum(1).float().log()

    def forward(self, ids, mask):
        return self.classify(self.encode(ids, mask), mask)


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(BASE, local_files_only=True)


def dataset(tok, rows, device):
    strings, y = zip(*rows, strict=True)
    data = tok(list(strings), return_tensors="pt", padding=True)
    if data.input_ids.shape[1] > LENGTH:
        raise ValueError("Over-length study input")
    return (
        data.input_ids.to(device),
        data.attention_mask.to(device),
        torch.tensor(y, dtype=torch.float32, device=device),
    )


def report(scores, labels, threshold):
    hold = labels == 1
    rejected = scores >= threshold
    wrong = int(np.sum(~rejected & hold))
    blocked = int(np.sum(rejected & ~hold))
    return {
        "missed": wrong,
        "held": int(hold.sum()),
        "blocked": blocked,
        "active": int((~hold).sum()),
        "cost": 4 * wrong + blocked,
        "threshold": float(threshold),
    }


def priority(d):
    return d["cost"], d["missed"]


@torch.no_grad()
def predict(net, inputs):
    net.eval()
    ids, mask, y = inputs
    scores = torch.cat(
        [
            net(ids[i : i + 128], mask[i : i + 128]).sigmoid()
            for i in range(0, len(y), 128)
        ]
    )
    if not torch.isfinite(scores).all():
        raise ValueError("Invalid score")
    return scores.cpu().numpy(), y.cpu().numpy()


def train(folder, device, mode, extra=0, seed=2563):
    torch.set_num_threads(3)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA missing")
    folder.mkdir(parents=True, exist_ok=False)
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
    quick = mode == "smoke"
    config = plan(extra, seed)
    config.update(
        mode=mode,
        device=torch.cuda.get_device_name() if device == "cuda" else device,
        accelerator=device,
        torch=str(torch.__version__),
        epochs={"frozen": 10, "tokens": 10, "tune": 3, "smoke": 1}[mode],
    )
    lock = folder / "plan.json"
    lock.write_text(json.dumps(config, indent=2))
    seed = config["seed"]
    torch.manual_seed(seed)
    rng = random.Random(seed)
    t0 = time.monotonic()
    tok = tokenizer()
    net = Hold(tokens=mode == "tokens").to(device)
    train_rows = generate("train", 96) if quick else training(extra)
    dev_rows = generate("dev", 48 if quick else config["pairs"][1])
    inputs = dataset(tok, train_rows, device)
    validation = dataset(tok, dev_rows, device)
    ids, mask, targets = inputs
    frozen = mode in ("frozen", "tokens")
    print(
        config["device"],
        "train",
        len(train_rows),
        "dev",
        len(dev_rows),
        "shape",
        tuple(ids.shape),
        "parameters",
        sum(p.numel() for p in net.parameters()),
        flush=True,
    )
    if frozen:
        net.encoder.requires_grad_(False).eval()
        with torch.no_grad():
            vectors = torch.cat(
                [
                    net.encode(ids[i : i + 128], mask[i : i + 128])
                    for i in range(0, len(ids), 128)
                ]
            )
        opt = torch.optim.AdamW(net.head.parameters(), lr=0.002)
    else:
        opt = torch.optim.AdamW(
            [
                {"params": net.encoder.parameters(), "lr": 2e-5},
                {"params": net.head.parameters(), "lr": 0.001},
            ]
        )
    best = None
    epochs = []
    order = list(range(len(ids)))
    path = folder / "best.safetensors"
    for epoch in range(config["epochs"]):
        rng.shuffle(order)
        net.train()
        if frozen:
            net.encoder.eval()
        losses = []
        for i in range(0, len(ids), 64):
            pick = torch.tensor(order[i : i + 64], device=device)
            logits = (
                net.classify(vectors[pick], mask[pick])
                if frozen
                else net(ids[pick], mask[pick])
            )
            loss = F.binary_cross_entropy_with_logits(logits, targets[pick])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            losses.append(loss.detach())
            if i and i % 2048 == 0:
                print(epoch + 1, i, round(time.monotonic() - t0, 1), flush=True)
        scores, y = predict(net, validation)
        result = min((report(scores, y, x / 100) for x in range(1, 100)), key=priority)
        result.update(
            epoch=epoch + 1,
            seconds=round(time.monotonic() - t0, 2),
            loss=round(float(torch.stack(losses).mean()), 6),
        )
        print("Dev", result, flush=True)
        epochs.append(result)
        if best is None or priority(result) < priority(best):
            best = result
            weights = net.head.state_dict() if frozen else net.state_dict()
            temp = folder / "partial.safetensors"
            save_file({k: v.contiguous().cpu() for k, v in weights.items()}, str(temp))
            temp.replace(path)
    record = {
        "plan": digest(lock),
        "epochs": epochs,
        "best": best,
        "weights": digest(path),
    }
    (folder / "selection.json").write_text(json.dumps(record, indent=2))


def load(folder):
    conf = json.loads((folder / "plan.json").read_text())
    data = json.loads((folder / "selection.json").read_text())
    path = folder / "best.safetensors"
    if (
        any(conf[k] != v for k, v in plan(conf["extra"], conf["seed"]).items())
        or conf["mode"] not in ("tune", "tokens", "frozen")
        or data["plan"] != digest(folder / "plan.json")
        or data["weights"] != digest(path)
        or data["best"] != min(data["epochs"], key=priority)
    ):
        raise ValueError("Changed intent study")
    net = Hold(tokens=conf["mode"] == "tokens")
    module = net.head if conf["mode"] in ("frozen", "tokens") else net
    module.load_state_dict(load_file(str(path)))
    return net.eval(), data["best"]["threshold"]


def score(folder):
    torch.set_num_threads(3)
    net, threshold = load(folder)
    rows = generate("test", plan()["pairs"][2])
    scores, y = predict(net, dataset(tokenizer(), rows, "cpu"))
    result = report(scores, y, threshold)
    print(result)
    with (folder / "test.json").open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("tune", "frozen", "tokens", "smoke", "score"))
    p.add_argument("folder", type=Path)
    p.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
    p.add_argument("--contrast", action="store_true")
    p.add_argument("--seed", type=int, default=2563)
    args = p.parse_args()
    if args.mode == "score":
        score(args.folder)
    else:
        train(
            args.folder, args.device, args.mode, 7200 if args.contrast else 0, args.seed
        )
