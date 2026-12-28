"""Compare ordinary replay, equal-word contrasts and pairwise training."""

import argparse
import json
import random
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from . import adapt, balance, intent, mining, order_check, order_transfer, reversals
from .runtime import digest


def plan():
    return {
        "source": {
            path.name: digest(path)
            for path in (
                Path(__file__),
                Path(reversals.__file__),
                Path(order_check.__file__),
                Path(order_transfer.__file__),
            )
        },
        "previous": balance.plan(),
        "rate": mining.settings()["rate"],
        "head_rate": mining.settings()["head_rate"],
        "seed": 3273,
        "methods": ["ordinary", "reversed", "ranked"],
        "epochs": 2,
        "batch_pairs": 32,
        "pairs": 4096,
        "review": 4096,
        "rank_weight": 0.5,
        "margin": 2.0,
        "criterion": "Half previous and half order validation loss, four points per miss and one per false stop, then fewer missed holds, earlier epoch and name.",
    }


def split():
    cfg = plan()
    original, _ = adapt.split()
    recent, dev, extra = balance.split()
    replay = random.Random(cfg["seed"]).sample(original + recent, cfg["review"])
    prior = dev + extra
    new = list(reversals.examples("dev"))
    rows = {
        name: list(reversals.examples("train", ordinary=name == "ordinary"))
        for name in ("ordinary", "reversed")
    }

    def keys(data):
        return {" ".join(text.casefold().split()) for text, _ in data}

    training = original + recent + rows["ordinary"] + rows["reversed"]
    reserved = [
        (task.request, label)
        for cases in (order_transfer.cases, order_check.cases)
        for *_, a, b in cases()
        for label, task in enumerate((a, b))
    ]
    if (
        keys(training) & keys(prior + new + reserved)
        or keys(prior + new) & keys(reserved)
        or len(keys(reserved)) != len(reserved)
        or len(dict(training)) != len(set(training))
    ):
        raise ValueError("Overlapping splits or conflicting labels")
    return replay, rows, (prior, new)


def objective(scores, labels, paired, ranked, weight=0.5, margin=2.0):
    loss = F.binary_cross_entropy_with_logits(scores, labels)
    if ranked:
        if not paired.any():
            return loss
        active, held = scores.view(-1, 2)[paired].unbind(1)
        loss = loss + weight * F.softplus(margin + active - held).mean()
    return loss


def priority(row):
    return (*row["score"], row["epoch"], row["method"])


def train(parent, folder, device):
    torch.set_num_threads(2)
    cfg = plan()
    folder.mkdir(mode=0o700)
    lock = folder / "plan.json"
    lock.write_text(json.dumps(cfg, indent=2))
    replay, train, dev = split()
    tokenizer = intent.tokenizer()
    valid = [intent.dataset(tokenizer, group, device) for group in dev]
    results = {}
    for method in cfg["methods"]:
        dest = folder / method
        dest.mkdir(mode=0o700)
        path = dest / "best.safetensors"
        rows = train["ordinary" if method == "ordinary" else "reversed"]
        if (
            len(rows) != cfg["pairs"] * 2
            or [y for _, y in rows] != [0, 1] * cfg["pairs"]
        ):
            raise ValueError("Invalid matching")
        samples = rows + replay
        ids, mask, labels = intent.dataset(tokenizer, samples, device)
        model, _ = balance.load(parent)
        model.to(device)
        torch.manual_seed(cfg["seed"])
        rng = random.Random(cfg["seed"])
        opt = torch.optim.AdamW(
            [
                {"params": model.encoder.parameters(), "lr": cfg["rate"]},
                {"params": model.head.parameters(), "lr": cfg["head_rate"]},
            ]
        )
        ranking = []
        for epoch in range(cfg["epochs"] + 1):
            if epoch:
                model.train()
                units = list(range(len(samples) // 2))
                rng.shuffle(units)
                batch = cfg["batch_pairs"]
                for j in range(0, len(units), batch):
                    block = units[j : j + batch]
                    matched = torch.tensor(
                        [i < cfg["pairs"] for i in block], device=device
                    )
                    idx = torch.tensor(
                        [k for i in block for k in (2 * i, 2 * i + 1)], device=device
                    )
                    pred = model(ids[idx], mask[idx])
                    loss = objective(
                        pred,
                        labels[idx],
                        matched,
                        method == "ranked",
                        cfg["rank_weight"],
                        cfg["margin"],
                    )
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 1.0, error_if_nonfinite=True
                    )
                    opt.step()
            row = {"method": method, "epoch": epoch, **mining.evaluate(model, valid)}
            print(row, flush=True)
            ranking.append(row)
            if min(ranking, key=priority) == row:
                save_file(
                    {k: v.cpu().contiguous() for k, v in model.state_dict().items()},
                    str(path),
                )
        results[method] = {
            "plan": digest(lock),
            "parent": digest(parent / "best.safetensors"),
            "weights": digest(path),
            "ranking": ranking,
            "selected": min(ranking, key=priority),
        }
        (dest / "selection.json").write_text(json.dumps(results[method], indent=2))
        del opt, model, loss, pred
    record = {
        "candidates": results,
        "winner": min((v["selected"] for v in results.values()), key=priority),
    }
    (folder / "selection.json").write_text(json.dumps(record, indent=2))


def load(folder):
    lock = folder.parent / "plan.json"
    record = json.loads((folder / "selection.json").read_text())
    path = folder / "best.safetensors"
    if (
        json.loads(lock.read_text()) != plan()
        or record["plan"] != digest(lock)
        or record["weights"] != digest(path)
        or record["selected"] != min(record["ranking"], key=priority)
        or record["selected"]["method"] != folder.name
    ):
        raise ValueError("Order study changed")
    model = intent.Hold()
    model.load_state_dict(load_file(str(path)))
    return model.eval(), record["selected"]["threshold"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parent", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = p.parse_args()
    train(args.parent, args.folder, args.device)
