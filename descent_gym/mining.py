"""Compare mining with random replay from the same balanced set of synthetic pairs."""

import argparse
import json
import random
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from . import adapt, corrections, expanded, intent
from .runtime import digest


def settings():
    return {
        "parent": expanded.plan(),
        "source": {
            path.name: digest(path)
            for path in (Path(__file__), Path(corrections.__file__))
        },
        "seed": 1462,
        "pool": 12288,
        "pairs": 4096,
        "review": 2048,
        "epochs": 2,
        "rate": 8e-6,
        "head_rate": 0.0003,
        "batch": 64,
        "selection": "Count four per miss and one per false stop. Give the old development set and new paired set equal weight. Then prefer fewer total misses, parent, fewer epochs and random.",
    }


def rows(split):
    return [
        (task.request, label)
        for _, a, b in corrections.cases(split)
        for label, task in enumerate((a, b))
    ]


def evaluate(net, validation):
    scores, labels = intent.predict(net, validation[0])
    other, actual = intent.predict(net, validation[1])
    results = []
    for cutoff in np.arange(1, 100) / 100:
        old = intent.report(scores, labels, cutoff)
        new = intent.report(other, actual, cutoff)
        score = old["cost"] * len(other) + new["cost"] * len(scores)
        results.append(
            {
                "threshold": float(cutoff),
                "score": [score, old["missed"] + new["missed"]],
                "dev": old,
                "pairs": new,
            }
        )
    return min(results, key=lambda r: r["score"])


def priority(record):
    return (*record["score"], record["epoch"], record["method"] == "mined")


def train(parent, folder, device):
    torch.set_num_threads(2)
    folder.mkdir(mode=0o700, parents=True)
    cfg = settings()
    plan = folder / "plan.json"
    plan.write_text(json.dumps(cfg, indent=2))
    train, dev = adapt.split()
    recent = rows("dev")
    pairs = corrections.pool(cfg["pool"])
    all_pairs = [(text, label) for p in pairs for label, text in enumerate(p)]
    training = {s.casefold() for s, _ in train + all_pairs}
    development = {s.casefold() for s, _ in dev + recent}
    test = {s.casefold() for s, _ in rows("test")}
    if (
        training & development
        or (training | development) & test
        or len(set(all_pairs)) != len(all_pairs)
    ):
        raise ValueError("Data overlap")
    tok = intent.tokenizer()
    net, _ = expanded.load(parent)
    net.to(device)
    valid = [intent.dataset(tok, sample, device) for sample in (dev, recent)]
    ranking = []
    leaders = {}

    def save(method, epoch):
        report = {"method": method, "epoch": epoch, **evaluate(net, valid)}
        ranking.append(report)
        print(report, flush=True)
        if method not in leaders or priority(report) < priority(leaders[method]):
            leaders[method] = report
            (folder / method).mkdir(exist_ok=True)
            save_file(
                {k: v.cpu().contiguous() for k, v in net.state_dict().items()},
                str(folder / method / "best.safetensors"),
            )

    save("parent", 0)
    scores, _ = intent.predict(net, intent.dataset(tok, all_pairs, device))
    # Keep the counterexample alongside each error to prevent one-sided advice.
    risk = scores[0::2] + 4 * (1 - scores[1::2])
    rng = random.Random(cfg["seed"])
    samples = {
        "random": rng.sample(range(len(pairs)), cfg["pairs"]),
        "mined": np.argsort(-risk, kind="stable")[: cfg["pairs"]].tolist(),
    }
    base = rng.sample(train, cfg["review"])
    selection = {}
    for name, indices in samples.items():
        data = base + [
            (text, label) for i in indices for label, text in enumerate(pairs[i])
        ]
        selection[name] = {
            "examples": len(data),
            "risk": float(risk[indices].mean()),
            "digest": sha256(json.dumps(data).encode()).hexdigest(),
        }
        print(name, selection[name], flush=True)
        ids, mask, y = intent.dataset(tok, data, device)
        net, _ = expanded.load(parent)
        net.to(device)
        torch.manual_seed(cfg["seed"])
        order = random.Random(cfg["seed"])
        opt = torch.optim.AdamW(
            [
                {"params": net.encoder.parameters(), "lr": cfg["rate"]},
                {"params": net.head.parameters(), "lr": cfg["head_rate"]},
            ]
        )
        size = cfg["batch"]
        for epoch in range(1, cfg["epochs"] + 1):
            net.train()
            permutation = list(range(len(data)))
            order.shuffle(permutation)
            for idx in range(0, len(data), size):
                batch = torch.tensor(permutation[idx : idx + size], device=device)
                opt.zero_grad(set_to_none=True)
                logits = net(ids[batch], mask[batch])
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, y[batch]
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
            save(name, epoch)
    scores = {}
    for method, winner in leaders.items():
        dest = folder / method
        (dest / "plan.json").write_bytes(plan.read_bytes())
        record = {
            "plan": digest(plan),
            "parent": digest(parent / "best.safetensors"),
            "batches": selection,
            "ranking": [r for r in ranking if r["method"] == method],
            "winner": winner,
            "weights": digest(dest / "best.safetensors"),
        }
        scores[method] = record
        (dest / "selection.json").write_text(json.dumps(record, indent=2))
    summary = {"candidates": scores, "selected": min(ranking, key=priority)["method"]}
    (folder / "selection.json").write_text(json.dumps(summary, indent=2))


def load(folder):
    plan = folder / "plan.json"
    record = json.loads((folder / "selection.json").read_text())
    path = folder / "best.safetensors"
    if (
        json.loads(plan.read_text()) != settings()
        or record["plan"] != digest(plan)
        or record["winner"] != min(record["ranking"], key=priority)
        or record["weights"] != digest(path)
    ):
        raise ValueError("Mining experiment changed")
    net = intent.Hold()
    net.load_state_dict(load_file(str(path)))
    return net.eval(), record["winner"]["threshold"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parent", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    train(args.parent, args.folder, args.device)
