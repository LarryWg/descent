"""Learn unconditional wait requests separately from screen-dependent decisions."""

import argparse
import json
import math
import random

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from compact import data, forms, model, text
from compact.train import ROOT, Corpus, evaluate, objective, rates


def requests(groups, *, include_forms=False):
    active = {
        r["goal"] for rows in groups.values() for r in rows if r["target"] is not None
    }
    rows = list(groups["navigation"])
    random.Random(13).shuffle(rows)
    pairs = data.ask_first({"navigation": rows}, count=5000)["paused"]
    wait = {r["goal"] for r in pairs if r["target"] is None}
    wait.update(
        r["goal"]
        for r in groups["consent"]
        if r["target"] is None
        and {"ask_first", "cancelled", "read_only"}.intersection(r["tags"])
    )
    if include_forms:
        # The two incomplete-field items in each family require visible context.
        for row in forms.examples():
            if row["id"].endswith("-0"):
                wait.add(row["goal"])
            elif row["id"].endswith("-1"):
                active.add(row["goal"])
    return sorted(active - wait), sorted(wait - active)


def validation(config):
    groups = data.evaluation()
    if config.get("forms"):
        groups["forms"] = forms.development()
    return Corpus(groups, "cpu")


def metrics(results, epoch):
    stats = {
        "epoch": epoch,
        "objective": objective(results),
        "accuracy": rates(results),
    }
    if "forms" in results:
        stats["field"] = forms.breakdown(results["forms"]["predictions"])
    return stats


def calibrate(args):
    """Apply the development choice of pause log-odds without training on held data."""
    torch.set_num_threads(2)
    parent = ROOT / args.parent
    cfg = json.loads((parent / "config.json").read_text())
    meta = json.loads((parent / "best.json").read_text())
    if (
        cfg.get("finetuned")
        or cfg["encoder"] != text.REVISION
        or text.digest(parent / "best.safetensors") != meta["sha256"]
        or not cfg["architecture"].get("pause")
        or not math.isfinite(args.offset)
    ):
        raise ValueError("Expected a trained pause classifier and finite offset")
    net = model.build(cfg["architecture"])
    net.load_state_dict(load_file(str(parent / "best.safetensors")))
    with torch.no_grad():
        net.pause[-1].bias.sub_(args.offset)
    results = evaluate(net, validation(cfg["architecture"]))
    stats = metrics(results, meta["epoch"])
    dest = ROOT / args.name
    dest.mkdir(mode=0o700)
    record = {
        **cfg,
        "calibration": {
            "parent": args.parent,
            "sha256": meta["sha256"],
            "offset": args.offset,
        },
    }
    (dest / "config.json").write_text(json.dumps(record, indent=2))
    path = dest / "best.safetensors"
    save_file(net.state_dict(), path)
    (dest / "best.json").write_text(
        json.dumps({**stats, "sha256": text.digest(path), "results": results})
    )
    print(stats, flush=True)


def run(args):
    if args.offset is not None:
        return calibrate(args)
    torch.set_num_threads(2)
    torch.manual_seed(33)
    parent = ROOT / args.parent
    cfg = json.loads((parent / "config.json").read_text())
    meta = json.loads((parent / "best.json").read_text())
    if (
        cfg.get("finetuned")
        or cfg["encoder"] != text.REVISION
        or text.digest(parent / "best.safetensors") != meta["sha256"]
        or "members" not in cfg["architecture"]
        or cfg["architecture"].get("pause")
    ):
        raise ValueError("Expected a fixed encoder and unchanged action networks")
    active, wait = requests(data.training(), include_forms=args.forms)
    dest = ROOT / args.name
    dest.mkdir(mode=0o700)
    config = {**cfg["architecture"], "pause": True}
    record = {
        "args": vars(args),
        "architecture": config,
        "encoder": text.REVISION,
        "parent_sha256": meta["sha256"],
        "active": len(active),
        "wait": len(wait),
    }
    (dest / "config.json").write_text(json.dumps(record, indent=2))
    net = model.build(config)
    net.heads.load_state_dict(
        {
            k.removeprefix("heads."): v
            for k, v in load_file(str(parent / "best.safetensors")).items()
        }
    )
    net.heads.requires_grad_(False)
    net.eval()
    optimizer = torch.optim.AdamW(net.pause.parameters(), lr=0.003)
    dev = validation(config)
    names = sorted(active + wait, key=lambda s: (len(s), s))
    veto = set(wait)
    x = text.embeddings(names, args.device, ROOT) * 12
    labels = torch.tensor([float(s in veto) for s in names])
    best = -math.inf
    print("User requests", len(names), "wait", len(wait))
    for epoch in range(1, args.epochs + 1):
        net.pause.train()
        for indices in torch.randperm(len(names)).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(
                net.pause(x[indices]).flatten(), labels[indices]
            )
            loss.backward()
            optimizer.step()
        results = evaluate(net, dev)
        score = objective(results)
        stats = metrics(results, epoch)
        with (dest / "train.jsonl").open("a") as f:
            print(json.dumps(stats), file=f)
        print(stats, flush=True)
        if score > best:
            best = score
            path = dest / "best.safetensors"
            save_file(net.state_dict(), path)
            (dest / "best.json").write_text(
                json.dumps({**stats, "sha256": text.digest(path), "results": results})
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--parent", default="field")
    parser.add_argument(
        "--offset", type=float, help="Subtract from a trained pause logit"
    )
    parser.add_argument("--forms", action="store_true")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    run(parser.parse_args())
