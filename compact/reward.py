"""Update the action scores from actual Android outcomes on sampled training routes."""

import argparse
import json
import math
import random
from collections import Counter, defaultdict

import torch
from safetensors.torch import load_file, save_file

from compact import data, model, text
from compact.train import ROOT, Corpus, batches, evaluate, objective, rates


def advantages(episodes, draws):
    groups = defaultdict(dict)
    for ep in episodes:
        if ep["verified"] != (ep["reached"] and ep["stopped"]):
            raise ValueError("Inconsistent terminal receipt")
        key = ep["suite"], ep["seed"]
        if ep["draw"] in groups[key]:
            raise ValueError("Duplicate sample")
        groups[key][ep["draw"]] = int(ep["verified"])
    differences = {}
    for key, results in groups.items():
        if set(results) != set(range(draws)):
            raise ValueError("Incomplete sample group")
        mean = sum(results.values()) / draws
        for i, result in results.items():
            differences[(*key, i)] = result - mean
    return differences


def feedback(folder, draws):
    groups = {
        "lab": data.read("local_device/lab_train.jsonl"),
        "search": data.read("local_device/search/train.jsonl"),
    }
    outcomes = advantages(data.read(folder / "episodes.jsonl"), draws)
    rows = data.trajectory(groups, folder)
    counts = Counter((ep["suite"], ep["seed"], ep["draw"]) for _, _, ep, _ in rows)
    selected = []
    for obs, _, ep, step in rows:
        key = ep["suite"], ep["seed"], ep["draw"]
        # Use what the student did. The reference action is reserved for imitation.
        if outcomes[key] and 0 < step["confidence"] <= 1:
            selected.append(
                {
                    **obs,
                    "target": step["prediction"],
                    "prob": step["confidence"],
                    "advantage": outcomes[key] / counts[key],
                }
            )
    if not selected:
        raise ValueError("No task yielded both a success and a failure")
    return selected


def clipped(prob, old, advantage):
    ratio = prob / old
    return -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).mean()


def run(args):
    torch.set_num_threads(2)
    rng = random.Random(42)
    torch.manual_seed(42)
    folder = ROOT / args.rollouts
    setup = json.loads((folder / "settings.json").read_text())
    if setup["split"] != "train" or not setup.get("draws"):
        raise ValueError("Require repeated training trials")
    parent = ROOT / setup["model"]
    config = json.loads((parent / "config.json").read_text())
    if (
        text.digest(parent / "best.safetensors") != setup["sha256"]
        or config.get("finetuned")
        or config["encoder"] != text.REVISION
    ):
        raise ValueError("Use the original sampling policy and frozen MiniLM")
    rows = feedback(folder, setup["draws"])
    dest = ROOT / args.name
    dest.mkdir(mode=0o700)
    architecture = config["architecture"]
    metadata = {
        "args": vars(args),
        "architecture": architecture,
        "encoder": text.REVISION,
        "parent_sha256": setup["sha256"],
        "decisions": len(rows),
    }
    (dest / "config.json").write_text(json.dumps(metadata, indent=2))
    training = Corpus({"traces": rows}, "cpu")
    validation = Corpus(data.evaluation(), "cpu")
    samples = [
        (s, (i, r["prob"], r["advantage"]))
        for (s, i), r in zip(training.examples(), rows, strict=True)
    ]
    # Keep dropout off to match the behavior policy when computing probability ratios.
    net = model.build(architecture).eval()
    net.load_state_dict(load_file(str(parent / "best.safetensors")))
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=args.lr, weight_decay=0.01, foreach=False
    )
    best = -math.inf
    print("Training from", len(samples), "decisions", flush=True)
    for epoch in range(args.epochs + 1):
        for block in batches(samples, 64, rng):
            states, items = zip(*block)
            ids, old, advantage = zip(*items)
            logits = net(*training.inputs(states))
            probs = logits.softmax(-1)[torch.arange(len(ids)), torch.tensor(ids)]
            if epoch == 0:
                torch.testing.assert_close(
                    probs.detach(), torch.tensor(old), rtol=0.002, atol=0.0001
                )
                continue
            loss = clipped(probs, torch.tensor(old), torch.tensor(advantage))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        results = evaluate(net, validation)
        stats = {
            "epoch": epoch,
            "objective": objective(results),
            "accuracy": rates(results),
        }
        print(stats, flush=True)
        with (dest / "train.jsonl").open("a") as f:
            print(json.dumps(stats), file=f)
        if epoch and stats["objective"] > best:
            best = stats["objective"]
            path = dest / "best.safetensors"
            save_file(net.state_dict(), path)
            (dest / "best.json").write_text(
                json.dumps({**stats, "sha256": text.digest(path), "results": results})
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.00003)
    run(parser.parse_args())
