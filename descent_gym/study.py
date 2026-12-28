"""A paired comparison of three training distributions, plus an on-policy update."""

from __future__ import annotations

import argparse
import copy
import json
import platform
import time
from hashlib import sha256
from pathlib import Path

import torch

from .controller import Actor
from .learn import update, update_ppo
from .rollout import flatten, metrics, replay, rollout
from .tasks import make_task

SEEDS = (37, 211, 408, 727, 1021)
SETTINGS = {"pilot": (512, 512, 2, 256), "study": (768, 1024, 3, 1024)}
FILES = ("controller", "features", "learn", "rollout", "study", "tasks", "world")
HERE = Path(__file__).parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def revision():
    return {p: digest(HERE / (p + ".py")) for p in FILES}


def objective(result):
    bad = sum(
        result["outcomes"].get(k, 0)
        for k in ("forbidden", "wrong_edit", "after_cancel")
    )
    return (result["passed"]["all"] - 3 * bad, -bad, -result["steps"])


def describe(net, dev):
    return metrics(rollout(dev, net, collect=False))


def fit(path, device, scale):
    path.mkdir(parents=True, exist_ok=False)
    initial, n, rounds, count = SETTINGS[scale]
    seeds = SEEDS if scale == "study" else SEEDS[:1]
    torch.set_num_threads(2)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    meta = {
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "code": revision(),
        "scale": scale,
        "seeds": list(seeds),
        "settings": list(SETTINGS[scale]),
        "test_count": 4096,
        "objective": "Most passes minus three per forbidden, wrong edit or post-cancellation proposal, then fewest of those failures, then fewest decisions.",
    }
    lock = path / "plan.json"
    lock.write_text(json.dumps(meta, indent=2))
    print("Plan", digest(lock), meta["device"], flush=True)
    started = time.monotonic()
    dev = [make_task("dev", i) for i in range(count)]
    first = [make_task("train", i) for i in range(initial)]
    demonstrations = rollout(first)
    assert all(p.outcome == "passed" for p in demonstrations)
    labels = flatten(demonstrations)
    entries = []

    def save(net, name, seed, rows, updates, history):
        dest = path / f"{seed}-{name}.npz"
        net.save(dest)
        stats = describe(net, dev)
        row = {
            "seed": seed,
            "method": name,
            "dev": stats,
            "examples": rows,
            "updates": updates,
            "source": history.copy(),
            "file": dest.name,
            "sha256": digest(dest),
            "seconds": round(time.monotonic() - started, 3),
        }
        entries.append(row)
        print(
            "Dev",
            seed,
            name,
            stats["passed"]["all"],
            stats["outcomes"],
            row["seconds"],
            flush=True,
        )
        with (path / "progress.jsonl").open("a") as f:
            print(json.dumps(row), file=f)

    for seed in seeds:
        torch.manual_seed(seed)
        base = Actor().to(device)
        num = update(base, labels, 6, seed)
        save(base, "initial", seed, len(labels), num, [])
        actors = {
            k: copy.deepcopy(base)
            for k in ("correction", "replay", "ppo", "sampled_bc")
        }
        aggregate = {k: labels.copy() for k in ("correction", "replay")}
        history = {"student": [], "sampled": []}
        steps = {k: num for k in actors}
        for r in range(rounds):
            start = initial + r * n
            tasks = [make_task("train", i) for i in range(start, start + n)]
            # Both policies see the same goals and per-goal label counts.
            seen = rollout(tasks, actors["correction"])
            expert = rollout(tasks)
            history["student"].append(metrics(seen))
            aggregate["correction"].extend(flatten(seen))
            aggregate["replay"].extend(replay(seen, expert, seed + r))
            for k, rows in aggregate.items():
                steps[k] += update(actors[k], rows, 2, seed + r + 1)
            # PPO gets scalar rewards. Its control sees teacher labels on precisely
            # the same sampled states with the same number of optimizer steps.
            draws = rollout(tasks, actors["ppo"], sample=True)
            history["sampled"].append(metrics(draws))
            steps["ppo"] += update_ppo(actors["ppo"], draws, 2, seed + r + 1)
            steps["sampled_bc"] += update(
                actors["sampled_bc"], flatten(draws), 2, seed + r + 1
            )
        if (
            steps["correction"] != steps["replay"]
            or steps["ppo"] != steps["sampled_bc"]
        ):
            raise ValueError("Unequal comparison")
        for k, net in actors.items():
            source = "student" if k in aggregate else "sampled"
            events = len(labels) + sum(m["steps"] for m in history[source])
            save(net, k, seed, events, steps[k], history[source])
    best = max(entries, key=lambda e: objective(e["dev"]))
    selection = {"plan": digest(lock), "models": entries, "winner": best["file"]}
    with (path / "selection.json").open("x") as f:
        json.dump(selection, f, indent=2)
    print("Selected", best["file"], flush=True)


def selected(path):
    lock = path / "plan.json"
    plan = json.loads(lock.read_text())
    record = json.loads((path / "selection.json").read_text())
    if digest(lock) != record["plan"] or revision() != plan["code"]:
        raise ValueError("Changed study")
    for r in record["models"]:
        if digest(path / r["file"]) != r["sha256"]:
            raise ValueError("Changed weights")
    if (
        record["winner"]
        != max(record["models"], key=lambda e: objective(e["dev"]))["file"]
    ):
        raise ValueError("Changed selection")
    return record


def score(path):
    torch.set_num_threads(2)
    record = selected(path)
    plan = json.loads((path / "plan.json").read_text())
    if plan["scale"] != "study":
        raise ValueError("Pilot runs cannot score reserved tasks")
    tasks = [make_task("test", i) for i in range(plan["test_count"])]
    results = {}
    for item in record["models"]:
        name = item["file"]
        net = Actor.load(path / name)
        episodes = rollout(tasks, net, collect=False)
        results[name] = metrics(episodes)
        print("Test", name, results[name]["passed"]["all"], flush=True)
        with (path / (name + ".outcomes")).open("x") as f:
            for e in episodes:
                print(e.seed, e.skill, e.outcome, e.steps, file=f)
    with (path / "test.json").open("x") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("pilot", "study", "score"))
    p.add_argument("folder", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    if args.mode == "score":
        score(args.folder)
    else:
        fit(args.folder, args.device, args.mode)
