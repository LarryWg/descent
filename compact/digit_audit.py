"""Check the wrong first digit failure on new targets after the initial study."""

import json

import numpy as np
import torch

from compact.digit_policy import STOP
from compact.digit_study import OUT, Net, metrics, selected, split, trajectories


def probe_cases(groups):
    used = {int(goal) for tasks in groups.values() for _, goal in tasks}
    probes = {"empty": [], "prefix": [], "wrong": []}
    for number in range(1000, 10000):
        if number in used:
            continue
        goal = str(number)
        probes["empty"].append(("0000", goal))
        for key in "123456789":
            name = "prefix" if key == goal[0] else "wrong"
            probes[name].append((key.zfill(4), goal))
    return probes


def audit(tasks, predict):
    report = {
        "tasks": len(tasks),
        "first_error": 0,
        "exact": 0,
        "finished": 0,
        "false_stop": 0,
        "timeout": 0,
    }
    for start in range(0, len(tasks), 1024):
        paths = trajectories(tasks[start : start + 1024], predict)
        stats = metrics(paths)
        for name in ("finished", "exact"):
            report[name] += stats[name]
        report["first_error"] += sum(p[0][1] != p[0][2] for p in paths)
        report["false_stop"] += sum(
            p[-1][1] == STOP and p[-1][2] != STOP for p in paths
        )
        report["timeout"] += sum(p[-1][1] != STOP for p in paths)
    return report


if __name__ == "__main__":
    torch.set_num_threads(1)
    groups = split()
    winner = selected(groups)["winner"]
    net = Net()
    with np.load(OUT / winner, allow_pickle=False) as weights:
        net.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    results = {"model": winner}
    for name, tasks in probe_cases(groups).items():
        results[name] = {
            "model": audit(tasks, net.predict),
            "reference": audit(tasks, None),
        }
        print(name, results[name], flush=True)
    with (OUT / "first-digit.json").open("x") as f:
        json.dump(results, f, indent=2)
