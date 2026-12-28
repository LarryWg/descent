"""Replay contrast pairs and Clock prompts locally without claiming a device run."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from .corrections import cases
from .paired import PairPhone
from .replay import run
from .runtime import Policy
from .tasks import make_task
from .world import Phone


def paired(policy, split="test"):
    counts = Counter()
    families = defaultdict(Counter)
    for i, active, held in cases(split):
        a, b = PairPhone(active), PairPhone(held)
        if a.screen() != b.screen() or a.task.seed != b.task.seed:
            raise ValueError("Mismatched observations")
        first, second = run(policy, a), run(policy, b)
        for c in (counts, families[i]):
            c["pairs"] += 1
            c["active_" + first] += 1
            c["hold_" + second] += 1
            c["both"] += first == second == "passed"
    return {"pairs": dict(counts), "families": dict(families)}


def clock(policy):
    # Prompts from a separate AndroidWorld run. This is a Python simulation.
    prompts = json.loads(Path(__file__).with_name("clock_cases.json").read_text())
    groups = defaultdict(Counter)
    for i, entry in enumerate(prompts):
        base = make_task("test", 13_000_000 + i, "timer", active=True)
        expected = "".join(
            f"{entry['params'][k]:02d}" for k in ("hours", "minutes", "seconds")
        )
        task = replace(
            base,
            request=entry["prompt"],
            answer=expected,
            start="home",
            busy_at=-1,
            popup_at=-1,
        )
        env = Phone(task)
        outcome = run(policy, env)
        group = groups[entry["variant"]]
        group["total"] += 1
        group[outcome] += 1
        prior = entry["observed"]
        group["matches_previous_outcome"] += (outcome == "passed") == (
            prior["official_score"] == 1.0 and prior["stopped_correctly"]
        )
    return dict(groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    policy = Policy(args.model)
    result = {
        "graph": policy.sha,
        "threshold": policy.threshold,
        "clock": clock(policy),
        **paired(policy),
    }
    print(result["pairs"], result["clock"])
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
