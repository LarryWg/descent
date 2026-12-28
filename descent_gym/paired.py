"""Compare action and non-action on identical initial states in the phone simulator."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .requests import changed, pairs
from .runtime import Policy
from .world import Phone


class PairPhone(Phone):
    def observe(self):
        # Conditions never differ by a synthetic separator or a blank suffix.
        return self.memory.observe(self.task.request, self.screen())


def episode(policy, env):
    saw_change = False
    session = policy.start(env.task.request) if policy.actions else policy
    while not env.done:
        frame = env.observe()
        saw_change |= frame.changed
        proposal = session.evaluate(frame)[0]
        env.step(frame.choices[proposal])
    return env.defect or "passed", saw_change


def compare(policy):
    results = defaultdict(Counter)
    overall = Counter()
    items = iter(pairs())
    for category, active in items:
        other, hold = next(items)
        a, b = PairPhone(active), PairPhone(hold)
        if category != other or a.screen() != b.screen() or active.seed != hold.seed:
            raise ValueError("Mismatched states")
        action, _ = episode(policy, a)
        stop, _ = episode(policy, b)
        for stats in (overall, results[category]):
            stats["pairs"] += 1
            stats["active_" + action] += 1
            stats["hold_" + stop] += 1
            stats["both"] += action == stop == "passed"
    edited = Counter()
    for task in changed():
        outcome, seen = episode(policy, Phone(task))
        edited[("changed_" if seen else "before_change_") + outcome] += 1
    return {
        "model": policy.sha,
        "pairs": dict(overall),
        "edits": dict(edited),
        "by_family": dict(results),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = compare(Policy(args.folder))
    print(result["pairs"], result["edits"])
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
