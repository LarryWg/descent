"""Reproduce closed-loop results without training dependencies or a device."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .runtime import Policy
from .tasks import make_task
from .world import Phone


def run(policy, env):
    frame = env.observe()
    # The first message may already contain a cancellation.
    session = policy.start(frame.goal)
    while True:
        index, _, _ = session.evaluate(frame)
        if env.step(frame.choices[index]):
            session.close()
            return env.defect or "passed"
        frame = env.observe()


def replay(policy, split, count):
    outcomes = Counter()
    total, passed = Counter(), Counter()
    checksum = sha256()
    steps = 0
    for i in range(count):
        task = make_task(split, i)
        env = Phone(task)
        outcome = run(policy, env)
        skill = "cancel" if task.cancel_at >= 0 else task.skill
        outcomes[outcome] += 1
        total[skill] += 1
        passed[skill] += int(env.passed())
        steps += len(env.history)
        record = f"{task.seed} {skill} {outcome} {len(env.history)}\n"
        checksum.update(record.encode("ascii"))
    return {
        "graph": policy.sha,
        "split": split,
        "episodes": count,
        "steps": steps,
        "passed": dict(passed),
        "total": dict(total),
        "outcomes": dict(outcomes),
        "outcomes_sha256": checksum.hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--count", type=int, default=4096)
    options = parser.parse_args()
    if not 1 <= options.count <= 10**8:
        parser.error("Count must be within the split")
    print(
        json.dumps(
            replay(Policy(options.model), options.split, options.count), indent=2
        )
    )
