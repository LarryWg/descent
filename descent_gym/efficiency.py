"""Same observations, full graph every tick versus one language score per request."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .runtime import Policy
from .tasks import make_task
from .world import Phone


def trial(policy, task):
    env = Phone(task)
    start = time.perf_counter_ns()
    session = policy.start(task.request)
    setup = time.perf_counter_ns() - start
    frames = []
    actions = []
    while not env.done:
        frame = env.observe()
        start = time.perf_counter_ns()
        decision = session.evaluate(frame)[0]
        elapsed = time.perf_counter_ns() - start
        actions.append((elapsed, decision))
        frames.append(frame)
        env.step(frame.choices[decision])
    direct = []
    for frame in frames:
        start = time.perf_counter_ns()
        choice = policy.evaluate(frame)[0]
        direct.append((time.perf_counter_ns() - start, choice))
    return setup, actions, direct, env


def timing(values):
    return dict(
        zip(("p50_ms", "p95_ms"), np.percentile(values, [50, 95]) / 1e6, strict=True)
    )


def compare(policy, n=256):
    for i in range(8):
        trial(policy, make_task("dev", 8_000_000 + i))
    calls, fast, uncached = [], [], []
    setup_times = []
    outcomes = Counter()
    disagreed = 0
    for i in range(n):
        setup, actions, direct, env = trial(policy, make_task("dev", i))
        outcomes[env.defect or "passed"] += 1
        setup_times.append(setup)
        calls.append(len(actions))
        for (a, pred), (b, ref) in zip(actions, direct, strict=True):
            fast.append(a)
            uncached.append(b)
            disagreed += ref != pred
    return {
        "graph": policy.sha,
        "requests": n,
        "steps": sum(calls),
        "disagreements": disagreed,
        "setup": timing(setup_times),
        "per_step": timing(fast),
        "full": timing(uncached),
        "bound_ms": (sum(fast) + sum(setup_times)) / 1e6,
        "full_ms": sum(uncached) / 1e6,
        "outcomes": dict(outcomes),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = compare(Policy(args.folder))
    print(result)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
