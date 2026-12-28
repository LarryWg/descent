"""Ablate associations separately from the availability of the correct action."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .controller import Actor
from .rollout import metrics, rollout
from .runtime import digest
from .tasks import make_task


def unbind(frame):
    return replace(frame, facts=tuple(("", "", "", v) for *_, v in frame.facts))


def forget_keys(frame):
    return replace(frame, keys="")


class Ablation:
    def __init__(self, actor, transform):
        self.actor = actor
        self.transform = transform

    def predict(self, frames):
        return self.actor.predict([self.transform(frame) for frame in frames])


def evaluate(file):
    actor = Actor.load(file).eval()
    tasks = [make_task("test", i) for i in range(4096)]
    results = {"sha256": digest(file)}
    for name, policy in (
        ("intact", actor),
        ("no_links", Ablation(actor, unbind)),
        ("no_keys", Ablation(actor, forget_keys)),
    ):
        result = metrics(rollout(tasks, policy, collect=False))
        print(name, result["passed"], flush=True)
        results[name] = result
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    results = evaluate(args.weights)
    with args.output.open("x") as stream:
        json.dump(results, stream, indent=2)
