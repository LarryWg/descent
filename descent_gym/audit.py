"""Report language, regression and closed-loop outcomes with the same weights."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import intent, recovery, regression, scope
from .bridge import Bridge
from .rollout import metrics, rollout
from .runtime import Policy
from .tasks import make_task
from .utterances import generate


def language(model, reference, pairs):
    labels = np.array([y for _, y in pairs])
    result = {}
    decisions = {}
    for name, policy in (("float", reference), ("int8", model)):
        scores = np.array([policy.hold_score(g) for g, _ in pairs])
        result[name] = intent.report(scores, labels, policy.threshold)
        decisions[name] = scores >= policy.threshold
    result["flips"] = int(np.sum(decisions["float"] != decisions["int8"]))
    return result


def check(folder, output):
    bridge = Bridge(folder)
    model = bridge.policy
    reference = Policy(folder, floating=True)
    result = {"graph": model.sha, "threshold": model.threshold}
    output.mkdir(mode=0o700, parents=True)
    checks = {
        "keypad": lambda: regression.keypad(model),
        "timer": lambda: regression.timer(bridge),
        "scope": lambda: language(model, reference, scope.inputs("test")),
        "original": lambda: language(
            model, reference, generate("test", intent.plan()["pairs"][2])
        ),
    }
    for name, evaluate in checks.items():
        result[name] = evaluate()
        print(name, result[name], flush=True)
    for name, episodes in (
        (
            "phone",
            lambda: rollout(
                [make_task("test", i) for i in range(4096)], model, collect=False
            ),
        ),
        (
            "stress",
            lambda: recovery.collect(list(recovery.challenges("test", 4096)), model),
        ),
    ):
        paths = episodes()
        result[name] = metrics(paths)
        print(name, result[name], flush=True)
        with (output / (name + ".outcomes")).open("x") as stream:
            for path in paths:
                print(path.seed, path.skill, path.outcome, path.steps, file=stream)
    (output / "results.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    check(args.folder, args.output)
