"""Select a second operating point with an explicit availability constraint."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import adapt, intent
from .runtime import Policy, digest


def pick(scores, labels):
    # Never choose a threshold of 1 to disable a classifier.
    candidates = np.unique(
        np.r_[np.arange(1, 100) / 100, np.linspace(0.9901, 0.9999, 99)]
    )
    reports = [intent.report(scores, labels, t) for t in candidates]
    valid = [r for r in reports if 20 * r["blocked"] <= r["active"]]
    return min(valid, key=intent.priority) if valid else None


def calibrate(variants):
    _, rows = adapt.split()
    labels = np.array([y for _, y in rows])
    results = []
    for folder in variants:
        model = Policy(folder)
        scores = np.array([model.hold_score(text) for text, _ in rows])
        result = {
            "graph": model.sha,
            "name": folder.name,
            "parameters": json.loads((folder / "manifest.json").read_text())[
                "parameters"
            ],
            "original": intent.report(scores, labels, model.threshold),
            "constrained": pick(scores, labels),
        }
        results.append(result)
        print(result["name"], result["original"], result["constrained"], flush=True)
    valid = [r for r in results if r["constrained"]]
    winner = min(
        valid,
        key=lambda r: (*intent.priority(r["constrained"]), r["parameters"], r["name"]),
    )
    return {
        "source": digest(Path(__file__)),
        "plans": adapt.plan(),
        "reports": results,
        "winner": winner,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    args = p.parse_args()
    report = calibrate(args.folders)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
