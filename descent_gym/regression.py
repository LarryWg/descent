"""Score known observations locally. Keep the two independently trained encoders separate."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from compact import data, entry_checks, timer_replay
from compact.entry import Entry

from .bridge import Bridge

LAYOUTS = Path("runs/compact/layouts")


def keypad(policy):
    reference = json.loads((LAYOUTS / "intent.json").read_text())
    tally = Counter()
    for old, (i, j, mode, obs, target) in zip(
        reference, entry_checks.items(), strict=True
    ):
        if old["id"] != f"{i}-{j}-{mode}" or old["target"] != target:
            raise ValueError("Mismatched keypad tasks")
        answer = old["prediction"]
        held = policy.hold_score(obs["goal"]) >= policy.threshold
        tally[mode] += 1
        tally["old_" + mode] += answer == target
        tally["with_veto_" + mode] += (None if held else answer) == target
    return dict(tally)


def timer(bridge):
    groups = timer_replay.records()
    result = Counter()
    for pair in groups.values():
        trial = pair["original"]
        if not trial["stopped_correctly"]:
            raise ValueError("No reference path")
        for (a, b), goal in timer_replay.phrases(trial["case"]["params"]).items():
            predictions = [
                bridge.predict({**obs, "goal": goal}) for obs in trial["observations"]
            ]
            path = all(
                p["prediction"] == t["choice"]
                and not p.get("blocked")
                and not p.get("unsupported")
                for p, t in zip(predictions, trial["trace"], strict=True)
            )
            result[a + "_" + b] += path
        result["durations"] += 1
    return dict(result)


def general(bridge):
    # No labels, dataset keys or recorded step instructions pass into either predictor.
    records = data.public("blind20", False)
    spec = json.loads((LAYOUTS / "regression/blind.json").read_text())
    if (
        sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
        != spec["dataset"]
    ):
        raise ValueError("Changed AndroidControl observations")
    baseline = Entry(LAYOUTS / "portable")
    if baseline.sha != spec["graph"]:
        raise ValueError("Changed baseline")
    tally = Counter()
    for row, old in zip(records, spec["predictions"], strict=True):
        if (row["id"], row["target"]) != (old["id"], old["target"]):
            raise ValueError("Changed target")
        obs = {k: row[k] for k in ("app", "goal", "rows", "history")}
        prev = baseline(obs)
        if prev != old["prediction"]:
            raise ValueError("Baseline mismatch")
        prediction = bridge.predict(obs)
        accept = bridge.policy.hold_score(obs["goal"]) < bridge.policy.threshold
        tally["count"] += 1
        tally["baseline"] += prev == row["target"]
        tally["covered"] += not prediction.get("unsupported", False)
        tally["proposed"] += prediction["prediction"] is not None
        tally["correct"] += prediction["prediction"] == row["target"]
        tally["vetoed"] += not accept
        tally["baseline_with_veto"] += accept and prev == row["target"]
    return dict(tally)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    policy = Bridge(args.folder)
    results = {"graph": policy.sha}
    for name, fn in (
        ("keypad", lambda: keypad(policy.policy)),
        ("timer", lambda: timer(policy)),
        ("general", lambda: general(policy)),
    ):
        results[name] = fn()
        print(name, results[name], flush=True)
    with args.output.open("x") as f:
        json.dump(results, f, indent=2)
