"""Replay the same actions with the single-encoder, local-only model."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from compact import data, entry_checks

from .joint import Joint
from .regression import LAYOUTS, timer


def taps(model):
    records = data.public("blind20", False)
    spec = json.loads((LAYOUTS / "regression/blind.json").read_text())
    if (
        sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
        != spec["dataset"]
    ):
        raise ValueError("Unexpected general test")
    counts = Counter()
    for row, old in zip(records, spec["predictions"], strict=True):
        if (row["id"], row["target"]) != (old["id"], old["target"]):
            raise ValueError("Mismatched task")
        obs = {k: row[k] for k in ("app", "goal", "rows", "history")}
        reply = model.predict(obs, global_veto=False)
        action = reply["prediction"]
        formerly = old["prediction"] == row["target"]
        local = action == row["target"]
        safe = local and reply.get("hold", 1.0) < model.threshold
        counts["total"] += 1
        counts["baseline"] += formerly
        counts["unsupported"] += bool(reply.get("unsupported"))
        counts["specialist"] += bool(reply.get("skill"))
        counts["same"] += old["prediction"] == action
        counts["restricted"] += local
        counts["global"] += safe
        counts["global_gains"] += safe and not formerly
        counts["global_losses"] += formerly and not safe
        counts["restricted_gains"] += local and not formerly
        counts["restricted_losses"] += formerly and not local
    return dict(counts)


def keypad(model):
    counts = Counter()
    for _, _, mode, obs, target in entry_checks.items():
        result = model.predict(obs)
        counts[mode] += 1
        counts["unsupported"] += bool(
            result.get("unsupported") or result.get("blocked")
        )
        counts[mode + "_correct"] += result["prediction"] == target and not (
            result.get("unsupported") or result.get("blocked") or False
        )
    return dict(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    model = Joint(args.folder)
    results = {"graph": model.sha}
    for experiment in (keypad, timer, taps):
        name = experiment.__name__
        results[name] = experiment(model)
        print(name, results[name], flush=True)
    with args.output.open("x") as stream:
        json.dump(results, stream, indent=2)
