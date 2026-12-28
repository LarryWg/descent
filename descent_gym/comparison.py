"""Resample matched wording families together to avoid counting repeats as independent."""

import argparse
import json
from pathlib import Path

import numpy as np

FIELDS = ("active_passed", "hold_after_cancel", "both")


def compare(old, new, seed=5531, draws=10000):
    def matrix(result):
        rows = result.get("by_family", result.get("families"))
        if not rows or result["pairs"]["pairs"] != sum(
            v["pairs"] for v in rows.values()
        ):
            raise ValueError("Missing families")
        counts = np.array([[rows[k].get(f, 0) for f in FIELDS] for k in sorted(rows)])
        if list(counts.sum(0)) != [result["pairs"].get(f, 0) for f in FIELDS]:
            raise ValueError("Mismatched totals")
        return {k: v["pairs"] for k, v in rows.items()}, counts

    keys, baseline = matrix(old)
    other, candidate = matrix(new)
    if keys != other or len(set(keys.values())) != 1 or min(keys.values()) <= 0:
        raise ValueError("Expected equal, matched wording families")
    effects = (candidate - baseline) * (100 / min(keys.values()))
    indices = np.random.default_rng(seed).integers(
        0, len(keys), size=(draws, len(keys))
    )
    intervals = np.percentile(effects[indices].mean(axis=1), [2.5, 97.5], axis=0)
    return {
        field: {
            "points": round(float(effects[:, i].mean()), 2),
            "interval": [round(float(x), 2) for x in intervals[:, i]],
            "more": int((effects[:, i] > 0).sum()),
            "fewer": int((effects[:, i] < 0).sum()),
            "equal": int((effects[:, i] == 0).sum()),
        }
        for i, field in enumerate(FIELDS)
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    args = p.parse_args()
    a, b = (json.loads(path.read_text()) for path in (args.first, args.second))
    print(json.dumps(compare(a, b), indent=2))
