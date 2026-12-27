"""Check how batching affects wait decisions and stored Android proposals."""

import argparse
import json
from math import isfinite
from pathlib import Path

from compare import compare, outcomes
from followup.intent_score import withhold
from followup.scope_data import reserve


def report(folder):
    def read(root):
        return json.loads((root / "metrics.json").read_text())

    rows = read(folder)["outcomes"]
    index = outcomes(rows)
    original = outcomes(read(folder.parent / "scope8")["outcomes"])
    keys = {key: w for _, key, _, w in reserve()}
    if len(keys) != 120 or not keys.keys() <= index.keys():
        raise ValueError("Not all reserve requests were processed")
    if any(
        (r["group"], r["wait"]) != (original[k]["group"], original[k]["wait"])
        for k, r in index.items()
    ):
        raise ValueError("Request mismatch")
    trials = read(folder.parent / "carryover8")["release"]
    groups = {key: r["predictions"] for key, r in trials.items()}
    groups["forms"] = read(folder.parent / "approval8")["start"]["fresh"]["predictions"]
    expected = keys.keys() | {r["id"] for rows_ in groups.values() for r in rows_}
    if not index.keys() <= expected:
        raise ValueError("Unexpected prediction ID")
    result = {"tested": len(rows), "expected": len(expected)}
    for method in ("first", "second"):
        grouped = method + "_grouped"
        changed = [
            key for key, r in index.items() if (r[method] >= 0) != (r[grouped] >= 0)
        ]
        result[method + "_changes"] = changed
        for m in (method, grouped):
            if not all(isfinite(r[m]) for r in rows):
                raise ValueError("Nonfinite score")
            selected = {key: index[key][m] >= 0 for key in keys}
            metrics = {
                "fresh": sum(selected[k] == w for k, w in keys.items()),
                "missed_wait": sum(w and not selected[k] for k, w in keys.items()),
                "unnecessary_stop": sum(not w and selected[k] for k, w in keys.items()),
            }
            for name, source in groups.items():
                if all(r["id"] in index for r in source):
                    filtered = withhold(source, [index[r["id"]] for r in source], m)
                    metrics[name] = compare(source, filtered)
            result[m] = metrics
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    print(json.dumps(report(ap.parse_args().run), indent=2))
