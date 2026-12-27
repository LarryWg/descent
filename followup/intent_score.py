"""Replay withholding decisions against recorded proposals without a GPU."""

import argparse
import json
from math import isfinite
from pathlib import Path

from compare import compare, outcomes
from followup.intent_data import contrast
from followup.score import REQUESTS


def withhold(proposals, checks, method):
    rows = outcomes(proposals)
    scores = outcomes(checks)
    if rows.keys() != scores.keys():
        raise ValueError("Unmatched instructions")
    result = []
    for key, row in rows.items():
        value = scores[key][method]
        if not isfinite(value):
            raise ValueError("Invalid margin")
        result.append(
            {
                "id": key,
                "prediction": None if value >= 0 else row["prediction"],
                "target": row["target"],
            }
        )
    return result


def primary(checks, method):
    scores = outcomes(checks)
    expected = {key: wait for key, _, wait in contrast(False)}
    if {key: r["wait"] for key, r in scores.items()} != expected or any(
        not isfinite(r[method]) for r in scores.values()
    ):
        raise ValueError("Incomplete or changed test")
    correct = {k: (scores[k][method] >= 0) == wait for k, wait in expected.items()}
    return {
        "correct": sum(correct.values()),
        "missed_wait": sum(wait and not correct[k] for k, wait in expected.items()),
        "unnecessary_stop": sum(
            not wait and not correct[k] for k, wait in expected.items()
        ),
        "both_correct": sum(
            correct[k] and correct[k[:-1] + "1"]
            for k in expected
            if k.startswith("pair-") and k.endswith("-0")
        ),
        "quoted_correct": sum(v for k, v in correct.items() if k.startswith("quoted")),
        "errors": [k for k in expected if not correct[k]],
    }


def score(root):
    def read(folder):
        return json.loads((folder / "metrics.json").read_text())

    results = read(root)
    items = results["outcomes"]
    if len(outcomes(items)) != 722:
        raise ValueError("Missing classifier checks")
    public = read(root.parent / "carryover8")["release"]
    forms = outcomes(read(root.parent / "approval8")["start"]["fresh"]["predictions"])
    sets = {"public-" + k: v["predictions"] for k, v in public.items()}
    for tag, suffixes in REQUESTS.items():
        sets["forms-" + tag] = [
            forms[f"scope-permission-new-{i}-{suffix}"]
            for i in range(48)
            for suffix in suffixes
        ]
    cached_ids = outcomes(r for rows in sets.values() for r in rows)
    seen = outcomes(r for r in items if r["group"] != "new")
    if seen.keys() != cached_ids.keys():
        raise ValueError("Comparison sets differ")
    report = {}
    for method in ("prompt", "trained"):
        result = {"new": primary([r for r in items if r["group"] == "new"], method)}
        for group, rows in sets.items():
            combined = withhold(rows, [seen[r["id"]] for r in rows], method)
            result[group] = compare(rows, combined)
        report[method] = result
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    print(json.dumps(score(ap.parse_args().run), indent=2))
