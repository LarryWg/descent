"""Post hoc diagnostic only. Requiring agreement can still allow shared errors."""

import json
from collections import defaultdict

from approval.train import read
from authority.data import ROOT
from authority.score import report
from entry_check.score import report as earlier_report


def compare(labels, left, right, group):
    rows = defaultdict(list)
    for ref, x, y in zip(labels, left, right, strict=True):
        a, b = x["prediction"], y["prediction"]
        consensus = a if a == b else None
        rows[group(ref)].append((ref["target"], a, b, consensus))
    return {
        key: {
            name: {
                "n": len(values),
                "correct": sum(row[i] == row[0] for row in values),
                "bad_proposals": sum(
                    row[i] is not None and row[i] != row[0] for row in values
                ),
                "early": sum(row[i] is None and row[0] is not None for row in values),
            }
            for i, name in enumerate(("balanced", "two_questions", "agreement"), 1)
        }
        for key, values in sorted(rows.items())
    }


def run():
    before = ROOT.parent / "consent_runpod"
    forms = ROOT.parent / "confirm_runpod"
    report(ROOT)
    earlier_report(before, True)
    primary = read(ROOT / "outcomes.json")
    old = read(before / "balanced/diagnostics.json")["sets"]
    new = read(ROOT / "prior-results.json")["sets"]
    out = {
        "audit": compare(
            read(ROOT / "answers.json"),
            primary["baseline"],
            primary["proposals"],
            lambda r: r["mode"] + "-" + r["request"],
        ),
        "blind": compare(
            read(before / "answers.json"),
            read(before / "balanced/outcomes.json")["current"],
            new["blind"]["predictions"],
            lambda r: r["kind"],
        ),
    }
    for key, n in (
        ("prior", "prior-truth"),
        ("native", "answers"),
        ("challenge", "challenge-truth"),
    ):
        out[key] = compare(
            read(forms / (n + ".json")),
            old[key]["predictions"],
            new[key]["predictions"],
            lambda r: r.get("group") or r["kind"],
        )
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
