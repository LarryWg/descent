"""Compare classifier decisions on independent language and stored app proposals."""

import argparse
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path

from compare import compare, outcomes, paired_interval
from followup.intent_score import primary, withhold
from followup.score import paired_scores


def language(rows):
    if any(not isfinite(r[k]) for r in rows for k in ("first", "second")):
        raise ValueError("Missing decision margin")
    scores = {}
    for method in ("first", "second"):
        correct = {r["id"]: (r[method] >= 0) == r["wait"] for r in rows}
        scores[method] = {
            "correct": sum(correct.values()),
            "missed_wait": sum(r["wait"] and not correct[r["id"]] for r in rows),
            "unnecessary_stop": sum(
                not r["wait"] and not correct[r["id"]] for r in rows
            ),
            "errors": [k for k, v in correct.items() if not v],
        }
        if rows[0]["group"] in {"paired", "two_step"}:
            scores[method]["pairs"] = sum(
                correct[k] and correct[k[:-1] + "1"]
                for k in correct
                if k.endswith("-0")
            )
    a, b = (set(scores[m]["errors"]) for m in ("first", "second"))
    scores.update(fixes=len(a - b), regressions=len(b - a), n=len(rows))
    return scores


def interval(rows, groups):
    units = defaultdict(list)
    for row in rows:
        if row["group"] not in groups:
            continue
        key = row["id"]
        if row["group"] in {"paired", "two_step"}:
            key = key.rsplit("-", 1)[0]
        first = (row["first"] >= 0) == row["wait"]
        second = (row["second"] >= 0) == row["wait"]
        units[key].append(int(second) - int(first))
    return paired_interval([(sum(ds), len(ds)) for ds in units.values()])


def report(root):
    from followup.intent_mix import blind

    def read(folder):
        return json.loads((folder / "metrics.json").read_text())

    data = read(root)
    rows = data["outcomes"]
    lookup = outcomes(rows)
    instructions = list(blind())
    if any(r["group"] in {"short", "two_step"} for r in rows):
        from followup.scope_data import reserve

        instructions.extend(reserve())
    groups = sorted({g for g, _, _, _ in instructions})
    expected = {key: (g, w) for g, key, _, w in instructions}
    fresh = {r["id"]: (r["group"], r["wait"]) for r in rows if r["group"] in groups}
    if (
        expected != fresh
        or len(fresh) != len(instructions)
        or len(rows) != len(expected) + 807
    ):
        raise ValueError("Unexpected test set")
    result = {g: language([r for r in rows if r["group"] == g]) for g in groups}
    primary_groups = (
        {"short", "two_step"} if "short" in groups else {"paired", "independent"}
    )
    result["primary_delta_95_pct_points"] = interval(rows, primary_groups)
    proposal_sets = read(root.parent / "carryover8")["release"]
    forms = read(root.parent / "approval8")["start"]["fresh"]["predictions"]
    original = outcomes(read(root.parent / "intent8")["outcomes"])
    if original.keys() != {r["id"] for r in rows if r["group"] not in (*groups, "dev")}:
        raise ValueError("Earlier study did not match")
    result["first_replay_changes"] = sum(
        (lookup[key]["first"] >= 0) != (r["trained"] >= 0)
        for key, r in original.items()
    )
    for method in ("first", "second"):

        def apply(records, field=method):
            return withhold(records, [lookup[r["id"]] for r in records], field)

        result[method] = {
            "dev_stops": sum(r[method] >= 0 for r in rows if r["group"] == "dev"),
            "previous_language": primary(
                [r for r in rows if r["group"] == "new"], method
            ),
            "public": {
                group: compare(data["predictions"], apply(data["predictions"]))
                for group, data in proposal_sets.items()
            },
            "forms": paired_scores(forms, apply(forms)),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    print(json.dumps(report(parser.parse_args().run), indent=2))
