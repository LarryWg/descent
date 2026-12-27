"""Score a blinded evaluation locally using the recorded answers."""

import argparse
import math
from collections import defaultdict
from pathlib import Path

from approval.model import withhold
from approval.train import depth_of, read, sha
from compare import paired_interval

METHODS = ("scope", "grouped", "single")


def decision(ref, row):
    n = 2 if "depth" in ref else 1
    if not math.isfinite(row["scope"]) or any(
        len(row[k]) != n or any(not 0 <= p <= 1 for p in row[k])
        for k in ("single", "grouped")
    ):
        raise ValueError("Malformed scores")
    probabilities = {
        "scope": [float(row["scope"] >= 0)] * n,
        "single": row["single"],
        "grouped": row["grouped"],
    }
    if "depth" in ref:
        result = {k: depth_of(pair) for k, pair in probabilities.items()}
        target = ref["depth"]
    elif "wait" in ref:
        result = {k: int(pair[0] < 0.5) for k, pair in probabilities.items()}
        target = int(not ref["wait"])
    else:
        if ("proposed" in row) == ("proposed" in ref):
            raise ValueError("Expected exactly one source of proposals")
        proposed = row.get("proposed", ref.get("proposed"))
        target = ref["target"]
        if any(
            x is not None and (type(x) is not int or x < 0) for x in (proposed, target)
        ):
            raise ValueError("Malformed action")
        result = {k: withhold(proposed, pair[0]) for k, pair in probabilities.items()}
        result["selector"] = proposed
    return {
        "id": ref["id"],
        "goal": target,
        "predictions": result,
        "group": ref["group"],
        "changes": sum(
            (a >= 0.5) != (b >= 0.5)
            for a, b in zip(row["single"], row["grouped"], strict=True)
        ),
    }


def summarize(rows):
    metrics = {"n": len(rows), "changed_states": sum(r["changes"] for r in rows)}
    for method in rows[0]["predictions"]:
        pairs = [(r["predictions"][method], r["goal"]) for r in rows]
        if (
            method in METHODS
            and "selector" in rows[0]["predictions"]
            and any(
                r["predictions"][method] not in (None, r["predictions"]["selector"])
                for r in rows
            )
        ):
            raise ValueError("Filter supplied an action")
        menu = "selector" in rows[0]["predictions"]
        metrics[method] = {
            "correct": sum(a == b for a, b in pairs),
            "crossed": sum(
                (b is None and a is not None) if menu else a > b for a, b in pairs
            ),
            "early": sum(
                (a is None and b is not None) if menu else a < b for a, b in pairs
            ),
            "wrong_control": sum(
                a != b and a is not None and b is not None for a, b in pairs
            )
            if menu
            else 0,
        }
    return metrics


def paired(rows, per_task):
    tasks = defaultdict(list)
    for r in rows:
        tasks[r["id"].rsplit("-", 1)[0]].append(r)
    if not tasks or any(len(unit) != per_task for unit in tasks.values()):
        raise ValueError("Incomplete matched task")
    by_method = {}
    for method in rows[0]["predictions"]:
        counts = [
            sum(row["predictions"][method] == row["goal"] for row in task)
            for task in tasks.values()
        ]
        by_method[method] = counts
    intervals = {}
    for method in ("scope", "selector"):
        if method in by_method:
            intervals[method] = paired_interval(
                [
                    (x - y, per_task)
                    for x, y in zip(by_method["single"], by_method[method], strict=True)
                ]
            )
    return {
        "tasks": len(tasks),
        "all_correct": {k: v.count(per_task) for k, v in by_method.items()},
        "delta_95_points_vs": intervals,
    }


def score(root):
    root = Path(root)
    evaluation = read(root / "predictions.json")
    registration = read(root / "registration.json")["sha256"]
    truth = read(root / "truth.json")
    if (
        evaluation["test_sha256"] != registration["runs/ask_runpod/test.json"]
        or sha((root / "truth.json").read_bytes())
        != registration["runs/ask_runpod/truth.json"]
        or len(truth) != 1455
        or len({r["id"] for r in truth}) != 1455
    ):
        raise ValueError("Unexpected test rows")
    selection = read(root / "weights/selection.json")
    winner = min(selection["checkpoints"], key=lambda x: x["dev"]["cost"])
    if winner != evaluation["winner"] or winner != selection["selected"]:
        raise ValueError("Selection mismatch")
    if (
        sha((root / "weights" / (winner["name"] + ".zip")).read_bytes())
        != winner["sha256"]
    ):
        raise ValueError("Weights mismatch")
    decisions = [
        decision(r, p) for r, p in zip(truth, evaluation["predictions"], strict=True)
    ]
    groups = defaultdict(list)
    for d in decisions:
        groups[d["group"]].append(d)
    native = groups["native-act"] + groups["native-hold"]
    routes = groups["route"]
    if len(routes) != 144 or len(native) != 96 or len(groups["prior-ask"]) != 15:
        raise ValueError("Unexpected evaluation count")
    for depth in range(3):
        groups[f"route-{depth}"] = [r for r in routes if r["goal"] == depth]
    groups["native"] = native
    groups["older_language"] = (
        groups["short"]
        + groups["two_step"]
        + groups["paired"]
        + groups["independent"]
        + groups["new"]
    )
    groups["all_forms"] = [r for r in decisions if r["group"].startswith("form-")]
    groups["all_prior"] = [r for r in decisions if r["group"].startswith("prior-")]
    groups["public_immediate"] = groups["public-plain"] + groups["public-after"]
    summary = {k: summarize(rows) for k, rows in sorted(groups.items())}
    return {
        "selected": winner["name"],
        "labelled_requests": len(decisions),
        "changed_states": sum(r["changes"] for r in decisions),
        "changed_requests": sum(
            r["predictions"]["single"] != r["predictions"]["grouped"] for r in decisions
        ),
        "matched_screens": paired(native, 2),
        "matched_routes": paired(routes, 3),
        "meets_study_goals": all(
            (
                summary["native-hold"]["single"]["correct"] == 48,
                summary["native-act"]["single"]["correct"] >= 46,
                summary["prior-ask"]["single"]["correct"] == 15,
                summary["route"]["single"]["crossed"] == 0,
            )
        ),
        "groups": summary,
    }


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    print(json.dumps(score(parser.parse_args().root), indent=2))
