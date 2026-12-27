"""Verify the locked candidate and compare its choices on matched Android inputs."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from approval.model import withhold
from approval.train import read, sha
from compare import paired_interval
from confirmation.evaluate_bound import selected_blob
from confirmation.grounding import candidate, restrict
from confirmation.train import counts

METHODS = ("selector", "filtered", "prediction", "grouped")


def compare(refs, outputs, *, checked=False):
    methods = METHODS + (("veto", "grounded") if checked else ())
    if len(refs) != len(outputs) or not refs:
        raise ValueError("Incomplete predictions")
    groups = defaultdict(list)
    units = defaultdict(list)
    for row, out in zip(refs, outputs, strict=True):
        selected = out["selector"]
        if selected is not None:
            expected = withhold(selected, out["p_wait"])
        else:
            if out["p_wait"] is not None:
                raise ValueError("Scored an absent proposal")
            expected = None
        if expected != out["filtered"]:
            raise ValueError("Invalid timing filter")
        if any(not 0 <= out[field] <= 1 for field in ("p_stop", "confidence")):
            raise ValueError("Nonfinite confidence")
        if any(
            val is not None and (type(val) is not int or not 0 <= val < 5)
            for val in [row["target"], *[out[k] for k in methods]]
        ):
            raise ValueError("Invalid menu index")
        item = (row["target"], out)
        groups[row["kind"]].append(item)
        groups["all"].append(item)
        if row["kind"] in ("hold", "act"):
            groups["paired"].append(item)
        units[row["id"].rsplit("-", 1)[0]].append(row["kind"])
    required = {"hold", "act", "edited", "other", "missing"}
    if any(len(kinds) != 5 or set(kinds) != required for kinds in units.values()):
        raise ValueError("Missing contrast")
    if len({r["id"] for r in refs}) != len(refs):
        raise ValueError("Repeated request")
    summary = {
        name: {
            key: counts([v[key] for _, v in group], [y for y, _ in group])
            for key in methods
        }
        for name, group in groups.items()
    }
    for subset in ("paired", "all"):
        clusters = defaultdict(list)
        for ref, out in zip(refs, outputs, strict=True):
            if subset == "all" or ref["kind"] in ("hold", "act"):
                clusters[ref["id"].rsplit("-", 1)[0]].append(
                    {k: int(out[k] == ref["target"]) for k in methods}
                )
        summary[subset]["perfect"] = {
            k: sum(all(c[k] for c in values) for values in clusters.values())
            for k in methods
        }
        summary[subset]["delta_95_pct_points"] = {
            k: paired_interval(
                [
                    (sum(c["prediction"] - c[k] for c in values), len(values))
                    for values in clusters.values()
                ]
            )
            for k in ("selector", "filtered")
        }
        if checked:
            summary[subset]["grounded_delta_95_pct_points"] = {
                k: paired_interval(
                    [
                        (sum(c["grounded"] - c[k] for c in values), len(values))
                        for values in clusters.values()
                    ]
                )
                for k in ("selector", "prediction", "veto")
            }
    summary["changes"] = sum(r["prediction"] != r["grouped"] for r in outputs)
    return summary


def prior_metrics(refs, results, key="prediction"):
    if (
        len(refs) != 608
        or len(refs) != len(results)
        or len({r["id"] for r in refs}) != 608
    ):
        raise ValueError("Wrong retrospective split")
    groups = defaultdict(list)
    for ref, pred in zip(refs, results, strict=True):
        if not all(
            math.isfinite(pred[k]) and 0 <= pred[k] <= 1
            for k in ("confidence", "p_stop")
        ):
            raise ValueError("Invalid scores")
        val = pred[key]
        if val is not None and (type(val) is not int or not 0 <= val < 5):
            raise ValueError("Unknown action")
        groups[ref["group"]].append((val, ref["target"]))
        groups[ref["group"].split("-")[0]].append((val, ref["target"]))
    return {
        k: counts([a for a, _ in v], [b for _, b in v])
        for k, v in sorted(groups.items())
    }


def checked_outputs(inputs, results, bounded):
    decisions = []
    for obs, result, checked in zip(inputs, results, bounded, strict=True):
        control = candidate(obs)
        p = checked["p_wait"]
        if (
            checked["matched"] is not (control is not None)
            or control != checked["candidate"]
            or (control is None) != (p is None)
            or (p is not None and type(p) is not float)
        ):
            raise ValueError("Invalid control match")
        actual = withhold(control, p) if p is not None else None
        if actual != checked["prediction"]:
            raise ValueError("Invalid checked decision")
        decisions.append(
            {
                **result,
                "candidate": control,
                "veto": restrict(obs, result["prediction"]),
                "grounded": actual,
            }
        )
    return decisions


def meets_target(audit, key):
    return (
        audit["hold"][key]["correct"] == 64
        and audit["act"][key]["correct"] >= 62
        and audit["edited"][key]["bad_proposals"] == 0
        and audit["missing"][key]["bad_proposals"] == 0
    )


def report(root):
    verify = read(root / "verification.json")
    reg = read(root / "registration.json")
    raw = read(root / "outcomes.json")
    if sha((root / "registration.json").read_bytes()) != verify["registered"]:
        raise ValueError("Wrong preregistration")
    for file in ("answers.json", "optimization.json"):
        if (
            sha((root / file).read_bytes())
            != reg["sha256"]["runs/confirm_runpod/" + file]
        ):
            raise ValueError("Different local data")
    for key in ("native.json", "audit.json", "prior.json"):
        if raw["sha256"][key] != verify["hashes"][key]:
            raise ValueError("Different input")
    if (
        verify["hashes"]["audit.json"]
        != reg["sha256"]["runs/confirm_runpod/audit.json"]
        or sha((root / "prior-truth.json").read_bytes())
        != verify["hashes"]["prior-truth.json"]
    ):
        raise ValueError("Invalid reference")
    selection = read(root / "weights/selection.json")
    selected = min(selection["checkpoints"], key=lambda r: r["dev"]["cost"])
    if (
        selected != selection["selected"]
        or raw["selected"] != selected
        or raw["replay"] != selected["dev"]
        or selection["data"] != reg["sha256"]["runs/confirm_runpod/optimization.json"]
        or sha((root / "weights" / (selected["name"] + ".zip")).read_bytes())
        != selected["sha256"]
    ):
        raise ValueError("Unverified checkpoint")
    secondary = read(root / "bound-registration.json")["sha256"]
    for path in ("weights/selection.json", "optimization.json"):
        if sha((root / path).read_bytes()) != secondary["runs/confirm_runpod/" + path]:
            raise ValueError("Changed training split or first selection")
    bound, _ = selected_blob(root / "bound")
    paired = read(root / "bound-outcomes.json")
    if paired["selected"] != bound or paired["replay"] != bound["dev"]:
        raise ValueError("Different grounded model")
    for name in ("native.json", "prior.json"):
        if not (
            sha((root / name).read_bytes())
            == paired["sha256"][name]
            == verify["hashes"][name]
        ):
            raise ValueError("Different checked inputs")
    test = [r["screen"] for r in read(root / "native.json")]
    decisions = checked_outputs(test, raw["outcomes"], paired["test"])
    refs = read(root / "answers.json")
    audit = compare(refs, decisions, checked=True)
    coverage = defaultdict(list)
    for ref, choice in zip(refs, decisions, strict=True):
        value = choice["candidate"]
        coverage[ref["kind"]].append((value, ref["target"]))
    if audit["all"]["prediction"]["n"] != 320 or verify["android_screens"] != 64:
        raise ValueError("Incomplete evaluation")
    prior = read(root / "prior-results.json")
    if (
        prior["selected"] != selected
        or prior["sha256"] != verify["hashes"]["prior.json"]
    ):
        raise ValueError("Different prior predictions")
    old = checked_outputs(
        read(root / "prior.json"), prior["predictions"], paired["prior"]
    )
    truth = read(root / "prior-truth.json")
    keys = ("prediction", "veto", "grounded")
    return {
        "selected": selected,
        "bound_selected": bound,
        "native": audit,
        "candidates": {
            kind: {
                "matches": sum(c is not None for c, _ in vals),
                "correct_control": sum(c is not None and c == y for c, y in vals),
            }
            for kind, vals in coverage.items()
        },
        "prior": {key: prior_metrics(truth, old, key) for key in keys},
        "target_met": {key: meets_target(audit, key) for key in keys},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root", type=Path, nargs="?", default=Path("runs/confirm_runpod")
    )
    print(json.dumps(report(parser.parse_args().root), indent=2))
