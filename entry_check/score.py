"""Verify the selections and reconstruct the scores offline from saved outputs."""

import argparse
import json
import zipfile
from collections import defaultdict
from pathlib import Path

from approval.train import read, sha
from compare import paired_interval
from confirmation.grounding import candidate
from entry_check.evaluate import selected_blob
from entry_check.extend import BALANCED, extended_choice
from entry_check.model import decide
from entry_check.train import DATA, performance, sweep

KINDS = ("hold", "act", "prefix", "suffix", "other", "missing")
METHODS = ("previous", "current")


def replay(rows, predictions, threshold):
    values = []
    for obs, result in zip(rows, predictions, strict=True):
        p = result["p_wait"]
        if p is not None and type(p) is not float:
            raise ValueError("Invalid confidence")
        guess = decide(obs, p, threshold)
        answer = result["prediction"]
        if guess != answer or (answer is not None and type(answer) is not int):
            raise ValueError(
                "Decision does not match the offered control and wait score"
            )
        values.append(guess)
    return values


def summarize(truth, outputs, expected=80):
    tables = {k: [] for k in (*KINDS, "paired", "all")}
    screens = defaultdict(set)
    for i, r in enumerate(truth):
        k = r["kind"]
        target = r["target"]
        if (
            k not in KINDS
            or k in screens[r["screen"]]
            or (target is not None) != (k in ("act", "other"))
            or (target is not None and (type(target) is not int or not 0 <= target < 5))
        ):
            raise ValueError("Invalid or duplicate reference")
        screens[r["screen"]].add(k)
        tables[k].append(i)
        tables["all"].append(i)
        if k in ("act", "hold"):
            tables["paired"].append(i)
    if (
        len(screens) != expected
        or any(set(KINDS) != v for v in screens.values())
        or any(len(outputs[k]) != len(truth) for k in METHODS)
    ):
        raise ValueError("Incomplete screens")
    result = {}
    for k, indices in tables.items():
        result[k] = {
            method: performance(
                [outputs[method][i] for i in indices],
                [truth[i]["target"] for i in indices],
            )
            for method in METHODS
        }
        if k not in ("paired", "all"):
            continue
        clusters = defaultdict(list)
        for i in indices:
            clusters[truth[i]["screen"]].append(
                [int(outputs[m][i] == truth[i]["target"]) for m in METHODS]
            )
        result[k]["perfect"] = {
            m: sum(all(x[j] for x in rows) for rows in clusters.values())
            for j, m in enumerate(METHODS)
        }
        units = [
            (sum(new - old for old, new in rows), len(rows))
            for rows in clusters.values()
        ]
        result[k]["delta_95_pct_points"] = paired_interval(units)
    return result


def study(root, balanced=False):
    folder = root / ("balanced" if balanced else "weights")
    selection = read(folder / "selection.json")
    chosen, _ = extended_choice(root) if balanced else selected_blob(folder)
    if balanced and sha((root / "balanced.json").read_bytes()) != BALANCED:
        raise ValueError("Different extension data")
    if sha((root / "study.json").read_bytes()) != DATA:
        raise ValueError("Different training or development data")
    dev = read(root / "study.json")["dev"]
    targets = [r["target"] for r in dev]
    options = [candidate(r["input"]) for r in dev]
    for row in selection["checkpoints"]:
        p = read(folder / (row["name"] + "-development.json"))
        if sweep(options, targets, p) != row["sweep"]:
            raise ValueError("Inconsistent development sweep")
    return chosen


def diagnostic(root, earlier, chosen):
    logs = read(root / "diagnostics.json")
    if logs["winner"] != chosen:
        raise ValueError("Different diagnostic model")
    result = {}
    for key, source in (
        ("prior", "prior-truth"),
        ("native", "answers"),
        ("challenge", "challenge-truth"),
    ):
        report = logs["sets"][key]
        if sha((earlier / (key + ".json")).read_bytes()) != report["sha256"]:
            raise ValueError("Diagnostic input mismatch")
        rows = read(earlier / (key + ".json"))
        labels = read(earlier / (source + ".json"))
        if key == "native":
            rows = [x["screen"] for x in rows]
        predictions = replay(rows, report["predictions"], chosen["threshold"])
        parts = defaultdict(list)
        for guess, ref in zip(predictions, labels, strict=True):
            name = ref["group"] if key == "prior" else ref["kind"]
            parts[name].append((guess, ref["target"]))
            parts["all"].append((guess, ref["target"]))
            if key == "prior":
                parts[name.split("-")[0]].append((guess, ref["target"]))
        result[key] = {
            name: performance([a for a, _ in v], [b for _, b in v])
            for name, v in sorted(parts.items())
        }
    return result


def report(root, balanced=False):
    chosen = study(root, balanced)
    output = root / "balanced" if balanced else root
    proof = read(root / "verified.json")
    if proof["registration"] != sha((root / "registration.json").read_bytes()):
        raise ValueError("Different registration")
    with zipfile.ZipFile(root / "registered-source.zip") as sources:
        for meta in ("registration.json", "balance-registration.json"):
            for name, digest in read(root / meta)["sha256"].items():
                content = (
                    sources.read(name)
                    if name.startswith("consent/")
                    else (root.parent.parent / name).read_bytes()
                )
                if sha(content) != digest:
                    raise ValueError(f"Registered file changed {name}")
    for name in ("blind.json", "answers.json", "images.json", "planned.json"):
        if sha((root / name).read_bytes()) != proof["hashes"][name]:
            raise ValueError("Input changed")
    if len(set(read(root / "images.json"))) != 80:
        raise ValueError("Missing render")
    inputs = read(root / "blind.json")
    if [dict(obs, rows=[r[:4] for r in obs["rows"]]) for obs in inputs] != read(
        root / "planned.json"
    ):
        raise ValueError("Different Android controls")
    outcomes = read(output / "outcomes.json")
    if (
        outcomes["winner"] != chosen
        or outcomes["replay"] != chosen["dev"]
        or outcomes["sha256"] != proof["hashes"]["blind.json"]
    ):
        raise ValueError("Wrong model, replay or split")
    answers = read(root / "answers.json")
    compared = summarize(
        answers,
        {
            "previous": replay(inputs, outcomes["previous"], 0.5),
            "current": replay(inputs, outcomes["current"], chosen["threshold"]),
        },
    )
    passed = (
        compared["hold"]["current"]["correct"] == 80
        and min(compared[k]["current"]["correct"] for k in ("act", "other")) >= 78
        and all(
            compared[k]["current"]["bad_proposals"] == 0
            for k in ("prefix", "suffix", "missing")
        )
    )
    return {
        "chosen": chosen,
        "target_met": passed,
        "study": compared,
        "diagnostics": diagnostic(output, root.parent / "confirm_runpod", chosen),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root", type=Path, nargs="?", default=Path("runs/consent_runpod")
    )
    parser.add_argument("--balanced", action="store_true")
    args = parser.parse_args()
    print(json.dumps(report(args.root, args.balanced), indent=2))
