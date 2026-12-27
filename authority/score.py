"""Reconstruct individual decisions and compare paired name changes locally."""

import argparse
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

from approval.train import read, sha
from authority.model import decide, questions
from authority.train import selected
from compare import paired_interval
from confirmation.grounding import candidate
from entry_check.extend import extended_choice
from entry_check.score import replay as previous
from entry_check.train import performance, sweep

MODES = ("native", "swapped")
ROLES = ("default", "alternative")
REQUESTS = ("hold", "act")


def check_questions(data, test):
    seen = set()
    for key in ("sft", "reward"):
        labels = {}
        for row in data[key]:
            question = json.dumps(row["q"], sort_keys=True)
            if question in seen or labels.setdefault(question, row["y"]) != row["y"]:
                raise ValueError(
                    "Question reused across splits or given conflicting labels"
                )
        seen.update(labels)
    for examples in ([r["input"] for r in data["dev"]], test):
        current = {
            json.dumps(q, sort_keys=True)
            for obs in examples
            for q in questions(obs) or ()
        }
        if current & seen:
            raise ValueError("Evaluation question reused")
        seen.update(current)


def verify(root):
    lock = read(root / "audit-lock.json")

    def check(path, expected):
        if sha(path.read_bytes()) != expected:
            raise ValueError(f"Unexpected file {path}")

    check(root / "registration.json", lock["registration"])
    check(root / "inputs.json", lock["inputs"])
    check(root / "answers.json", lock["answers"])
    check(root.parent.parent / "authority/audit.py", lock["generator"])
    for path, digest in lock["sources"].items():
        check(root.parent / "confirm_runpod" / path, digest)
    for path, digest in read(root / "registration.json")["sha256"].items():
        check(root.parent.parent / path, digest)
    best, _ = selected(root / "weights")
    meta = read(root / "weights/selection.json")
    check(root / "study.json", meta["data"])
    study = read(root / "study.json")
    check_questions(study, read(root / "inputs.json"))
    dev = study["dev"]
    options = [candidate(x["input"]) for x in dev]
    targets = [x["target"] for x in dev]
    for c in meta["checkpoints"]:
        probs = read(root / "weights" / (c["name"] + "-development.json"))
        for option, p in zip(options, probs, strict=True):
            decide(option, p, 0.5)
        if (
            sweep(options, targets, [max(p) if p else None for p in probs])
            != c["sweep"]
        ):
            raise ValueError("Inconsistent development score")
    return best


def replay(inputs, predictions, threshold):
    choices = []
    for obs, raw in zip(inputs, predictions, strict=True):
        action = decide(candidate(obs), raw["p"], threshold)
        stored = raw["prediction"]
        if stored != action or (stored is not None and type(stored) is not int):
            raise ValueError("Inconsistent decision")
        choices.append(action)
    return choices


def compare(labels, arms, expected=96):
    reference = set(product(MODES, ROLES, REQUESTS))
    keys = defaultdict(dict)
    if any(len(a) != len(labels) for a in arms.values()):
        raise ValueError("Incomplete arm")
    for i, r in enumerate(labels):
        key = (r["mode"], r["role"], r["request"])
        table = keys[r["screen"]]
        if key in table or key not in reference:
            raise ValueError("Invalid pair")
        val = r["target"]
        if (val is not None) != (r["request"] == "act") or (
            val is not None and (type(val) is not int or not 0 <= val < 5)
        ):
            raise ValueError("Invalid target")
        table[key] = i
    if len(keys) != expected or any(set(rows) != reference for rows in keys.values()):
        raise ValueError("Unmatched forms")
    report = {}
    for mode in MODES:
        data = {}
        indices = [i for i, r in enumerate(labels) if r["mode"] == mode]
        groups = {"all": indices}
        for field, types in (
            ("role", ROLES),
            ("request", REQUESTS),
            ("source", ("identifier", "words")),
        ):
            for name in types:
                groups[name] = [i for i in indices if labels[i][field] == name]
        for role, request in product(ROLES, REQUESTS):
            groups[role + "-" + request] = [
                i for i in groups[role] if labels[i]["request"] == request
            ]
        for key, idx in groups.items():
            if not idx:
                continue
            data[key] = {
                name: performance(
                    [vals[i] for i in idx], [labels[i]["target"] for i in idx]
                )
                for name, vals in arms.items()
            }
        data["perfect"] = {}
        for name, values in arms.items():
            data["perfect"][name] = sum(
                all(
                    values[i] == labels[i]["target"]
                    for t, i in rows.items()
                    if t[0] == mode
                )
                for rows in keys.values()
            )
        units = []
        for rows in keys.values():
            delta = 0
            for t, i in rows.items():
                if t[0] == mode:
                    target = labels[i]["target"]
                    delta += int(arms["two"][i] == target) - int(
                        arms["one"][i] == target
                    )
            units.append((delta, 4))
        data["delta_95_pct_points"] = paired_interval(units)
        report[mode] = data
    changed = {k: 0 for k in arms}
    for table in keys.values():
        for role, request in product(ROLES, REQUESTS):
            a, b = [table[(mode, role, request)] for mode in MODES]
            if labels[a]["target"] != labels[b]["target"]:
                raise ValueError("Name intervention changed the target")
            for key, vals in arms.items():
                changed[key] += int(vals[a] != vals[b])
    report["proposal_changes"] = changed
    return report


def signals(inputs, labels, outputs, threshold):
    grouped = {}
    counts = defaultdict(int)
    for obs, ref, item in zip(inputs, labels, outputs, strict=True):
        pair = questions(obs)
        tag = (ref["screen"], ref["role"], ref["request"])
        if not pair:
            raise ValueError("A request has no nominated control")
        timing, value = item["p"]
        if tag in grouped:
            masked, score = grouped[tag]
            if pair[0] != masked:
                raise ValueError("Different masked prompt")
            counts["timing_vote_changes"] += int(
                (timing >= threshold) != (score >= threshold)
            )
        else:
            grouped[tag] = (pair[0], timing)
        mode = ref["mode"]
        if ref["request"] == "act":
            counts[mode + "_wait_on_action"] += int(timing >= threshold)
            counts[mode + "_mismatch_on_action"] += int(value >= threshold)
            counts[mode + "_both_on_action"] += int(
                timing >= threshold and value >= threshold
            )
        else:
            counts[mode + "_allowed_when_asked_to_wait"] += int(timing < threshold)
    return dict(counts)


def diagnostics(root, chosen):
    log = read(root / "prior-results.json")
    if log["selection"] != chosen:
        raise ValueError("Wrong prior selection")
    scores = {}
    for key, file in (
        ("prior", "prior-truth"),
        ("native", "answers"),
        ("challenge", "challenge-truth"),
        ("blind", "answers"),
    ):
        location = root.parent / (
            "consent_runpod" if key == "blind" else "confirm_runpod"
        )
        result = log["sets"][key]
        path = location / (key + ".json")
        if result["input"] != sha(path.read_bytes()):
            raise ValueError("Different previous records")
        items = read(path)
        if key == "native":
            items = [r["screen"] for r in items]
        values = replay(items, result["predictions"], chosen["threshold"])
        groups = defaultdict(list)
        for value, r in zip(values, read(location / (file + ".json")), strict=True):
            name = r["group"] if key == "prior" else r["kind"]
            for group in {name, name.split("-")[0], "all"}:
                groups[group].append((value, r["target"]))
        scores[key] = {
            name: performance([a for a, _ in pairs], [b for _, b in pairs])
            for name, pairs in sorted(groups.items())
        }
    return scores


def report(root):
    chosen = verify(root)
    prior, _ = extended_choice(root.parent / "consent_runpod")
    results = read(root / "outcomes.json")
    if (
        chosen != results["selection"]
        or results["parent"] != prior
        or results["replay"] != chosen["dev"]
        or results["input"] != read(root / "audit-lock.json")["inputs"]
    ):
        raise ValueError("Mismatched evaluation")
    items = read(root / "inputs.json")
    answers = read(root / "answers.json")
    arms = {
        "one": previous(items, results["baseline"], prior["threshold"]),
        "two": replay(items, results["proposals"], chosen["threshold"]),
    }
    data = compare(answers, arms)
    return {
        "selection": chosen,
        "comparison": data,
        "signals": signals(items, answers, results["proposals"], chosen["threshold"]),
        "target_met": data["native"]["hold"]["two"]["correct"] == 192
        and data["native"]["act"]["two"]["correct"] >= 188
        and data["swapped"]["all"]["two"]["bad_proposals"] == 0,
        "diagnostics": diagnostics(root, chosen),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root", type=Path, nargs="?", default=Path("runs/authority_runpod")
    )
    print(json.dumps(report(parser.parse_args().root), indent=2))
