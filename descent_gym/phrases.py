"""Does matching shorter parts of a goal improve general tap ranking? Offline only."""

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

from compact import data
from compact.entry import implicit_launcher, single_keys
from compact.runtime import Runtime
from compact.state import observe

from .joint import Joint, keypad, restricted
from .regression import LAYOUTS
from .runtime import digest

BASE = ("unchanged", 0)
METHODS = (BASE,) + tuple(
    (kind, weight)
    for kind in ("whole", "phrase", "difference")
    for weight in (2, 5, 10)
)


def fragments(goal):
    parts = re.findall(r'["“]([^"”]+)["”]', goal)
    parts.extend(re.split(r"[,.?!]|\b(?:and|then)\b", goal, flags=re.IGNORECASE))
    terms = goal.split()
    for size, step in ((3, 2), (5, 3)):
        parts.extend(
            " ".join(terms[i : i + size]) for i in range(0, len(terms) - size + 1, step)
        )
    return list(
        dict.fromkeys(t.strip() for t in parts if t.strip() and t.strip() != goal)
    )[:48]


def predict(model, record, methods):
    """Read only the controls and goal. Keep all stops and dedicated routes."""
    if (
        restricted(record)
        or implicit_launcher(record)
        or keypad(record["rows"])
        or "actions" in record
    ):
        uid = model.predict(record, global_veto=False)["prediction"]
        return dict.fromkeys(methods, uid)
    obs = observe(single_keys(record))
    goal = record["goal"]
    ids = model.tokenizer.encode(goal).ids
    if not 2 < len(ids) <= 96:
        return dict.fromkeys(methods)
    scores, vectors, _, _ = model.net.run(None, model.inputs(obs, ids, None))
    base = Runtime.choose(obs, scores)["prediction"]
    result = dict.fromkeys(methods, base)
    if base is None or len(obs.ids) < 3 or len(methods) == 1:
        return result
    n = len(obs.ids)
    candidates = vectors[1:n]
    whole = candidates @ vectors[n]
    local = whole
    spans = fragments(goal)
    if spans and any(name in ("phrase", "difference") for name, _ in methods):
        # Encode phrases independently. Don't alter the original screen or its scores.
        query = observe(
            {
                "goal": goal,
                "app": "",
                "rows": [
                    [i + 1, phrase, "Button", "tap"] for i, phrase in enumerate(spans)
                ],
            }
        )
        parts = model.net.run(["vectors"], model.inputs(query, ids, None))[0]
        local = (candidates @ parts[1 : len(query.ids)].T).max(axis=1)
    bonus = {"whole": whole, "phrase": local, "difference": local - whole}
    for name, weight in methods:
        if weight:
            adjusted = scores[1:n] + weight * bonus[name]
            result[name, weight] = obs.ids[1 + int(adjusted.argmax())]
    return result


def score(model, records, methods, previous=None):
    totals = {k: Counter() for k in methods}
    if previous is not None and len(records) != len(previous):
        raise ValueError("Missing previous reference")
    for i, row in enumerate(records):
        choices = predict(
            model, {k: row[k] for k in ("app", "rows", "goal", "history")}, methods
        )
        baseline = choices[BASE]
        target = row["target"]
        reference = baseline
        if previous is not None:
            old = previous[i]
            if (old["id"], old["target"]) != (row["id"], target):
                raise ValueError("Previous test data differs")
            reference = old["prediction"]
        for key, pred in choices.items():
            c = totals[key]
            c["total"] += 1
            c["matched"] += pred == target
            c["gains"] += pred == target and baseline != target
            c["losses"] += pred != target and baseline == target
            c["gains_vs_v1"] += pred == target and reference != target
            c["losses_vs_v1"] += pred != target and reference == target
            c["changed"] += pred != baseline
            c["stops"] += pred is None
    return [{"method": k, "results": dict(v)} for k, v in totals.items()]


def evaluate(model, output):
    dev = data.public("dev", False)
    ranking = score(model, dev, METHODS)
    winner = max(ranking, key=lambda r: r["results"]["matched"])["method"]
    result = {
        "graph": model.sha,
        "source": digest(Path(__file__)),
        "dev": ranking,
        "selected": winner,
    }
    print(
        "Development",
        [(r["method"], r["results"]["matched"]) for r in ranking],
        flush=True,
    )
    path = output / "selection.json"
    output.mkdir(mode=0o700)
    path.write_text(json.dumps(result, indent=2))
    test = data.public("blind20", False)
    ref = json.loads((LAYOUTS / "regression/blind.json").read_text())
    if sha256(json.dumps(test, sort_keys=True).encode()).hexdigest() != ref["dataset"]:
        raise ValueError("Mismatched test")
    rows = score(model, test, tuple(dict.fromkeys([BASE, winner])), ref["predictions"])
    print(rows)
    (output / "test.json").write_text(
        json.dumps({"selection": digest(path), "test": rows}, indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    evaluate(Joint(args.model), args.out)
