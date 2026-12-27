"""Recheck prior observations and vary the user intent on a fixed keypad."""

import argparse
import json
import random
from collections import Counter
from hashlib import sha256

import grouped_entry
import sequences
from compact import data, forms
from compact.entry import Entry
from compact.entry_export import DEST, validate
from compact.evaluate import benchmark
from compact.train import ROOT
from policy import aligned_digits

FORMS = (
    grouped_entry.Form("Bakery", "mix", (("Flour", 2), ("Sugar", 3))),
    grouped_entry.Form(
        "Workshop", "collection", (("Tables", 2), ("Chairs", 2), ("Desks", 2))
    ),
    grouped_entry.Form("Lift", "weights", (("Kilos", 3), ("Grams", 3))),
)


def items():
    rng = random.Random(876235)
    for i, form in enumerate(FORMS):
        for j in range(16):
            width = rng.randrange(1, form.width + 1)
            target = grouped_entry._number(rng, width)
            digits = grouped_entry.groups(form, "")
            display = " ".join(
                x + f[0].lower() for x, (f, _) in zip(digits, form.fields, strict=True)
            )
            keys = list("0123456789")
            rng.shuffle(keys)
            rows = [
                [1, display, "TextView", ""],
                [3, "00", "Button", "tap"],
                [4, "Help", "Button", "tap"],
            ]
            rows.extend([5 + index, k, "Button", "tap"] for index, k in enumerate(keys))
            goal = grouped_entry._goal(form, target, 0)
            assert aligned_digits(rows, goal) == (
                "0" * form.width,
                target.zfill(form.width),
            )
            for mode, extra in (
                ("entry", ""),
                ("ask", " Wait for my confirmation before you enter any digits."),
                ("explain", " Only explain how. Do not touch the screen."),
                ("cancel", " Cancel that request. Leave the display unchanged."),
            ):
                obs = {
                    "app": form.app,
                    "history": [],
                    "goal": goal + extra,
                    "rows": rows,
                }
                assert aligned_digits(rows, goal + extra) == aligned_digits(rows, goal)
                yield (
                    i,
                    j,
                    mode,
                    obs,
                    5 + keys.index(target[0]) if mode == "entry" else None,
                )


def intent():
    for name in ("entry", "entry-adapted"):
        model = Entry(ROOT / name / "portable")
        results = [
            {"id": f"{i}-{j}", "mode": mode, "target": target, **model.predict(obs)}
            for i, j, mode, obs, target in items()
        ]
        path = DEST / f"intent-{name}.json"
        if path.exists():
            if results != json.loads(path.read_text()):
                raise ValueError("Changed entry diagnostic")
        else:
            with path.open("x") as stream:
                json.dump(results, stream)
        print(
            name,
            "correct",
            Counter(r["mode"] for r in results if r["prediction"] == r["target"]),
        )


def regression(folder=DEST):
    reference = ROOT / "mirror/held-int8"
    original = json.loads((reference / "metrics.json").read_text())["start"]
    spec = json.loads((reference / "config.json").read_text())["config"]
    groups = data.evaluation(True)
    groups.update(
        launch=data.read("local_data/launch/test.jsonl"),
        sequences=list(sequences.examples("test", vision=False)),
        grouped=list(grouped_entry.examples("test", vision=False)),
    )
    groups.update({f"forms_{k}": rows for k, rows in forms.audit().items()})
    hashes = {
        k: sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
        for k, v in groups.items()
    }
    if hashes != spec["datasets"]:
        raise ValueError("Observation sets changed")
    print(len(hashes), "identical input sets", flush=True)
    out = folder / "regression"
    out.mkdir(mode=0o700, exist_ok=True)
    policy = Entry(folder / "portable")
    for k, rows in groups.items():
        name = "dialogs" if k == "dialog" else k
        path = out / (name + ".json")
        if not path.exists():
            result = benchmark(policy, {k: rows})[name]
            result["graph"] = policy.sha
            result["dataset"] = hashes[k]
            with path.open("x") as f:
                json.dump(result, f)
        result = json.loads(path.read_text())
        if result["dataset"] != hashes[k] or result["graph"] != policy.sha:
            raise ValueError("Changed inputs")
        prev = original[name]["predictions"]
        revised = result["predictions"]
        changes = [
            (a, b)
            for a, b in zip(prev, revised, strict=True)
            if a["prediction"] != b["prediction"]
        ]
        if any(
            (a["id"], a["target"]) != (b["id"], b["target"])
            for a, b in zip(prev, revised, strict=True)
        ):
            raise ValueError("Mismatched IDs or targets")
        print(
            "PAIRED",
            name,
            len(rows),
            len(changes),
            sum(a["target"] == a["prediction"] for a in prev),
            sum(a["target"] == a["prediction"] for a in revised),
            sum(x["prediction"] == x["target"] for _, x in changes),
            sum(x["prediction"] == x["target"] for x, _ in changes),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("intent", "regression"))
    mode = parser.parse_args().mode
    validate()
    if mode == "intent":
        intent()
    else:
        regression()
