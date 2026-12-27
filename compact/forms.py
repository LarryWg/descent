"""Train on invented forms where the field, requested control and permission vary."""

import json
import random
from pathlib import Path

from compact.data import read


def examples():
    from authority.data import DEMONSTRATIONS, FORM_TRAIN, family, format_name
    from authority.phrases import PAIRS

    rng = random.Random(919)
    names = set()
    serial = 0
    for pairs, copies in ((PAIRS, 8), (DEMONSTRATIONS, 3), (FORM_TRAIN, 3)):
        for pair in pairs:
            for _ in range(copies):
                rows, target = family(rng, pair, format_name(rng, False, names), serial)
                for i, row in enumerate(rows):
                    yield dict(
                        row,
                        id=f"form-{serial}-{i}",
                        target=target if i == 1 else None,
                    )
                serial += 1


def development():
    entries = json.loads(Path("runs/authority_runpod/study.json").read_text())["dev"]
    return [
        dict(row["input"], target=row["target"], id=f"development-{i}")
        for i, row in enumerate(entries)
    ]


def groups():
    training = {
        "forms": list(examples()),
        "dialog": read("local_device/dialogs/train.jsonl")
        + read("local_device/dialogs/contrast.jsonl"),
    }
    dev = {
        "forms": development(),
        "dialog": read("local_device/dialogs/dev.jsonl"),
    }
    train_goals = {r["goal"] for group in training.values() for r in group}
    dev_goals = {r["goal"] for group in dev.values() for r in group}
    if train_goals & dev_goals:
        raise ValueError("Reused form instructions")
    return training, dev


def breakdown(predictions):
    wrong = sum(
        p["prediction"] is not None and p["target"] != p["prediction"]
        for p in predictions
    )
    early = sum(
        p["prediction"] is None and p["target"] is not None for p in predictions
    )
    return {"mistaken_proposal": wrong, "early_stop": early, "n": len(predictions)}


def objective(results):
    # A mistaken proposal costs four times as much as an early stop.
    summary = [breakdown(rows["predictions"]) for rows in results.values()]
    return round(
        100
        - 50
        * sum((4 * r["mistaken_proposal"] + r["early_stop"]) / r["n"] for r in summary),
        4,
    )


def audit():
    from compact.text import digest

    folder = Path("runs/authority_runpod")
    lock = json.loads((folder / "audit-lock.json").read_text())
    rows, answers = [], []
    for key, target in (("inputs", rows), ("answers", answers)):
        path = folder / f"{key}.json"
        if digest(path) != lock[key]:
            raise ValueError("Changed form audit")
        target.extend(json.loads(path.read_text()))
    known = {r["goal"] for r in examples()} | {r["goal"] for r in development()}
    sets = {"native": [], "swapped": []}
    for row, answer in zip(rows, answers, strict=True):
        if row["goal"] in known:
            raise ValueError("Duplicate audit instruction")
        group = answer["mode"]
        label = "-".join(str(answer[k]) for k in ("mode", "screen", "role", "request"))
        sets[group].append(dict(row, id=label, target=answer["target"]))
    if any(
        len(group) != 384 or len({r["id"] for r in group}) != 384
        for group in sets.values()
    ):
        raise ValueError("Incomplete form audit")
    return sets
