"""Score restricted app launches and grouped entry with the frozen INT8 model."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from compact.runtime import Runtime
from compact.state import observe, words
from policy import aligned_digits


def single_keys(record):
    """Omit redundant shortcuts only on an unambiguous fixed-width keypad."""
    if "actions" in record:
        return record
    rows = record["rows"]
    digits = Counter(
        label
        for _, label, _, flags, *_ in rows
        if "tap" in flags.split() and "disabled" not in flags.split()
    )
    if not all(digits[k] == 1 for k in "0123456789"):
        return record
    shortcuts = {
        row[0]
        for row in rows
        if "tap" in row[3].split()
        and "disabled" not in row[3].split()
        and row[1].isascii()
        and row[1].isdigit()
        and len(row[1]) > 1
        and row[2].casefold() == "button"
    }
    if not shortcuts or not aligned_digits(rows, record["goal"]):
        return record
    return {**record, "rows": [row for row in rows if row[0] not in shortcuts]}


def implicit_launcher(record):
    if "actions" in record or record["app"] != "Pip launcher" or not record["rows"]:
        return False
    goal = " " + " ".join(words(record["goal"])) + " "
    names = set()
    for _, label, kind, flags, *_ in record["rows"]:
        name = " ".join(words(label))
        if kind != "App" or flags != "tap" or not name or name in names:
            return False
        if " " + name + " " in goal:
            return False
        names.add(name)
    return True


def rank_apps(obs, vectors, result):
    if result["prediction"] is None:
        return result
    count = len(obs.ids)
    similarities = vectors[1:count] @ vectors[count]
    if len(similarities) != count - 1 or not np.isfinite(similarities).all():
        raise ValueError("Invalid launcher scores")
    best = float(similarities.max())
    if best <= 0 or np.isclose(similarities, best).sum() > 1:
        return {"prediction": None, "confidence": 1.0, "p_stop": 1.0}
    index = int(similarities.argmax())
    weights = np.exp(similarities - best)
    # Preserve Stop mass and distribute the remaining mass over the apps.
    return {
        "prediction": obs.ids[index + 1],
        "confidence": float((1 - result["p_stop"]) / weights.sum()),
        "p_stop": result["p_stop"],
        "cosine": best,
    }


class Entry(Runtime):
    def predict(self, record):
        if not implicit_launcher(record):
            return super().predict(single_keys(record))
        obs = observe(record)
        scores, vectors = self.net.run(None, self.inputs(obs))
        return rank_apps(obs, vectors, self.choose(obs, scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    policy = Entry(parser.parse_args().folder)
    for line in sys.stdin:
        print(json.dumps(policy.predict(json.loads(line))), flush=True)
