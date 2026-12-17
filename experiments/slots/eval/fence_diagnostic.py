"""Paired syntax-only sensitivity: strip exactly one whole outer Markdown JSON fence."""
import argparse
import json
import re
from pathlib import Path

from compare import paired
from evaluate import HOLDOUT, parse, score, user

FENCE = re.compile(r"\A```(?:json)?\r?\n([^\r\n]+)\r?\n```\Z")
CASES = {x["case"]: x for x in json.loads(HOLDOUT.read_bytes())}

def diagnose(data):
    active = {}
    for row in data["rows"]:
        case = CASES[row["case"]]
        state = next(s for s in case["states"] if s["state"] == row["state"])
        ids = {x["id"] for x in user(case, state)["snapshot"]["capabilities"]}
        if row["choice"] is None:
            wrapped = FENCE.fullmatch(row["raw"].strip())
            if wrapped:
                row["choice"] = parse(wrapped[1], ids)
        row["correct"] = row["choice"] == row["expected"]
        row["progressed"] = active.get(row["case"], True) and row["correct"]
        active[row["case"]] = row["progressed"]
    data["metrics"] = score(data["rows"])
    return data

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("tuned", type=Path)
    args = p.parse_args()
    b, t = [diagnose(json.loads(x.read_text())) for x in (args.base, args.tuned)]
    print(json.dumps({"diagnostic": "single exact whole Markdown JSON fence removal only",
                      "base": b["metrics"], "tuned": t["metrics"], "paired": paired(b, t)}, indent=2))
