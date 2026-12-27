"""A goal-only classifier can suppress a proposal. It cannot supply a new action."""

import argparse
import json
import math
import re
import sys
from pathlib import Path

from compact.entry import Entry


def features(goal, order):
    tokens = ["^", *re.findall(r"[^\W\d_]+|[.!?]", goal.lower().replace("’", "'")), "$"]
    return sorted(
        {
            " ".join(tokens[i : i + n])
            for n in range(1, order + 1)
            for i in range(len(tokens) + 1 - n)
        }
    )


def probability(goal, model):
    weights = model["weights"]
    terms = features(goal, model["order"])
    logit = model["bias"] + sum(weights.get(t, 0.0) for t in terms)
    return 1 / (1 + math.exp(min(40.0, max(-40.0, -logit))))


def withhold(goal, proposal, model):
    p = probability(goal, model)
    if p < model["threshold"] or proposal["prediction"] is None:
        return proposal
    return {"prediction": None, "confidence": p, "p_stop": p, "withheld": True}


class Hold(Entry):
    def __init__(self, folder):
        super().__init__(folder)
        self.classifier = json.loads((Path(folder) / "hold.json").read_text())

    def predict(self, record):
        return withhold(record["goal"], super().predict(record), self.classifier)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    policy = Hold(parser.parse_args().folder)
    for line in sys.stdin:
        print(json.dumps(policy.predict(json.loads(line))), flush=True)
