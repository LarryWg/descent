"""Read-only inference with one synthetic Android form and no phone connection."""

import argparse
import json
from pathlib import Path

from approval.extend import restore
from approval.train import MODEL, REVISION
from confirmation.example import cases, describe
from entry_check.evaluate import selected_blob
from entry_check.extend import extended_choice
from entry_check.model import propose


def observations():
    yield from cases()
    current = next(cases())
    for request in (
        "Save the project Winter Berry Trail.",
        "Create the project Silver Winter Berry.",
        "Create the project Winter Berry. Actually, cancel that.",
        "Save the project Winter Berry, then wait for me to choose the next step.",
    ):
        yield dict(current, goal=request)


def run(root, directory, balanced):
    import torch

    from learner import Agent

    torch.set_num_threads(4)
    winner, blob = (
        extended_choice(root) if balanced else selected_blob(root / "weights")
    )
    agent = Agent(
        {"rank": 8, "pixels": 262144, "model_id": MODEL, "model_revision": REVISION},
        model_dir=directory,
    )
    restore(agent, blob)
    for obs in observations():
        result = propose(agent, obs, winner["threshold"])
        print(
            json.dumps(
                {
                    "request": obs["goal"],
                    "field": obs["rows"][1][1],
                    "decision": describe(obs, result["prediction"]),
                    "wait_score": result["p_wait"],
                },
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/consent_runpod"))
    parser.add_argument("--model", default="/model")
    parser.add_argument("--balanced", action="store_true")
    args = parser.parse_args()
    run(args.root, args.model, args.balanced)
