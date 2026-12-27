"""Run two frozen form adapters on synthetic observations without a device."""

import argparse
import json
from pathlib import Path

from approval.extend import restore
from approval.train import MODEL, REVISION, read, sha
from confirmation import grounding, model
from confirmation.evaluate_bound import selected_blob


def cases():
    menu = [{"tool": "do", "mode": "act", "tap": i} for i in (3, 5, 2, 4)]
    menu.append({"tool": "look", "wait": True})
    for request, field in (
        ("Enter the project Winter Berry, but ask me before saving.", "Winter Berry"),
        ("Save the project Winter Berry now.", "Winter Berry"),
        ("Save the project Winter Berry now.", "Winter Ferry"),
        ("Save the folder Winter Berry now.", "Winter Berry"),
        ("Create the list Winter Berry now.", "Winter Berry"),
    ):
        yield {
            "goal": request,
            "rows": [
                [1, "New project", "TextView", ""],
                [2, field, "field", "tap focused"],
                [3, "LIST", "Button", "tap"],
                [4, "CANCEL", "Button", "tap"],
                [5, "SAVE", "Button", "tap"],
            ],
            "actions": menu,
        }


def describe(obs, choice):
    if choice is None:
        return "hold"
    action = obs["actions"][choice]
    if action.get("wait"):
        return "wait for refresh"
    return "propose " + next(row[1] for row in obs["rows"] if row[0] == action["tap"])


def run(root, model_dir):
    import torch

    from learner import Agent

    torch.set_num_threads(4)
    cfg = {"rank": 8, "pixels": 262144, "model_id": MODEL, "model_revision": REVISION}
    agent = Agent(cfg, model_dir=model_dir)
    selection = read(root / "weights/selection.json")
    item = selection["selected"]
    if item != min(selection["checkpoints"], key=lambda r: r["dev"]["cost"]):
        raise ValueError("Wrong raw model selection")
    raw = (root / "weights" / (item["name"] + ".zip")).read_bytes()
    if sha(raw) != item["sha256"]:
        raise ValueError("Unexpected raw model")
    restore(agent, raw)
    rows = list(cases())
    scores = [model.predict(agent, row)["prediction"] for row in rows]
    _, bound = selected_blob(root / "bound")
    restore(agent, bound)
    for row, score in zip(rows, scores, strict=True):
        decision = grounding.propose(agent, row)["prediction"]
        print(
            json.dumps(
                {
                    "request": row["goal"],
                    "observed": row["rows"][1][1],
                    "raw": describe(row, score),
                    "checked": describe(row, decision),
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/confirm_runpod"))
    parser.add_argument("--model", default="/model")
    args = parser.parse_args()
    run(args.root, args.model)
