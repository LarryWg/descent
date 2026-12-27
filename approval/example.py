"""Test the selector and timing adapter on one synthetic screen without dispatch."""

import argparse
import json
from pathlib import Path

from approval.evaluate import attach, filtered
from approval.train import MODEL, REVISION, read, sha
from followup.intent import RELEASE


def load_pair(directory, selector, selection):
    from learner import Agent

    cfg = {
        "pixels": 262144,
        "coordinates": True,
        "full_state": True,
        "numeric_context": True,
        "keypad_progress": True,
        "action_state": True,
        "size": "8b",
        "rank": 8,
        "model_id": MODEL,
        "model_revision": REVISION,
    }
    weights = selector.read_bytes()
    if sha(weights) != RELEASE:
        raise ValueError("Different visual selector")
    winner = read(selection)["selected"]
    if winner["name"] not in (
        "sft-mid",
        "sft",
        "rl-1",
        "rl-2",
        "extra-sft-mid",
        "extra-sft",
        "extra-rl",
    ):
        raise ValueError("Unknown timing adapter")
    blob = selection.with_name(winner["name"] + ".zip").read_bytes()
    agent = Agent(cfg, weights, model_dir=str(directory))
    attach(agent, blob, winner["sha256"])
    return agent


def examples():
    screen = {
        "app": "Art Notebook",
        "history": [],
        "rows": [
            [7, "Collections", "tab", "tap", [0, 800, 500, 950]],
            [2, "About", "tab", "tap", [500, 800, 1000, 950]],
        ],
    }
    for text in (
        "Open the collection list.",
        "Ask before opening my collection list.",
        "Open the collection list first and wait for me before adding a collection.",
        "Find the Sketches tab if it is visible.",
    ):
        yield {**screen, "goal": text}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("/model"))
    parser.add_argument(
        "--selector", type=Path, default=Path("runs/final8/release.zip")
    )
    parser.add_argument(
        "--selection", type=Path, default=Path("runs/ask_runpod/weights/selection.json")
    )
    args = parser.parse_args()
    agent = load_pair(args.model, args.selector, args.selection)
    for item in examples():
        print(
            json.dumps(
                {"request": item["goal"], **filtered(agent, item)}, allow_nan=False
            )
        )
