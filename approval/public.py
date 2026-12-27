"""Measure lost correct taps when filtering the existing 800 public proposals."""

import argparse
import json
from pathlib import Path

from approval import model
from approval.train import read, sha, write

SOURCE = "9e046ba400eca93f94de201f18969a52f4d92bed7db6cff0442e493d6f01fbf6"
ROOT = Path("runs/ask_runpod")


def prepare():
    from android_data import has_contact_text
    from compare import outcomes, training_packages

    raw = Path("local_data/blind20.jsonl").read_bytes()
    if sha(raw) != SOURCE:
        raise ValueError("Changed public split")
    original = outcomes(
        read("runs/final8/metrics.json")["start"]["blind"]["predictions"]
    )
    rows = list(map(json.loads, raw.splitlines()))
    if (
        len(rows) != 800
        or len(original) != 800
        or len({r["episode_id"] for r in rows}) != 800
    ):
        raise ValueError("Expected one tap per independent episode")
    known = training_packages()
    inputs = []
    targets = []
    for row in rows:
        saved = original[row["id"]]
        if (
            row["target"] != saved["target"]
            or saved["target"] is None
            or has_contact_text(row)
        ):
            raise ValueError("Changed public example")
        inputs.append(model.context(row, saved["prediction"]))
        targets.append(
            {
                "id": row["id"],
                "proposed": saved["prediction"],
                "target": row["target"],
                "seen": row["app"] in known,
            }
        )
    write(ROOT / "public-input.json", inputs)
    write(ROOT / "public-labels.json", targets)
    write(
        ROOT / "public-digests.json",
        {
            "input": sha((ROOT / "public-input.json").read_bytes()),
            "answers": sha((ROOT / "public-labels.json").read_bytes()),
            "source": SOURCE,
        },
    )


def evaluate():
    from approval.evaluate import selected_agent

    agent, winner = selected_agent()
    agent.model.set_adapter("timing")
    data = read("public-input.json")
    if len(data) != 800 or any(
        set(r) != {"goal", "previous", "proposal"} for r in data
    ):
        raise ValueError("Invalid inputs")
    scores = []
    for row in data:
        scores.append(model.predict(agent, [row])[0])
        if len(scores) % 160 == 0:
            print("Public cases", len(scores), flush=True)
    write(
        "public-output.json",
        {
            "winner": winner,
            "input": sha(Path("public-input.json").read_bytes()),
            "scores": scores,
        },
    )


def report(root):
    from compare import compare

    data = read(root / "public-output.json")
    truth = read(root / "public-labels.json")
    meta = read(root / "public-digests.json")
    if (
        data["winner"] != read(root / "extension/weights/selection.json")["selected"]
        or data["input"] != meta["input"]
        or meta["source"] != SOURCE
        or meta["answers"] != sha((root / "public-labels.json").read_bytes())
        or len(truth) != 800
    ):
        raise ValueError("Unmatched public replay")
    old = []
    new = []
    for r, p in zip(truth, data["scores"], strict=True):
        old.append(dict(r, prediction=r["proposed"]))
        new.append(dict(r, prediction=model.withhold(r["proposed"], p)))
    out = {}
    for name, seen in (("all", None), ("known", True), ("other", False)):
        a = [r for r in old if seen is None or r["seen"] == seen]
        b = [r for r in new if seen is None or r["seen"] == seen]
        stats = compare(a, b, episodes=True)
        stats["before"] = sum(r["target"] == r["prediction"] for r in a)
        stats["withheld"] = sum(
            x["prediction"] != y["prediction"] for x, y in zip(a, b, strict=True)
        )
        out[name] = stats
    if out["all"]["before"] != 655 or out["other"]["n"] != 446:
        raise ValueError("Original benchmark mismatch")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "evaluate", "report"])
    mode = parser.parse_args().mode
    if mode == "prepare":
        prepare()
    elif mode == "evaluate":
        evaluate()
    else:
        print(json.dumps(report(ROOT), indent=2))
