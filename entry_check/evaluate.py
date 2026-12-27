"""Record the locked decisions in individual inference without access to answers."""

import time
from pathlib import Path

from approval.extend import restore
from approval.train import read, sha, write
from confirmation.grounding import propose as prior
from confirmation.train import agent_for_training
from entry_check.extend import extended_choice
from entry_check.model import propose
from entry_check.train import DATA, START, selection, split, validation


def selected_blob(root):
    metadata = read(root / "selection.json")
    chosen = selection(metadata["checkpoints"])
    if (
        chosen != metadata["selected"]
        or metadata["parent"] != START
        or metadata["data"] != DATA
    ):
        raise ValueError("Wrong development selection")
    blob = (root / (chosen["name"] + ".zip")).read_bytes()
    if sha(blob) != chosen["sha256"]:
        raise ValueError("Selected weight mismatch")
    return chosen, blob


def predict(rows, function, name):
    scores = []
    for i, row in enumerate(rows, 1):
        scores.append(function(row))
        if i % 120 == 0 or i == len(rows):
            print(name, i, flush=True)
    return scores


def run():
    start = time.monotonic()
    if Path("answers.json").exists():
        raise RuntimeError("Keep the answers local")
    chosen, weights = selected_blob(Path("weights"))
    second, more = extended_choice(Path("."))
    reference = Path("parent.zip").read_bytes()
    if sha(reference) != START or sha(Path("study.json").read_bytes()) != DATA:
        raise ValueError("Incorrect weights or inputs")
    test = read("blind.json")
    if len(test) != 480 or any(
        set(r) != {"app", "goal", "history", "rows", "actions"} for r in test
    ):
        raise ValueError("Unexpected native input")
    agent = agent_for_training()
    restore(agent, reference)
    baseline = predict(test, lambda r: prior(agent, r), "Previous policy")
    evaluate(agent, chosen, weights, test, baseline, Path("."), start)
    evaluate(agent, second, more, test, baseline, Path("balanced"), start)


def evaluate(agent, chosen, weights, test, baseline, output, start):
    restore(agent, weights)
    dev = read("study.json")["dev"]
    checks, _ = validation(agent, split(agent, dev), [r["target"] for r in dev])
    replay = next(r["dev"] for r in checks if r["threshold"] == chosen["threshold"])
    print("Reproduced selection", replay, flush=True)
    if replay != chosen["dev"]:
        raise ValueError("Different development outcome")

    def current(row):
        return propose(agent, row, chosen["threshold"])

    results = {
        "winner": chosen,
        "replay": replay,
        "sha256": sha(Path("blind.json").read_bytes()),
        "previous": baseline,
        "current": predict(test, current, "Individual predictions"),
        "seconds": round(time.monotonic() - start, 2),
    }
    write(output / "outcomes.json", results)
    replay = {}
    for key, n in (("prior", 608), ("native", 320), ("challenge", 320)):
        source = Path("../form", key + ".json")
        records = read(source)
        if len(records) != n:
            raise ValueError("Incomplete diagnostic set")
        if key == "native":
            records = [r["screen"] for r in records]
        replay[key] = {
            "sha256": sha(source.read_bytes()),
            "predictions": predict(records, current, key),
        }
    write(
        output / "diagnostics.json",
        {
            "winner": chosen,
            "sets": replay,
            "seconds": round(time.monotonic() - start, 2),
        },
    )
    print("EVALUATED", flush=True)


if __name__ == "__main__":
    run()
