"""Score frozen models on individual requests and reproduce development."""

import time
from pathlib import Path

from approval.extend import restore
from approval.train import read, sha, write
from authority.model import propose
from authority.train import INITIAL, selected, validate, validation_inputs
from confirmation.train import agent_for_training
from entry_check.extend import extended_choice
from entry_check.model import propose as previous


def record(items, policy, name):
    out = []
    for i, item in enumerate(items, 1):
        out.append(policy(item))
        if i % 128 == 0 or i == len(items):
            print(name, i, flush=True)
    return out


def run():
    start = time.monotonic()
    if Path("answers.json").exists():
        raise ValueError("Answers must remain local")
    choice, blob = selected(Path("weights"))
    parent, reference = extended_choice(Path("../next"))
    if (
        parent["sha256"] != INITIAL
        or parent["threshold"] != 0.5
        or sha(Path("study.json").read_bytes())
        != read("weights/selection.json")["data"]
    ):
        raise ValueError("Wrong data or parent")
    records = read("inputs.json")
    if len(records) != 768 or any(
        set(r) != {"goal", "history", "rows", "app", "actions"} for r in records
    ):
        raise ValueError("Unknown evaluation format")
    agent = agent_for_training()
    restore(agent, reference)
    baseline = record(
        records, lambda r: previous(agent, r, parent["threshold"]), "Baseline"
    )
    restore(agent, blob)
    metrics, _ = validate(agent, validation_inputs(agent, read("study.json")["dev"]))
    replay = next(x["dev"] for x in metrics if x["threshold"] == choice["threshold"])
    if replay != choice["dev"]:
        raise ValueError("Development failed to reproduce")
    print("Reproduced", replay, flush=True)

    def current(obs):
        return propose(agent, obs, choice["threshold"])

    result = {
        "selection": choice,
        "parent": parent,
        "replay": replay,
        "input": sha(Path("inputs.json").read_bytes()),
        "baseline": baseline,
        "proposals": record(records, current, "Two questions"),
        "elapsed": round(time.monotonic() - start, 2),
    }
    write("outcomes.json", result)
    earlier = {}
    for name, n in (
        ("prior", 608),
        ("native", 320),
        ("challenge", 320),
        ("blind", 480),
    ):
        path = Path("../next" if name == "blind" else "../form", name + ".json")
        items = read(path)
        if len(items) != n:
            raise ValueError("Missing earlier data")
        if name == "native":
            items = [r["screen"] for r in items]
        earlier[name] = {
            "input": sha(path.read_bytes()),
            "predictions": record(items, current, name),
        }
        write(
            "prior-results.json",
            {
                "selection": choice,
                "sets": earlier,
                "elapsed": round(time.monotonic() - start, 2),
            },
        )
    print("REPLAY_COMPLETE", flush=True)


if __name__ == "__main__":
    run()
