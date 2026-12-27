"""Reproduce development and record the second policy without test labels."""

import time
from pathlib import Path

from approval.extend import restore
from approval.train import inference, read, sha, write
from confirmation.fit_bound import PARENT, encode
from confirmation.grounding import candidate, propose
from confirmation.train import agent_for_training, counts


def selected_blob(root):
    selection = read(root / "selection.json")
    winner = selection["selected"]
    if (
        selection["parent"] != PARENT
        or [r["name"] for r in selection["checkpoints"]]
        != ["parent", "sft-mid", "sft", "reward-mid", "reward"]
        or winner != min(selection["checkpoints"], key=lambda r: r["dev"]["cost"])
    ):
        raise ValueError("Incorrect selection")
    blob = (root / (winner["name"] + ".zip")).read_bytes()
    if sha(blob) != winner["sha256"]:
        raise ValueError("Checkpoint did not match selection")
    return winner, blob


def predict(agent, rows):
    proposals = []
    for i, row in enumerate(rows, 1):
        proposals.append({**propose(agent, row), "candidate": candidate(row)})
        if i % 80 == 0:
            print("Grounded form decisions", i, flush=True)
    return proposals


def run():
    start = time.monotonic()
    winner, blob = selected_blob(Path("bound"))
    agent = agent_for_training()
    restore(agent, blob)
    dev = read("optimization.json")["dev"]
    tokens, _, inds, candidates = encode(agent, dev)
    probs = inference(agent, tokens).softmax(-1)[:, 0].tolist()
    actions = [None] * len(dev)
    for i, p in zip(inds, probs, strict=True):
        if p < 0.5:
            actions[i] = candidates[i]
    replay = counts(actions, [r["target"] for r in dev])
    print("Grounded development replay", replay, flush=True)
    if replay != winner["dev"]:
        raise ValueError("Development replay changed")
    test = [r["screen"] for r in read("native.json")]
    prior = read("prior.json")
    if len(test) != 320 or len(prior) != 608:
        raise ValueError("Missing inputs")
    write(
        "bound-outcomes.json",
        {
            "selected": winner,
            "replay": replay,
            "test": predict(agent, test),
            "prior": predict(agent, prior),
            "sha256": {
                k: sha(Path(k).read_bytes()) for k in ("native.json", "prior.json")
            },
            "seconds": round(time.monotonic() - start, 2),
        },
    )
    print("Bounded evaluation complete", flush=True)


if __name__ == "__main__":
    run()
