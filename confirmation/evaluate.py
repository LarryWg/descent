"""Compare the visual selector, the earlier filter and the form specialist."""

import time
from pathlib import Path

from approval import model as timing
from approval.evaluate import attach, visual
from approval.train import load, read, sha, write
from confirmation import model
from confirmation.train import counts, infer

TIMING = "7b53ca5366eb443348af7a417d745e88835bedf0e559a8e2b2246a36afe4dc7f"


def install(agent, selection):
    selected = selection["selected"]
    if selected != min(selection["checkpoints"], key=lambda row: row["dev"]["cost"]):
        raise ValueError("Selection changed")
    if selected["name"] not in ("sft-mid", "sft", "reward-mid", "reward"):
        raise ValueError("Invalid checkpoint name")
    blob = Path("weights", selected["name"] + ".zip").read_bytes()
    attach(agent, blob, selected["sha256"])
    agent.model.set_adapter("timing")
    agent.model.eval()


def policies(agent, items):
    proposals = visual(agent, items)
    attach(agent, Path("timing.zip").read_bytes(), TIMING)
    agent.model.set_adapter("timing")
    baseline = []
    for i, row in enumerate(items):
        uid = proposals[i]
        prob = None
        if uid is not None:
            (prob,) = timing.predict(agent, [timing.context(row["screen"], uid)])
        baseline.append(
            {
                "selector": uid,
                "filtered": timing.withhold(uid, prob) if prob is not None else None,
                "p_wait": prob,
            }
        )
    agent.model.set_adapter("default")
    agent.model.delete_adapter("timing")
    return baseline


def run():
    start = time.monotonic()
    registered = read("audit.json")
    test = read("native.json")
    if (
        len(test) != 320
        or [{**r["screen"], "rows": [x[:4] for x in r["screen"]["rows"]]} for r in test]
        != registered
    ):
        raise ValueError("Unexpected Android inputs")
    agent = load()
    selection = read("weights/selection.json")
    result = policies(agent, test)
    print("Recorded both baselines", len(result), flush=True)
    install(agent, selection)
    dev = read("optimization.json")["dev"]
    pred = infer(agent, model.encode(agent, [r["input"] for r in dev])).argmax(1)
    replay = counts(
        [model.action(i) for i in pred.tolist()], [r["target"] for r in dev]
    )
    print("Development replay", replay, flush=True)
    if replay != selection["selected"]["dev"]:
        raise ValueError("Development replay changed")
    inputs = [r["screen"] for r in test]
    grouped = infer(agent, model.encode(agent, inputs)).argmax(1).tolist()
    for i, row in enumerate(inputs):
        result[i].update(model.predict(agent, row), grouped=model.action(grouped[i]))
        if (i + 1) % 80 == 0:
            print("Native form decisions", i + 1, flush=True)
    audit = {
        "selected": selection["selected"],
        "replay": replay,
        "outcomes": result,
        "sha256": {
            k: sha(Path(k).read_bytes())
            for k in ("native.json", "prior.json", "audit.json")
        },
    }
    write("outcomes.json", audit)
    prior = read("prior.json")
    scores = []
    for i, row in enumerate(prior, 1):
        scores.append(model.predict(agent, row))
        if i % 100 == 0:
            print("Retrospective decisions", i, flush=True)
    write(
        "prior-results.json",
        {
            "selected": selection["selected"],
            "predictions": scores,
            "sha256": audit["sha256"]["prior.json"],
            "seconds": round(time.monotonic() - start, 2),
        },
    )
    print("FINISHED", flush=True)


if __name__ == "__main__":
    run()
