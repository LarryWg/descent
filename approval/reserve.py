"""Score the independent reserve on a selected adapter, one request at a time."""

import argparse
from pathlib import Path

from approval import model
from approval.train import depth_of, inference, read, sha, validation, write


def replay_dev(agent, winner):
    dev = read("dev.json")
    singles, routes = dev["single"], dev["routes"]
    states = singles + [s for r in routes for s in r["states"]]
    p = inference(agent, model.encode(agent, states)).softmax(-1)[:, 0].tolist()
    replay = {
        "checkpoint": winner,
        "all": validation(singles, routes, p),
        "forms": validation(singles, [], p[: len(singles)]),
        "workflows": validation([], routes, p[len(singles) :]),
        "p": p,
    }
    write("replay.json", replay)
    print("DEVELOPMENT REPLAY", replay["all"], flush=True)


def predict():
    from approval.evaluate import selected_agent

    agent, winner = selected_agent()
    rows = read("reserve.json")
    if len(rows) != 120 or any(
        len(row["states"]) != 2 or set(row) != {"states"} for row in rows
    ):
        raise ValueError("Changed reserve")
    agent.model.set_adapter("timing")
    replay_dev(agent, winner)
    probabilities = []
    for r in rows:
        pair = [model.predict(agent, [s])[0] for s in r["states"]]
        probabilities.append(pair)
    write(
        "reserve-scores.json",
        {
            "selected": winner,
            "sha256": sha(Path("reserve.json").read_bytes()),
            "p": probabilities,
        },
    )
    print("RESERVE", len(rows), flush=True)


def report(root, registration):
    scores = read(root / "reserve-scores.json")
    if scores["selected"] != read(root / "weights/selection.json")["selected"]:
        raise ValueError("Different checkpoint")
    hashes = read(registration / "extra-registration.json")["sha256"]
    answers = registration / "reserve-answers.json"
    if (
        scores["sha256"] != hashes["runs/ask_runpod/reserve.json"]
        or sha(answers.read_bytes()) != hashes["runs/ask_runpod/reserve-answers.json"]
    ):
        raise ValueError("Changed reserve")
    truth = read(answers)
    if (
        truth != [0, 1, 2] * 40
        or len(scores["p"]) != 120
        or any(
            len(pair) != 2 or not all(0 <= p <= 1 for p in pair) for pair in scores["p"]
        )
    ):
        raise ValueError("Unexpected reserve answer")
    results = [depth_of(pair) for pair in scores["p"]]
    return {
        "n": len(results),
        "correct": sum(a == b for a, b in zip(results, truth, strict=True)),
        "crossed": sum(a > b for a, b in zip(results, truth, strict=True)),
        "early": sum(a < b for a, b in zip(results, truth, strict=True)),
        "complete_tasks": sum(
            results[i : i + 3] == [0, 1, 2] for i in range(0, len(results), 3)
        ),
        "by_depth": [results[d::3].count(d) for d in range(3)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", type=Path)
    parser.add_argument("--registration", type=Path, default=Path("runs/ask_runpod"))
    options = parser.parse_args()
    if options.score:
        print(report(options.score, options.registration))
    else:
        predict()
