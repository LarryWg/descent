"""Check the combined keypad model on paired timer requests with new phrasing."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from android_world.task_evals.single.clock import ClockTimerEntry

import world_eval
from compact import entry_world as previous
from completion import run, world

FOLDER = previous.ROOT / "layouts"
OUT = FOLDER / "world"


def cases():
    old = set(previous.plan()["goals"])
    old.update(t.goal for t in previous.suite(917, 3))
    old.update(
        r["goal"]
        for r in json.loads(Path("runs/world-final8/results.json").read_text())
    )
    pilot = previous.ROOT / "mirror/pilot/results/compact/ClockTimerEntry.json"
    old.add(json.loads(pilot.read_text())["goal"])
    rng = random.Random(87701)
    pairs = []
    for i, task in enumerate(previous.suite(406651, 12)):
        if task.goal in old:
            raise ValueError("Repeated duration")
        old.add(task.goal)
        h, m, s = (task.params[k] for k in ("hours", "minutes", "seconds"))
        if i % 2:
            alt = (
                "short",
                f"Set up a timer for {h:02}:{m:02}:{s:02} (hh:mm:ss). Don't start it.",
            )
        else:
            alt = (
                "words",
                f"Please put {h} hours, {m} minutes and {s} seconds on a timer. Leave it ready without starting.",
            )
        options = [("original", task.goal), alt]
        rng.shuffle(options)
        for variant, prompt in options:
            pairs.append(
                {
                    "index": i,
                    "params": task.params,
                    "variant": variant,
                    "prompt": prompt,
                }
            )
    if len({r["prompt"] for r in pairs}) != len(pairs):
        raise ValueError("Repeated prompts")
    return pairs


def plan():
    files = json.loads((FOLDER / "freeze.json").read_text())
    paths = [Path(name) for name in files]
    paths.extend([Path(__file__), FOLDER / "freeze.json", previous.OUT / "plan.json"])
    if any(previous.digest(Path(k)) != v for k, v in files.items()):
        raise ValueError("Changed graph or source")
    if previous.plan() != json.loads((previous.OUT / "plan.json").read_text()):
        raise ValueError("Changed reference")
    return {"files": {str(p): previous.digest(p) for p in paths}, "cases": cases()}


def evaluate(spec):
    run.guard()
    world_eval.check_avd()
    previous.MODELS["layouts"] = "compact.entry"
    with previous.local_policy("layouts") as policy:
        env = world.connect()
        try:
            for i, row in enumerate(spec["cases"]):
                path = OUT / f"{i}.json"
                if path.is_file():
                    if json.loads(path.read_text())["case"] != row:
                        raise ValueError("Changed prior task")
                    continue
                run.guard()
                world_eval.check_avd()
                observations = []

                def choose(obs, prompt=row["prompt"], seen=observations):
                    sample = {**obs, "goal": prompt}
                    seen.append(sample)
                    return policy(sample)

                task = ClockTimerEntry(dict(row["params"]))
                trial = world_eval.trial(env, task, choose, vision=False)
                trial.update(
                    case=row,
                    observations=observations,
                    plan=previous.digest(OUT / "plan.json"),
                )
                with path.open("x") as f:
                    json.dump(trial, f)
                print(
                    i,
                    row["variant"],
                    trial["official_score"],
                    trial["outcome"],
                    trial["actions"],
                    flush=True,
                )
        finally:
            env.close()


def report(spec):
    scores = {}
    for i, row in enumerate(spec["cases"]):
        result = json.loads((OUT / f"{i}.json").read_text())
        if (
            result["case"] != row
            or result["plan"] != previous.digest(OUT / "plan.json")
            or result["goal"] != ClockTimerEntry(dict(row["params"])).goal
            or not 1 <= len(result["trace"]) <= 12
            or len(result["trace"]) != len(result["observations"])
            or any(
                r["goal"] != row["prompt"] or "pixels" in r
                for r in result["observations"]
            )
            or result["stopped_correctly"]
            != (result["official_score"] == 1 and result["outcome"] == "stopped")
        ):
            raise ValueError("Unexpected trial")
        group = scores.setdefault(row["variant"], Counter())
        group["n"] += 1
        group["state"] += result["official_score"]
        group["finished"] += result["stopped_correctly"]
        group["backspaces"] += result["actions"].count("⌫")
        group["decisions"] += len(result["trace"])
        group[result["outcome"]] += 1
    for name, counts in scores.items():
        print(name, dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("lock", "run", "report"))
    mode = parser.parse_args().mode
    config = plan()
    if mode == "lock":
        OUT.mkdir(mode=0o700)
        with (OUT / "plan.json").open("x") as f:
            json.dump(config, f, indent=2)
    else:
        if config != json.loads((OUT / "plan.json").read_text()):
            raise ValueError("Changed protocol")
        if mode == "run":
            evaluate(config)
        else:
            report(config)
