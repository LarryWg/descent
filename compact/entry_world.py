"""Compare local entry policies in the disposable AndroidWorld clock harness."""

import argparse
import json
import random
import subprocess
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path

from android_world.task_evals.single import clock

import world_eval
from completion import run, world

ROOT = Path("runs/compact")
OUT = ROOT / "entry-world"
PYTHON = Path("local_device/compact-runtime/bin/python").absolute()
MODELS = {
    "mirror": "compact.runtime",
    "entry": "compact.entry",
    "entry-adapted": "compact.entry",
}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def suite(seed, count):
    random.seed(seed)
    return [
        clock.ClockTimerEntry(clock.ClockTimerEntry.generate_random_params())
        for _ in range(count)
    ]


def plan():
    goals = [t.goal for t in suite(808361, 20)]
    dev = [t.goal for t in suite(917, 3)]
    ref = json.loads(Path("runs/world-final8/results.json").read_text())
    pilot = json.loads(
        (ROOT / "mirror/pilot/results/compact/ClockTimerEntry.json").read_text()
    )
    all_goals = [*dev, *goals, *[r["goal"] for r in ref], pilot["goal"]]
    if len(set(all_goals)) != len(all_goals):
        raise ValueError("Overlapping timer tasks")
    code = [
        Path("compact", name)
        for name in (
            "entry.py",
            "state.py",
            "runtime.py",
            "entry_export.py",
            "key_layouts.py",
            "entry_world.py",
        )
    ]
    code.extend(
        Path(n)
        for n in (
            "world_eval.py",
            "policy.py",
            "completion/world.py",
            "completion/run.py",
        )
    )
    for name in MODELS:
        code.extend(
            ROOT / name / "portable" / p
            for p in ("graphs.json", "model.int8.onnx", "tokenizer.json")
        )
    rng = random.Random(512)
    return {
        "files": {str(p): digest(p) for p in code},
        "goals": goals,
        "order": [rng.sample(list(MODELS), len(MODELS)) for _ in goals],
        "protocol": "One 12-choice trial per model and task. No app or action supplied. Record the official score, voluntary stop and actions separately.",
    }


@contextmanager
def local_policy(name):
    model = ROOT / name / "portable"
    with subprocess.Popen(
        [str(PYTHON), "-u", "-m", MODELS[name], str(model)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:

        def choose(obs):
            public = {k: obs[k] for k in ("app", "goal", "history", "rows")}
            print(json.dumps(public), file=proc.stdin, flush=True)
            result = json.loads(proc.stdout.readline())
            return result["prediction"], result["confidence"], result["p_stop"]

        try:
            yield choose
        finally:
            proc.stdin.close()
            proc.wait(timeout=30)


def evaluate():
    config = json.loads((OUT / "plan.json").read_text())
    if config != plan():
        raise ValueError("Changed evaluation")
    run.guard()
    world_eval.check_avd()
    tasks = suite(808361, len(config["goals"]))
    with ExitStack() as stack:
        policies = {name: stack.enter_context(local_policy(name)) for name in MODELS}
        env = world.connect()
        stack.callback(env.close)
        for i, task in enumerate(tasks):
            for name in config["order"][i]:
                path = OUT / name / f"{i}.json"
                if path.is_file():
                    if json.loads(path.read_text())["goal"] != task.goal:
                        raise ValueError("Unexpected prior result")
                    continue
                run.guard()
                world_eval.check_avd()
                trial = world_eval.trial(
                    env,
                    clock.ClockTimerEntry(dict(task.params)),
                    policies[name],
                    vision=False,
                )
                if trial["goal"] != config["goals"][i]:
                    raise ValueError("Unexpected task")
                trial["model"] = name
                trial["plan"] = digest(OUT / "plan.json")
                with path.open("x") as f:
                    json.dump(trial, f, indent=2)
                print(
                    i,
                    name,
                    trial["official_score"],
                    trial["stopped_correctly"],
                    trial["outcome"],
                    trial["actions"],
                    flush=True,
                )


def report():
    config = json.loads((OUT / "plan.json").read_text())
    if config != plan():
        raise ValueError("Changed protocol")
    for name in MODELS:
        scores = []
        for i, goal in enumerate(config["goals"]):
            r = json.loads((OUT / name / f"{i}.json").read_text())
            if (
                r["goal"] != goal
                or r["model"] != name
                or r["plan"] != digest(OUT / "plan.json")
                or r["official_score"] not in (0, 1)
                or r["stopped_correctly"]
                != (r["official_score"] == 1 and r["outcome"] == "stopped")
                or not 1 <= len(r["trace"]) <= 12
                or any(p["image_bytes"] for p in r["trace"])
            ):
                raise ValueError("Unexpected result")
            scores.append(r)
        print(
            name,
            len(scores),
            "state",
            sum(r["official_score"] for r in scores),
            "stopped",
            sum(r["stopped_correctly"] for r in scores),
            "decisions",
            sum(len(r["trace"]) for r in scores),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["lock", "run", "report"])
    action = p.parse_args().mode
    if action == "lock":
        record = plan()
        OUT.mkdir(mode=0o700)
        for name in MODELS:
            (OUT / name).mkdir(mode=0o700)
        with (OUT / "plan.json").open("x") as f:
            json.dump(record, f, indent=2)
    elif action == "run":
        evaluate()
    else:
        report()
