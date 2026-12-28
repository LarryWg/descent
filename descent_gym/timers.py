"""Paired Clock regression plus a separate set of new wording on AndroidWorld."""

import argparse
import json
import random
import subprocess
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from android_world.task_evals.single.clock import ClockTimerEntry

import world_eval
from compact import layout_world
from completion import run, world


def cases():
    pairs = layout_world.cases()
    seen = {
        tuple(row["params"][k] for k in ("hours", "minutes", "seconds"))
        for row in pairs
    }
    rng = random.Random(730144)
    for i in range(12):
        while True:
            h, m, s = rng.randrange(24), rng.randrange(60), rng.randrange(1, 60)
            if (h, m, s) not in seen:
                break
        seen.add((h, m, s))
        goal = (
            f"Please get a timer ready for {h} hours {m} minutes {s} seconds. I'll start it myself.",
            f"Use a countdown of {h:02}:{m:02}:{s:02} (hh:mm:ss) and let me start it later.",
            f"Fill the timer with {h} hrs {m} mins {s} secs. Leave it alone once the numbers are in.",
            f"I'll start the timer. Can you put in {h}h {m}m {s}s for me?",
        )[i % 4]
        pairs.append(
            {
                "index": 12 + i,
                "params": {"hours": h, "minutes": m, "seconds": s},
                "variant": "fresh",
                "prompt": goal,
            }
        )
    return pairs


@contextmanager
def local(folder, python):
    with subprocess.Popen(
        [str(python), "-u", "-m", "descent_gym.bridge", str(folder)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as worker:

        def predict(obs):
            print(json.dumps(obs), file=worker.stdin, flush=True)
            return json.loads(worker.stdout.readline())

        try:
            yield predict
        finally:
            worker.stdin.close()
            worker.wait(timeout=30)


def evaluate(folder, python, output):
    run.guard()
    world_eval.check_avd()
    digest = sha256((folder / "model.int8.onnx").read_bytes()).hexdigest()
    spec = {
        "model": digest,
        "cases": cases(),
        "source": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = output / "plan.json"
    if lock.exists():
        if json.loads(lock.read_text()) != spec:
            raise ValueError("Evaluation changed")
    else:
        lock.write_text(json.dumps(spec, indent=2))
    with local(folder, python) as predict:
        env = world.connect()
        try:
            for i, row in enumerate(spec["cases"]):
                path = output / f"{i}.json"
                if path.is_file():
                    prior = json.loads(path.read_text())
                    if prior["case"] != row or prior["model"] != digest:
                        raise ValueError("Changed case or model")
                    continue
                run.guard()
                world_eval.check_avd()
                replies = []

                def choose(obs, goal=row["prompt"], trace=replies):
                    public = {k: obs[k] for k in ("app", "history", "rows")}
                    answer = predict({**public, "goal": goal})
                    trace.append(answer)
                    return answer["prediction"], answer["confidence"], answer["p_stop"]

                task = ClockTimerEntry(dict(row["params"]))
                result = world_eval.trial(env, task, choose, vision=False)
                blocked = any(r.get("blocked") or r.get("unsupported") for r in replies)
                result.update(
                    model=digest,
                    case=row,
                    replies=replies,
                    verified=result["stopped_correctly"] and not blocked,
                )
                with path.open("x") as f:
                    json.dump(result, f)
                print(
                    i,
                    row["variant"],
                    result["official_score"],
                    result["outcome"],
                    result["verified"],
                    flush=True,
                )
        finally:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--python", type=Path, default=Path("local_device/gymlab/bin/python")
    )
    args = p.parse_args()
    evaluate(args.folder, args.python, args.output)
