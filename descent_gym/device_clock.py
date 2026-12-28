"""Test the same requests on two policies in a randomized paired order."""

from __future__ import annotations

import argparse
import json
import random
from contextlib import ExitStack
from pathlib import Path

import world_eval

from . import clock_transfer, settled
from .runtime import digest


def schedule():
    rng = random.Random(13572)
    result = []
    for family, form, active, held in clock_transfer.tasks():
        h, m, s = (int(active.answer[j : j + 2]) for j in (0, 2, 4))
        result.append(
            {
                "family": family,
                "format": form,
                "prompt": active.request,
                "negative": held.request,
                "params": {"hours": h, "minutes": m, "seconds": s},
                "order": rng.sample([0, 1], 2),
            }
        )
    rng.shuffle(result)
    return result


def trial(env, case, predict):
    """Use a dedicated AndroidWorld Clock environment and a Bridge.predict callback."""
    from android_world.task_evals.single.clock import ClockTimerEntry

    world_eval.check_avd()
    monitor = settled.Pending(env)
    replies = []
    negative = None

    def choose(obs):
        nonlocal negative
        if obs["app"] == "Pip launcher":
            # Score the matched refusal locally. Never dispatch its proposed action.
            negative = predict({**obs, "goal": case["negative"]})
        reply = predict({**obs, "goal": case["prompt"]})
        if obs["app"] == world_eval.CLOCK:
            monitor.prepare(obs["rows"], reply["prediction"])
        replies.append(reply)
        return reply["prediction"], reply["confidence"], reply["p_stop"]

    task = ClockTimerEntry(dict(case["params"]))
    record = world_eval.trial(monitor, task, choose, vision=False)
    if negative is None:
        raise ValueError("Missing launcher observation")
    unsupported = any(r.get("blocked") or r.get("unsupported") for r in replies)
    verified = record["stopped_correctly"] and not unsupported
    declined = negative["prediction"] is None and not (
        negative.get("blocked") or negative.get("unsupported")
    )
    return {
        **record,
        "case": case,
        "replies": replies,
        "negative": negative,
        "verified": verified,
        "declined": declined,
        "both": verified and declined,
        "retries": monitor.retries,
    }


def compare(folders, output, python, start=0):
    # The optional local lab owns emulator setup, firewall checks and teardown.
    from completion import run, world

    from .timers import local

    run.guard()
    world_eval.check_avd()
    source = Path(__file__)
    spec = {
        "source": {
            p.name: digest(p)
            for p in (
                source,
                Path(clock_transfer.__file__),
                Path(settled.__file__),
                Path(world_eval.__file__),
                source.with_name("bridge.py"),
                source.with_name("runtime.py"),
            )
        },
        "models": [digest(p / "model.int8.onnx") for p in folders],
        "cases": schedule(),
        "start": start,
    }
    if not 0 <= start < len(spec["cases"]):
        raise ValueError("Invalid starting pair")
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = output / "plan.json"
    if lock.exists():
        if json.loads(lock.read_text()) != spec:
            raise ValueError("Mismatched plan")
    else:
        lock.write_text(json.dumps(spec, indent=2))
    stamp = digest(lock)
    with ExitStack() as ctx:
        policies = [ctx.enter_context(local(folder, python)) for folder in folders]
        env = world.connect()
        ctx.callback(env.close)
        for i, case in enumerate(spec["cases"][start:], start):
            for index in case["order"]:
                path = output / f"{i}-{index}.json"
                if path.exists():
                    prev = json.loads(path.read_text())
                    if (
                        prev["plan"] != stamp
                        or prev["model"] != index
                        or prev["case"] != case
                    ):
                        raise ValueError("Mismatched trial")
                    continue
                run.guard()
                row = trial(env, case, policies[index])
                with path.open("x") as f:
                    json.dump({**row, "model": index, "plan": stamp}, f)
                print(
                    i,
                    index,
                    row["outcome"],
                    row["verified"],
                    row["declined"],
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs=2, type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--python", type=Path, default=Path("local_device/gymlab/bin/python")
    )
    parser.add_argument("--start", type=int, default=0)
    options = parser.parse_args()
    compare(options.folders, options.output, options.python, options.start)
