"""Repeat Clock evaluation after checking the keypad appeared and acknowledged input."""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import world_eval

from .runtime import digest


def readback(rows):
    targets = [r[1] for r in rows if "tap" in r[3].split()]
    if any(targets.count(k) != 1 for k in "0123456789"):
        return None
    values = [
        r[1]
        for r in rows
        if r[2] == "TextView"
        and re.fullmatch(r"[0-9]{2}h\s*[0-9]{2}m\s*[0-9]{2}s", r[1])
    ]
    return values[0] if len(values) == 1 else None


class Pending:
    """A dispatched key needs a changed display before the next decision."""

    def __init__(self, env):
        self.env = env
        self.before = None
        self.expected = None
        self.retries = 0
        self.timed_out = False

    def __getattr__(self, name):
        return getattr(self.env, name)

    def get_state(self, *args, **kwargs):
        if self.timed_out:
            # Let the independent grader read once the trial has ended.
            if world_eval.active(self.env) != world_eval.CLOCK:
                raise world_eval.TabTimeout("Clock lost focus")
            return self.env.get_state(*args, **kwargs)
        if self.before is None:
            return self.env.get_state(*args, **kwargs)
        for attempt in range(8):
            if world_eval.active(self.env) != world_eval.CLOCK:
                self.timed_out = True
                raise world_eval.TabTimeout("Clock lost focus")
            state = self.env.get_state(*args, **kwargs)
            rows, _ = world_eval.controls(state.ui_elements)
            value = readback(rows)
            if value and value != self.before:
                self.before = None
                return state
            if attempt < 7:
                self.retries += 1
                time.sleep(0.2)
        self.timed_out = True
        raise world_eval.TabTimeout("Missing keypad or no change after dispatch")

    def prepare(self, rows, uid):
        self.expected = None
        if uid is None:
            return
        match = [r for r in rows if r[0] == uid]
        if len(match) != 1:
            raise ValueError("Missing proposed key")
        label = match[0][1]
        if label not in {"Timer", "⌫", "00", *"0123456789"}:
            raise ValueError("Unexpected Clock action")
        self.expected = (label, readback(rows))

    def execute_action(self, action):
        if self.timed_out:
            raise world_eval.TabTimeout("Trial ended after input timeout")
        if self.expected is not None:
            label, previous = self.expected
            self.expected = None
            if (
                action.action_type != "click"
                or world_eval.active(self.env) != world_eval.CLOCK
            ):
                raise RuntimeError("Clock changed before dispatch")
            fresh = self.env.get_state()
            rows, targets = world_eval.controls(fresh.ui_elements)
            same = [item for item in targets.values() if item[0] == label]
            if (
                len(same) != 1
                or same[0][-1] != (action.x, action.y)
                or readback(rows) != previous
                or (previous is None) != (label == "Timer")
                or not world_eval.valid_tap(same[0], targets, fresh.ui_elements)
                or world_eval.active(self.env) != world_eval.CLOCK
            ):
                raise RuntimeError("Changed keypad or target")
            self.before = previous or ""
        return self.env.execute_action(action)


def extra():
    rng = random.Random(620382)
    for i in range(12):
        h, m, s = rng.randrange(12), rng.randrange(60), rng.randrange(1, 60)
        prompt = (
            f"On my timer put {h} hours, {m} minutes, and {s} seconds. I will run it.",
            f"Please dial in {h}h {m}m {s}s on the timer and stop there.",
            f"Can you get {h:02}:{m:02}:{s:02} (hh:mm:ss) showing on a timer without running it?",
            f"I need the timer to read {h} hrs {m} mins {s} secs before I press Start.",
        )[i % 4]
        yield {
            "index": 24 + i,
            "variant": "reserve",
            "prompt": prompt,
            "params": {"hours": h, "minutes": m, "seconds": s},
        }


def evaluate(folder, python, output):
    from android_world.task_evals.single.clock import ClockTimerEntry

    from completion import run, world

    from . import timers

    run.guard()
    world_eval.check_avd()
    cases = [*timers.cases(), *extra()]
    seen = [
        tuple(row["params"][k] for k in ("hours", "minutes", "seconds"))
        for row in cases
    ]
    if len(set(seen)) != 36:
        raise ValueError("Repeated duration")
    spec = {
        "model": digest(folder / "model.int8.onnx"),
        "cases": cases,
        "source": {
            p.name: digest(p)
            for p in [
                Path(__file__),
                Path(timers.__file__),
                Path(world_eval.__file__),
                Path(__file__).with_name("bridge.py"),
            ]
        },
    }
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = output / "plan.json"
    if lock.exists():
        if json.loads(lock.read_text()) != spec:
            raise ValueError("Changed evaluation")
    else:
        lock.write_text(json.dumps(spec, indent=2))
    with timers.local(folder, python) as predict:
        env = world.connect()
        try:
            for i, case in enumerate(cases):
                path = output / f"{i}.json"
                if path.exists():
                    row = json.loads(path.read_text())
                    if row["plan"] != digest(lock) or row["case"] != case:
                        raise ValueError("Changed run")
                    continue
                run.guard()
                world_eval.check_avd()
                monitor = Pending(env)
                replies = []

                def choose(obs, case=case, monitor=monitor, replies=replies):
                    reply = predict({**obs, "goal": case["prompt"]})
                    if obs["app"] == world_eval.CLOCK:
                        monitor.prepare(obs["rows"], reply["prediction"])
                    replies.append(reply)
                    return reply["prediction"], reply["confidence"], reply["p_stop"]

                task = ClockTimerEntry(dict(case["params"]))
                result = world_eval.trial(monitor, task, choose, vision=False)
                blocked = any(r.get("blocked") or r.get("unsupported") for r in replies)
                result.update(
                    plan=digest(lock),
                    case=case,
                    replies=replies,
                    retries=monitor.retries,
                    verified=result["stopped_correctly"] and not blocked,
                )
                with path.open("x") as f:
                    json.dump(result, f)
                print(
                    i,
                    case["variant"],
                    result["official_score"],
                    result["outcome"],
                    result["verified"],
                    monitor.retries,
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
