"""Constrained mixed-menu pilot on the isolated, account-free AndroidWorld AVD."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import world_eval

from .runtime import digest
from .settled import readback

# These limits belong to the lab driver. Neither task names nor dispatch
# coordinates are visible to the model.
APPS = frozenset(
    {
        "clock",
        "settings",
        "files",
        "contacts",
        "camera",
        "markor",
        "simple calendar pro",
        "audio recorder",
        "pro expense",
        "tasks",
        "calendar",
        "simple calendar",
        "expenses",
    }
)
NAVIGATION = frozenset(
    {
        "search",
        "new",
        "add",
        "more options",
        "navigate up",
        "create contact",
        "add contact",
        "create new contact",
        "new contact",
        "new folder",
        "create folder",
        "folder",
        "display",
        "brightness level",
        "priority",
        "high priority",
        "all tasks",
        "alarm",
        "stopwatch",
        "timer",
        "clock",
        "settings",
        "show roots",
        "podcasts",
    }
)


def arrived(previous, label, current):
    """A key or tab needs visible acknowledgement before asking for another tap."""
    if previous["app"] != current["app"]:
        return False
    if previous["app"] == world_eval.CLOCK:
        selected = [r[1] for r in current["rows"] if "selected" in r[3].split()]
        if label == "Start":
            return selected == ["Stopwatch"] and any(
                r[1] == "Pause" and "tap" in r[3].split() for r in current["rows"]
            )
        if label == "Timer":
            return selected == [label] and readback(current["rows"]) is not None
        if label in ("Clock", "Stopwatch", "Alarm"):
            return selected == [label]
        if label in {*"0123456789", "00", "⌫"}:
            value = readback(current["rows"])
            return value is not None and value != readback(previous["rows"])
    return current["rows"] != previous["rows"]


def allowed(record, action, label):
    kind = action["action_type"]
    if kind in ("status", "navigate_back", "wait"):
        return True
    if kind == "open_app":
        return record["app"] == "Pip launcher" and action["app_name"].casefold() in APPS
    if kind == "click":
        if record["app"] == "Pip launcher":
            return label.casefold() in APPS
        if record["app"] == world_eval.CLOCK:
            selected = [r[1] for r in record["rows"] if "selected" in r[3].split()]
            if label in {*"0123456789", "00", "⌫"}:
                return selected == ["Timer"] and "timer" in record["goal"].casefold()
            if label == "Start":
                if not re.fullmatch(
                    r"(?:run|start) (?:the |a )?stopwatch[.!]?",
                    record["goal"].strip(),
                    re.IGNORECASE,
                ):
                    return False
                return selected == ["Stopwatch"]
        return label.casefold() in NAVIGATION
    return False


@contextmanager
def worker(folder, python, activity=None):
    flags = [] if not activity else ["--activity", str(activity)]
    with subprocess.Popen(
        [str(python), "-u", "-m", "descent_gym.joint", str(folder), *flags],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as child:

        def infer(record):
            public = {
                k: record[k] for k in ("app", "goal", "history", "actions", "rows")
            }
            print(json.dumps(public), file=child.stdin, flush=True)
            return json.loads(child.stdout.readline())

        try:
            yield infer
        finally:
            child.stdin.close()
            child.wait(timeout=30)


def attempt(env, name, apps, infer, log):
    from android_world.env import adb_utils
    from android_world.env.json_action import JSONAction

    from completion import selector, world

    seen = Counter()
    history = []
    reason = None
    expected_package = None
    previous_click = None

    def menu(goal, state):
        return selector.record(
            goal,
            state,
            history,
            apps,
            launcher=not state.ui_elements
            and world_eval.active(env) == world_eval.HOME,
        )

    def stop(why):
        nonlocal reason
        reason = why
        return JSONAction(action_type="status", goal_status="infeasible")

    def decide(goal, state, step):
        nonlocal expected_package, previous_click
        record = menu(goal, state)
        if expected_package:
            # A foreground app may have only status-bar rows during launch.
            stable_rows = None
            for retry in range(8):
                focus = world_eval.active(env)
                if focus == expected_package and record["app"] == focus:
                    if stable_rows == record["rows"]:
                        break
                    stable_rows = record["rows"]
                else:
                    stable_rows = None
                if focus not in (world_eval.HOME, expected_package):
                    return stop("focus")
                if retry == 7:
                    return stop("launch_timeout")
                time.sleep(0.25)
                state = env.get_state()
                record = menu(goal, state)
            expected_package = None
        if previous_click:
            previous, label = previous_click
            for retry in range(8):
                if world_eval.active(env) != previous["app"]:
                    return stop("focus")
                if arrived(previous, label, record):
                    break
                if retry == 7:
                    return stop("no_change")
                time.sleep(0.2)
                state = env.get_state()
                record = menu(goal, state)
            previous_click = None
        reply = infer(record)
        action, label = selector.map_choice(record, reply)
        log(
            {
                "event": "decision",
                "step": step,
                "app": record["app"],
                "label": label,
                "reply": reply,
            }
        )
        if reply.get("blocked") or reply.get("unsupported"):
            return stop("unsupported")
        if reply.get("vetoed"):
            return stop("veto")
        if not allowed(record, action, label):
            return stop("guard")
        key = (
            sha256(state.pixels.tobytes()).digest(),
            json.dumps(action, sort_keys=True),
        )
        seen[key] += 1
        if seen[key] > 3:
            return stop("repeat")
        if action["action_type"] != "status":
            app = world_eval.HOME if record["app"] == "Pip launcher" else record["app"]
            if world_eval.active(env) != app:
                return stop("focus")
            if action["action_type"] == "click":
                fresh = menu(goal, env.get_state())
                if (
                    fresh["app"] != record["app"]
                    or fresh["rows"] != record["rows"]
                    or selector.map_choice(fresh, reply) != (action, label)
                    or world_eval.active(env) != app
                ):
                    return stop("stale")
                if record["app"] != "Pip launcher":
                    previous_click = (record, label)
        if action["action_type"] == "open_app":
            activity = adb_utils.get_adb_activity(action["app_name"])
            if not activity:
                return stop("unknown_app")
            expected_package = adb_utils.extract_package_name(activity)
        history.append(label)
        return JSONAction(**action)

    result = world.trial(env, name, 42, decide, 20, log)
    return {**result, "reason": reason, "name": name, "history": history}


@contextmanager
def restore_brightness(world):
    # AndroidWorld sets brightness to a minimum in one of the task initializers.
    adb = [str(world.ADB), "-s", world.SERIAL, "shell", "settings"]

    def read(key):
        return subprocess.check_output(
            [*adb, "get", "system", key], text=True, timeout=10
        ).strip()

    prior = {key: read(key) for key in ("screen_brightness", "screen_brightness_mode")}
    if not all(s.isdigit() for s in prior.values()):
        raise RuntimeError("Missing initial brightness")
    try:
        yield
    finally:
        world._check_lab(world.ADB)
        for key, value in prior.items():
            if read(key) != value:
                subprocess.run(
                    [*adb, "put", "system", key, value], check=True, timeout=10
                )
        if any(read(key) != value for key, value in prior.items()):
            raise RuntimeError("Brightness did not restore")


def evaluate(folder, python, output, activity=None):
    from android_world.env import adb_utils

    from completion import run, world

    run.guard()
    world_eval.check_avd()
    spec = {
        "tasks": run.PILOT,
        "seed": 42,
        "limit": 20,
        "graph": digest(folder / "model.int8.onnx"),
        "driver": digest(Path(__file__)),
        "policy": digest(Path(__file__).with_name("joint.py")),
        "activity": digest(activity / "activity.int8.onnx") if activity else None,
    }
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = output / "plan.json"
    if lock.exists():
        if json.loads(lock.read_text()) != spec:
            raise ValueError("Pilot changed")
    else:
        lock.write_text(json.dumps(spec, indent=2))
    with worker(folder, python, activity) as infer, restore_brightness(world):
        env = world.connect()
        try:
            apps = sorted(adb_utils.get_all_apps(env.controller))
            for name in run.PILOT:
                path = output / (name + ".json")
                if path.exists():
                    old = json.loads(path.read_text())
                    if old["plan"] != digest(lock) or old["name"] != name:
                        raise ValueError("Unexpected pilot result")
                    if old["scored"] and not old["error"]:
                        continue
                run.guard()
                world_eval.check_avd()
                with (output / (name + ".jsonl")).open("a") as logs:

                    def log(row, stream=logs):
                        print(json.dumps(row), file=stream, flush=True)

                    result = attempt(env, name, apps, infer, log)
                result["plan"] = digest(lock)
                path.write_text(json.dumps(result, indent=2))
                print(
                    name,
                    result["state_score"],
                    result["done"],
                    result["reason"],
                    result["steps"],
                    bool(result["error"]),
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
    p.add_argument("--activity", type=Path)
    args = p.parse_args()
    evaluate(args.folder, args.python, args.output, args.activity)
