"""Training-only Android environment for a disposable emulator."""

from __future__ import annotations

import json
import random
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

PACKAGE = "dev.descent.training"
ROOT = Path(__file__).parent
APK = ROOT / "build/outputs/apk/debug/descent-training-debug.apk"
CATALOG = json.loads((ROOT / "src/main/assets/catalog.json").read_text())
TERMS = {
    "Availability": "whether it is in stock",
    "Author": "who wrote it",
    "Formats": "which editions are available",
    "Length": "how many pages it has",
    "Preparation time": "how long the prep takes",
    "Cooking time": "how long it needs to cook",
    "Servings": "how many people it feeds",
    "Equipment": "which cookware is needed",
    "Artist": "who made it",
    "Year": "when it was created",
    "Materials": "what it was made with",
    "Dimensions": "how large it is",
}


@dataclass(frozen=True)
class Task:
    family: str
    seed: int
    goal: str
    path: tuple[str, ...]


@dataclass(frozen=True)
class Snapshot:
    path: tuple[str, ...]
    terminal: bool
    generation: int
    rows: list
    points: dict[int, tuple[int, int]]


def labels(family, path):
    """Ground-truth transitions for a catalog prefix. The policy never sees this."""
    menu = CATALOG[family]
    node = menu["items"]
    for name in path:
        if isinstance(node, list) and name in node:
            node = menu["topics"]
        elif node is menu["topics"] and name in node:
            node = ()
        elif isinstance(node, dict) and name in node:
            node = node[name]
        else:
            raise ValueError("Unknown menu path")
    return tuple(node)


def paths(family, prefix=()):
    options = labels(family, prefix)
    if not options:
        yield prefix
    for name in options:
        yield from paths(family, (*prefix, name))


def task(seed, family=None):
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Expected a non-negative Android integer seed")
    index = seed
    if family is None:
        index, arm = divmod(seed, len(CATALOG))
        family = tuple(CATALOG)[arm]
    routes = list(paths(family))
    random.Random(f"training-app-v1/{family}").shuffle(routes)
    path = routes[index % len(routes)]
    item, topic = path[-2:]
    location = ", ".join(path[:-2])
    subject = f"{item} in {location}" if location else item
    goals = (
        f"Open {topic} for {subject}.",
        f"Find {subject} and check {TERMS[topic]}.",
        f"Go to {' / '.join(path)}.",
        f"Look up {subject}. Show me {TERMS[topic]}.",
    )
    goal = random.Random(f"goal/{seed}/{family}").choice(goals)
    return Task(family, seed, goal, path)


def _adb(serial, *args):
    if not re.fullmatch(r"emulator-[0-9]+", serial):
        raise ValueError("Use a disposable Android emulator")
    return subprocess.run(
        ["adb", "-s", serial, *map(str, args)],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    ).stdout.strip()


def _decode(data, t):
    if data["family"] != t.family or data["seed"] != t.seed:
        raise RuntimeError("The active episode changed")
    path = tuple(data["path"])
    if data["terminal"] != (not labels(t.family, path)):
        raise RuntimeError("Inconsistent terminal state")
    w, h = data["width"], data["height"]
    rows, points = [], {}
    for i, (label, clickable, box) in enumerate(data["rows"], start=1):
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise RuntimeError("Unexpected viewport or clipped control")
        uid = data["offset"] + i
        if clickable:
            points[uid] = ((x1 + x2) // 2, (y1 + y2) // 2)
        bounds = [x1 * 1000 // w, y1 * 1000 // h, x2 * 1000 // w, y2 * 1000 // h]
        rows.append(
            [
                uid,
                label,
                "Button" if clickable else "TextView",
                "tap" if clickable else "",
                bounds,
            ]
        )
    return Snapshot(path, data["terminal"], data["generation"], rows, points)


def snapshot(serial, t, after=None):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        try:
            raw = _adb(serial, "exec-out", "run-as", PACKAGE, "cat", "files/state.json")
        except subprocess.CalledProcessError:
            raw = ""
        if raw.startswith("{"):
            data = json.loads(raw)
            if after is None or data["generation"] > after:
                return _decode(data, t)
        time.sleep(0.025)
    raise TimeoutError("No fresh foreground receipt from Descent Lab")


def reset(serial, t):
    if t.family not in CATALOG or type(t.seed) is not int or not 0 <= t.seed < 2**31:
        raise ValueError("Invalid reset parameters")
    if _adb(serial, "shell", "getprop", "ro.boot.qemu.avd_name") != "DescentEval35":
        raise RuntimeError("Use the dedicated DescentEval35 emulator")
    status = _adb(
        serial,
        "shell",
        "am",
        "start",
        "-S",
        "-W",
        "-n",
        f"{PACKAGE}/.MainActivity",
        "--es",
        "family",
        t.family,
        "--ei",
        "seed",
        t.seed,
    )
    if "Status: ok" not in status:
        raise RuntimeError(status)
    view = snapshot(serial, t)
    if view.path:
        raise RuntimeError("The app did not return to the menu")
    return view


def tap(serial, t, view, uid):
    if type(uid) is not int or uid not in view.points:
        raise ValueError("Select a current tappable row")
    if snapshot(serial, t) != view:
        raise RuntimeError("The controls changed before the tap")
    focus = _adb(serial, "shell", "dumpsys window | grep -m 1 mCurrentFocus=")
    if f"{PACKAGE}/" not in focus:
        raise RuntimeError("Descent Lab lost focus")
    _adb(serial, "shell", "input", "tap", *view.points[uid])
    return snapshot(serial, t, after=view.generation)


def receipt(serial, t):
    return snapshot(serial, t).path


def success(serial, t):
    view = snapshot(serial, t)
    return view.terminal and view.path == t.path
