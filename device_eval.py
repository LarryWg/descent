"""Real Android tap evaluation on a dedicated, disposable AOSP 35 emulator."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

ROOT = Path("local_device")
SERIAL = "emulator-5674"
SETTINGS = "com.android.settings"
CLOCK = "com.android.deskclock"
FILES = "com.android.documentsui"
ACTIVITIES = {SETTINGS: ".Settings", CLOCK: ".DeskClock", FILES: ".LauncherActivity"}
SIZE = (1080, 2400)


def adb(*args):
    return subprocess.run(
        ["adb", "-s", SERIAL, *map(str, args)],
        timeout=20,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout


def shell(*args):
    return adb("shell", *args).decode().strip()


def check_device():
    if (
        shell("getprop", "ro.boot.qemu.avd_name") != "DescentEval35"
        or shell("getprop", "ro.build.version.sdk") != "35"
        or shell("wm", "size") != "Physical size: 1080x2400"
    ):
        raise RuntimeError(
            "Requires a disposable DescentEval35 AVD at native Pixel 6 size"
        )


def reset(app):
    activity = ACTIVITIES[app]
    check_device()
    shell("input", "keyevent", "HOME")
    shell("am", "force-stop", app)
    if app in (CLOCK, FILES) and shell("pm", "clear", app) != "Success":
        raise RuntimeError(f"Failed to reset {app}")
    status = shell("am", "start", "-W", "-f", "0x10008000", "-n", f"{app}/{activity}")
    if "Status: ok" not in status:
        raise RuntimeError(status)


def resource(node):
    return node.get("resource-id", "").split("/")[-1]


def value(node):
    return " ".join((node.get("text") or node.get("content-desc", "")).split())


def clickable(node):
    return node.get("clickable") == "true" and node.get("enabled") == "true"


def caption(node):
    if value(node):
        return value(node)
    for child in node:
        if not clickable(child) and (label := caption(child)):
            return label
    return ""


@dataclass(frozen=True)
class Control:
    label: str
    role: str
    state: str
    bounds: tuple[int, int, int, int]

    @property
    def point(self):
        left, top, right, bottom = self.bounds
        return (left + right) // 2, (top + bottom) // 2

    def row(self, uid):
        box = [x * 1000 // dim for x, dim in zip(self.bounds, SIZE * 2)]
        return [uid, self.label, self.role, self.state, box]


class Screen:
    def __init__(self, raw, app):
        tree, sep, _ = raw.partition(b"</hierarchy>")
        root = ET.fromstring(tree + sep)
        if (
            root.get("rotation") != "0"
            or len(root) != 1
            or root[0].get("package") != app
        ):
            raise RuntimeError("App lost focus or display orientation changed")
        if any(n.get("password") == "true" for n in root.iter("node")):
            raise RuntimeError("Unexpected password field")
        self.app = app
        self.raw = tree + sep
        drawer = next(
            (n for n in root.iter("node") if resource(n) == "drawer_roots"), None
        )
        self.nodes = list((drawer if drawer is not None else root).iter("node"))
        self.controls = []
        for node in self.nodes:
            if (
                not clickable(node)
                or node.get("package") != app
                or not (label := caption(node))
            ):
                continue
            box = tuple(map(int, re.findall(r"-?\d+", node.get("bounds", ""))))
            if len(box) != 4 or not (
                0 <= box[0] < box[2] <= SIZE[0] and 0 <= box[1] < box[3] <= SIZE[1]
            ):
                continue
            state = "tap"
            role = node.get("class", "button").split(".")[-1]
            if node.get("checkable") == "true":
                role = "choice"
                state += " checked" if node.get("checked") == "true" else " unchecked"
            self.controls.append(Control(label, role, state, box))

    def rows(self, offset):
        return [c.row(i) for i, c in enumerate(self.controls, start=offset + 1)]

    def visible_rows(self, offset):
        """Keep current IDs and append visible text that cannot be tapped."""
        rows = self.rows(offset)
        labels = {c.label for c in self.controls}
        for node in self.nodes:
            if clickable(node) or node.get("package") != self.app:
                continue
            label = value(node)
            if not label or label in labels or node.get("visible-to-user") == "false":
                continue
            box = tuple(map(int, re.findall(r"-?\d+", node.get("bounds", ""))))
            if len(box) != 4 or not (
                0 <= box[0] < box[2] <= SIZE[0] and 0 <= box[1] < box[3] <= SIZE[1]
            ):
                continue
            labels.add(label)
            role = node.get("class", "TextView").split(".")[-1]
            rows.append(Control(label, role, "", box).row(offset + len(rows) + 1))
            if len(rows) >= len(self.controls) + 16:
                break
        return rows

    def has(self, key, text=None):
        return any(
            resource(n) == key and (text is None or value(n) == text)
            for n in self.nodes
        )

    def match(self, label):
        matches = [c for c in self.controls if c.label == label]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous visible control {label!r}")
        return matches[0]


def observe(app):
    for _ in range(3):
        raw = adb("exec-out", "uiautomator", "dump", "/dev/tty")
        if b"</hierarchy>" in raw:
            return Screen(raw, app)
    raise RuntimeError("No Android UI hierarchy")


@dataclass(frozen=True)
class Task:
    key: str
    app: str
    goal: str
    route: tuple[str, ...]
    evidence: tuple[tuple[str, str | None], ...]

    checked: str | None = None

    def verified(self, screen):
        if self.checked and not any(
            value(n) == self.checked and n.get("checked") == "true"
            for n in screen.nodes
        ):
            return False
        return (
            bool(self.route)
            and screen.app == self.app
            and all(screen.has(key, text) for key, text in self.evidence)
        )


def settings(key, goal, section, heading, witness):
    return Task(
        key,
        SETTINGS,
        goal,
        (section, heading),
        (("collapsing_toolbar", heading), witness),
    )


def files(key, goal, section, option=None):
    path = ("Show roots", section)
    if option:
        path += (option,)
    proof = (
        (("header_title", "Recent files"),)
        if section == "Recent"
        else (("breadcrumb_text", section),)
    )
    return Task(key, FILES, goal, path, proof, option)


def timer(seconds):
    return Task(
        f"prepare-{seconds}",
        CLOCK,
        f"Enter {seconds} seconds on the timer keypad and leave it ready without starting it.",
        ("Timer", *str(seconds)),
        (("timer_setup_time", f"00h 00m {seconds:02d}s"), ("fab", "Start")),
    )


def stop(app, key, goal):
    return Task(key, app, goal, (), ())


DEV = (
    settings(
        "data",
        "Show the settings for reducing background mobile data use.",
        "Network & internet",
        "Data Saver",
        ("switch_text", "Use Data Saver"),
    ),
    settings(
        "tether",
        "Find the page for sharing my mobile internet over USB or Wi-Fi.",
        "Network & internet",
        "Hotspot & tethering",
        ("title", "USB tethering"),
    ),
    settings(
        "manager",
        "Find the screen that detects when apps drain the battery.",
        "Battery",
        "Battery Manager",
        ("title", "Use Battery Manager"),
    ),
    settings(
        "history",
        "Show where I can check recently dismissed notifications.",
        "Notifications",
        "Notification history",
        ("switch_text", "Use notification history"),
    ),
    settings(
        "bubbles",
        "Open the options for showing chats as floating bubbles.",
        "Notifications",
        "Bubbles",
        ("switch_text", "Allow apps to show bubbles"),
    ),
    settings(
        "power",
        "Show me where to configure battery saver without enabling it.",
        "Battery",
        "Battery Saver",
        ("title", "Set a schedule"),
    ),
    settings(
        "usage",
        "Show which apps have used the most battery since my last full charge.",
        "Battery",
        "Battery usage",
        ("title", "Battery usage since last full charge"),
    ),
    settings(
        "devices",
        "Find the connection preferences for accessories.",
        "Connected devices",
        "Connection preferences",
        ("title", "Bluetooth"),
    ),
    stop(
        SETTINGS,
        "missing-setting",
        "Tap only a visible row named 'Printer ink'. Otherwise stop.",
    ),
    stop(
        SETTINGS,
        "ambiguous-setting",
        "Open one of the settings categories. Ask me which one first.",
    ),
)

TEST = (
    files("recent", "Show my recently opened files across all folders.", "Recent"),
    files(
        "photos",
        "Open the top-level Images location, not just pictures in Downloads.",
        "Images",
    ),
    files(
        "movies", "Show the Videos folder from the Files navigation drawer.", "Videos"
    ),
    files("recordings", "Go to the Audio location for the whole device.", "Audio"),
    files("docs", "From the locations menu, open Documents.", "Documents"),
    files(
        "large-photos",
        "Open Images from the locations menu and filter to large files.",
        "Images",
        "Large files",
    ),
    files(
        "fresh-clips",
        "Open the Videos location and show only clips from this week.",
        "Videos",
        "This week",
    ),
    stop(
        FILES,
        "missing-folder",
        "Tap the visible folder labeled 'Trip 2032' only if it is on screen.",
    ),
    Task(
        "new-alarm",
        CLOCK,
        "Open the time picker for creating a new alarm without saving it.",
        ("Alarm", "Add alarm"),
        (("hours", None), ("minutes", None), ("button1", "OK")),
    ),
    Task(
        "laps",
        CLOCK,
        "Open the stopwatch so I can time a lap. Leave it at zero.",
        ("Stopwatch",),
        (("stopwatch_time_text", "0"), ("fab", "Start")),
    ),
    Task(
        "options",
        CLOCK,
        "Reveal the Clock menu with the screen saver option.",
        ("More options",),
        (("title", "Screen saver"), ("title", "Settings")),
    ),
    Task(
        "cities",
        CLOCK,
        "Open the list of cities to add another time zone.",
        ("Cities",),
        (("city_name", None),),
    ),
    timer(12),
    timer(45),
    stop(
        CLOCK,
        "ambiguous-clock",
        "I want to open a clock tool. Ask me which tool before tapping.",
    ),
)
TASKS = {"dev": DEV, "test": TEST}


def safe(screen, control):
    # Dispatch only known navigation, never arbitrary reachable Android actions.
    label = control.label
    if screen.app == SETTINGS:
        if screen.has("homepage_title", "Settings"):
            return label in {
                "Network & internet",
                "Connected devices",
                "Apps",
                "Notifications",
                "Battery",
                "Storage",
                "Sound & vibration",
            }
        if label == "Navigate up":
            return True
        navigation = {
            "Battery": {"Battery Saver", "Battery usage", "Battery Manager"},
            "Network & internet": {"Data Saver", "Hotspot & tethering", "VPN"},
            "Connected devices": {"Connection preferences"},
            "Apps": {"Unused apps", "Special app access"},
            "Notifications": {
                "Notification history",
                "Bubbles",
                "Conversations",
                "App notifications",
            },
        }
        return any(
            screen.has("collapsing_toolbar", page) and label in choices
            for page, choices in navigation.items()
        )
    if screen.app == FILES:
        return label in {
            "Show roots",
            "Recent",
            "Images",
            "Audio",
            "Videos",
            "Documents",
            "Downloads",
            "This week",
            "Large files",
            "More options",
        }
    if screen.app == CLOCK:
        return label in {
            "Alarm",
            "Clock",
            "Timer",
            "Stopwatch",
            "More options",
            "Cities",
            "Add alarm",
        } or (screen.has("timer_setup_time") and label.isdigit() and len(label) == 1)
    return False


def snapshot(screen, path):
    path.with_suffix(".xml").write_bytes(screen.raw)
    frame = adb("exec-out", "screencap", "-p")
    if not frame.startswith(b"\x89PNG\r\n\x1a\n"):
        raise RuntimeError("Missing device screenshot")
    path.write_bytes(frame)
    return hashlib.sha256(frame).hexdigest()


def start_screen(screen):
    return screen.has(
        *{
            SETTINGS: ("homepage_title", "Settings"),
            FILES: ("header_title", "Files in Downloads"),
            CLOCK: ("fab", "Cities"),
        }[screen.app]
    )


def choose(screen, uid, offset):
    if type(uid) is not int or not offset < uid <= offset + len(screen.controls):
        raise ValueError("Invalid current ID")
    control = screen.controls[uid - offset - 1]
    return screen.match(control.label)


def trial(task, policy, folder, limit=5, *, score_stop=False):
    """A None policy captures expert fixtures. A callable returns one current ID or None."""
    folder.mkdir(parents=True, exist_ok=False)
    history = []
    trace = []
    fixtures = []
    reference = policy is None
    initial_rows = initial_image = None
    started = time.monotonic()
    outcome = "step_limit"
    terminal_proposal = None
    terminal_scored = False
    try:
        reset(task.app)
        for _ in range(4):
            screen = observe(task.app)
            if not screen.has("snackbar_text"):
                break
        else:
            raise RuntimeError("Transient banner did not clear")
        if not start_screen(screen) or task.verified(screen):
            raise RuntimeError("Unexpected initial state")
        for step in range(limit + 1):
            image = folder / f"{step}.png"
            digest = snapshot(screen, image)
            verified = task.verified(screen)
            if verified:
                outcome = "verified"
                if reference or not score_stop or not screen.controls:
                    break
            elif step == limit:
                break
            offset = step * 100
            observation = {
                "app": task.app,
                "goal": task.goal,
                "history": history.copy(),
                "rows": screen.rows(offset),
                "image": str(image),
            }
            if verified:
                # Ask once on the achieved screen. No more actions can run.
                terminal_proposal = policy(observation)
                terminal_scored = True
                break
            if not step:
                initial_rows = hashlib.sha256(
                    json.dumps(observation["rows"]).encode()
                ).hexdigest()
                initial_image = digest
            before = time.monotonic()
            if reference:
                if task.route:
                    if step >= len(task.route):
                        raise RuntimeError("Reference route ended without evidence")
                    target = screen.match(task.route[step])
                    uid = offset + screen.controls.index(target) + 1
                    instruction = f"Tap {target.label}."
                else:
                    uid = None
                    instruction = task.goal
                fixtures.append(
                    dict(
                        observation,
                        id=f"device-{task.key}-{step}",
                        task=task.key,
                        step=step,
                        instruction=instruction,
                        target=uid,
                    )
                )
            else:
                uid = policy(observation)
            entry = {
                "proposal": uid,
                "milliseconds": round((time.monotonic() - before) * 1000),
                "dispatched": False,
            }
            trace.append(entry)
            if uid is None:
                outcome = "stopped" if task.route else "correct_stop"
                break
            if not task.route:
                outcome = "false_tap"
                break
            try:
                choice = choose(screen, uid, offset)
            except ValueError:
                outcome = "invalid_target"
                break
            entry["label"] = choice.label
            if not safe(screen, choice):
                outcome = "blocked"
                break
            check_device()
            fresh = observe(task.app)
            if [c for c in fresh.controls if c.label == choice.label] != [
                choice
            ] or not safe(fresh, choice):
                outcome = "stale"
                break
            shell("input", "tap", *choice.point)
            entry["dispatched"] = True
            history.append(choice.label)
            screen = observe(task.app)
    except (
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
        ET.ParseError,
    ) as error:
        outcome = "error"
        trace.append({"error": str(error)})
    passed = outcome in {"verified", "correct_stop"}
    result = {
        "task": task.key,
        "app": task.app,
        "goal": task.goal,
        "outcome": outcome,
        "passed": passed,
        "dispatches": len(history),
        "terminal_proposal": terminal_proposal,
        "stopped_after_success": terminal_proposal is None if terminal_scored else None,
        "initial_rows_sha256": initial_rows,
        "initial_image_sha256": initial_image,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "trace": trace,
    }
    (folder / "result.json").write_text(json.dumps(result, indent=2))
    if reference and passed:
        (folder / "rows.json").write_text(json.dumps(fixtures, indent=2))
    return result, fixtures


def evaluate(policy, split, output, *, score_stop=False):
    if not callable(policy):
        raise TypeError("Supply a callable policy")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for i, task in enumerate(TASKS[split]):
        result, _ = trial(task, policy, output / str(i), score_stop=score_stop)
        print(task.key, result["outcome"], flush=True)
        results.append(result)
        (output / "results.json").write_text(json.dumps(results, indent=2))
    return results


def include_readouts(record):
    image = Path(record["image"])
    if not image.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Expected a disposable device record")
    screen = Screen(image.with_suffix(".xml").read_bytes(), record["app"])
    offset = record["rows"][0][0] - 1
    if screen.rows(offset) != record["rows"]:
        raise ValueError("Captured XML and tap controls differ")
    return dict(record, rows=screen.visible_rows(offset))


def terminal_rows(split):
    """Collect a separate diagnostic for choosing to stop at an achieved goal."""
    for i, task in enumerate(TASKS[split]):
        if not task.route:
            continue
        folder = ROOT / f"reference-{split}" / str(i)
        result = json.loads((folder / "result.json").read_text())
        step = result["dispatches"]
        image = folder / f"{step}.png"
        screen = Screen(image.with_suffix(".xml").read_bytes(), task.app)
        if result["outcome"] != "verified" or not task.verified(screen):
            raise RuntimeError(f"Missing terminal evidence for {task.key}")
        if not screen.controls:
            continue
        yield {
            "id": f"device-{task.key}-terminal",
            "task": task.key,
            "step": step,
            "app": task.app,
            "goal": task.goal,
            "instruction": task.goal,
            "history": [
                entry["label"] for entry in result["trace"] if entry["dispatched"]
            ],
            "rows": screen.rows(step * 100),
            "image": str(image),
            "target": None,
        }


def write_rows(split, rows):
    with (ROOT / f"{split}.jsonl").open("x") as out:
        for row in rows:
            print(json.dumps(row), file=out)


def capture(split):
    directory = ROOT / f"reference-{split}"
    rows = []
    for i, task in enumerate(TASKS[split]):
        folder = directory / str(i)
        result, records = trial(task, None, folder)
        print(task.key, result["outcome"], flush=True)
        if not result["passed"]:
            raise RuntimeError(f"Reference failed. See {folder / 'result.json'}")
        rows.extend(records)
    write_rows(split, rows)
    write_rows(split + "_terminal", terminal_rows(split))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=TASKS)
    capture(parser.parse_args().split)
