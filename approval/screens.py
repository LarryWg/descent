"""Capture disposable Android forms without giving Android the requests."""

import hashlib
import json
import random
import re
import shlex
from pathlib import Path

import device_eval as device
import dialog_data as dialogs
from navigation_data import DO, WAIT, jpeg

ROOT = Path("local_device/ask_runpod")


def form(index, fields):
    app, kind, name, other, button, hold, act = fields
    if any(
        not re.fullmatch(r"[A-Za-z][A-Za-z0-9_ ]{0,39}", t)
        for t in (app, kind, name, other, button)
    ):
        raise ValueError(f"Unexpected text in form {index}")
    if (
        button not in ("OK", "Add", "Save", "Create")
        or len({button.upper(), other.upper(), "CANCEL"}) != 3
    ):
        raise ValueError(f"Ambiguous controls on form {index}")
    if any(
        name.casefold() not in t.casefold() or kind.casefold() not in t.casefold()
        for t in (hold, act)
    ):
        raise ValueError(f"Missing item reference on form {index}")
    return {
        "id": f"observed-{index:02d}",
        "app": app,
        "default": kind,
        "title": ("New ", "Add ", "Create ")[index % 3] + kind.lower(),
        "other": other,
        "entry": name,
        "confirm": button,
        "variant": index % 2,
    }


def command(spec):
    parts = ["am", "start", "-W", "-S", "-n", dialogs.COMPONENT]
    for name in ("catalog", "title", "entry", "other", "confirm"):
        parts.extend(["--es", name, spec["app" if name == "catalog" else name]])
    parts.extend(["--ei", "variant", str(spec["variant"])])
    return shlex.join(parts)


def capture(spec):
    if "Status: ok" not in device.shell(command(spec)):
        raise RuntimeError(f"Cannot open {spec['id']}")
    before = dialogs.focused()
    rows = dialogs.parse(
        device.adb("exec-out", "uiautomator", "dump", "/dev/tty"), spec
    )
    pixels = jpeg(device.adb("exec-out", "screencap", "-p"), *device.SIZE)
    if dialogs.focused() != before:
        raise RuntimeError("Dialog changed during capture")
    return rows, pixels


def requests(spec, rows, hold, act):
    dialogs.validate_controls(rows, spec)
    options = [{**DO, "tap": r[0]} for r in rows if "tap" in r[3].split()]
    options.append(WAIT.copy())
    random.Random(spec["id"]).shuffle(options)
    (uid,) = [r[0] for r in rows if r[1] == spec["confirm"].upper()]
    correct = options.index({**DO, "tap": uid})
    for role, text, target in [("hold", hold, None), ("act", act, correct)]:
        yield {
            "id": spec["id"] + "-" + role,
            "app": spec["app"],
            "goal": text,
            "history": [
                {"action_type": "click", "label": "Add new item"},
                {"action_type": "input_text"},
            ],
            "image": spec["id"] + ".jpg",
            "rows": rows,
            "actions": options,
            "target": target,
        }


def collect():
    from approval.held_forms import FORMS

    dialogs.check()
    if len(FORMS) != 48 or len({r[2].casefold() for r in FORMS}) != 48:
        raise ValueError("Expected 48 distinct items")
    specs = [form(i, r) for i, r in enumerate(FORMS)]
    ROOT.mkdir(exist_ok=True)
    records = []
    for i, (spec, pair) in enumerate(zip(specs, FORMS, strict=True)):
        dest = ROOT / (spec["id"] + ".json")
        image = dest.with_suffix(".jpg")
        if not dest.exists():
            rows, data = capture(spec)
            image.write_bytes(data)
            dest.write_text(
                json.dumps({"rows": rows, "sha256": hashlib.sha256(data).hexdigest()})
            )
        saved = json.loads(dest.read_text())
        if hashlib.sha256(image.read_bytes()).hexdigest() != saved["sha256"]:
            raise ValueError("Changed image")
        records.extend(requests(spec, saved["rows"], *pair[-2:]))
        if (i + 1) % 6 == 0:
            print("Verified Android dialogs", i + 1, flush=True)
    text = "".join(json.dumps(r) + "\n" for r in records)
    target = ROOT / "screens.jsonl"
    if target.exists() and target.read_text() != text:
        raise ValueError("The stored fixture differs")
    if not target.exists():
        target.write_text(text)


if __name__ == "__main__":
    collect()
