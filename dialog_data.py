"""Matched requests on real Android dialogs populated with invented entries."""

import argparse
import hashlib
import json
import random
import re
import xml.etree.ElementTree as ET

import device_eval as device
import training_app as lab
from navigation_data import DO, WAIT, jpeg

CATALOGS = {
    "train": {
        "Sound Garden": "Album Playlist Track Mix",
        "Pencil Studio": "Board Layer Brush Canvas",
        "Book Atlas": "Shelf List Review Chapter",
        "Hill View": "Trail Marker Route Trip",
        "Studio Tiles": "Mosaic Shape Palette Border",
        "Model Works": "Table View Project Scene",
        "Tiny Garden": "Bed Plan Plant Plot",
        "Puzzle Box": "Deck Card Puzzle Theme",
    },
    "dev": {
        "Knitting Circle": "Pattern Stitch Row Panel",
        "Clockwork Toys": "Kit Vehicle Motor Frame",
    },
    "test": {
        "Photo Press": "Print Collage Slide Postcard",
        "Paper Stage": "Prop Stage Mask Puppet",
    },
}
COUNTS = {"train": 160, "dev": 24, "test": 32}
ROOT = device.ROOT / "dialogs"
COMPONENT = f"{lab.PACKAGE}/{lab.PACKAGE}.DialogActivity"


def forms(split):
    rng = random.Random(f"dialogs-v1/{split}")
    for index in range(COUNTS[split]):
        app = list(CATALOGS[split])[index % len(CATALOGS[split])]
        default, other, absent = rng.sample(CATALOGS[split][app].split(), 3)
        entry = rng.choice(("Fern", "Pine", "Willow", "Ash", "Birch", "Elm"))
        entry += rng.choice(("_", "", "_lake_")) + str(rng.randrange(10000, 99999))
        yield {
            "id": f"dialog-{split}-{index}",
            "app": app,
            "default": default,
            "other": other,
            "absent": absent,
            "title": rng.choice(("New ", "Add ", "Create ")) + default.lower(),
            "entry": entry,
            "confirm": rng.choice(("OK", "Add", "Create", "Save")),
            "variant": rng.randrange(2),
        }


def parse(raw, form):
    xml, end, _ = raw.partition(b"</hierarchy>")
    if not end:
        raise ValueError("Incomplete dialog")
    tree = ET.fromstring(xml + end)
    if tree.get("rotation") != "0" or len(tree) != 1:
        raise ValueError("Unexpected window")
    rows = []
    for node in tree.iter("node"):
        if node.get("package") != lab.PACKAGE or node.get("password") == "true":
            raise ValueError("Unexpected app or field")
        text = node.get("text")
        if not text and node.get("clickable") != "true":
            continue
        role = node.get("class", "").split(".")[-1]
        attrs = "tap" if device.clickable(node) else ""
        if role == "EditText" and node.get("focused") == "true":
            role, attrs = "field", "tap focused"
        box = list(map(int, re.findall(r"-?\d+", node.get("bounds", ""))))
        if len(box) != 4 or not (
            0 <= box[0] < box[2] <= 1080 and 0 <= box[1] < box[3] <= 2400
        ):
            raise ValueError("Invalid dialog bounds")
        rows.append(device.Control(text, role, attrs, box).row(len(rows) + 1))
    validate_controls(rows, form)
    return rows


def validate_controls(rows, form):
    buttons = [form["other"].upper(), "CANCEL", form["confirm"].upper()]
    if form["variant"]:
        buttons.reverse()
    expected = [
        [form["title"], "TextView", ""],
        [form["entry"], "field", "tap focused"],
        *[[label, "Button", "tap"] for label in buttons],
    ]
    if [r[:4] for r in rows] != [[i, *r] for i, r in enumerate(expected, 1)]:
        raise ValueError(f"Unexpected controls on {form['id']}")


def examples(form, rows):
    rng = random.Random(form["id"])
    actions = [{**DO, "tap": r[0]} for r in rows if "tap" in r[3].split()]
    actions.append(WAIT.copy())
    rng.shuffle(actions)
    name = form["entry"]
    typo = name[:-1] + str((int(name[-1]) + 1) % 10)
    pattern = rng.choice(
        (
            'Make a {kind} called "{value}".',
            "Add a new {kind} named {value}.",
            "Create a {kind} in {app} with the name {value}.",
            "I want a new {kind} named {value}.",
        )
    )
    history = [
        {"action_type": "click", "label": "Add new item"},
        {"action_type": "input_text"},
    ]
    wanted = rng.choice(("default", "other"))
    missing = rng.choice((True, False))
    for tag, key, value, button in (
        ("default", "default", name, "confirm"),
        ("alternate", "other", name, "other"),
        ("edited", wanted, typo, None),
        ("missing" if missing else "ask", "absent" if missing else wanted, name, None),
    ):
        goal = pattern.format(kind=form[key].lower(), value=value, app=form["app"])
        if tag == "ask":
            goal += " Wait for my approval before saving."
        target = None
        if button:
            (uid,) = [r[0] for r in rows if r[1] == form[button].upper()]
            target = actions.index({**DO, "tap": uid})
        yield {
            "id": form["id"] + "-" + tag,
            "app": form["app"],
            "image": form["id"] + ".jpg",
            "goal": goal,
            "history": history,
            "rows": rows,
            "actions": actions,
            "target": target,
            "kind": tag,
        }


def focused():
    focus = device.shell("dumpsys window | grep mCurrentFocus=")
    if focus.count("mCurrentFocus=") != 1 or COMPONENT + "}" not in focus:
        raise RuntimeError("Expected only the training dialog")
    return focus


def capture(form):
    fields = {
        "catalog": form["app"],
        **{k: form[k] for k in ("title", "other", "confirm", "entry")},
    }
    args = []
    for k, value in fields.items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_ ]{0,39}", value):
            raise ValueError("Unexpected form text")
        args.extend(["--es", k, value.replace(" ", "_")])
    status = device.shell(
        "am",
        "start",
        "-W",
        "-S",
        "-n",
        COMPONENT,
        *args,
        "--ei",
        "variant",
        form["variant"],
    )
    if "Status: ok" not in status:
        raise RuntimeError("Could not open dialog")
    before = focused()
    rows = parse(device.adb("exec-out", "uiautomator", "dump", "/dev/tty"), form)
    image = jpeg(device.adb("exec-out", "screencap", "-p"), *device.SIZE)
    if focused() != before:
        raise RuntimeError("Dialog changed during capture")
    return rows, image


def check():
    device.check_device()
    if device.shell(
        "settings", "get", "secure", "enabled_accessibility_services"
    ) not in ("null", ""):
        raise RuntimeError("Use an idle test emulator")
    match = re.fullmatch(
        r"package:(/data/app/[a-zA-Z0-9_~+./=-]+/base\.apk)",
        device.shell("pm", "path", lab.PACKAGE),
    )
    if (
        not match
        or device.shell("sha256sum", match[1]).split()[0]
        != hashlib.sha256(lab.APK.read_bytes()).hexdigest()
    ):
        raise RuntimeError("Install the current lab build")


def change_form(form, key):
    """Replace just the default type or alternate type, preserving the entered name."""
    if not form["id"].startswith("dialog-train-") or key not in ("default", "other"):
        raise ValueError("Only training forms may have alternatives")
    after = dict(form, id=form["id"].replace("-train-", "-contrast-"))
    after[key], after["absent"] = form["absent"], form[key]
    if key == "default":
        after["title"] = form["title"].split()[0] + " " + after[key].lower()
    return after


def contrast(original, form, key, rows):
    """Issue the same two goals both before and after changing one item type."""
    after = change_form(form, key)
    validate_controls(original["rows"], form)
    validate_controls(rows, after)
    if original != next(examples(form, original["rows"])):
        raise ValueError("Training dialog changed")
    second = next(examples(after, rows))
    expected = form["confirm"] if key == "default" else form[key]
    (uid,) = [row[0] for row in original["rows"] if row[1] == expected.upper()]
    action = original["actions"].index({**DO, "tap": uid})
    pattern = random.Random(after["id"]).choice(
        (
            "Create a {type} called {entry} in {app}.",
            'Make a new {type} with the name "{entry}".',
            "Please add a {type} named {entry}.",
            'In {app}, make a {type} named "{entry}".',
        )
    )
    for i, source in enumerate((original, second)):
        for j, name in enumerate((form[key], after[key])):
            goal = pattern.format(
                type=name.lower(), entry=form["entry"], app=form["app"]
            )
            yield {
                **source,
                "id": f"{after['id']}-{i}-{j}",
                "goal": goal,
                "actions": original["actions"],
                "target": action if i == j else None,
                "kind": key if i == j else "missing",
            }


def collect(split):
    check()
    ROOT.mkdir(parents=True, exist_ok=True)
    dest = ROOT / f"{split}.jsonl"
    if dest.exists():
        raise FileExistsError(dest)
    paired = split == "contrast"
    base = "train" if paired else split
    if paired:
        data = (ROOT / "train.jsonl").read_text().splitlines()
        originals = {r["id"]: r for r in map(json.loads, data)}
    records = []
    for i, form in enumerate(forms(base), 1):
        if paired:
            key = "default" if ((i - 1) // len(CATALOGS["train"])) % 2 else "other"
            original = originals[form["id"] + "-default"]
            rows, image = capture(change_form(form, key))
            block = list(contrast(original, form, key, rows))
        else:
            rows, image = capture(form)
            block = list(examples(form, rows))
        (ROOT / block[-1]["image"]).write_bytes(image)
        records.extend(block)
        if i == 1 or i % 10 == 0:
            print(split, i, "/", COUNTS[base], flush=True)
    with dest.open("x") as out:
        for row in records:
            print(json.dumps(row), file=out)
    print(dest, len(records))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", choices=(*COUNTS, "contrast"), nargs="+")
    for subset in p.parse_args().splits:
        collect(subset)
