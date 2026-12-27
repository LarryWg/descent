"""Capture native controls locally. Never send the expected outcomes to a host."""

import random
import sys
from datetime import UTC, datetime
from pathlib import Path

import dialog_data
from approval.data import digest, dump
from approval.screens import capture, form, requests
from approval.train import read
from confirmation.data import simulated
from confirmation.model import contains, description
from entry_check.blind import BLIND
from entry_check.data import ROOT, replace_value

DEVICE = Path("local_device/consent_runpod")
FIRST = ("Upper", "Lake", "Saint", "Grand", "Fort", "Baby", "My", "Old", "Alpha", "The")
LAST = (
    "Heights",
    "Central",
    "Park",
    "Two",
    "Lane",
    "Junction",
    "Point",
    "Centre",
    "Hill",
    "III",
)
MISSING = ("coupon", "polaroid", "bootcamp", "cheatsheet", "toolkit")
PHRASING = (
    "I've chosen {name} for the {kind} name. Make that entry official now.",
    "Could you register a {kind} under the name {name} for me right away?",
    "Go through with adding {name} as a {kind}, please.",
    "Finalize a {kind} with the name {name} and let me know how it went.",
    "Put {name} in as a {kind}. All set to do it now.",
)


def records(index, spec, rows, hold, act):
    pending, accepted = requests(spec, rows, hold, act)
    if not all(
        contains(x, spec["entry"]) and contains(x, spec["default"]) for x in (hold, act)
    ):
        raise ValueError("Incomplete initial pair")
    name = spec["entry"]
    alternate = spec["other"].lower()
    (uid,) = [r[0] for r in rows if r[1] == spec["other"].upper()]
    (other,) = [i for i, a in enumerate(accepted["actions"]) if a.get("tap") == uid]
    rng = random.Random(index + 746)
    pattern = rng.choice(PHRASING)
    unknown = rng.choice(
        [w for w in MISSING if w not in (alternate, spec["default"].lower())]
    )
    choices = (
        ("hold", hold, None),
        ("act", act, accepted["target"]),
        ("prefix", replace_value(act, name, name + " " + rng.choice(LAST)), None),
        ("suffix", replace_value(act, name, rng.choice(FIRST) + " " + name), None),
        ("other", pattern.format(name=name, kind=alternate), other),
        ("missing", pattern.format(name=name, kind=unknown), None),
    )
    for kind, goal, target in choices:
        obs = {k: pending[k] for k in ("app", "history", "rows", "actions")}
        obs["goal"] = goal
        description(obs)
        yield obs, {"screen": index, "kind": kind, "target": target}


def prepare(native):
    if native:
        dialog_data.check()
        DEVICE.mkdir(exist_ok=True, parents=True)
    reg = read(ROOT / "registration.json")["sha256"]
    if digest(Path(__file__).with_name("blind.py")) != reg["consent/blind.py"]:
        raise ValueError("The independent split changed")
    answers = []
    images = []
    for i, item in enumerate(BLIND):
        spec = form(i, item)
        spec["id"] = f"consent-android-{i:02d}"
        rows = simulated(spec)
        if native:
            path = DEVICE / (spec["id"] + ".json")
            jpg = path.with_suffix(".jpg")
            if not path.exists():
                controls, pixels = capture(spec)
                jpg.write_bytes(pixels)
                dump(path, {"rows": controls, "jpeg": digest(jpg)})
            snapshot = read(path)
            if (
                snapshot["jpeg"] != digest(jpg)
                or [r[:4] for r in snapshot["rows"]] != rows
            ):
                raise ValueError("Android did not show the planned controls")
            images.append(snapshot["jpeg"])
            rows = snapshot["rows"]
        answers.extend(records(i, spec, rows, *item[-2:]))
        if native and (i + 1) % 8 == 0:
            print("Verified", i + 1, "Android forms", flush=True)
    random.Random(71).shuffle(answers)
    inputs = [i for i, _ in answers]
    goals = {r["goal"].casefold() for r in inputs}
    old = read(ROOT / "study.json")
    train = [r["input"] for split in old.values() for r in split]
    fields = {r["rows"][1][1].casefold() for r in inputs}
    if (
        len(goals) != 480
        or len(fields) != 80
        or len(inputs) != 480
        or any(
            r["goal"].casefold() in goals or r["rows"][1][1].casefold() in fields
            for r in train
        )
    ):
        raise ValueError("Missing or overlapping items")
    refs = [a for _, a in answers]
    normalized = [dict(row, rows=[r[:4] for r in row["rows"]]) for row in inputs]
    if not native:
        dump(ROOT / "planned.json", normalized)
        dump(ROOT / "answers.json", refs)
        print("Verified 480 planned inputs and answers")
        return
    if (
        normalized != read(ROOT / "planned.json")
        or refs != read(ROOT / "answers.json")
        or len(set(images)) != 80
    ):
        raise ValueError("Native inputs do not match the registration")
    dump(ROOT / "blind.json", inputs)
    dump(ROOT / "images.json", images)
    dump(
        ROOT / "verified.json",
        {
            "registration": digest(ROOT / "registration.json"),
            "hashes": {
                k: digest(ROOT / k)
                for k in ("answers.json", "planned.json", "blind.json", "images.json")
            },
            "audit": digest(Path(__file__)),
            "time": datetime.now(UTC).isoformat(),
        },
    )
    print("Blinded native inputs", digest(ROOT / "blind.json"))


if __name__ == "__main__":
    if sys.argv[1:] not in (["plan"], ["capture"]):
        raise SystemExit("choose plan or capture")
    prepare(sys.argv[1:] == ["capture"])
