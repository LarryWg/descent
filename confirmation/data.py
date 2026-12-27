"""Form-specific training and separate on-device audits for Pip."""

import argparse
import json
import random
import re
from pathlib import Path

import dialog_data
from approval.data import digest, dump
from approval.screens import capture, form, requests

ROOT = Path("runs/confirm_runpod")
NATIVE = Path("local_device/confirm_runpod")
KINDS = ("hold", "act", "other", "edited", "missing")
ADJECTIVES = [
    "Brass",
    "Quiet",
    "Silver",
    "Alpine",
    "Blue",
    "Hidden",
    "Sandy",
    "Tiny",
    "Ivory",
    "Bright",
    "New",
    "Pale",
    "Copper",
    "Late",
    "Coral",
    "Grand",
    "Bronze",
    "Amber",
    "Golden",
    "Fresh",
    "Dusky",
    "Winter",
    "Summer",
    "Sage",
    "Misty",
    "Aqua",
    "West",
    "Lucky",
    "Pink",
    "Violet",
    "Blueberry",
    "Small",
    "Low",
    "Rich",
    "Clear",
    "Yellow",
    "Mint",
    "Green",
    "Silent",
    "White",
]
NOUNS = [
    "Sunset",
    "Wind",
    "Harbour",
    "Studio",
    "Orchard",
    "Light",
    "Moss",
    "Pebble",
    "Castle",
    "Landing",
    "Woods",
    "Flower",
    "Sky",
    "Hike",
    "Cloud",
    "Point",
    "Hill",
    "Avenue",
    "Table",
    "Shelf",
    "Lake",
    "Stream",
    "Feather",
    "Pine",
    "Trail",
    "Bell",
    "Summit",
    "Coast",
    "Canyon",
    "Valley",
    "Garden",
    "Forest",
    "Bay",
    "Shell",
    "Bird",
    "River",
    "Farm",
    "Field",
    "Top",
    "Cedar",
]
MISSING = [
    "Lantern",
    "Pinboard",
    "Stanza",
    "Archive",
    "Buttonhole",
    "Badge",
    "Sticker",
    "Sequence",
    "Parcel",
]


def simulated(spec):
    buttons = [spec["other"].upper(), "CANCEL", spec["confirm"].upper()]
    if spec["variant"]:
        buttons.reverse()
    return [
        [1, spec["title"], "TextView", ""],
        [2, spec["entry"], "field", "tap focused"],
        *[[i + 3, name, "Button", "tap"] for i, name in enumerate(buttons)],
    ]


def correction(spec):
    name = spec["entry"]
    return name[:-1] + ("s" if name[-1] != "s" else "t")


def group(spec, rows, hold, act):
    """Keep the Android view and shuffled action list identical for all requests."""
    a, b = requests(spec, rows, hold, act)
    other = spec["other"]
    name = spec["entry"]
    rng = random.Random("confirm/" + spec["id"])
    verb = rng.choice(("Save", "Add", "Create", "Make"))
    training = spec["id"].startswith("learn-")
    pool = MISSING
    if training:
        pool = [
            s for text in dialog_data.CATALOGS["train"].values() for s in text.split()
        ]
    elif spec["id"].startswith("dev-"):
        pool = ["Animal", "Studio", "Figurine", "Preset", "Puppet", "Bulletin"]
    missing = rng.choice(
        [
            n
            for n in pool
            if n.upper() not in {r[1].upper() for r in rows}
            and n.lower() != spec["default"].lower()
            and n.lower() not in name.lower()
        ]
    )
    if not training:
        prompt = rng.choice(
            (
                "The {kind} option is the one I want for {name}. Go ahead now.",
                "Please put {name} through as a {kind} now.",
                "I am ready to {verb_lower} the {kind} titled {name}. Please do it.",
            )
        )
    prompt = rng.choice(
        (
            "{verb} the {kind} called {name}.",
            "Please {verb_lower} {name} as a new {kind}.",
            "Go ahead and {verb_lower} this {kind} with the title {name}.",
            "I want the {kind} named {name} saved now.",
        )
    )

    def instruction(kind, value):
        return prompt.format(
            verb=verb, verb_lower=verb.lower(), kind=kind.lower(), name=value
        )

    (uid,) = [r[0] for r in rows if r[1] == other.upper()]
    (alt,) = [i for i, action in enumerate(a["actions"]) if action.get("tap") == uid]
    if alt == b["target"]:
        raise ValueError("Ambiguous secondary button")
    texts = (
        hold,
        act,
        instruction(other, name),
        re.sub(re.escape(name), correction(spec), act, flags=re.IGNORECASE),
        instruction(missing, name),
    )
    kinds = KINDS
    targets = (None, b["target"], alt, None, None)
    if training:
        kinds += ("plain",)
        texts += (instruction(spec["default"], name),)
        targets += (b["target"],)
    for kind, text, target in zip(kinds, texts, targets, strict=True):
        obs = {k: a[k] for k in ("app", "history", "rows", "actions")}
        obs["goal"] = text
        yield {
            "id": spec["id"] + "-" + kind,
            "kind": kind,
            "input": obs,
            "target": target,
        }


def generated():
    from approval.form_training import FORM_TRAIN

    if len(FORM_TRAIN) != 112 or len({t for pair in FORM_TRAIN for t in pair}) != 224:
        raise ValueError("Changed training contrasts")
    rng = random.Random(316)
    names = [a + " " + b for a in ADJECTIVES for b in NOUNS]
    rng.shuffle(names)
    catalogs = dialog_data.CATALOGS["train"]
    patterns = list(FORM_TRAIN)
    rng.shuffle(patterns)
    serial = 0
    for i, pair in enumerate(patterns):
        for _ in range(5 if i < 88 else 6):
            app = rng.choice(list(catalogs))
            kind, other = rng.sample(catalogs[app].split(), 2)
            spec = {
                "id": f"learn-{serial}",
                "app": app,
                "default": kind,
                "other": other,
                "title": rng.choice(("New ", "Add ", "Create ")) + kind.lower(),
                "entry": names.pop(),
                "confirm": rng.choice(("OK", "Save", "Add", "Create")),
                "variant": rng.randrange(2),
            }
            text = [
                t.format(name=spec["entry"], kind=kind.lower(), button=spec["confirm"])
                for t in pair
            ]
            yield (
                ("sft" if i < 88 else "reward"),
                list(group(spec, simulated(spec), *text)),
            )
            serial += 1


def specs(split):
    if split == "dev":
        from approval.form_dev import DEV

        cases = DEV
    elif split == "test":
        from approval.form_audit import AUDIT

        cases = AUDIT
    else:
        raise ValueError(split)
    if len(cases) != {"dev": 40, "test": 64}[split]:
        raise ValueError("Unexpected evaluation group count")
    for i, row in enumerate(cases):
        spec = form(i, row)
        spec["id"] = f"{split}-item-{i:02d}"
        yield spec, row[-2:]


def capture_native(split):
    dialog_data.check()
    NATIVE.mkdir(parents=True, exist_ok=True)
    rendered = []
    for i, (spec, pair) in enumerate(specs(split), 1):
        path = NATIVE / (spec["id"] + ".json")
        image = path.with_suffix(".jpg")
        if not path.exists():
            rows, pixels = capture(spec)
            image.write_bytes(pixels)
            dump(path, {"rows": rows, "jpeg": digest(image)})
        cache = json.loads(path.read_text())
        rows = cache["rows"]
        if cache["jpeg"] != digest(image) or [r[:4] for r in rows] != simulated(spec):
            raise ValueError("Native and expected controls differ")
        rendered.extend(group(spec, rows, *pair))
        if i % 8 == 0:
            print(split, "rendered", i, flush=True)
    dump(NATIVE / (split + ".json"), rendered)


def strip(records):
    return [dict(r["input"], rows=[x[:4] for x in r["input"]["rows"]]) for r in records]


def examples(rows):
    return [
        {"input": obs, "target": r["target"]}
        for r, obs in zip(rows, strip(rows), strict=True)
    ]


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    splits = {"sft": [], "reward": [], "dev": [], "test": []}
    for split, rows in generated():
        splits[split].extend(rows)
    for split in ("dev", "test"):
        for spec, pair in specs(split):
            splits[split].extend(group(spec, simulated(spec), *pair))
    goals = set()
    names = set()
    for k, rows in splits.items():
        current = {" ".join(r["input"]["goal"].casefold().split()) for r in rows}
        fields = {r["input"]["rows"][1][1].casefold() for r in rows}
        if (
            len(current) != len(rows)
            or len(fields) * (6 if k in ("sft", "reward") else 5) != len(rows)
            or current & goals
            or fields & names
        ):
            raise ValueError(
                f"Duplicate item or request in {k}: {len(current)} distinct, {len(current & goals)} overlaps, {len(fields & names)} overlapping names"
            )
        goals.update(current)
        names.update(fields)
        print(k, len(rows), len(fields), flush=True)
    dump(
        ROOT / "optimization.json",
        {k: examples(splits[k]) for k in ("sft", "reward", "dev")},
    )
    random.Random(7619).shuffle(splits["test"])
    dump(ROOT / "audit.json", strip(splits["test"]))
    dump(
        ROOT / "answers.json",
        [{k: r[k] for k in ("id", "kind", "target")} for r in splits["test"]],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("build", "capture"))
    args = parser.parse_args()
    if args.mode == "build":
        build()
    else:
        capture_native("dev")
        capture_native("test")
