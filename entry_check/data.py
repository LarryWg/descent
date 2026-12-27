"""Build matched demonstrations without including the evaluation dialogs."""

import random
import re
from pathlib import Path

import dialog_data
from approval.data import dump
from approval.screens import requests
from approval.train import read
from confirmation.data import ADJECTIVES, NOUNS, simulated
from confirmation.grounding import candidate
from confirmation.model import contains

ROOT = Path("runs/consent_runpod")
OLD = Path("runs/confirm_runpod/optimization.json")
SPECIES = [
    "Egret",
    "Magpie",
    "Plover",
    "Cricket",
    "Owl",
    "Falcon",
    "Juniper",
    "Tulip",
    "Heron",
    "Petrel",
    "Clover",
    "Lilac",
    "Camellia",
    "Aspen",
    "Willow",
    "Quartz",
    "Pebble",
    "Birch",
    "Finch",
    "Vine",
    "Comet",
    "Brook",
    "Fern",
    "Indigo",
    "Rocket",
    "Sparrow",
]
DEV_NAMES = [
    "Quail",
    "Cormorant",
    "Harrier",
    "Lark",
    "Parrot",
    "Koala",
    "Coyote",
    "Gerbil",
    "Moose",
    "Otter",
    "Puffin",
    "Badger",
    "Wren",
    "Cardinal",
    "Raven",
    "Osprey",
]
DEV_WORDS = [
    "Dawn",
    "Dusk",
    "Moon",
    "Sunrise",
    "Hillside",
    "Meadow",
    "Horizon",
    "Pumpkin",
    "Stone",
    "Coastline",
    "Dandelion",
    "Foxtail",
    "Ocean",
    "Summit",
    "Planet",
    "Peony",
]


def fill(phrase, name, kind, button):
    return phrase.format(name=name, kind=kind.lower(), button=button)


def replace_value(goal, old, new):
    return re.sub(
        r"(?<!\w)" + re.escape(old) + r"(?!\w)",
        lambda _: new,
        goal,
        flags=re.IGNORECASE,
    )


def variants(spec, rows, hold, act, head, tail):
    a, b = requests(spec, rows, hold, act)
    first = spec["default"]
    other = spec["other"]
    name = spec["entry"]
    (uid,) = [r[0] for r in rows if r[1] == other.upper()]
    (secondary,) = [
        i for i, action in enumerate(b["actions"]) if action.get("tap") == uid
    ]

    def switch(goal):
        changed = replace_value(goal, first, other.lower())
        if spec["confirm"] in ("Save", "Add", "Create"):
            changed = changed.replace('"' + spec["confirm"] + '"', '"' + other + '"')
        return changed

    for kind, goal, label in (
        ("hold", hold, None),
        ("act", act, b["target"]),
        ("left", replace_value(act, name, head + " " + name), None),
        ("right", replace_value(act, name, name + " " + tail), None),
        ("other", switch(act), secondary),
        ("hold_other", switch(hold), None),
    ):
        obs = {k: a[k] for k in ("app", "history", "rows", "actions")}
        yield {"kind": kind, "input": dict(obs, goal=goal), "target": label}


def name_pool(rng, training):
    if not training:
        names = [x + " " + y for x in DEV_WORDS for y in DEV_NAMES]
    else:
        names = []
        for word in sorted(set(SPECIES)):
            for a in ADJECTIVES:
                names.extend(
                    [a + " " + word, a + word, a + " " + word + " " + rng.choice(NOUNS)]
                )
    rng.shuffle(names)
    return names


def rows_for(templates, copies, split, names, rng):
    training = split != "dev"
    catalogs = dialog_data.CATALOGS["train" if training else "dev"]
    extra = SPECIES if training else DEV_NAMES
    for i, pair in enumerate(templates):
        for j in range(copies):
            app = rng.choice(list(catalogs))
            options = [
                w for w in catalogs[app].split() if not contains(" ".join(pair), w)
            ]
            primary, other = rng.sample(options, 2)
            entry = names.pop()
            while (
                primary.casefold() in entry.casefold().split()
                or other.casefold() in entry.casefold().split()
            ):
                entry = names.pop()
            spec = {
                "app": app,
                "default": primary,
                "other": other,
                "title": rng.choice(("New ", "Create ", "Add ")) + primary.lower(),
                "id": f"consent-{split}-{entry.replace(' ', '-')}",
                "entry": entry,
                "variant": rng.randrange(2),
                "confirm": rng.choice(("Create", "Add", "OK", "Save")),
            }
            hold, act = [fill(t, entry, primary, spec["confirm"]) for t in pair]
            left, right = rng.sample(extra, 2)
            for row in variants(spec, simulated(spec), hold, act, left, right):
                if row["kind"] in ("other", "hold_other"):
                    key = int(row["kind"] == "other")
                    row["input"]["goal"] = fill(pair[key], entry, other, other.upper())
                if training and row["kind"] in (
                    "hold_other",
                    "left" if (i + j) % 2 else "right",
                ):
                    continue
                match = candidate(row["input"])
                if match is None or row["target"] not in (None, match):
                    raise ValueError(f"Check training grounding {row}")
                yield {k: row[k] for k in ("input", "target")}


def build():
    from approval.form_training import FORM_TRAIN
    from entry_check.demonstrations import DEMONSTRATIONS
    from entry_check.development import DEVELOPMENT

    ROOT.mkdir(exist_ok=True, parents=True)
    rng = random.Random(612)
    pairs = list(DEMONSTRATIONS)
    if len(pairs) != 120 or len(DEVELOPMENT) != 40 or len(FORM_TRAIN) != 112:
        raise ValueError("Unexpected number of templates")
    rng.shuffle(pairs)
    reuse = list(FORM_TRAIN)
    prior_rng = random.Random(316)
    prior_rng.shuffle([a + " " + b for a in ADJECTIVES for b in NOUNS])
    prior_rng.shuffle(reuse)
    previous = read(OLD)
    used = {
        r["input"]["rows"][1][1].casefold()
        for split in previous.values()
        for r in split
    }
    names = [name for name in name_pool(rng, True) if name.casefold() not in used]
    data = {}
    for key, fresh, older in (
        ("sft", pairs[:96], reuse[:88]),
        ("reward", pairs[96:], reuse[88:]),
    ):
        data[key] = list(rows_for(fresh, 5, key, names, rng))
        data[key].extend(rows_for(older, 2, key, names, rng))
    dev_names = name_pool(rng, False)
    data["dev"] = list(rows_for(DEVELOPMENT, 1, "dev", dev_names, rng))
    data["dev"].extend(previous["dev"])
    seen = set()
    for split, expected in [("sft", 2624), ("reward", 672), ("dev", 440)]:
        records = data[split]
        goals = {" ".join(r["input"]["goal"].casefold().split()) for r in records}
        if len(records) != expected or goals & seen or len(goals) != len(records):
            raise ValueError(f"Repeated or missing {split} input")
        seen.update(goals)
        print(
            split,
            len(records),
            "requested",
            sum(r["target"] is not None for r in records),
        )
    dump(ROOT / "study.json", data)


if __name__ == "__main__":
    build()
