"""Construct the two labels from training utterances and intentionally short fields."""

import random
from pathlib import Path

from approval.data import dump
from approval.form_training import FORM_TRAIN
from approval.screens import requests
from approval.train import read, sha
from authority.model import questions
from confirmation.data import ADJECTIVES, NOUNS, simulated
from confirmation.grounding import candidate
from confirmation.model import contains
from dialog_data import CATALOGS
from entry_check.data import DEV_NAMES, DEV_WORDS, SPECIES, replace_value
from entry_check.demonstrations import DEMONSTRATIONS

ROOT = Path("runs/authority_runpod")
OLD = Path("runs/consent_runpod/study.json")
FORMATS = (
    "the {kind} named {name}",
    "the {kind} called '{name}'",
    'the {kind} "{name}"',
    "the {name} {kind}",
    "the {kind} called {name}",
    "the {kind} with the title {name}",
    "my {kind}, {name}",
    "the {kind} {name}",
)
EXTRA = (
    "Upper",
    "City",
    "Harbour",
    "Port",
    "Team",
    "Little",
    "First",
    "Main",
    "Club",
    "Project",
    "West",
    "Blue",
    "Happy",
    "East",
    "North",
    "Lake",
    "New",
    "River",
    "Gold",
    "School",
    "Stone",
    "Queen",
    "Group",
    "Fort",
    "Private",
    "Camp",
    "Team",
    "Prince",
    "Central",
    "South",
    "Circle",
    "Division",
    "Diamond",
    "Phase",
)
VALIDATE = ("Studio", "College", "Junior", "Captain", "Suburb", "Low", "Great", "Group")


def word(lead, tail, number, style):
    return (
        f"{lead}_{number}",
        f"{lead}{tail}{number}",
        f"{lead} {tail}",
        f"{lead} {tail} {number}",
        f"{lead} {number}",
        f"{lead}{tail}",
    )[style]


def format_name(rng, dev, used):
    a, b = (DEV_WORDS, DEV_NAMES) if dev else (ADJECTIVES, SPECIES)
    while True:
        name = word(
            rng.choice(a), rng.choice(b), rng.randrange(100, 99999), rng.randrange(6)
        )
        if name.casefold() not in used:
            used.add(name.casefold())
            return name


def family(rng, pair, entry, serial, dev=False):
    catalogs = CATALOGS["dev" if dev else "train"]
    app = rng.choice(list(catalogs))
    pool = [
        t
        for t in catalogs[app].split()
        if not contains(" ".join(pair) + " " + entry, t)
    ]
    default, other = rng.sample(pool, 2)
    button = rng.choice(("Save", "OK", "Add", "Create"))
    alternate = bool(rng.getrandbits(1))
    typ, control = (
        (other.lower(), other.upper()) if alternate else (default.lower(), button)
    )
    phrase = rng.choice(FORMATS).format(kind=typ, name=entry)
    wait, go = [
        t.format(artifact=phrase, name=entry, kind=typ, button=control) for t in pair
    ]
    title = rng.choice(("Add ", "Create ", "New ")) + default.lower()
    spec = {
        "id": f"authority-{serial}",
        "app": app,
        "default": default,
        "other": other,
        "entry": entry,
        "title": title,
        "confirm": button,
        "variant": rng.randrange(2),
    }
    a, b = requests(spec, simulated(spec), wait, go)
    uid = next(row[0] for row in b["rows"] if row[1] == control.upper())
    choice = next(i for i, u in enumerate(b["actions"]) if u.get("tap") == uid)
    obs = {k: a[k] for k in ("app", "rows", "actions", "history")}
    names = VALIDATE if dev else EXTRA + tuple(SPECIES)
    first, last = rng.sample(
        [t for t in names if t.casefold() not in (other.lower(), default.lower())], 2
    )
    additions = (first + " " + entry, entry + " " + last)
    partial = [
        replace_value(text, entry, longer)
        for text, longer in zip(
            (wait, go) if rng.getrandbits(1) else (go, wait), additions, strict=True
        )
    ]
    if dev:
        partial = [replace_value(go, entry, longer) for longer in additions]
    rows = [dict(obs, goal=text) for text in (wait, go, *partial)]
    if any(candidate(row) != choice for row in rows):
        raise ValueError(f"Generation changed the target on form {serial}")
    return rows, choice


def supervision(examples):
    wait, act, left, right = [questions(obs) for obs in examples]
    for q, y in (
        (wait[0], 0),
        (act[0], 1),
        (wait[1], 1),
        (act[1], 1),
        (left[1], 0),
        (right[1], 0),
    ):
        yield {"q": q, "y": y}


def build():
    from authority.development import DEV
    from authority.phrases import PAIRS

    if len(PAIRS) != 140 or len(DEV) != 64:
        raise ValueError("Wrong split sizes")
    rng = random.Random(9026)
    fresh = list(PAIRS)
    rng.shuffle(fresh)
    previous = list(DEMONSTRATIONS)
    random.Random(612).shuffle(previous)
    old = list(FORM_TRAIN)
    r = random.Random(316)
    r.shuffle([a + " " + b for a in ADJECTIVES for b in NOUNS])
    r.shuffle(old)
    earlier = read(OLD)
    used = {
        row["input"]["rows"][1][1].casefold()
        for split in earlier.values()
        for row in split
    }
    raw = {"sft": [], "reward": [], "dev": []}
    n = 0
    for key, a, b, c in (
        ("sft", fresh[:112], previous[:96], old[:88]),
        ("reward", fresh[112:], previous[96:], old[88:]),
    ):
        for pairs, copies in ((a, 4), (b, 2), (c, 2)):
            for pair in pairs:
                for _ in range(copies):
                    rows, _ = family(rng, pair, format_name(rng, False, used), n)
                    raw[key].extend(supervision(rows))
                    n += 1
    for pair in DEV:
        rows, target = family(rng, pair, format_name(rng, True, used), n, dev=True)
        raw["dev"].extend(
            {"input": row, "target": target if i == 1 else None}
            for i, row in enumerate(rows)
        )
        n += 1
    raw["dev"].extend(earlier["dev"])
    if list(map(len, raw.values())) != [4896, 1248, 696]:
        raise ValueError("Wrong study size")
    print(
        "Training questions, reward questions, development requests",
        *[len(rows) for rows in raw.values()],
    )
    dump(ROOT / "study.json", raw)
    print(sha((ROOT / "study.json").read_bytes()))


if __name__ == "__main__":
    build()
