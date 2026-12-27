"""Compare identical instructions across alternative controls and name styles."""

import random
from copy import deepcopy

from approval.data import digest, dump
from approval.train import read
from authority.audit_pairs import AUDIT
from authority.data import ROOT
from authority.model import questions
from confirmation.grounding import ACCEPT
from confirmation.model import description

EARLIER = ROOT.parent / "confirm_runpod"
NATURAL = (
    "Orchid",
    "Strawberry",
    "Mango",
    "Starling",
    "Dove",
    "Daisy",
    "Robin",
    "Bear",
)
ENDINGS = ("Valley", "Garden", "Lantern", "Village")
IDENTIFIERS = (
    "Falcon",
    "Branch",
    "Ocean",
    "Coffee",
    "Campus",
    "Grove",
    "Snowfall",
    "Cherry",
)
PATTERNS = (
    'the {kind} named "{name}"',
    "the {kind} called {name}",
    "the {kind} with the title {name}",
    "the {kind} {name}",
    "the {name} {kind}",
    "the {kind} named {name}",
)


def source_rows():
    coded = [
        obs
        for obs, y in zip(
            read(EARLIER / "prior.json"),
            read(EARLIER / "prior-truth.json"),
            strict=True,
        )
        if y["group"] == "prior-default"
    ]
    named = [
        item["screen"]
        for item, y in zip(
            read(EARLIER / "native.json"), read(EARLIER / "answers.json"), strict=True
        )
        if y["kind"] == "act"
    ]
    if len(coded) != 32 or len(named) != 64:
        raise ValueError("Wrong screen mix")
    for i, row in enumerate(coded):
        yield row, "identifier", f"{NATURAL[i % 8]} {ENDINGS[i // 8]}"
    for i, row in enumerate(named):
        yield row, "words", f"{IDENTIFIERS[i % 8]}_{7841 + 123 * i}"


def targets(record):
    name = description(record)["entry"]
    kind = record["rows"][0][1].split(" ", 1)[1].lower()
    buttons = {r[1].casefold(): r[0] for r in record["rows"] if r[2] == "Button"}
    (positive,) = buttons.keys() & ACCEPT
    (alternate,) = buttons.keys() - ACCEPT - {"cancel"}

    def choice(label):
        (index,) = [
            i for i, a in enumerate(record["actions"]) if a.get("tap") == buttons[label]
        ]
        return index

    return name, (kind, choice(positive)), (alternate, choice(alternate))


def cases(index, original, style, replacement, pair, pattern):
    name, primary, other = targets(original)
    for role, (kind, uid) in (("default", primary), ("alternative", other)):
        for permission, phrase in zip(("hold", "act"), pair, strict=True):
            for mode, field in (("native", name), ("swapped", replacement)):
                form = deepcopy(original)
                form["rows"][1][1] = field
                form["goal"] = phrase.format(
                    artifact=pattern.format(kind=kind, name=field)
                )
                reference = {
                    "screen": index,
                    "source": style,
                    "role": role,
                    "request": permission,
                    "mode": mode,
                    "target": uid if permission == "act" else None,
                }
                yield form, reference


def build():
    lock = read(ROOT / "registration.json")["sha256"]
    if any(digest(k) != v for k, v in lock.items()):
        raise ValueError("Unexpected training or audit source")
    rng = random.Random(3810)
    sources = list(source_rows())
    rng.shuffle(sources)
    output = []
    for i, ((record, style, replacement), pair) in enumerate(
        zip(sources, AUDIT, strict=True)
    ):
        output.extend(cases(i, record, style, replacement, pair, rng.choice(PATTERNS)))
    rng.shuffle(output)
    inputs = [r for r, _ in output]
    answers = [ref for _, ref in output]
    prompts = {obs["goal"].casefold() for obs in inputs}
    if len(prompts) != 768:
        raise ValueError("Missing or repeated audit prompt")
    prior = read(ROOT / "study.json")
    for key in ("sft", "reward"):
        for row in prior[key]:
            if row["q"][1].get("request", "").casefold() in prompts:
                raise ValueError("Training request leaked")
    if any(r["input"]["goal"].casefold() in prompts for r in prior["dev"]):
        raise ValueError("Development request leaked")
    print(
        "Requests without a single candidate",
        sum(questions(obs) is None for obs in inputs),
    )
    dump(ROOT / "inputs.json", inputs)
    dump(ROOT / "answers.json", answers)
    dump(
        ROOT / "audit-lock.json",
        {
            "registration": digest(ROOT / "registration.json"),
            "inputs": digest(ROOT / "inputs.json"),
            "answers": digest(ROOT / "answers.json"),
            "generator": digest(__file__),
            "sources": {
                f: digest(EARLIER / f)
                for f in (
                    "native.json",
                    "answers.json",
                    "prior.json",
                    "prior-truth.json",
                )
            },
        },
    )
    print("Inputs", len(inputs), digest(ROOT / "inputs.json"))


if __name__ == "__main__":
    build()
