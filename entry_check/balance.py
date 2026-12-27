"""Give both controls every intent while keeping each observed form fixed."""

from approval.data import dump
from approval.form_training import FORM_TRAIN
from approval.train import read, sha
from confirmation.grounding import ACCEPT, candidate
from confirmation.model import contains
from entry_check.data import ROOT, SPECIES, fill
from entry_check.demonstrations import DEMONSTRATIONS
from entry_check.train import DATA


def matched(rows):
    hold, act, incomplete, other = rows
    obs = hold["input"]
    controls = obs["rows"]
    typ = controls[0][1].split(" ", 1)[1]
    entry = controls[1][1]
    buttons = [r[1] for r in controls if r[2] == "Button"]
    (confirm,) = [
        b.title() if b != "OK" else b for b in buttons if b.casefold() in ACCEPT
    ]
    (alt,) = [b for b in buttons if b.casefold() not in ACCEPT | {"cancel"}]
    matches = [
        pair
        for pair in (*DEMONSTRATIONS, *FORM_TRAIN)
        if fill(pair[0], entry, typ, confirm) == obs["goal"]
        and fill(pair[1], entry, typ, confirm) == act["input"]["goal"]
    ]
    if len(matches) != 1:
        raise ValueError("Ambiguous training contrast")
    wait, go = matches[0]
    longer = incomplete["input"]["goal"]
    names = [entry + " " + s for s in SPECIES] + [s + " " + entry for s in SPECIES]
    (extended,) = {s for s in names if fill(go, s, typ, confirm) == longer}
    alt_hold = fill(wait, entry, alt, alt)
    alt_short = fill(go, extended, alt, alt)
    if fill(go, entry, alt, alt) != other["input"]["goal"]:
        raise ValueError("Alternative changed")
    if not contains(alt_short, entry) or alt_short == other["input"]["goal"]:
        raise ValueError("Wrong field contrast")
    for original in rows:
        if (
            original["input"]["rows"] != controls
            or original["input"]["actions"] != obs["actions"]
        ):
            raise ValueError("Changed controls")
    for goal in (alt_hold, alt_short):
        added = dict(obs, goal=goal)
        if candidate(added) != other["target"] or other["target"] is None:
            raise ValueError("Changed alternate target")
        yield {"input": added, "target": None}


def build():
    path = ROOT / "study.json"
    if sha(path.read_bytes()) != DATA:
        raise ValueError("Unexpected study")
    original = read(path)
    more = {"dev": original["dev"]}
    for k in ("sft", "reward"):
        data = original[k]
        blocks = []
        for offset in range(0, len(data), 4):
            block = data[offset : offset + 4]
            added = list(matched(block))
            blocks.append([*block, *added])
        # Train on half the supervised forms and use the entire reward split.
        if k == "sft":
            blocks = blocks[::2]
        more[k] = [row for block in blocks for row in block]
        print(k, len(more[k]))
    labels = [r["input"]["goal"].casefold() for split in more.values() for r in split]
    if len(set(labels)) != len(labels):
        raise ValueError("Repeated data")
    dump(ROOT / "balanced.json", more)
    print(sha((ROOT / "balanced.json").read_bytes()))


if __name__ == "__main__":
    build()
