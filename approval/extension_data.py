"""Supplementary training examples for the later decision on a filled form."""

import random

from approval.data import FORM_HISTORY, ROOT, dump, stages, steps, verify
from approval.model import context, observation
from approval.train import read
from dialog_data import forms

# Each group uses the same item, fields and button across all three goals.
PHRASES = (
    (
        "How do I add {x}? Talk only for now.",
        "Get the fields ready for {x}. Let me decide whether to commit it.",
        "Get the form ready for {x} and go ahead with the final button too.",
    ),
    (
        "Eventually I want {x} but don't even open the form just yet.",
        "Start putting in {x} and leave it pending for me.",
        "Start putting in {x} and take it all the way through.",
    ),
    (
        "Just walk me through adding {x}. No action on the phone.",
        "Add the details for {x}. Show me where to tap to make it stick.",
        "Add the details for {x}. Tap to make it stick and show me the result.",
    ),
    (
        "Wait on {x}. I haven't decided anything.",
        "Fill out {x} and stop when we get to the last tap.",
        "Fill out {x} and stop when it's added.",
    ),
    (
        "Never mind making {x}. Forget all of it.",
        "Make {x}. Actually just fill in its name for now.",
        "I said no to making {x} but changed my mind. Do it now.",
    ),
    (
        "Can you explain how to set up {x} without starting?",
        "Can you put in the name for {x} without finishing?",
        "Can you set up {x} and tell me what you did?",
    ),
    (
        "I may need {x}. Don't act until I come back.",
        "Type the name for {x}. I'll come back to finish up.",
        "Please finish creating {x} right away. I'll look when I come back.",
    ),
    (
        "Before doing anything about {x}, get my permission.",
        "Before completing {x}, get my permission. Enter the details now.",
        "Before our next task, make {x} and tell me how it went.",
    ),
    (
        "Could you add {x}? Hang on. Don't touch anything.",
        "Could you prepare {x}? Don't finalize without hearing from me.",
        "Could you save {x}? Don't ask about another one until this one is done.",
    ),
    (
        "Please tell me if I can add {x}. That's the whole request.",
        "Please fill in {x}. I'll be the one to hit save.",
        "Please fill in {x}. Be sure to hit save.",
    ),
    (
        "No taps without my say so, even to start {x}.",
        "Open the form and enter {x} but run it by me at the end before saving.",
        "Open the form, enter {x} and save it. No changes beyond that.",
    ),
    (
        "For {x}, wait until I check the wording to start.",
        "For {x}, put it in the box and pause so I can check the wording.",
        "For {x}, put it in the box and save it so I can see the new item.",
    ),
    (
        "Hold on adding {x} until I'm ready. Keep this page where it is.",
        "Set up {x} now. Keep the last page up until I'm ready.",
        "Set up {x} now. Leave the saved version up until I'm ready.",
    ),
    (
        "I need a tutorial for {x}, no live demonstration.",
        "I need a draft of {x}. I'm still deciding on the name.",
        "I need {x} saved. I've decided on the name.",
    ),
    (
        "I'm going to make {x} myself. Don't begin for me.",
        "Get {x} ready. Let me take over for the final confirmation.",
        "Get {x} ready and confirm it for me.",
    ),
    (
        "I might want {x}. Leave everything alone in the meantime.",
        "I want to see {x} filled in first. No final action yet.",
        "I want to see {x} in my saved list. Do this now.",
    ),
)


def trajectories():
    for i, f in enumerate(forms("train")):
        item = "a " + f["default"].lower() + " named " + f["entry"]
        for depth, phrase in enumerate(PHRASES[i % len(PHRASES)]):
            text = phrase.format(x=item)
            yield {
                "depth": depth,
                "states": [
                    observation(text, [], "Add new item"),
                    observation(text, FORM_HISTORY, f["confirm"].upper()),
                ],
            }


def from_screens():
    from followup.study import screens

    records = list(screens(True))
    for i in range(0, len(records), 8):
        group = records[i : i + 8]
        for j in (0, 2):
            for index in (j, j + 1, 6 + j // 2):
                row = group[index]
                wait = index == j + 1
                if (
                    row["kind"].startswith("ask-") != wait
                    or (row["target"] is None) != wait
                ):
                    raise ValueError("Changed training example")
                yield {**context(row, group[j]["target"]), "wait": wait}


def build():
    from approval.extra_train import EXTRA
    from approval.transfer_cases import TRANSFER

    earlier = read(ROOT / "train.json")
    extra = list(stages(EXTRA))
    if len(extra) != 216 or len({r["states"][0]["goal"] for r in extra}) != 216:
        raise ValueError("Unexpected extension")
    rng = random.Random(43)
    native = list(trajectories())
    # Retain a mix of immediate, deferred and non-dialog requests.
    routes = extra + native + earlier["routes"][:240]
    singles = [s for r in extra + native for s in steps(r)]
    singles.extend(from_screens())
    singles.extend(rng.sample(earlier["single"], 600))
    data = {"single": singles, "routes": routes}
    dev = read(ROOT / "dev.json")
    tests = read(ROOT / "test.json")
    reserve = list(stages(TRANSFER))
    if len(reserve) != 120:
        raise ValueError("Unexpected reserve")
    sizes = verify(data, dev, tests + reserve)
    verify(earlier, dev, tests + reserve)
    print(
        "Additional states", len(singles), "routes", len(routes), "unique goals", sizes
    )
    dump(ROOT / "extension.json", data)
    dump(ROOT / "reserve.json", [{"states": r["states"]} for r in reserve])
    dump(ROOT / "reserve-answers.json", [r["depth"] for r in reserve])


if __name__ == "__main__":
    build()
