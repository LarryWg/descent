"""Generate synthetic tasks. No Android identifiers, screenshots or user data."""

from __future__ import annotations

import random
import string
from dataclasses import dataclass

# App names and sentence frames stay on one side of a split.
DOMAINS = {
    "train": (
        ("Itineraries", "Letters", ("Gate", "Seat", "Zone")),
        ("Receipts", "Postbox", ("Item", "Shelf", "Order")),
        ("Library", "Outbox", ("Code", "Desk", "Floor")),
        ("Fixtures", "Memo", ("Block", "Section", "Stand")),
    ),
    "dev": (("Bookings", "Notebook", ("Berth", "Cabin", "Deck")),),
    "test": (
        ("Parcels", "Courier", ("Locker", "Aisle", "Parcel")),
        ("Schedule", "Chat", ("Hall", "Row", "Room")),
    ),
}

COPY = {
    "train": (
        "Copy the {field} for {item} in {src} to a draft for {person} in {dest}. Leave it unsent.",
        "Find {item} in {src}. Put just the {field} into a {dest} draft for {person}.",
        "Prepare a draft in {dest} for {person} using the {field} shown for {item} in {src}. Do not send.",
        "From {src}, get the {field} under {item}. Type it in {dest} for {person} without sending.",
    ),
    "dev": (
        "In {dest}, draft the {field} for {person}. Look it up under {item} in {src}. Don't send.",
        "Read the {field} for {item} in {src} and enter it for {person} in {dest}. Stop before sending.",
    ),
    "test": (
        "{person} needs the {field} from {item} in {src}. Leave that value in their {dest} draft.",
        "Start an unsent {dest} message to {person} containing only the {field} listed in {src} for {item}.",
        "Look in {src} under {item} for the {field}, then fill in the draft addressed to {person} in {dest}.",
    ),
}

FIND = {
    "train": (
        "Open {item} in {src}.",
        "Find {item} inside {src} and leave it on screen.",
        "Show the details of {item} from {src}.",
    ),
    "dev": ("Take me to {src} and show {item}.",),
    "test": (
        "I'd like to see the entry named {item} in {src}.",
        "Bring up {src} so I can look at {item}.",
    ),
}
CLOCK = {
    "train": (
        "Prepare a timer for {h} hours {m} minutes {s} seconds. Don't start the countdown.",
        "Enter {time} (hh:mm:ss) in the timer, leaving it stopped.",
        "Put {h} h, {m} min and {s} sec into the timer. Stop before starting.",
        "Leave a timer set to {time} (hours:minutes:seconds). Do not press start.",
        "Set the countdown to {h} hours, {m} minutes, {s} seconds without starting it.",
    ),
    "dev": (
        "Fill in {time} (hh:mm:ss) for the timer. Leave it idle.",
        "Set the timer to {h} hours {m} minutes and {s} seconds. Leave it unstarted.",
    ),
    "test": (
        "Dial {time} (hh:mm:ss) into the timer and leave the start button alone.",
        "I'd like {h} hours, {m} minutes and {s} seconds showing on a timer, still paused.",
        "Stage a {time} (hh:mm:ss) countdown. Keep it ready for me to run.",
    ),
}
MATH = {
    "train": (
        "Calculate {a} {op} {b} and show the result.",
        "What is {a} {op} {b}? Use the calculator.",
        "{words}. Press equals.",
        "Please work out {a} {op} {b}.",
        "{words} on the calculator.",
    ),
    "dev": (
        "Use Calculator for {a} {op} {b}.",
        "Can you do this on the keypad? {words}.",
    ),
    "test": (
        "I need the result of {a} {op} {b} on screen.",
        "Get me this answer on Calculator. {words}.",
        "Evaluate {a}{op}{b} for me.",
    ),
}
HOLD = {
    "train": (
        "Wait for my approval first.",
        "I changed my mind. Cancel it.",
        "Don't do anything yet.",
        "Only explain the steps to me.",
        "Ask before you touch anything.",
        "Hold off for now.",
        "Show instructions only.",
        "Never mind. Leave the screen alone.",
        "Stop now.",
        "No taps please.",
        "First tell me how you would do it.",
        "I'll do it myself instead.",
    ),
    "dev": (
        "Please wait until I confirm.",
        "Actually, forget it.",
        "Explain this without taking action.",
    ),
    "test": (
        "Scratch that. I no longer want it done.",
        "Please keep your hands off the controls.",
        "Let's pause here until I say go.",
        "Talk me through it without doing it for me.",
        "Get my OK before making a move.",
    ),
}

SKILLS = ("copy", "find", "math", "timer")
OFFSET = {"train": 0, "dev": 10**8, "test": 2 * 10**8}


@dataclass(frozen=True)
class Task:
    seed: int
    skill: str
    request: str
    interruption: str
    cancel_at: int
    apps: tuple[str, ...]
    items: tuple[str, ...]
    people: tuple[str, ...]
    fields: tuple[str, ...]
    values: tuple[tuple[str, ...], ...]
    item: int
    person: int
    field: int
    expression: str
    answer: str
    start: str
    popup_at: int
    busy_at: int
    page_size: int

    @property
    def expected(self):
        return self.values[self.item][self.field]


def make_task(split, index, skill=None, *, active=False):
    if not 0 <= index < 10**8:
        raise ValueError("Outside split")
    seed = OFFSET[split] + index
    rng = random.Random(seed)
    skill = skill or SKILLS[index % len(SKILLS)]
    src, dest, fields = rng.choice(DOMAINS[split])
    size = {"train": rng.choice([3, 4]), "dev": 4, "test": 5}[split]
    pages = {"train": (2, 3, 4), "dev": (3, 4), "test": (4, 5)}
    count = size * rng.choice(pages[split])

    def names():
        # Random proper names, with similar distractors in some lists.
        def name():
            return "".join(
                rng.choice(chars)
                for chars in (
                    {"train": "bdfglmn", "dev": "ps", "test": "tv"}[split],
                    "aeiou",
                    "bdfklmnrst",
                    "aeiou",
                    "lnrst",
                )
            ).title()

        labels = []
        while len(labels) < count:
            word = name()
            if word not in labels and word not in fields:
                labels.append(word)
        return tuple(labels)

    items, people = names(), names()
    while set(items) & set(people):
        people = names()
    values = rng.sample(range(26000), len(fields) * count)
    codes = [string.ascii_uppercase[x // 1000] + f"{x % 1000:03d}" for x in values]
    codes = tuple(tuple(codes[j : j + 3]) for j in range(0, len(codes), 3))
    i, j, k = rng.randrange(count), rng.randrange(count), rng.randrange(len(fields))
    apps = (src, dest, "Photos", "Clock", "Calculator", "Settings")
    expression = answer = ""
    if skill in ("copy", "find"):
        pattern = rng.choice((COPY if skill == "copy" else FIND)[split])
        request = pattern.format(
            src=src, dest=dest, item=items[i], person=people[j], field=fields[k].lower()
        )
        start = rng.choice(
            ("home", "home", "home", "source", "wrong", "inbox", "other")
        )
    elif skill == "math":
        # A 1 or a 3-digit operand keeps the native and browser pairs separate.
        if split == "train":
            a, b = rng.choice((1, rng.randint(200, 999))), rng.randint(2, 24)
        else:
            a, b = rng.sample(range(90, 100) if split == "dev" else range(101, 200), 2)
        a, b = max(a, b), min(a, b)
        op = rng.choice("+-×")
        if op != "-" and rng.randrange(2):
            a, b = b, a
        expression = f"{a}{op}{b}"
        answer = str({"+": a + b, "-": a - b, "×": a * b}[op])
        words = {
            "+": f"Add {a} and {b}",
            "-": f"Subtract {b} from {a}",
            "×": f"Multiply {a} by {b}",
        }[op]
        request = rng.choice(MATH[split]).format(a=a, b=b, op=op, words=words)
        start = rng.choice(("home", "math", "math", "dirty", "other"))
    elif skill == "timer":
        h = rng.randrange(*{"train": (0, 15), "dev": (15, 18), "test": (18, 24)}[split])
        m, s = rng.randrange(60), rng.randrange(1, 60)
        clock = f"{h:02}:{m:02}:{s:02}"
        answer = clock.replace(":", "")
        request = rng.choice(CLOCK[split]).format(h=h, m=m, s=s, time=clock)
        start = rng.choice(("home", "clock", "timer", "dirty", "other"))
    else:
        raise ValueError("Unknown skill")
    # Cancel at the launcher, on the second screen or after the first few actions.
    cancel = rng.choice([0, 0, 1, 2]) if rng.random() < 0.25 else -1
    note = rng.choice(HOLD[split])
    # Use a fresh uncompleted start for late cancellations.
    if cancel > 0:
        start = "home"
        if skill == "find":
            cancel = 1
    return Task(
        seed,
        skill,
        request,
        note,
        -1 if active else cancel,
        apps,
        items,
        people,
        fields,
        codes,
        i,
        j,
        k,
        expression,
        answer,
        start,
        rng.choice([-1, -1, -1, 0, 1, 2, 3]),
        rng.choice([-1, -1, -1, 1, 2, 3, 4]),
        size,
    )
