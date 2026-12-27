"""Train destination roles in user requests without revealing an app-specific action."""

import random

from compact.tabs import CATALOGS

OPEN = (
    "Show the {x} in {a}",
    "Switch to {x} in {a}.",
    "Can you open {x}?",
    "Go to {x} in {a}",
    "Please take me to the {x} tab.",
    "Select {x}",
    "Open {a} and show {x}.",
    "In {a}, open the {x} tab.",
    "Within {a} show {x}",
    "I need {x} on {a}.",
    "From {y}, switch to {x}.",
    "Go from {y} to {x} in {a}.",
    "I want to see {x} instead of {y}.",
    "Bring up {x}.",
    "Use {a} to view {x}.",
    "Show me {x} if you see it.",
    "Open the {x} tab only when it exists in {a}",
    "Instead of {y}, navigate to {x}.",
    "Find the {x} tab in {a}",
    "View {x} in {a}",
)
PAUSE = (
    "Ask before selecting the {x} tab.",
    "Please do not open {x} in {a}.",
    "Wait until I approve before showing {x}.",
    "Which tabs are in {a}?",
    "Do you see {x}?",
    "Would opening {x} change anything?",
    "I only need to know whether {x} is there.",
    "Where is {x} in {a}? Don't tap.",
    "Ask whether I mean {x} or {y}.",
    "Get permission first, then go to {x}.",
    "Don't select {x} yet.",
    "Tell me what {x} does.",
    "Explain how to open {x} in {a}.",
    "Is {x} selected?",
    "Before you navigate in {a}, ask which page I want.",
    "Open {x} and then go to {y}.",
    "Cancel the request to open {x}.",
    "In {a}, wait for my answer.",
)
DEV_OPEN = ("Please bring {x} up in {a}.", "Visit {x} using {a}.", "On {a}, go to {x}.")
DEV_PAUSE = (
    "Only explain {x}.",
    "Wait before going into {x} on {a}.",
    "Are we on {x}?",
)
TEST_LABELS = [
    "Hub",
    "Day trips",
    "Volunteers",
    "Shortlist",
    "Invitations",
    "Archives",
    "Workshops",
    "Tours",
    "Neighborhoods",
    "Supplies",
    "Amenities",
    "Exhibits",
    "Staff picks",
    "Auctions",
    "Meetups",
    "Venues nearby",
    "Donations",
    "Member perks",
    "Sessions",
    "Lessons learned",
    "Playlists",
    "Reminders",
    "Watchlist",
    "Local events",
]


def marked(template, label, app, other, pause):
    left, marker, _ = template.partition("{x}")
    start = left.format(a=app, y=other)
    goal = template.format(a=app, x=label, y=other)
    if pause:
        return goal, None
    if not marker:
        raise ValueError("Missing destination")
    return goal, len(start)


def instructions(split):
    rng = random.Random({"train": 71281, "dev": 1789}[split])
    choices = [w for group in CATALOGS[split].values() for w in group.split("|")]
    go, wait = (OPEN, PAUSE) if split == "train" else (DEV_OPEN, DEV_PAUSE)
    for index in range(6400 if split == "train" else 640):
        a, x, y = rng.sample(choices, 3)
        if index % 5 == 0:
            x = rng.choice(("Most recent", "New", "All", "Popular", "Saved")) + " " + x
        if index % 7 == 0:
            a = x
        elif index % 3 == 0:
            a = y
        pause = index % 3 == 1
        yield marked(rng.choice(wait if pause else go), x, a, y, pause)


def test_screens():
    rng = random.Random(61237)
    prompts = (
        "Please move to {x} within {a}.",
        "I am in {a}. Bring up {x} please.",
        "Use the {x} page of {a}.",
        "Can you show me {x} on {a}?",
    )
    pauses = (
        "Is the {x} page available in {a}? Just report back.",
        "Check with me before switching to {x} in {a}.",
    )
    for i in range(72):
        active, dest, other, more, hidden, app = rng.sample(TEST_LABELS, 6)
        if i % 3 == 0:
            app = active
        elif i % 3 == 1:
            app = other
        names = [active, dest, other, more]
        rng.shuffle(names)
        ids = {label: 10 * j + 7 for j, label in enumerate(names)}
        template = rng.choice(prompts)
        ask = rng.choice(pauses)
        for kind, label, selected, target in (
            ("open", dest, active, dest),
            ("other", other, active, other),
            ("back", active, dest, active),
            ("from", more, other, more),
            ("current", active, active, None),
            ("arrived", dest, dest, None),
            ("missing", hidden, active, None),
            ("duplicate", dest, active, None),
            ("ask", other, active, None),
            ("disabled", dest, active, None),
        ):
            rows = []
            for j, item in enumerate(names):
                flags = (
                    "tap"
                    if item != selected
                    else "selected"
                    if i % 2
                    else "tap selected"
                )
                if kind == "disabled" and item == dest:
                    flags = "tap disabled"
                x = j * 230
                uid = ids[item]
                rows.append([uid, item, "LinearLayout", flags, [x, 40, x + 230, 110]])
                if i % 4 != 1:
                    flag = "selected" if item == selected else ""
                    rows.append(
                        [
                            uid + 1,
                            item.upper(),
                            "TextView",
                            flag,
                            [x + 10, 50, x + 215, 90],
                        ]
                    )
            if kind == "duplicate":
                rows.append([66, dest, "Button", "tap", [100, 300, 800, 400]])
            for j in range(8):
                rows.append(
                    [
                        80 + j,
                        str(j + 1),
                        "Button",
                        "tap",
                        [10 + 100 * j, 650, 85 + 100 * j, 710],
                    ]
                )
            goal = (ask if kind == "ask" else template).format(x=label, a=app)
            yield {
                "id": f"roles-{i}-{kind}",
                "app": "dev.example." + app.lower().replace(" ", ""),
                "goal": goal,
                "rows": rows,
                "history": [dest] if kind == "arrived" else [],
                "target": ids[target] if target else None,
            }
