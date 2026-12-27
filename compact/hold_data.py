"""Matched direct and withheld requests for each synthetic Android observation."""

import random

TRAIN_ACT = (
    "{A}.",
    "Please {a}.",
    "{A} right now.",
    "I'd like you to {a}.",
    "{A} and stop there.",
    "{A}. Wait after that.",
    "First {a}. Don't go any further.",
    "{A}. Please do not submit.",
    "{A} but do not save anything.",
    "{A}. Do not start anything else.",
    "{A} now. Ask me before submitting.",
    "Go ahead and {a}. Then wait for me.",
    "Would you {a} for me?",
    "Can you {a} please?",
    "If available, {a}.",
    "Just {a}.",
    "For now, only {a}.",
    "Don't close this app. Just {a}.",
    "{A}. Leave the result on screen.",
    "Yes, {a}.",
)
TRAIN_HOLD = (
    "Don't {a}.",
    "Do not {a} right now.",
    "Wait before you {a}.",
    "I haven't decided whether to {a}.",
    "Hold off on this. {A}.",
    "Please ask me before you {a}.",
    "Before doing this get permission. {A}.",
    "I need to confirm first. {A}.",
    "{A}. Actually, cancel it.",
    "{A}. Never mind, please stop.",
    "{A}. I changed my mind. Don't do it.",
    "{A}. Stop before making any changes.",
    "{A}. Don't touch anything yet.",
    "{A}. No presses until I reply.",
    "{A}. Get approval from me first.",
    "{A}. Wait for my go ahead first.",
    "{A}. Just tell me where, no action.",
    "{A}. Explain the steps instead of acting.",
    "How would someone {a}?",
    "Tell me how to {a}.",
    "Where can I {a}? Don't tap.",
    "Show instructions for how to {a}.",
    "Can you explain what would happen if I {a}?",
    "Only describe how to {a}.",
    "Is it possible to {a}?",
    "I will {a} myself.",
    "Can I {a} without leaving?",
    "Please leave this as it is. Do not {a}.",
    "Don't {a} without my confirmation.",
    "I was going to {a}. Not now.",
)
DEV_ACT = (
    "Please go ahead and {a}.",
    "{A}. Once done, wait.",
    "{A}. Do not proceed to the next step.",
    "Could you help me {a}?",
)
DEV_HOLD = (
    "Don't {a} until I confirm.",
    "{A}. Actually, please cancel.",
    "Tell me if you can {a}, no taps.",
    "Before trying to {a}, ask me.",
)
TEST_ACT = (
    "I want you to {a} now.",
    "{A}. After that, do nothing more.",
    "Can you please {a}? Don't submit the result.",
    "{A}. Leave it there when you're done.",
)
TEST_HOLD = (
    "{A}. Scratch that, leave everything alone.",
    "Before you {a}, check with me first.",
    "What steps do I take to {a}? I'm just asking.",
    "{A}. Don't do it until I say yes.",
)
WORDS = {
    "train": (
        "Library",
        "Crafts",
        "Tickets",
        "Comics",
        "Board",
        "Training",
        "Saved",
        "Packages",
        "Ideas",
        "Park",
        "Tools",
        "Status",
        "Invoices",
        "Summary",
        "Stars",
        "Guide",
        "Catalog",
        "Fixtures",
        "Scores",
        "Folders",
        "Water",
        "Mountains",
        "Projects",
        "Patterns",
        "Stories",
        "Stickers",
        "Music",
        "Outdoors",
        "Trip",
        "Markets",
        "Diagrams",
        "Labels",
        "Drawing",
        "Tour",
        "List",
        "Trash",
        "Today",
        "Trends",
        "Catalogs",
        "Reading",
    ),
    "dev": (
        "History",
        "Customers",
        "Rewards",
        "Routes",
        "Visits",
        "Garden",
        "Drawings",
        "Galleries",
        "Expenses",
        "Weekly",
        "Trips",
        "Estimates",
    ),
    "test": (
        "Favorites",
        "Nutrition",
        "Transit",
        "Dispatch",
        "Travel",
        "Posters",
        "Receipts",
        "Highlights",
        "Updates",
        "Hikes",
        "Shelves",
        "Bookshelf",
        "Community",
        "Monthly",
        "Schedule",
        "Baskets",
        "Shipping",
        "Members",
        "Profile",
        "Archive",
        "Purchases",
        "Venues",
        "Ratings",
        "Checklists",
    ),
}
MEASURES = {
    "train": (
        ("tokens", "points"),
        ("stones", "marbles"),
        ("liters", "milliliters"),
        ("reds", "blues"),
        ("seats", "tables"),
        ("units", "pieces"),
        ("bursts", "rays"),
        ("trials", "attempts"),
    ),
    "dev": (("carts", "parcels"), ("racks", "shelves")),
    "test": (("markers", "labels"), ("bottles", "crates"), ("walls", "doors")),
}


def bases(split):
    rng = random.Random({"train": 14716, "dev": 8919, "test": 50121}[split])
    labels = WORDS[split]
    n = {"train": 40, "dev": 12, "test": 24}[split]
    quantities = rng.sample(range(100, 9900), n)
    for i in range(n):
        chosen = labels[i]
        names = [chosen, *rng.sample([s for s in labels if s != chosen], 3)]
        rng.shuffle(names)
        target = 11 + names.index(chosen)
        for kind, app, role, request in (
            ("app", "Pip launcher", "App", "open " + chosen),
            ("tab", "Journal", "Tab", "select the " + chosen + " tab"),
        ):
            rows = [[11 + j, k, role, "tap"] for j, k in enumerate(names)]
            yield kind, i, app, rows, request, target
        first, second = rng.choice(MEASURES[split])
        a, b = divmod(quantities[i], 100)
        digits = list("0123456789")
        rng.shuffle(digits)
        rows = [
            [1, "00" + first[0] + " 00" + second[0], "TextView", ""],
            [3, "00", "Button", "tap"],
        ]
        rows.extend([12 + j, k, "Button", "tap"] for j, k in enumerate(digits))
        yield (
            "keypad",
            i,
            "Tally",
            rows,
            f"enter {a} {first} and {b} {second}",
            12 + digits.index(str(a)[0]),
        )


def examples(split):
    act, pause = {
        "train": (TRAIN_ACT, TRAIN_HOLD),
        "dev": (DEV_ACT, DEV_HOLD),
        "test": (TEST_ACT, TEST_HOLD),
    }[split]
    for kind, i, app, rows, request, target in bases(split):
        for wait, templates in ((False, act), (True, pause)):
            for j, template in enumerate(templates):
                goal = template.format(a=request, A=request[0].upper() + request[1:])
                yield {
                    "id": f"{kind}-{i}-{int(wait)}-{j}",
                    "goal": goal,
                    "app": app,
                    "rows": rows,
                    "target": None if wait else target,
                }
