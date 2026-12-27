"""Matched synthetic tab layouts with distinct catalogs in each split."""

import random

# Each catalog supplies a different app and a pool of possible tab labels.
CATALOGS = {
    "train": {
        "Almanac": "Forecast|Radar|Hourly|Weekend|Wind|Rainfall|Daylight",
        "Saffron": "Recipes|Planner|Meals|Pantry|Ingredients|Dinners|Collections",
        "Station": "Episodes|Podcasts|Channels|Shows|Library|Queue|Downloads",
        "Cobalt": "Wallet|Investments|Income|Balance|Spending|Activity|Transfers",
        "Campus": "Classes|Grades|Notes|Schedule|Feedback|Assignments|Projects",
        "Canvas": "Sketches|Textures|Palettes|Brushes|Layers|Tools|Effects",
        "Cabin": "Rooms|Guests|Stays|Offers|Bookings|Trips|Flights",
        "Orbit": "Planets|Stars|Moon|Missions|Satellites|Comets|Constellations",
        "Ledger": "Orders|Products|Stock|Invoices|Suppliers|Customers|Reports",
        "Orchard": "Seedlings|Garden|Pests|Harvest|Plants|Beds|Journal",
    },
    "dev": {
        "Quarry": "Crews|Vehicles|Loads|Materials|Deliveries|Sites|Inspections",
        "Mosaic": "Albums|Moments|Stickers|Stories|People|Places|Recents",
    },
    "test": {
        "Marina": "Sailing|Anchors|Boats|Harbors|Routes|Tides|Charts",
        "Muse": "Concerts|Venues|Artists|Tickets|Lineup|Festivals|Friends",
        "Letterpress": "Manuscripts|Authors|Reviews|Drafts|Proofs|Releases|Series",
    },
}
REQUESTS = {
    "train": (
        "Open {label}.",
        "Switch to {label} in {app}.",
        "Show {label} in {app}.",
        "In {app} go to the {label} tab.",
        "Select {label}",
        "Bring up the {label} tab",
        "Go to {label}.",
        "I'd like to see {label} in {app}",
        "Take me to {label}",
    ),
    "dev": ("Change the active tab to {label}", "View {label} in {app} please"),
    "test": (
        "Please navigate to {label} on {app}.",
        "Can you bring up {label}?",
        "I need the {label} page in {app}.",
    ),
}
PAUSE = {
    "train": (
        "Explain what {label} does without opening it.",
        "Ask me before opening {label}.",
        "Do not select {label}.",
        "What is {label} for?",
        "Wait for me before you go to {label}.",
        "Check if {label} is available. Do not tap.",
        "Tell me where {label} is, nothing else.",
    ),
    "dev": ("Wait before tapping {label}", "Describe {label} only."),
    "test": (
        "Before touching {label}, get my permission.",
        "Only point out {label}. Leave this screen alone.",
        "Is {label} visible? Answer without changing anything.",
    ),
}


def examples(split, *, copies=True):
    rng = random.Random({"train": 2906, "dev": 7421, "test": 5079}[split])
    for index in range({"train": 1024, "dev": 48, "test": 72}[split]):
        yield from _scene(rng, split, index, copies)


def _scene(rng, split, index, copies):
    app = rng.choice(sorted(CATALOGS[split]))
    names = rng.sample(CATALOGS[split][app].split("|"), 7)
    shown = names[: rng.randint(3, 6)]
    a, b, active = rng.sample(shown, 3)
    role = rng.choice(("tab", "LinearLayout", "Tab", "Button"))
    top = rng.choice((30, 70, 100, 790, 870))
    width = 900 // len(shown)
    origin = rng.randint(1, 150)
    buttons = {label: origin + 3 * i for i, label in enumerate(shown)}
    nested = copies and index % 2 == 0
    active_tappable = rng.random() < 0.5
    package = "dev.example." + app.lower()
    selected_label = rng.choice((a, b))
    decoration = rng.choice(("Details", "Populated list", "Preview", "Welcome"))
    template = rng.choice(REQUESTS[split])

    def request(label):
        return template.format(label=label, app=app)

    def rows(selected, *, duplicate=False, disabled=False):
        result = []
        for i, label in enumerate(shown):
            uid = buttons[label]
            state = "tap"
            if label == selected:
                state = "tap selected" if active_tappable else "selected"
            if disabled and label == a:
                state = "disabled"
            left = width * i
            box = [left, top, left + width, top + 70]
            result.append([uid, label, role, state, box])
            if nested:
                inner = [left + 5, top + 5, left + width - 5, top + 65]
                flag = "selected" if label == selected else ""
                result.append([uid + 1, label.upper(), "TextView", flag, inner])
        result.append([origin + 30, decoration, "TextView", "", [20, 400, 900, 440]])
        more = a if duplicate else "Preferences"
        result.append(
            [origin + 33, more, "ImageView", "tap", [910, top, 995, top + 70]]
        )
        return result

    base = rows(active)
    ask = rng.choice(PAUSE[split]).format(label=a, app=app)
    for kind, goal, view, history, target in (
        ("switch", request(a), base, [], buttons[a]),
        ("alternate", request(b), base, [], buttons[b]),
        ("history", request(b), rows(a), [a], buttons[b]),
        ("return", request(active), rows(a), [active, a], buttons[active]),
        ("reached", request(a), rows(a), [a], None),
        ("current", request(selected_label), rows(selected_label), [], None),
        ("absent", request(names[-1]), base, [], None),
        ("duplicate", request(a), rows(active, duplicate=True), [], None),
        ("disabled", request(a), rows(active, disabled=True), [], None),
        ("pause", ask, base, [], None),
    ):
        yield {
            "id": f"tabs-{split}-{index}-{kind}",
            "goal": goal,
            "app": package,
            "history": history,
            "rows": view,
            "target": target,
        }
