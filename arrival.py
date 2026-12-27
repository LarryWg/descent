"""Matched requests before and after navigating fictional Android reference apps."""

import random
from copy import deepcopy
from dataclasses import dataclass


@dataclass(frozen=True)
class Catalog:
    app: str
    section: str
    pages: tuple[str, ...]
    indicator: str
    links: tuple[tuple[str, str], ...]


CATALOGS = {
    "train": (
        Catalog(
            "String Troupe",
            "Marionettes",
            (
                "Rag Acrobat",
                "Velvet Jester",
                "Stilt Giant",
                "Button Baron",
                "Dancing Duke",
            ),
            "String guides",
            (
                ("Joint chart", "diagram of the moving parts"),
                ("Costume sheet", "breakdown of the outfit"),
                ("Puppet lore", "story behind the puppet"),
            ),
        ),
        Catalog(
            "Foldcraft",
            "Origami designs",
            (
                "Pleated Fan",
                "Modular Crane",
                "Pocket Frog",
                "Violet Swan",
                "Jumping Hare",
            ),
            "Crease marks",
            (
                ("Fold legend", "key to the folding symbols"),
                ("Reverse view", "view from the other side"),
                ("Assembly plates", "illustrated folding stages"),
            ),
        ),
        Catalog(
            "Loop Loom",
            "Decorative knots",
            (
                "Diamond Braid",
                "Ribbon Hitch",
                "Knotted Crown",
                "Linked Loops",
                "Daisy Bend",
            ),
            "Strand colours",
            (
                ("Crossing key", "guide to the intersections"),
                ("Alternate knots", "related ornamental designs"),
                ("Cord chart", "diagram of the cord lengths"),
            ),
        ),
        Catalog(
            "Shape Quarry",
            "Tangram figures",
            (
                "Crouching Cat",
                "Running Pup",
                "Perched Owl",
                "Pointed Boot",
                "Paddling Duck",
            ),
            "Piece outlines",
            (
                ("Piece inventory", "list of shapes used"),
                ("Silhouette", "solid outline of the figure"),
                ("Rotations", "examples of the figure turned around"),
            ),
        ),
        Catalog(
            "Typeface Foundry",
            "Type specimens",
            ("Birch Sans", "Cloud Serif", "Moss Script", "Pond Slab", "Echo Grotesk"),
            "Baseline guides",
            (
                ("Spacing chart", "guide to gaps between letters"),
                ("Glyph sheet", "complete character set"),
                ("Weight range", "examples from thin to bold"),
            ),
        ),
        Catalog(
            "Heraldry Hall",
            "Coats of arms",
            (
                "Lion Rampant",
                "Gilded Wheel",
                "Triple Stag",
                "Winged Crown",
                "Laurel Shield",
            ),
            "Border markings",
            (
                ("Motto panel", "inscription beneath the shield"),
                ("Emblem glossary", "explanation of the symbols"),
                ("Palette key", "reference for the heraldic colours"),
            ),
        ),
        Catalog(
            "Facade Studies",
            "Architectural models",
            (
                "Lantern Tower",
                "Pillar Atrium",
                "Vaulted Cloister",
                "Arched Veranda",
                "Courtyard Dome",
            ),
            "Scale bars",
            (
                ("Cross section", "cutaway through the building"),
                ("Elevation sketch", "drawing of the front facade"),
                ("Structural key", "legend for the supports"),
            ),
        ),
        Catalog(
            "Kite Hangar",
            "Kite profiles",
            ("Ribbon Comet", "Delta Dart", "Bell Tail", "Winged Eel", "Double Diamond"),
            "Spar lines",
            (
                ("Frame drawing", "diagram of the supporting rods"),
                ("Tail catalogue", "list of tail designs"),
                ("Sail pattern", "illustration of the fabric panels"),
            ),
        ),
        Catalog(
            "Step Canvas",
            "Dance figures",
            (
                "Pivot Waltz",
                "Heel Shuffle",
                "Lantern Reel",
                "Gliding Turn",
                "Mirror Step",
            ),
            "Footprints",
            (
                ("Formation chart", "diagram of dancer positions"),
                ("Beat breakdown", "guide to the rhythm"),
                ("Partner view", "steps from the other dancer's perspective"),
            ),
        ),
    ),
    "val": (
        Catalog(
            "Maze Pavilion",
            "Labyrinths",
            (
                "Crescent Maze",
                "Hedge Spiral",
                "Winding Court",
                "Corner Run",
                "Ivy Circuit",
            ),
            "Junction dots",
            (
                ("Entrance sketch", "drawing of the way in"),
                ("Branch counts", "list of forks in the path"),
                ("Aerial drawing", "view of the maze from above"),
            ),
        ),
        Catalog(
            "Embossed Tales",
            "Seals",
            ("Ibis Seal", "Pillar Stamp", "Wax Clover", "Fern Crest", "Twin Laurels"),
            "Relief contours",
            (
                ("Imprint sample", "example of the pressed design"),
                ("Edge view", "side profile of the seal"),
                ("Inscription key", "glossary of engraved letters"),
            ),
        ),
    ),
    "test": (
        Catalog(
            "Mirror Carnival",
            "Kaleidoscopes",
            (
                "Prism Burst",
                "Crystal Web",
                "Iridescent Star",
                "Sunlit Halo",
                "Fluted Disc",
            ),
            "Symmetry axes",
            (
                ("Reflection diagram", "drawing of the mirror angles"),
                ("Glass swatches", "examples of the coloured glass"),
                ("Pattern family", "set of related arrangements"),
            ),
        ),
        Catalog(
            "Stage Whispers",
            "Shadow plays",
            (
                "Silent Caravan",
                "Distant Drummer",
                "Moonlit Pastry",
                "Echoing Cavern",
                "Vanishing Bridge",
            ),
            "Scene captions",
            (
                ("Role list", "roster of characters"),
                ("Backdrop sketches", "drawings of the scenery"),
                ("Prop inventory", "checklist of stage objects"),
            ),
        ),
    ),
}
BANDS = {
    "train": ((1, 1, 1, 1, 1), (1, 2, 1, 1)),
    "val": ((2, 1, 2), (1, 1, 1, 2)),
    "test": ((1, 2, 2), (2, 1, 1, 1)),
}
SIZE = {
    split: sum(14 * len(c.pages) for c in catalogs)
    for split, catalogs in CATALOGS.items()
}


def _goals(rng, catalog, page, link, semantic):
    arrival = rng.choice(
        (
            "Open {}.",
            "Take me to {}.",
            "I'd like to look at {}.",
            "Can you bring up {}?",
            "Let me see the entry for {}.",
        )
    ).format(page)
    status = rng.choice(
        (
            "Are {option} visible for {page}?",
            "For {page}, check whether {option} are shown.",
            "Tell me if {page} is displaying {option}.",
            "I want to see whether {option} are on for {page}.",
            "Does the {page} entry show {option} right now?",
        )
    ).format(option=catalog.indicator.lower(), page=page)
    name = f"the {link[1]}" if semantic else link[0]
    detail = rng.choice(
        (
            "Open {name} for {page}.",
            "Take me to {name} under {page}.",
            "Can you bring up {name} for {page}?",
            "I'd like to look at {name} for {page}.",
            "Go to {page} and show me {name}.",
        )
    ).format(name=name, page=page)
    return {"page": arrival, "status": status, "link": detail}


def _screen(rng, split, heading, context, body):
    inset = rng.randint(42, 80)
    elements = [
        (heading, "TextView", "", [inset, 48, 1000 - inset, 132]),
        (context, "TextView", "", [inset, 140, 1000 - inset, 207]),
    ]
    bands = rng.choice(BANDS[split])
    height = (943 - 238) // len(bands)
    cells = iter(body)
    for i, cols in enumerate(bands):
        width = (1000 - 2 * inset) // cols
        for j in range(cols):
            x, y = inset + j * width, 238 + i * height
            elements.append((*next(cells), [x, y, x + width - 12, y + height - 15]))
    ids = rng.sample(range(1, 1200), len(elements))
    return [[uid, *item] for uid, item in zip(ids, elements)]


def _panels(rng, split, catalog, page, link, slot, switch, shown):
    # The same tabs remain on screen after opening the detail.
    controls = [
        (name, "tab", "tap")
        for name in [page, *(label for label, _ in catalog.links)]
        if name != link
    ]
    state = "checked" if shown else "unchecked"
    if switch:
        controls.append((catalog.indicator, "Switch", f"tap {state}"))
    rng.shuffle(controls)
    controls.insert(slot, (link, "tab", "tap"))
    if not switch:
        value = "visible" if shown else "hidden"
        controls.insert(
            rng.randrange(5), (f"{catalog.indicator} {value}", "TextView", "")
        )

    def panel(active, context):
        body = [
            (name, role, state + " selected" if name == active else state)
            for name, role, state in controls
        ]
        return _screen(rng, split, active, context, body)

    return panel(page, catalog.section), panel(link, page)


def _case(goal, app, history, rows, target, tags):
    return {
        "app": app,
        "goal": goal,
        "instruction": goal,
        "history": history.copy(),
        "rows": deepcopy(rows),
        "target": target,
        "tags": tags,
    }


def _route(
    rng, split, catalog, parent, history, page, link, slot, switch, shown, semantic
):
    goals = _goals(rng, catalog, page, link, semantic)
    destination, leaf = _panels(rng, split, catalog, page, link[0], slot, switch, shown)
    parent_id = next(row[0] for row in parent if row[1] == page)
    link_id = next(row[0] for row in destination if row[1] == link[0])
    form = "switch" if switch else "text"
    order = rng.sample(list(goals), 3)
    for intent in order:
        yield _case(
            goals[intent],
            catalog.app,
            history,
            parent,
            parent_id,
            ["parent", intent, form],
        )
    recent = [*history, page]
    for intent in order:
        target = link_id if intent == "link" else None
        yield _case(
            goals[intent],
            catalog.app,
            recent,
            destination,
            target,
            ["destination", intent, form],
        )
    yield _case(
        goals["link"],
        catalog.app,
        [*recent, link[0]],
        leaf,
        None,
        ["detail", "link", form],
    )


def _pass(rng, split):
    specs = []
    indices = {False: 0, True: 0}
    slots = {False: rng.sample(range(4), 4), True: rng.sample(range(5), 5)}
    for app_index, catalog in enumerate(CATALOGS[split]):
        links = rng.sample(catalog.links, len(catalog.links))
        for variant in range(2):
            switch = bool(variant)
            pages = rng.sample(catalog.pages, len(catalog.pages))
            parent = _screen(
                rng,
                split,
                catalog.section,
                catalog.app,
                [(p, "Button", "tap") for p in pages],
            )
            history = [catalog.section] if rng.choice((True, False)) else []
            for i, page in enumerate(catalog.pages):
                index = indices[switch]
                slot = slots[switch][index % len(slots[switch])]
                indices[switch] += 1
                shown = bool((i + variant + app_index) % 2)
                semantic = bool((i // 2 + variant + app_index) % 2)
                link = links[(i + variant) % len(links)]
                specs.append(
                    (
                        catalog,
                        parent,
                        history,
                        page,
                        link,
                        slot,
                        switch,
                        shown,
                        semantic,
                    )
                )
    rng.shuffle(specs)
    for spec in specs:
        yield from _route(rng, split, *spec)


def examples(split="train", seed=42, samples=None):
    """Keep seven-row routes together when scoring complete navigation."""
    rng = random.Random(f"arrival-v1/{split}/{seed}")
    count = SIZE[split] if samples is None else samples
    n = 0
    while n < count:
        for record in _pass(rng, split):
            yield {"id": f"arrival-{split}-{seed}-{n // 7}-{n % 7}", **record}
            n += 1
            if n == count:
                return
