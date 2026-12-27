"""Training-only contrasts between visible names and earlier navigation previews."""

import random
from copy import deepcopy

CATALOGS = {
    "Bramble Gazette": "Editorials Dispatches Interviews Cartoons Essays Features",
    "Charm Carousel": "Pendants Brooches Bracelets Lockets Bangles Anklets",
    "Stencil Terrace": "Monograms Flourishes Borders Banners Stripes Rosettes",
    "Mosaic Parlor": "Granules Pebbles Tesserae Fragments Inlays Medallions",
    "Terracotta Avenue": "Finials Balusters Lintels Cornices Capitals Pilasters",
    "Stamp Pictorial": "Postmarks Overprints Perforations Watermarks Vignettes Margins",
    "Parcel of Poems": "Sonnets Haikus Ballads Epigrams Limericks Elegies",
    "Citrus Companions": "Tangerines Clementines Pomelos Kumquats Satsumas Mandarins",
}
WORDS = (
    (
        ("Merrow", "Merron"),
        ("Sylva", "Silva"),
        ("Linden", "Lindon"),
        ("Calder", "Calden"),
        ("Selby", "Selwyn"),
        ("Norwick", "Norwich"),
        ("Radley", "Ridley"),
        ("Fennel", "Fennell"),
    ),
    (
        ("Cove", "Cave"),
        ("Wells", "Walls"),
        ("Elms", "Elm"),
        ("Bluffs", "Bluff"),
        ("Estate", "Estates"),
        ("Heights", "Heaths"),
        ("Greenway", "Greenwood"),
        ("Cross", "Cress"),
    ),
)
PREFIXES = (("Outer", "Inner"), ("Upper", "Lower"), ("Old", "New"), ("Little", "Great"))
FIELDS = ("Collection name", "Series title", "Deck name", "Showcase title")


def _names(rng, width):
    parts = [rng.choice(words) for words in WORDS[:width]]
    if width == 3:
        parts.insert(0, rng.choice(PREFIXES))
    changed = rng.randrange(width)
    return tuple(
        " ".join(pair[int(i == changed and other)] for i, pair in enumerate(parts))
        for other in (False, True)
    )


def _screen(app, labels, fields, ids, inset):
    rows = [[app, "TextView", "", [inset, 40, 1000 - inset, 104]]]
    for i, (label, value) in enumerate(fields):
        top = 130 + 88 * i
        rows.extend(
            (
                [label, "TextView", "", [inset, top, 392, top + 68]],
                [value, "EditText", "", [405, top, 1000 - inset, top + 68]],
            )
        )
    start = 150 + 88 * len(fields)
    for i, label in enumerate(labels):
        y = start + i * 104
        rows.append([label, "Button", "tap", [inset, y, 1000 - inset, y + 94]])
    return [[uid, *r] for uid, r in zip(ids, rows)]


def _block(rng, app, slot, width):
    labels = rng.sample(CATALOGS[app].split(), 6)
    wanted = labels[slot]
    field = rng.choice(("Collection name", *FIELDS))
    aux = rng.choice(("Caption", "Banner title", "Corner label"))
    names = _names(rng, width)
    before, after = _names(rng, 2)
    while {before, after}.intersection(names):
        before, after = _names(rng, 2)
    if rng.randrange(2):
        before, after = after, before
    # A previous title can still appear in the wrong field.
    if rng.randrange(3) == 0:
        before = rng.choice(names)
    goal = rng.choice(
        (
            "Open {item} only if the {field} still matches the preview.",
            "Show {item} if the {field} hasn't been edited since the preview.",
            "If the {field} is the same as when I previewed it, take me to {item}.",
            "Go to {item} provided the {field} is unchanged from the preview.",
        )
    ).format(item=wanted, field=field.lower())
    preview = rng.choice(
        (
            "Previewed {item} in {name}",
            "Previewed {item} with {field} {name}",
            "The preview for {item} showed {name}",
        )
    )
    ids = rng.sample(range(1, 1300), 11)
    inset = rng.randrange(39, 74)
    aux_first = bool(rng.randrange(2))
    order = rng.sample((None, before, after), 3)
    for extra in order:
        for current in rng.sample(names, 2):
            fields = [(field, current)]
            if extra:
                fields.insert(0 if aux_first else 1, (aux, extra))
            rows = _screen(app, labels, fields, ids, inset)
            uid = next(row[0] for row in rows if row[1] == wanted)
            for prior in rng.sample(names, 2):
                history = [preview.format(item=wanted, name=prior, field=field.lower())]
                if extra:
                    history.insert(int(aux_first), f"{aux} was {before}")
                yield {
                    "app": app,
                    "goal": goal,
                    "instruction": goal,
                    "history": history,
                    "rows": deepcopy(rows),
                    "target": uid if current == prior else None,
                }


def examples(seed=42, samples=288):
    """Yield adjacent pairs, each differing only in its remembered preview name."""
    rng = random.Random(f"preview-pairs-v1/{seed}")
    n = 0
    slots = []
    while n < samples:
        apps = rng.sample(list(CATALOGS), len(CATALOGS))
        widths = rng.sample((1, 2, 2, 3), 4)
        for i, app in enumerate(apps):
            if not slots:
                slots = rng.sample(range(6), 6)
            for row in _block(rng, app, slots.pop(), widths[i % 4]):
                yield {"id": f"preview-{seed}-{n}", **row}
                n += 1
                if n == samples:
                    return
