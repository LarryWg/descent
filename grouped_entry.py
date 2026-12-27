"""Synthetic Android forms with one keypad shared by several padded fields."""

from __future__ import annotations

import io
import random
from dataclasses import dataclass

from sequences import _font


@dataclass(frozen=True)
class Form:
    app: str
    title: str
    fields: tuple[tuple[str, int], ...]
    mode: str = "measure"

    @property
    def width(self):
        return sum(width for _, width in self.fields)


FORMS = {
    "train": (
        Form("Studio Mix", "colour blend", (("Black", 2), ("White", 2)), "drops"),
        Form("Volley Tally", "match score", (("Owls", 2), ("Foxes", 2)), "points"),
        Form("Parcel Bench", "parcel mass", (("Kilograms", 2), ("Grams", 3))),
        Form(
            "Cut List",
            "board length",
            (("Metres", 2), ("Centimetres", 2), ("Millimetres", 1)),
        ),
        Form("Signal Bench", "test frequency", (("Kilohertz", 2), ("Hertz", 3))),
        Form(
            "Floor Panel",
            "grid position",
            (("Section", 2), ("Row", 2), ("Column", 2)),
            "index",
        ),
        Form(
            "Target Review",
            "trial totals",
            (("Hits", 2), ("Misses", 2), ("Retries", 2)),
            "counts",
        ),
        Form("Tank Gauge", "sample volume", (("Litres", 3), ("Millilitres", 3))),
        Form("Arcade League", "round score", (("North", 3), ("South", 3)), "points"),
    ),
    "val": (
        Form("Route Book", "trail length", (("Kilometres", 2), ("Metres", 3))),
        Form(
            "Orchard Grid",
            "tree position",
            (("Plot", 2), ("Lane", 2), ("Tree", 2)),
            "index",
        ),
    ),
    "test": (
        Form("Load Planner", "cargo mass", (("Tonnes", 2), ("Kilograms", 3))),
        Form("Pond Hockey", "series score", (("Herons", 3), ("Otters", 3)), "points"),
    ),
}

PADS = {
    "train": (
        ("123", "456", "789", "H0E"),
        ("789", "456", "123", "E0H"),
        ("12345", "67890", "HE"),
    ),
    "val": (("123", "456", "789", "0EH"), ("01234", "56789", "EH")),
    "test": (("789", "456", "123", "0HE"), ("12", "34", "56", "78", "90", "HE")),
}
ERASE = ("Backspace", "Delete digit", "Undo digit")
SIZE = {"train": 1472, "val": 352, "test": 352}


def groups(form, current):
    """Read the fixed-width fields from left to right. Empty input displays zero."""
    if len(current) > form.width or (current and not current.isdigit()):
        raise ValueError("Invalid readout")
    display = current.zfill(form.width)
    result = []
    for _, width in form.fields:
        result.append(display[:width])
        display = display[width:]
    return result


def _phrase(mode, name, value):
    if mode == "index":
        return f"{name.lower()} {value}"
    if mode in ("points", "drops"):
        unit = mode.removesuffix("s") if value == 1 else mode
        return (
            f"{value} {unit} for {name}"
            if mode == "points"
            else f"{value} {unit} of {name.lower()}"
        )
    unit = name.lower()
    if value == 1:
        unit = {"misses": "miss", "retries": "retry"}.get(unit, unit.removesuffix("s"))
    return f"{value} {unit}"


def _goal(form, desired, style):
    fields = list(zip(form.fields, groups(form, desired)))
    if form.mode == "measure" and style == 1:
        fields = [pair for pair in fields if int(pair[1])] or fields[-1:]
    parts = [_phrase(form.mode, name, int(value)) for (name, _), value in fields]
    request = (
        ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]
    )
    return (
        f"Set the {form.title} to {request}.",
        f"For the {form.title}, enter {request}.",
        f"Enter {request} as the {form.title}.",
    )[style]


def _layout(rng, split, form, erase):
    pad = rng.choice(PADS[split])
    keys = {"H": rng.choice(("Help", "Guide", "Keypad help")), "E": erase}
    rows = [
        [form.app, "TextView", "", [58, 39, 942, 86]],
        [form.title.capitalize(), "TextView", "", [58, 99, 942, 155]],
    ]
    width = 900 // len(form.fields)
    for i, (label, _) in enumerate(form.fields):
        left = 50 + i * width
        rows.append([label, "TextView", "", [left + 5, 180, left + width - 5, 226]])
        rows.append(["", "TextView", "", [left + 5, 226, left + width - 5, 303]])
    rows.append(["Digits shift left as you type", "TextView", "", [58, 322, 942, 366]])
    inset, top = rng.randrange(35, 66), rng.randrange(383, 414)
    height = (952 - top) // len(pad)
    for y, line in enumerate(pad):
        width = (1000 - 2 * inset) // len(line)
        for x, key in enumerate(line):
            left, upper = inset + x * width, top + y * height
            box = [left + 8, upper + 5, left + width - 8, upper + height - 5]
            rows.append([keys.get(key, key), "Button", "tap", box])
    return [[uid, *row] for uid, row in zip(rng.sample(range(1, 600), len(rows)), rows)]


def _screen(template, form, current):
    values = iter(groups(form, current))
    rows = []
    for uid, label, role, action, bounds in template:
        if not label:
            label = next(values)
        elif (not current and label in ERASE) or (
            len(current) == form.width and label.isdigit()
        ):
            action = ""
        rows.append([uid, label, role, action, bounds.copy()])
    return rows


def render(rows):
    """Only visible labels, bounds and enabled states affect the image."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (480, 960), "#f3f6fa")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((24, 164, 456, 297), 20, fill="#153e50")
    for _, label, role, action, box in rows:
        left, top, right, bottom = [v * d // 1000 for v, d in zip(box, image.size * 2)]
        if role == "Button":
            fill = "#ffffff" if action else "#e5eaf0"
            if action and label in ERASE:
                fill = "#d1e9ef"
            draw.rounded_rectangle(
                (left, top, right, bottom), 16, fill=fill, outline="#cbd5df"
            )
            size = 34 if label.isdigit() else 20
            colour = "#173958" if action else "#627487"
        elif box[1] == 180:
            size, colour = 19, "#bce6e8"
        elif box[1] == 226:
            size, colour = 49, "white"
        elif box[1] == 99:
            size, colour = 31, "#102f45"
        else:
            size, colour = 20, "#355774"
        while draw.textlength(label, font=_font(size)) > right - left - 12:
            size -= 1
        draw.text(
            ((left + right) // 2, (top + bottom) // 2),
            label,
            anchor="mm",
            font=_font(size),
            fill=colour,
        )
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=88)
    return out.getvalue()


def _number(rng, length):
    first = rng.choice("123456789")
    rest = "".join(rng.choices("0000123456789", k=length - 1))
    if length > 1 and rng.randrange(4) == 0:
        zeros = rng.randint(1, length - 1)
        rest = rest[:-zeros] + "0" * zeros
    return first + rest


def _wrong(rng, current):
    choices = "0123456789" if len(current) > 1 else "123456789"
    return current[:-1] + rng.choice(choices.replace(current[-1], ""))


def _key(current, desired, erase):
    if current == desired:
        return None
    return desired[len(current)] if desired.startswith(current) else erase


def _requests(rng, current, desired, form, erase):
    # Match stop, correction and different continuations on the very same display.
    requests = {None: current, _key(current, desired, erase): desired}
    if current and erase not in requests:
        requests[erase] = current[:-1] if rng.randrange(2) else _wrong(rng, current)
    remaining = form.width - len(current)
    if remaining:
        keys = [
            d for d in ("0123456789" if current else "123456789") if d not in requests
        ]
        for digit in rng.sample(keys, 4 - len(requests)):
            suffix = "".join(rng.choices("000123456789", k=rng.randrange(remaining)))
            requests[digit] = current + digit + suffix
    choices = list(requests.items())
    rng.shuffle(choices)
    return choices


def _trace(rng, split, form, length, correction, vision):
    desired = _number(rng, length)
    current = _wrong(rng, desired[: length // 2 + 1]) if correction else ""
    history = list(current)
    erase = rng.choice(ERASE)
    template = _layout(rng, split, form, erase)
    style = rng.randrange(3)
    while True:
        rows = _screen(template, form, current)
        ids = {label: uid for uid, label, _, state, _ in rows if state == "tap"}
        pixels = {"pixels": render(rows)} if vision else {}
        for key, value in _requests(rng, current, desired, form, erase):
            goal = _goal(form, value, style)
            yield {
                "app": form.app,
                "goal": goal,
                "instruction": goal,
                "history": history[-4:],
                "rows": [[*r[:4], r[4].copy()] for r in rows],
                "target": ids[key] if key is not None else None,
                **pixels,
            }
        key = _key(current, desired, erase)
        if key is None:
            break
        current = current[:-1] if key == erase else current + key
        history.append(key)


def examples(split, seed=42, samples=None, vision=True):
    """Use complete splits to keep matched goals and multi-step traces intact."""
    rng = random.Random(f"grouped-entry-v1/{split}/{seed}")
    count = SIZE[split] if samples is None else samples
    specs = [
        (form, length, correction)
        for form in FORMS[split]
        for length in range(1, form.width + 1)
        for correction in (False, True)
    ]
    n = 0
    while n < count:
        rng.shuffle(specs)
        for spec in specs:
            for row in _trace(rng, split, *spec, vision):
                yield {"id": f"grouped-{split}-{seed}-{n}", **row}
                n += 1
                if n == count:
                    return
