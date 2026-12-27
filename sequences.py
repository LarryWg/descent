"""Synthetic Android digit-entry traces with paired stop and continue decisions."""

import io
import random
from functools import lru_cache

# Numeric displays may pad with zeros. Literal boards preserve entered zeros.
CONTEXTS = {
    "train": (
        ("Trail Atlas", "waypoint label", "Marker", "literal"),
        ("Stack Count", "box count", "Pallet", "number"),
        ("Court Board", "home score", "Away score", "padded"),
        ("Tile Mosaic", "number pattern", "Board", "literal"),
        ("Unit Lab", "distance in metres", "Last conversion", "number"),
        ("Lap Counter", "lap total", "Lane", "padded"),
    ),
    "val": (
        ("Garden Map", "plot label", "Bed", "literal"),
        ("Tank Monitor", "volume in litres", "Tank", "padded"),
    ),
    "test": (
        ("Stage Desk", "scene label", "Stage", "literal"),
        ("Pixel Editor", "brush width in pixels", "Layer", "padded"),
    ),
}
PADS = {
    "train": (("123456789", 3), ("789456123", 3), ("1234567890", 5)),
    "val": (("1357924680", 5), ("0123456789", 2)),
    "test": (("0123456789", 5), ("1234567890", 2)),
}
SIZE = {"train": 768, "val": 192, "test": 192}
ERASE = ("Backspace", "Erase last", "Undo digit")


def _goal(field, mode, digits, style):
    if not digits and mode == "literal":
        return f"Clear the {field}."
    value = digits or "0"
    if mode == "literal":
        return (
            f"Enter {value} exactly as the {field}."
            if style
            else f"Show {value} on the {field}."
        )
    return (
        f"Set the {field} to {value}." if style else f"Enter {value} for the {field}."
    )


def _layout(rng, split, app, field, extra, erase):
    digits, columns = rng.choice(PADS[split])
    digit_rows = [list(digits[i : i + columns]) for i in range(0, len(digits), columns)]
    aux = [rng.choice(("Help", "Guide", "Hints")), erase]
    rng.shuffle(aux)
    if len(digits) == 9:
        aux.insert(1, "0")
    grid = [*digit_rows, aux]
    # Draw the same normalized boxes used by the Android rows.
    boxes = [
        [app, "TextView", "", [52, 42, 948, 90]],
        [field.capitalize(), "TextView", "", [52, 115, 948, 152]],
        ["", "TextView", "", [52, 160, 948, 265]],
        [f"{extra} {rng.randrange(1, 99)}", "TextView", "", [52, 275, 948, 320]],
    ]
    inset = rng.randint(35, 72)
    top = rng.randint(345, 385)
    step = (940 - top) // len(grid)
    for y, names in enumerate(grid):
        width = (1000 - 2 * inset) // len(names)
        for x, key in enumerate(names):
            left, upper = inset + x * width, top + y * step
            box = [left + 8, upper + 5, left + width - 8, upper + step - 5]
            boxes.append([key, "Button", "tap", box])
    ids = rng.sample(range(1, 420), len(boxes))
    return [[uid, *box] for uid, box in zip(ids, boxes)]


@lru_cache(maxsize=16)
def _font(size):
    from PIL import ImageFont

    return ImageFont.load_default(size=size)


def render(rows):
    """Render only the observation. No goal, pointer or answer goes into the image."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (480, 960), "#f1f5f9")
    draw = ImageDraw.Draw(image)
    for i, (_, text, role, action, box) in enumerate(rows):
        left, top, right, bottom = [v * d // 1000 for v, d in zip(box, image.size * 2)]
        x, y = (left + right) // 2, (top + bottom) // 2
        if role == "Button":
            draw.rounded_rectangle(
                (left, top, right, bottom),
                radius=15,
                fill="white" if action else "#e2e8f0",
                outline="#cbd5e1",
            )
            size = 35 if text.isdigit() else 20
            color = "#173354" if action else "#526781"
        elif i == 2:
            draw.rounded_rectangle(
                (left, top, right, bottom), radius=15, fill="#153c4a"
            )
            size, color = 50, "white"
        else:
            size, color = (27, "#142e47") if i == 0 else (22, "#32516e")
        draw.text((x, y), text, anchor="mm", font=_font(size), fill=color)
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=88)
    return out.getvalue()


def _trace(rng, split, context, length, vision):
    app, field, extra, mode = context
    erase = rng.choice(ERASE)
    template = _layout(rng, split, app, field, extra, erase)
    style = rng.randrange(2)
    initial = rng.choice("000123456789" if mode == "literal" else "123456789")
    number = initial + "".join(rng.choices("0123456789", k=length - 1))
    # Some episodes start just after correcting a stray digit.
    prior = [rng.choice("123456789"), erase] if rng.randrange(4) == 0 else []
    for i in range(length + 1):
        prefix = number[:i]
        shown = {
            "number": prefix or "0",
            "literal": prefix or "Empty",
            "padded": prefix.zfill(6),
        }[mode]
        rows = [
            [
                uid,
                shown if j == 2 else name,
                role,
                "" if name == erase and not prefix else state,
                box.copy(),
            ]
            for j, (uid, name, role, state, box) in enumerate(template)
        ]
        keys = {name: uid for uid, name, _, action, _ in rows if action}
        # Include the full demonstration goal alongside counterfactual requests.
        requests = [(prefix, None)]
        if i < length:
            requests.append((number, number[i]))
        if prefix:
            corrected = prefix[:-1]
            # Include same-length typos as well as one excess key.
            if rng.randrange(2):
                valid = "123456789" if i == 1 and mode != "literal" else "0123456789"
                corrected += rng.choice(valid.replace(prefix[-1], ""))
            requests.append((corrected, erase))
        digits = "123456789" if not prefix and mode != "literal" else "0123456789"
        alternatives = [d for d in digits if d != number[i : i + 1]]
        for digit in rng.sample(alternatives, 4 - len(requests)):
            suffix = "".join(rng.choices("0123456789", k=rng.randint(0, min(2, 5 - i))))
            requests.append((prefix + digit + suffix, digit))
        rng.shuffle(requests)
        pixels = {"pixels": render(rows)} if vision else {}
        for desired, key in requests:
            goal = _goal(field, mode, desired, style)
            yield {
                "app": app,
                "goal": goal,
                "instruction": goal,
                "history": prior + list(prefix),
                "rows": [[*row[:4], row[4].copy()] for row in rows],
                "target": keys[key] if key is not None else None,
                **pixels,
            }


def examples(split, seed=42, samples=None, vision=False):
    """Yield matched quartets in complete trajectories. Use full splits for evaluation."""
    rng = random.Random(f"number-boards-v1/{split}/{seed}")
    count = SIZE[split] if samples is None else samples
    n = 0
    while n < count:
        for context in rng.sample(CONTEXTS[split], len(CONTEXTS[split])):
            length = rng.randint(1, 5)
            for digits in (length, 6 - length):
                for row in _trace(rng, split, context, digits, vision):
                    yield {"id": f"digits-{split}-{seed}-{n}", **row}
                    n += 1
                    if n == count:
                        return
