import io
import re
import unittest
from collections import Counter
from hashlib import sha256
from importlib.util import find_spec
from itertools import combinations, groupby

import grouped_entry as entry
from policy import describe


def batches(records):
    for _, episode in groupby(
        records, key=lambda r: tuple(row[0] for row in r["rows"])
    ):
        yield [list(group) for _, group in groupby(episode, key=lambda r: r["rows"])]


def pressed(record):
    if record["target"] is None:
        return None
    (label,) = [
        row[1]
        for row in record["rows"]
        if row[0] == record["target"] and row[3] == "tap"
    ]
    return label


def requested(form, goal):
    # Parse the request independently, restoring any omitted metric components.
    if form.mode == "measure":
        values = []
        for name, _ in form.fields:
            unit = name.lower().removesuffix("s")
            match = re.search(rf"\b(\d+) {unit}s?\b", goal)
            values.append(int(match[1]) if match else 0)
    else:
        values = [int(n) for n in re.findall(r"\d+", goal)]
    return "".join(
        str(value).zfill(width)
        for value, (_, width) in zip(values, form.fields, strict=True)
    ).lstrip("0")


class TestGroupedEntry(unittest.TestCase):
    def test_carry_and_implicit_zeros(self):
        forms = {f.app: f for f in entry.FORMS["train"]}
        board = forms["Cut List"]
        self.assertEqual(entry.groups(board, ""), ["00", "00", "0"])
        self.assertEqual(entry.groups(board, "1"), ["00", "00", "1"])
        self.assertEqual(entry.groups(board, "10"), ["00", "01", "0"])
        self.assertEqual(entry.groups(board, "105"), ["00", "10", "5"])
        self.assertEqual(entry.groups(board, "1050"), ["01", "05", "0"])
        self.assertIn("1 metre and 5 centimetres", entry._goal(board, "1050", 1))
        parcel = forms["Parcel Bench"]
        self.assertEqual(entry.groups(parcel, "4007"), ["04", "007"])
        self.assertEqual(
            entry._goal(parcel, "5000", 1), "For the parcel mass, enter 5 kilograms."
        )
        self.assertIn(
            "1 hit, 1 miss and 1 retry", entry._goal(forms["Target Review"], "10101", 0)
        )
        for current in ("123456", "bad"):
            with self.assertRaises(ValueError):
                entry.groups(board, current)

    def test_splits_and_repeatability(self):
        seen_apps, seen_pads, seen_prompts = set(), set(), set()
        for split, size in entry.SIZE.items():
            rows = list(entry.examples(split, vision=False))
            self.assertEqual(len(rows), size)
            self.assertEqual(len({r["id"] for r in rows}), size)
            self.assertEqual(
                rows[:35], list(entry.examples(split, samples=35, vision=False))
            )
            self.assertNotEqual(
                rows[:35], list(entry.examples(split, seed=9, samples=35, vision=False))
            )
            apps = {r["app"] for r in rows}
            self.assertEqual(apps, {form.app for form in entry.FORMS[split]})
            self.assertFalse(seen_apps & apps)
            positions = {
                tuple(re.sub("[HE]", "_", row) for row in pad)
                for pad in entry.PADS[split]
            }
            self.assertFalse(seen_pads.intersection(positions))
            seen_apps.update(apps)
            seen_pads.update(positions)
            for record in rows:
                prompt, options = describe(record)
                self.assertNotIn(prompt, seen_prompts)
                seen_prompts.add(prompt)
                self.assertIn(record["target"], options)
                self.assertEqual(record["instruction"], record["goal"])
                self.assertNotIn("pixels", record)

    def test_every_state_and_transition(self):
        for split, forms in entry.FORMS.items():
            by_name = {f.app: f for f in forms}
            coverage, decisions = Counter(), Counter()
            truncated = 0
            for trace in batches(entry.examples(split, vision=False)):
                form = by_name[trace[0][0]["app"]]
                (goal,) = [r["goal"] for r in trace[-1] if r["target"] is None]
                history = trace[0][0]["history"].copy()
                current = "".join(history)
                coverage[form.app, len(requested(form, goal)), bool(history)] += 1
                for i, state in enumerate(trace):
                    expected = 2 if len(current) == form.width else 4
                    self.assertEqual(len(state), expected)
                    self.assertEqual(len({pressed(r) for r in state}), expected)
                    self.assertIn(None, {pressed(r) for r in state})
                    labels = [row[1] for row in state[0]["rows"]]
                    self.assertEqual(
                        labels[2 : 2 + 2 * len(form.fields) : 2],
                        [k for k, _ in form.fields],
                    )
                    digits = labels[3 : 2 + 2 * len(form.fields) : 2]
                    self.assertEqual(
                        list(map(len, digits)), [w for _, w in form.fields]
                    )
                    self.assertEqual("".join(digits), current.zfill(form.width))
                    truncated += len(history) > 4
                    for record in state:
                        self.assertEqual(record["history"], history[-4:])
                        desired = requested(form, record["goal"])
                        label = pressed(record)
                        if desired == current:
                            self.assertIsNone(label)
                            decisions["stop"] += 1
                        elif desired.startswith(current):
                            self.assertEqual(label, desired[len(current)])
                            decisions["digit"] += 1
                        else:
                            self.assertIn(label, entry.ERASE)
                            self.assertTrue(desired.startswith(current[:-1]))
                            decisions["erase"] += 1
                    (main,) = [r for r in state if r["goal"] == goal]
                    label = pressed(main)
                    if label is None:
                        self.assertEqual(i, len(trace) - 1)
                    else:
                        history.append(label)
                        current = (
                            current[:-1] if label in entry.ERASE else current + label
                        )
            expected = Counter(
                (f.app, n, fix)
                for f in forms
                for n in range(1, f.width + 1)
                for fix in (False, True)
            )
            self.assertEqual(coverage, expected)
            self.assertGreater(truncated, 0)
            self.assertEqual(
                decisions,
                Counter(digit=774, erase=321, stop=377)
                if split == "train"
                else Counter(digit=185, erase=77, stop=90),
            )

    def test_layout(self):
        for split in entry.FORMS:
            for trace in batches(entry.examples(split, vision=False)):
                for state in trace:
                    rows = state[0]["rows"]
                    self.assertEqual(len({row[0] for row in rows}), len(rows))
                    numbers = [
                        label
                        for _, label, role, *_ in rows
                        if label.isdigit() and role == "Button"
                    ]
                    self.assertEqual(sorted(numbers), list("0123456789"))
                    boxes = [r[4] for r in rows]
                    self.assertTrue(
                        all(
                            0 <= l < r <= 1000 and 0 <= t < b <= 1000
                            for l, t, r, b in boxes
                        )
                    )
                    for a, b in combinations(boxes, 2):
                        self.assertTrue(
                            a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]
                        )

    @unittest.skipUnless(find_spec("PIL"), "Pillow required to render grouped inputs")
    def test_readable_jpeg_and_split_isolation(self):
        from PIL import Image

        seen = set()
        for split in entry.SIZE:
            digests = set()
            plain = iter(entry.examples(split, vision=False))
            for trace in batches(entry.examples(split)):
                for state in trace:
                    (frame,) = {r["pixels"] for r in state}
                    digests.add(sha256(frame).digest())
                    for r in state:
                        self.assertEqual(
                            {k: v for k, v in r.items() if k != "pixels"}, next(plain)
                        )
                    with Image.open(io.BytesIO(frame)) as image:
                        self.assertEqual(image.format, "JPEG")
                        self.assertEqual(image.size, (480, 960))
                        gray = image.convert("L")
                    for _, label, _, _, box in state[0]["rows"]:
                        x1, y1, x2, y2 = [
                            v * d // 1000 for v, d in zip(box, gray.size * 2)
                        ]
                        lo, hi = gray.crop(
                            (x1 + 5, y1 + 5, x2 - 5, y2 - 5)
                        ).getextrema()
                        self.assertGreater(hi - lo, 60, label)
            self.assertIsNone(next(plain, None))
            self.assertTrue(digests.isdisjoint(seen))
            seen.update(digests)
