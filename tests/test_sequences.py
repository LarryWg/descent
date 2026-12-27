import io
import re
import unittest
from collections import Counter, defaultdict
from importlib.util import find_spec
from itertools import combinations, pairwise

from policy import describe
from sequences import CONTEXTS, ERASE, PADS, SIZE, examples


def current(record):
    value = ""
    for label in record["history"]:
        if label in ERASE:
            assert value
            value = value[:-1]
        else:
            assert len(label) == 1 and label.isdigit()
            value += label
    return value


def key(record):
    if record["target"] is None:
        return None
    (name,) = [
        r[1] for r in record["rows"] if r[0] == record["target"] and r[3] == "tap"
    ]
    return name


class TestSequences(unittest.TestCase):
    def test_splits(self):
        for a, b in combinations(SIZE, 2):
            self.assertTrue(set(PADS[a]).isdisjoint(PADS[b]))
            self.assertTrue(
                {r[0] for r in CONTEXTS[a]}.isdisjoint(r[0] for r in CONTEXTS[b])
            )
        for split, size in SIZE.items():
            rows = list(examples(split))
            self.assertEqual(len(rows), size)
            self.assertEqual(len({r["id"] for r in rows}), size)
            self.assertEqual(len({describe(r)[0] for r in rows}), size)
            self.assertEqual(rows[:15], list(examples(split, samples=15)))
            self.assertNotEqual(rows[:15], list(examples(split, seed=13, samples=15)))
            self.assertEqual({r["app"] for r in rows}, {x[0] for x in CONTEXTS[split]})
            self.assertTrue(
                {"Clock", "Settings", "Files"}.isdisjoint(r["app"] for r in rows)
            )

    def test_control_grounding(self):
        for split in SIZE:
            modes = {app: mode for app, _, _, mode in CONTEXTS[split]}
            counts = Counter()
            for r in examples(split):
                bits = r["rows"]
                self.assertEqual(len(bits), len({x[0] for x in bits}))
                self.assertTrue(
                    all(
                        0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000
                        for *_, (x1, y1, x2, y2) in bits
                    )
                )
                self.assertEqual(r["instruction"], r["goal"])
                value = current(r)
                goal = "".join(re.findall("[0-9]+", r["goal"]))
                shown = bits[2][1]
                if modes[r["app"]] == "literal":
                    self.assertEqual(shown, value or "Empty")
                    if len(value) > 1 and value.startswith("0"):
                        counts["literal_zero"] += 1
                else:
                    self.assertEqual(int(shown), int(value or "0"))
                    if goal == "0":
                        goal = ""
                pressed = key(r)
                if value == goal:
                    self.assertIsNone(pressed)
                    counts["stop"] += 1
                elif goal.startswith(value):
                    self.assertEqual(pressed, goal[len(value)])
                    counts["digit"] += 1
                else:
                    self.assertIn(pressed, ERASE)
                    self.assertTrue(goal.startswith(value[:-1]))
                    counts["fix"] += 1
                    if len(value) == len(goal):
                        counts["typo"] += 1
            self.assertEqual(counts["stop"], SIZE[split] // 4)
            self.assertEqual(counts["fix"], SIZE[split] * 3 // 16)
            self.assertEqual(counts["digit"], SIZE[split] * 9 // 16)
            self.assertGreater(counts["literal_zero"], 0)
            self.assertTrue(0 < counts["typo"] < counts["fix"])

    def test_paired_goals_and_replay(self):
        for split in SIZE:
            episodes = defaultdict(list)
            rows = list(examples(split))
            for i in range(0, len(rows), 4):
                group = rows[i : i + 4]
                self.assertEqual(len({r["target"] for r in group}), 4)
                self.assertIn(None, {r["target"] for r in group})
                for r in group:
                    self.assertEqual(r["history"], group[0]["history"])
                    self.assertEqual(r["rows"], group[0]["rows"])
                episodes[tuple(x[0] for x in group[0]["rows"])].append(group)
            for groups in episodes.values():
                (goal,) = [r["goal"] for r in groups[-1] if r["target"] is None]
                for group, following in pairwise(groups):
                    (match,) = [r for r in group if r["goal"] == goal]
                    self.assertEqual(
                        match["history"] + [key(match)], following[0]["history"]
                    )

    @unittest.skipUnless(
        find_spec("PIL"), "Pillow required for optional image generation"
    )
    def test_frames(self):
        from PIL import Image

        for split in SIZE:
            rows = list(examples(split, samples=12, vision=True))
            for expected, real in zip(examples(split), rows):
                self.assertEqual(
                    expected, {k: v for k, v in real.items() if k != "pixels"}
                )
            self.assertEqual(len({r["pixels"] for r in rows}), 3)
            for r in rows[::4]:
                with Image.open(io.BytesIO(r["pixels"])) as im:
                    self.assertEqual(im.size, (480, 960))
                    self.assertEqual(im.format, "JPEG")
                    im.verify()
