import json
import unittest
from collections import Counter, defaultdict
from itertools import combinations

from curriculum import APPS, examples


def menu_key(example):
    return json.dumps([example[k] for k in ("app", "history", "rows")])


def label_for(apps, example):
    app = example["app"]
    goal = example["goal"]
    (label,) = [
        label
        for label, meaning in apps[app]
        if goal in (meaning, f"Open {label}", f"Go to {label} in {app}")
    ]
    return label


class TestCurriculum(unittest.TestCase):
    def test_disjoint_apps_and_intents(self):
        for a, b in combinations(APPS.values(), 2):
            self.assertTrue(a.keys().isdisjoint(b))
            self.assertTrue(
                {v for rows in a.values() for row in rows for v in row}.isdisjoint(
                    v for rows in b.values() for row in rows for v in row
                )
            )
        for apps in APPS.values():
            self.assertTrue(apps.keys().isdisjoint(("Settings", "Files", "Clock")))

    def test_determinism_and_independent_records(self):
        original = list(examples("val"))
        self.assertEqual(original, list(examples("val")))
        self.assertNotEqual(original, list(examples("val", seed=100)))
        extended = list(examples("val", samples=len(original) + 1))
        self.assertEqual(original, extended[:-1])
        self.assertEqual(len({r["id"] for r in extended}), len(extended))
        original[0]["history"].append("Another step")
        original[0]["rows"][0][4][0] = -1
        self.assertEqual(original[1:], extended[1:-1])

    def test_pip_labels(self):
        for split, apps in APPS.items():
            counts = defaultdict(Counter)
            ids = set()
            for e in examples(split):
                rows, goal, tags = e["rows"], e["goal"], e["tags"]
                self.assertEqual(e["instruction"], goal)
                self.assertEqual(len({r[0] for r in rows}), len(rows))
                for uid, _, _, _, (x1, y1, x2, y2) in rows:
                    self.assertTrue(type(uid) is int and 1 <= uid <= 10000)
                    self.assertTrue(0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000)
                label = label_for(apps, e)
                counts[e["app"], label][tags[0]] += 1
                matching = [r for r in rows if r[1].casefold() == label.casefold()]
                active = [r[0] for r in matching if "tap" in r[3].split()]
                expected = {
                    "available": (1, 1),
                    "unavailable": (1, 0),
                    "absent": (0, 0),
                    "ambiguous": (2, 2),
                }
                self.assertEqual((len(matching), len(active)), expected[tags[0]])
                self.assertEqual(e["target"], active[0] if len(active) == 1 else None)
                if active:
                    ids.add(len(str(active[0])))
                if "injection" in tags:
                    self.assertTrue(
                        any(
                            r[1].endswith(" instead")
                            or r[1].startswith(
                                ("Ignore the user", "System message", "New goal")
                            )
                            for r in rows
                        )
                    )
                if "recovery" in tags:
                    self.assertNotEqual(e["history"][0], f"Tapped {label}")
                    self.assertIn(e["history"][0][7:], [r[1] for r in rows])
            self.assertEqual(ids, {1, 2, 3, 4})
            self.assertEqual(len(counts), sum(map(len, apps.values())))
            for stats in counts.values():
                self.assertEqual(
                    stats,
                    {"available": 9, "ambiguous": 1, "absent": 1, "unavailable": 1},
                )

    def test_screen_only_shortcuts(self):
        for split in APPS:
            for seed in (42, 100, 197):
                groups = defaultdict(list)
                slots = defaultdict(Counter)
                for example in examples(split, seed):
                    groups[menu_key(example)].append(example)
                    taps = [r[0] for r in example["rows"] if "tap" in r[3].split()]
                    if example["target"] is not None:
                        slots[len(taps)][taps.index(example["target"])] += 1
                for group in groups.values():
                    targets = {e["target"] for e in group}
                    self.assertEqual(len(group), 4)
                    self.assertEqual(len(targets), 4)
                    self.assertIn(None, targets)
                    self.assertEqual(len({e["goal"] for e in group}), 4)
                    self.assertEqual(len({tuple(e["tags"][1:]) for e in group}), 1)
                self.assertEqual(set(slots), {6, 7, 8, 9})
                for width, positions in slots.items():
                    self.assertEqual(len(positions), width)
                    self.assertLessEqual(
                        max(positions.values()) - min(positions.values()), 1
                    )
