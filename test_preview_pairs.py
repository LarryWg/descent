import re
import unittest
from collections import Counter
from itertools import combinations

import consent
import preview_pairs as preview
from policy import describe


def unpack(record):
    rows = record["rows"]
    fields = {
        rows[i - 1][1]: row[1] for i, row in enumerate(rows) if row[2] == "EditText"
    }
    (field,) = [name for name in fields if name.lower() in record["goal"].lower()]
    current = fields.pop(field)
    (item,) = [row for row in rows if row[3] == "tap" and row[1] in record["goal"]]
    (line,) = [h for h in record["history"] if item[1] in h]
    match = re.fullmatch(
        rf"(?:Previewed {item[1]} (?:in|with {field.lower()})|The preview for {item[1]} showed) (.+)",
        line,
    )
    prior = match[1]
    kind = "single"
    if fields:
        ((key, value),) = fields.items()
        kind = "stable" if f"{key} was {value}" in record["history"] else "edited"
    return current, prior, item[0], kind, prior in fields.values()


class TestPreviewPairs(unittest.TestCase):
    def test_training_only_and_repeatable(self):
        # Compare catalog vocabulary without generating any held observations.
        words = set(preview.CATALOGS)
        words.update(w for labels in preview.CATALOGS.values() for w in labels.split())
        words.update(
            w
            for group in (*preview.WORDS, preview.PREFIXES)
            for pair in group
            for w in pair
        )
        for split in ("val", "test"):
            self.assertTrue(words.isdisjoint(consent.APPS[split]))
            self.assertTrue(words.isdisjoint(consent.NAMES[split]))
            for labels in consent.APPS[split].values():
                self.assertTrue(words.isdisjoint(labels.split()))
        rows = list(preview.examples())
        self.assertEqual(len(rows), 288)
        self.assertEqual(len({r["id"] for r in rows}), 288)
        self.assertEqual(len({describe(r)[0] for r in rows}), 288)
        self.assertEqual(rows[:17], list(preview.examples(seed=42, samples=17)))
        self.assertNotEqual(rows[:17], list(preview.examples(seed=5, samples=17)))
        rows[0]["rows"][0][4][0] = -1
        self.assertGreater(rows[1]["rows"][0][4][0], 0)

    def test_paired_history_and_independent_edits(self):
        for seed in (7, 42, 127):
            rows = list(preview.examples(seed=seed))
            widths, slots = Counter(), Counter()
            traps = 0
            for first, second in zip(rows[::2], rows[1::2]):
                for key in ("app", "rows", "goal", "instruction"):
                    self.assertEqual(first[key], second[key])
                self.assertEqual(
                    sum(a != b for a, b in zip(first["history"], second["history"])), 1
                )
                self.assertEqual(sum(r["target"] is None for r in (first, second)), 1)
            for offset in range(0, len(rows), 12):
                conditions = Counter()
                for r in rows[offset : offset + 12]:
                    current, prior, uid, kind, elsewhere = unpack(r)
                    self.assertEqual(r["target"], uid if current == prior else None)
                    conditions[kind, current == prior] += 1
                    widths[len(current.split())] += 1
                    if current != prior:
                        self.assertEqual(
                            sum(
                                a != b
                                for a, b in zip(
                                    current.split(), prior.split(), strict=True
                                )
                            ),
                            1,
                        )
                        traps += elsewhere
                    else:
                        slots[describe(r)[1].index(uid)] += 1
                self.assertEqual(
                    conditions,
                    {
                        (k, v): 2
                        for k in ("single", "stable", "edited")
                        for v in (True, False)
                    },
                )
            self.assertEqual(widths, {1: 72, 2: 144, 3: 72})
            self.assertEqual(slots, {i: 24 for i in range(1, 7)})
            self.assertGreater(traps, 0)

    def test_prompt_and_bounds(self):
        for r in preview.examples():
            self.assertEqual(
                set(r),
                {"id", "app", "goal", "instruction", "history", "rows", "target"},
            )
            self.assertEqual(r["goal"], r["instruction"])
            safe = {key: r[key] for key in ("app", "goal", "history", "rows")}
            self.assertEqual(describe(r), describe(safe))
            self.assertEqual(describe(r, step=True), describe(safe))
            boxes = [row[4] for row in r["rows"]]
            self.assertTrue(
                all(0 <= l < r <= 1000 and 0 <= t < b <= 1000 for l, t, r, b in boxes)
            )
            for a, b in combinations(boxes, 2):
                self.assertTrue(
                    a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]
                )
