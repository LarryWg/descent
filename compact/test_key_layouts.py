"""Check that synthetic display changes preserve the teacher's actions."""

import unittest
from itertools import islice

from compact import key_layouts
from compact.state import observe


class DisplayTest(unittest.TestCase):
    def test_matched_cases(self):
        plain = islice(key_layouts.examples("train", False), 128)
        varied = islice(key_layouts.examples("train"), 128)
        for a, b in zip(plain, varied, strict=True):
            for attr in ("goal", "target", "id"):
                self.assertEqual(a[attr], b[attr])
            self.assertNotEqual(a["rows"], b["rows"])
            self.assertIn(b["target"], observe(b).ids)
            values = [r[1] for r in a["rows"] if r[2] == "TextView" and r[1].isdigit()]
            display = b["rows"][1][1]
            self.assertEqual(
                "".join(c for c in display if c.isdigit()), "".join(values)
            )
            self.assertTrue(
                set("0123456789") <= {row[1] for row in b["rows"] if row[3] == "tap"}
            )

    def test_no_target_in_rendering(self):
        row = next(key_layouts.examples("train", False))
        a = key_layouts.change_display(row)
        b = key_layouts.change_display(
            {**row, "goal": "A new request", "target": -1, "id": 0}
        )
        self.assertEqual(a["rows"], b["rows"])
        self.assertEqual(a["history"], b["history"])

    def test_unseen_forms(self):
        train = {r.app for r in key_layouts.grouped.FORMS["train"]}
        test = {r.app for r in key_layouts.UNSEEN}
        self.assertTrue(train.isdisjoint(test))
