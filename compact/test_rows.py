"""Preserve row IDs, selected labels and ambiguity in synthetic layouts."""

import unittest

from compact.rows import compact_rows


class RowTest(unittest.TestCase):
    def setUp(self):
        self.container = [7, "Archive", "LinearLayout", "tap", [0, 0, 200, 60]]
        self.title = [21, "ARCHIVE", "TextView", "", [5, 5, 195, 55]]
        self.other = [31, "Map", "Button", "tap", [200, 0, 400, 60]]
        self.record = {"rows": [self.container, self.title, self.other]}

    def test_unique_nested_copy(self):
        out = compact_rows(self.record)
        self.assertEqual(out["rows"], [self.container, self.other])
        self.assertEqual(len(self.record["rows"]), 3)
        self.assertEqual(compact_rows(out), out)

    def test_keep_state_and_unrelated_text(self):
        for col, value in [
            (1, "Other"),
            (2, "field"),
            (3, "tap"),
            (3, "selected"),
            (3, "disabled"),
            (4, [0, 1, 195, 110]),
            (4, self.container[4]),
            (4, None),
        ]:
            with self.subTest(col=col, value=value):
                row = self.title.copy()
                row[col] = value
                rec = {"rows": [self.container, row]}
                self.assertEqual(compact_rows(rec), rec)

    def test_keep_ambiguous_or_disabled_parent(self):
        duplicate = [99, *self.container[1:]]
        rec = {"rows": [*self.record["rows"], duplicate]}
        self.assertEqual(compact_rows(rec), rec)
        self.container[3] = "tap disabled"
        self.assertEqual(compact_rows(self.record), self.record)

    def test_explicit_menus_and_missing_bounds_are_unchanged(self):
        rec = {**self.record, "actions": []}
        self.assertEqual(compact_rows(rec), rec)
        self.container.pop()
        self.assertEqual(compact_rows(self.record), self.record)
