import unittest
from collections import Counter
from unittest.mock import patch

from policy import describe
from report_data import capture, examples, pages


def controls(fields):
    labels = [
        fields[k]
        for k in ("up", "toggle", "selection", "first", "second", "third")
        if k in fields
    ]
    others = [
        " ".join(fields[k].split()) for k in ("title", "summary", "body") if k in fields
    ]
    return [
        [j + 1, v, "Button", "tap" if j < len(labels) else ""]
        for j, v in enumerate(labels + others)
    ]


class ReportTests(unittest.TestCase):
    def test_same_request_on_menu_and_two_report_states(self):
        layouts = list(pages())
        self.assertEqual(len(layouts), 96)
        self.assertEqual(layouts, list(pages()))
        names = set()
        totals = Counter()
        for i in range(0, len(layouts), 3):
            blocks = []
            for j in range(i, i + 3):
                page = layouts[j]
                items = list(examples(j, page, controls(page[1])))
                self.assertEqual(len(items), 5)
                blocks.append(items)
                for r in items:
                    self.assertNotIn(r["id"], names)
                    names.add(r["id"])
                    prompt, ids = describe(r, full_state=True)
                    self.assertIn(r["target"], ids)
                    self.assertNotIn(r["id"], prompt)
                    totals["stop" if r["target"] is None else "act"] += 1
            menu, one, two = blocks
            self.assertIsNone(menu[-1]["target"])
            for a, b, c in zip(menu[:4], one[:4], two[:4], strict=True):
                self.assertEqual(a["goal"], b["goal"])
                self.assertEqual(b["goal"], c["goal"])
                self.assertEqual(a["rows"][a["target"] - 1][1], b["history"][-1])
            for detail in (one, two):
                self.assertIsNone(detail[0]["target"])
                self.assertEqual(detail[-1]["target"], 1)
            for idx in (2, 3):
                self.assertEqual({one[idx]["target"], two[idx]["target"]}, {2, None})
        self.assertEqual(totals, {"act": 288, "stop": 192})

    def test_ambiguous_control_or_stale_status_is_rejected(self):
        page = list(pages())[1]
        rows = controls(page[1])
        for malformed in (rows[:-1], rows + [rows[1]], rows[1:]):
            with self.assertRaises(ValueError):
                list(examples(1, page, malformed))
        with patch("report_data.device.shell") as command:
            with self.assertRaises(ValueError):
                capture({"title": "Unexpected/input"})
            command.assert_not_called()
