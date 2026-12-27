"""Check how the tab pointer handles synthetic controls and token positions."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from compact.pointer import mapping, matches
from compact.role_data import instructions, marked
from compact.role_data import test_screens as reserve
from compact.role_export import assign
from compact.state import observe


class PointerTest(unittest.TestCase):
    def setUp(self):
        self.record = {
            "goal": "Open Blue",
            "app": "Swatches",
            "rows": [[9, "Blue", "Tab", "tap"], [6, "Red", "Tab", "tap"]],
        }
        self.encoding = SimpleNamespace(
            offsets=[(0, 0), (0, 4), (5, 9), (0, 0)], overflowing=[]
        )

    def test_unique_match(self):
        obs = observe(self.record)
        table = mapping(obs, self.encoding)
        self.assertEqual(np.argwhere(table).tolist(), [[obs.ids.index(9), 2]])

    def test_ineligible(self):
        for status in ("tap disabled", "tap selected", "", "selected"):
            self.record["rows"][0][3] = status
            self.assertFalse(mapping(observe(self.record), self.encoding).any())

    def test_duplicate_selected_or_tappable(self):
        for status in ("tap", "selected"):
            record = {
                **self.record,
                "rows": self.record["rows"] + [[7, "BLUE", "Tab", status]],
            }
            self.assertFalse(mapping(observe(record), self.encoding).any())

    def test_overflow(self):
        self.encoding.overflowing = [object()]
        self.assertFalse(mapping(observe(self.record), self.encoding).any())

    def test_words(self):
        goal = "Blues, BLUE  hIll!"
        offsets = [(0, 5), (5, 6), (7, 11), (13, 15), (15, 17), (17, 18)]
        self.assertEqual(list(matches("Blue", goal, offsets)), [2])
        self.assertEqual(list(matches("Blue hill", goal, offsets)), [2, 3, 4])
        self.assertEqual(list(matches("", goal, offsets)), [])

    def test_conflicts_and_context_flow_to_stop(self):
        scores = torch.tensor([0.1, 0.2, 0.3, 0.4])
        table = torch.zeros(4, 9)
        table[1, 1:3] = 1
        table[2, 2] = 1
        table[3, 3] = 1
        probs = assign(scores, table, torch.tensor([3]))
        torch.testing.assert_close(probs, torch.tensor([0.8, 0.2, 0.0, 0.0]))

    def test_empty_menu(self):
        record = {**self.record, "rows": []}
        obs = observe(record)
        table = torch.from_numpy(mapping(obs, self.encoding))
        probs = assign(torch.full((4,), 0.25), table, torch.tensor([1]))
        self.assertEqual(probs.tolist(), [1, 0, 0])

    def test_app_and_destination_share_name(self):
        goal, offset = marked("In {a}, select {x}.", "Blue", "Blue", "", False)
        self.assertEqual(offset, goal.rindex("Blue"))
        self.assertIsNone(marked("Ask about {x}.", "Blue", "", "", True)[1])

    def test_disjoint_requests_and_valid_answers(self):
        train = {goal for goal, _ in instructions("train")}
        dev = {goal for goal, _ in instructions("dev")}
        self.assertTrue(train.isdisjoint(dev))
        held = list(reserve())
        self.assertEqual(len({r["id"] for r in held}), 720)
        self.assertEqual(sum(r["target"] is None for r in held), 432)
        self.assertTrue((train | dev).isdisjoint(r["goal"] for r in held))
        for row in held:
            self.assertIn(row["target"], observe(row).ids)
