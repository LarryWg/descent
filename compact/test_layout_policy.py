"""Check keypad routing for matched, ambiguous and unrelated numeric controls."""

import unittest
from collections import Counter

import torch
from torch import nn

from compact.entry import single_keys
from compact.entry_checks import items
from compact.layout_policy import ALIGNED, Keypads
from compact.state import observe


class Fixed(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, vectors, features, counts, lengths):
        return features.new_full(features.shape[:2], self.value)


class LayoutTest(unittest.TestCase):
    def setUp(self):
        self.record = {
            "goal": "Enter 20 trays and 3 boxes.",
            "app": "Inventory",
            "rows": [
                [1, "00t 00b", "TextView", ""],
                [2, "00", "Button", "tap"],
                *[[j + 15, str(j), "Button", "tap"] for j in range(10)],
            ],
        }

    def test_alignment(self):
        def flag(row):
            return observe(single_keys(row)).features[0, ALIGNED]

        self.assertEqual(flag(self.record), 1)
        self.assertEqual(flag({**self.record, "app": "Another app"}), 1)
        for goal in ["Enter 20 trays", "Enter 20 ships and 3 cars", "Add 20 and 3"]:
            self.assertEqual(flag({**self.record, "goal": goal}), 0)
        self.record["rows"].append([35, "3", "Button", "tap"])
        self.assertEqual(flag(self.record), 0)

    def test_mask_applies_to_all_logits_per_observation(self):
        a = observe(single_keys(self.record))
        b = observe({**single_keys(self.record), "goal": "Add 20 and 3"})
        self.assertEqual(len(a.labels), len(b.labels))
        features = torch.stack([torch.from_numpy(s.features) for s in (a, b, a)])
        scores = Keypads(Fixed(6), Fixed(3))(None, features, None, None)
        expected = torch.tensor([3.0, 6.0, 3.0])[:, None].expand_as(scores)
        torch.testing.assert_close(scores, expected)

    def test_intent_diagnostic(self):
        modes = Counter()
        screens = {}
        for i, j, mode, obs, target in items():
            modes[mode] += 1
            self.assertEqual(screens.setdefault((i, j), obs["rows"]), obs["rows"])
            self.assertEqual(target is None, mode != "entry")
            self.assertIn(target, observe(single_keys(obs)).ids)
        self.assertEqual(
            modes, dict.fromkeys(("entry", "ask", "explain", "cancel"), 48)
        )
        self.assertEqual(len(screens), 48)
