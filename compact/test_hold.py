"""A learned veto may remove an action and can never invent one."""

import unittest

import numpy as np

from compact import hold_data, hold_train, semantic_hold
from compact.hold import features, withhold


class HoldTest(unittest.TestCase):
    def test_veto_cannot_execute_or_change_targets(self):
        for action in (None, 0, 17):
            proposal = {"prediction": action, "p_stop": 0.1, "confidence": 0.9}
            for b in (-5, 5):
                m = {
                    "weights": {},
                    "order": 1,
                    "threshold": 0.5,
                    "bias": b,
                    "coefficients": np.zeros(384),
                }
                lexical = withhold("A request", proposal, m)
                embedding = semantic_hold.veto(proposal, np.ones(384), m)
                for result in (lexical, embedding):
                    if b < 0 or action is None:
                        self.assertIs(result, proposal)
                    else:
                        self.assertIsNone(result["prediction"])
                self.assertEqual(proposal["prediction"], action)

    def test_vocabulary(self):
        self.assertEqual(features("Enter 67 flags", 3), features("enter 29 flags", 3))
        self.assertIn("before you enter", features("Before you enter", 3))
        self.assertNotIn("before you enter", features("Before you enter", 1))

    def test_disjoint_utterances_and_identical_controls(self):
        prior = set()
        for source in [
            *(hold_data.examples(s) for s in ("train", "dev", "test")),
            semantic_hold.requests(),
        ]:
            menus = {}
            for row in source:
                self.assertNotIn(row["goal"], prior)
                prior.add(row["goal"])
                kind, index, mode, _ = row["id"].split("-")
                layout = (kind, index)
                self.assertEqual(menus.setdefault(layout, row["rows"]), row["rows"])
                self.assertEqual(row["target"] is None, mode == "1")
                if row["target"] is not None:
                    self.assertIn(row["target"], {r[0] for r in row["rows"]})

    def test_fit_does_not_read_screen(self):
        a = list(hold_data.examples("dev"))
        b = [{**row, "app": "Other", "rows": []} for row in a]
        self.assertEqual(hold_train.fit(a, 1), hold_train.fit(b, 1))
