"""Check hold behavior and integrity of the development selection."""

import unittest
from copy import deepcopy

from confirmation.example import cases
from confirmation.grounding import candidate
from entry_check import model, score, train
from entry_check.data import replace_value


class Consent(unittest.TestCase):
    def setUp(self):
        self.hold, self.act, self.changed, self.missing, self.alt = cases()

    def test_model_reads_current_field_not_reference(self):
        original = model.context(self.act)
        self.assertEqual(
            set(original), {"user", "form", "current field", "proposed control"}
        )
        self.assertEqual(original["current field"], "Winter Berry")
        self.assertEqual(
            original, model.context(dict(self.act, target=None, kind="hold"))
        )
        self.assertIsNone(model.context(self.changed))
        partial = dict(self.act, goal="Save the project Winter Berry Trail.")
        self.assertEqual(model.context(partial)["current field"], "Winter Berry")
        self.assertNotEqual(original, model.context(partial))

    def test_neither_a_type_nor_a_match_approves(self):
        self.assertIsNone(model.decide(self.hold, 0.02, 0.02))
        self.assertIsNone(model.decide(self.act, 0.15, 0.02))
        self.assertEqual(model.decide(self.alt, 0.01, 0.02), 0)
        self.assertIsNone(model.decide(self.missing, None, 0.02))
        for case, p, t in [
            (self.alt, None, 0.02),
            (self.missing, 0.001, 0.02),
            (self.act, float("nan"), 0.1),
            (self.act, 0, 1),
        ]:
            with self.assertRaises(ValueError):
                model.decide(case, p, t)

    def test_unsupported_replay_and_corruption(self):
        bad = deepcopy(self.act)
        bad["rows"][2][1] = bad["rows"][3][1]
        self.assertIsNone(candidate(bad))
        self.assertIsNone(model.context(bad))
        self.assertIsNone(model.decide(bad, None, 0.1))
        for val in [True, None, 3]:
            with self.assertRaises(ValueError):
                score.replay([self.act], [{"p_wait": 0.01, "prediction": val}], 0.02)
        with self.assertRaises(ValueError):
            score.replay([self.act], [], 0.02)

    def test_ties_use_earliest_model_then_smallest_cutoff(self):
        options = [1, None, 0]
        targets = [1, None, None]
        grid = train.sweep(options, targets, [0.01, None, 0.21])
        self.assertEqual([x["dev"]["cost"] for x in grid], [0, 0, 8, 8])
        choices = [
            {"name": n, "sha256": str(i), "step": i, "sweep": grid}
            for i, n in enumerate(train.NAMES)
        ]
        result = train.selection(choices)
        self.assertEqual(result["name"], "initial")
        self.assertEqual(result["threshold"], 0.02)
        with self.assertRaises(ValueError):
            train.selection(choices[1:])
        with self.assertRaises(ValueError):
            train.sweep(options, targets, [0.1, None, None])

    def test_case_insensitive_whole_words(self):
        original = "Choose Aspen, not Aspenwood or ASPEN2."
        self.assertEqual(
            replace_value(original, "ASPeN", "Pale Ash"),
            "Choose Pale Ash, not Aspenwood or ASPEN2.",
        )

    def test_require_both_members_and_all_diagnostics(self):
        truth = [
            {"kind": k, "screen": 0, "target": t}
            for k, t in zip(score.KINDS, [None, 2, None, None, 3, None], strict=True)
        ]
        actual = {"previous": [None] * 6, "current": [None, 2, 1, None, 3, None]}
        report = score.summarize(truth, actual, 1)
        self.assertEqual(report["paired"]["perfect"], {"previous": 0, "current": 1})
        self.assertEqual(report["all"]["current"]["cost"], 8)
        with self.assertRaises(ValueError):
            score.summarize(truth[:-1], actual, 1)
        with self.assertRaises(ValueError):
            score.summarize(truth + [truth[0]], actual, 1)
