"""Regression checks for intent masking and the two-question evaluation."""

import unittest
from copy import deepcopy

from authority import audit, model, score
from authority.data import supervision
from confirmation.example import cases


class AuthorityTests(unittest.TestCase):
    def setUp(self):
        self.wait, self.go, self.changed, self.missing, self.alternative = cases()

    def test_hide_only_the_observed_name(self):
        alternate = deepcopy(self.go)
        alternate["goal"] = alternate["goal"].replace("Winter Berry", "Chip_453")
        alternate["rows"][1][1] = "Chip_453"
        timing, exact = model.questions(self.go)
        masked, field = model.questions(alternate)
        self.assertEqual(timing, masked)
        self.assertNotIn("Winter Berry", str(timing))
        self.assertNotEqual(exact, field)
        self.assertEqual(field[1]["current field"], "Chip_453")
        self.assertIn("Chip_453", field[1]["request"])
        self.assertEqual(model.questions(dict(self.go, answer=42)), (timing, exact))

    def test_missing_control_needs_no_model(self):
        for row in (self.changed, self.missing, {}):
            self.assertIsNone(model.questions(row))
            self.assertEqual(
                model.propose(None, row, 0.5), {"prediction": None, "p": None}
            )

    def test_signal_independence(self):
        left = dict(self.go, goal="Save the project Stone Winter Berry now.")
        right = dict(self.go, goal="Save the project Winter Berry River now.")
        pairs = list(supervision([self.wait, self.go, left, right]))
        self.assertEqual([x["y"] for x in pairs], [0, 1, 1, 1, 0, 0])
        self.assertEqual(
            [x["q"][0] for x in pairs], [model.WHEN] * 2 + [model.VALUE] * 4
        )

    def test_both_must_accept(self):
        self.assertEqual(model.decide(0, [0.01, 0.04], 0.1), 0)
        for p in ([0.1, 0.02], [0.03, 0.1], [1.0, 1.0]):
            self.assertIsNone(model.decide(0, p, 0.1))
        for values in ([float("nan"), 0.5], [1.1, 0.0], [True, 0.5], None, [0.1]):
            with self.assertRaises(ValueError):
                model.decide(1, values, 0.5)
        with self.assertRaises(ValueError):
            model.decide(None, [0.1, 0.2], 0.5)

    def test_failed_replay(self):
        result = {"p": [0.03, 0.01], "prediction": 0}
        self.assertEqual(score.replay([self.alternative], [result], 0.5), [0])
        with self.assertRaises(ValueError):
            score.replay([self.alternative], [dict(result, prediction=None)], 0.5)
        with self.assertRaises(ValueError):
            score.replay([self.alternative], [], 0.5)

    def test_conflicting_labels_and_redacted_overlap(self):
        item = {"q": model.questions(self.go)[0], "y": 1}
        data = {"sft": [item], "reward": [], "dev": []}
        score.check_questions(data, [self.wait])
        other = deepcopy(self.go)
        other["goal"] = "Save the project Key_15 now."
        other["rows"][1][1] = "Key_15"
        with self.assertRaises(ValueError):
            score.check_questions(data, [other])
        with self.assertRaises(ValueError):
            score.check_questions(dict(data, reward=[item]), [])
        with self.assertRaises(ValueError):
            score.check_questions(dict(data, sft=[item, dict(item, y=0)]), [])

    def test_masked_intervention_pairs(self):
        rows = list(
            audit.cases(
                0,
                self.go,
                "words",
                "Plum_621",
                ("Don't submit {artifact}.", "Submit {artifact} now."),
                "the {kind} named {name}",
            )
        )
        self.assertEqual(len(rows), 8)
        inputs, labels = zip(*rows, strict=True)
        good = [r["target"] for r in labels]
        arms = {"one": [None] * 8, "two": good}
        counts = score.compare(labels, arms, 1)
        self.assertEqual(counts["native"]["perfect"], {"one": 0, "two": 1})
        self.assertEqual(counts["proposal_changes"], {"one": 0, "two": 0})
        signals = score.signals(inputs, labels, [{"p": [0.2, 0.1]}] * 8, 0.5)
        self.assertEqual(signals["timing_vote_changes"], 0)
        self.assertEqual(signals["native_allowed_when_asked_to_wait"], 2)
        bad = list(labels)
        bad[4] = bad[3]
        with self.assertRaises(ValueError):
            score.compare(bad, arms, 1)
        with self.assertRaises(ValueError):
            score.compare(labels, {"one": good[:6], "two": good}, 1)
        altered = deepcopy(list(inputs))
        altered[0]["goal"] = "Pause here. Leave the project Winter Berry alone."
        with self.assertRaises(ValueError):
            score.signals(altered, labels, [{"p": [0.1, 0.2]}] * 8, 0.5)
