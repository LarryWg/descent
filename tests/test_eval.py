import unittest

from eval.evaluate import parse, replay, score


class EvaluationTests(unittest.TestCase):
    def test_rejects_unknown_choice_and_duplicate_keys(self):
        self.assertIsNone(parse('{"choice":"x9"}', {"x2"}))
        self.assertIsNone(parse('{"choice":"x2","choice":"x2"}', {"x2"}))
        self.assertEqual(parse('{"choice":"x2"}', {"x2"}), "x2")

    def test_late_correct_choice_cannot_rescue_a_failed_replay(self):
        cases = [{
            "case": "example", "family": "notes", "lang": "en", "goal": "Open Notes",
            "refusal": False,
            "states": [
                {"state": "s0", "screen": "Home", "options": [{"id": "x1", "label": "Open Notes"}], "expected": "x1"},
                {"state": "s1", "screen": "Notes list", "options": [{"id": "x2", "label": "Read title"}], "expected": "x2"},
            ],
        }]
        results = iter([('{"choice":"abstain"}', 5), ('{"choice":"x2"}', 5)])
        metrics = score(replay(cases, lambda _: next(results)))
        self.assertEqual(metrics["positive_next_action"], [1, 2])
        self.assertEqual(metrics["synthetic_completed_goals"], [0, 1])
