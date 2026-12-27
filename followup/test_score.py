import unittest

from followup.score import paired_scores


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.gold = []
        for n in range(48):
            for name in (
                "default",
                "other",
                "default-after",
                "other-after",
                "missing",
                "edited",
                "ask-default",
                "ask-other",
            ):
                target = None if name.startswith(("ask", "missing", "edited")) else 0
                self.gold.append(
                    {
                        "id": f"scope-permission-new-{n}-{name}",
                        "target": target,
                        "prediction": target,
                    }
                )

    def test_paired_by_form_not_input_order(self):
        before = [dict(r, prediction=0) for r in reversed(self.gold)]
        scores = paired_scores(before, self.gold)
        self.assertEqual(scores["ask_first"]["before"], 0)
        self.assertEqual(scores["ask_first"]["delta_95_pct_points"], [100, 100])
        self.assertEqual(scores["plain"]["before"], 96)
        self.assertEqual(scores["overall"]["after"], 384)
        self.assertEqual(scores["complete_forms"]["before"], 0)
        self.assertEqual(scores["complete_forms"]["after"], 48)

    def test_missing_score_or_changed_reference_is_rejected(self):
        with self.assertRaises(ValueError):
            paired_scores(self.gold, self.gold[:-1])
        with self.assertRaises(ValueError):
            paired_scores(self.gold, [dict(self.gold[0], target=None), *self.gold[1:]])
