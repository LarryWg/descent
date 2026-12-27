import unittest

from followup.intent_data import contrast
from followup.intent_mix import blind
from followup.mixed_score import language
from followup.scope_data import extra, reserve
from followup.train_language import EXAMPLES


class MixedTests(unittest.TestCase):
    def test_additional_pairs_and_final_reserve(self):
        rows = list(reserve())
        earlier = {t.casefold() for _, _, t, _ in blind()}
        train = list(extra())
        self.assertEqual(len(train), 928)
        self.assertEqual(sum(w for _, w in train), 464)
        self.assertEqual(len({t.casefold() for t, _ in train}), 928)
        self.assertEqual(len({r[2].casefold() for r in rows}), 120)
        self.assertEqual(sum(r[3] for r in rows), 60)
        self.assertTrue(earlier.isdisjoint(r[2].casefold() for r in rows))
        self.assertTrue(
            {t.casefold() for t, _ in train}.isdisjoint(r[2].casefold() for r in rows)
        )
        scored = [
            {
                "group": g,
                "id": key,
                "wait": wait,
                "first": -1,
                "second": 0 if wait else -1,
            }
            for g, key, _, wait in rows
            if g == "two_step"
        ]
        self.assertEqual(language(scored)["second"]["pairs"], 30)

    def test_independent_language(self):
        rows = list(blind())
        self.assertEqual(len({r[1] for r in rows}), 160)
        self.assertEqual(len({r[2].casefold() for r in rows}), 160)
        self.assertEqual(sum(r[3] for r in rows), 80)
        self.assertEqual(len(EXAMPLES), 100)
        self.assertEqual(sum(wait for _, wait in EXAMPLES), 50)
        seen = {text.casefold() for text, _ in EXAMPLES}
        seen.update(text.casefold() for _, text, _ in contrast(True))
        self.assertTrue(seen.isdisjoint(r[2].casefold() for r in rows))

    def test_paired_direction_and_ties(self):
        rows = [
            {
                "group": g,
                "id": key,
                "wait": wait,
                "first": 1.0,
                "second": 0.0 if wait else -1.0,
            }
            for g, key, _, wait in blind()
            if g == "paired"
        ]
        score = language(rows)
        self.assertEqual(score["first"]["unnecessary_stop"], 40)
        self.assertEqual(score["second"]["pairs"], 40)
        self.assertEqual(score["fixes"], 40)
        rows[0]["second"] = -1
        score = language(rows)
        self.assertEqual(score["regressions"], 1)
        self.assertEqual(score["second"]["pairs"], 39)
        rows[0]["first"] = float("nan")
        with self.assertRaises(ValueError):
            language(rows)
