"""Replay only paired action proposals and keep deployment decisions separate."""

import unittest

from compact.selective import named_taps, pair, pick, summarize


class SelectiveTest(unittest.TestCase):
    def setUp(self):
        self.row = {
            "id": "8_4",
            "episode_id": 8,
            "goal": "Go to Recent Trails",
            "rows": [
                [15, "Recent Trails", "Button", "tap"],
                [7, "Trail", "Button", "tap"],
            ],
            "target": 15,
        }
        self.local = {"id": "8_4", "prediction": 15, "target": 15, "confidence": 0.95}
        self.ref = {**self.local, "prediction": 7}

    def test_names_are_distinct_words(self):
        self.assertEqual(named_taps(self.row), [15])
        self.row["rows"].append([22, "Recent Trails", "Button", "tap"])
        pairs = pair([self.row], [self.local], [self.ref])
        self.assertEqual(summarize(pairs, 0.95, True)["calls_skipped"], 0)
        self.assertEqual(summarize(pairs, 0.95, False)["wins"], 1)

    def test_abstention_never_replaces_reference(self):
        self.local["prediction"] = None
        self.local["confidence"] = 1
        result = summarize(pair([self.row], [self.local], [self.ref]), 0.95, False)
        self.assertEqual(result["calls_skipped"], 0)
        self.assertEqual(result["losses"], 0)

    def test_refuse_unmatched(self):
        for field in ("id", "target"):
            with self.assertRaises(ValueError):
                pair([self.row], [self.local], [{**self.ref, field: 0}])

    def test_development_minimums(self):
        point = {
            "calls_skipped": 15,
            "precision": 0.91,
            "wins": 1,
            "losses": 1,
            "touched_episodes": 10,
            "threshold": 0.9,
        }
        failures = [
            {**point, "calls_skipped": 20, **bad}
            for bad in [{"precision": 0.8}, {"losses": 2}, {"touched_episodes": 9}]
        ]
        self.assertIsNone(pick(failures))
        self.assertEqual(pick([point, *failures]), point)
