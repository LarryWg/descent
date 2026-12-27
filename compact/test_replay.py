"""Synthetic tests for the offline proposal experiment."""

import unittest

from compact.replay import replay


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.small = [
            {"id": "a_1", "target": 0, "prediction": 0, "confidence": 0.95},
            {"id": "b_1", "target": 2, "prediction": 1, "confidence": 0.94},
            {"id": "b_2", "target": 3, "prediction": None, "confidence": 0.99},
            {"id": "c_1", "target": None, "prediction": 3, "confidence": 0.96},
        ]
        self.large = [dict(r, prediction=r["target"]) for r in reversed(self.small)]
        self.large[-1]["prediction"] = 1

    def test_uses_action_zero_and_falls_back_on_stops(self):
        result = replay(self.small, self.large)
        self.assertEqual(result["reference_calls"], 2)
        self.assertEqual(result["reference_correct"], 3)
        self.assertEqual(result["local_proposals"]["should_have_stopped"], 1)
        delta = result["combined_vs_reference"]
        self.assertEqual(delta["episodes"], 3)
        self.assertEqual((delta["wins"], delta["losses"], delta["correct"]), (1, 1, 3))

    def test_refuses_mismatches_and_invalid_probabilities(self):
        for key, value in [("id", "x_1"), ("target", 42), ("confidence", float("nan"))]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay([self.small[0] | {key: value}, *self.small[1:]], self.large)
