"""Test the paired wording analysis without an Android device."""

import unittest

from compact.timer_replay import phrases, replay


class WordingTest(unittest.TestCase):
    def setUp(self):
        self.params = {"hours": 2, "minutes": 3, "seconds": 4}
        self.prompts = phrases(self.params)

    def test_phrase_cross(self):
        self.assertEqual(len(set(self.prompts.values())), 9)
        for (prefix, ending), goal in self.prompts.items():
            if prefix == "short":
                self.assertIn("02:03:04", goal)
            else:
                self.assertIn("2 hours", goal)
                self.assertIn("3 minutes", goal)
                self.assertIn("4 seconds", goal)
            self.assertEqual(
                goal.split(". ")[1], self.prompts["original", ending].split(". ")[1]
            )

    def test_imperfect_replay_stops(self):
        original = {"observations": [{"goal": "open"}], "trace": [{"choice": 2}]}
        with self.assertRaisesRegex(ValueError, "Replay prediction changed"):
            replay(lambda obs: 5, {0: {"original": original}})

    def test_unchanged_state_substitution(self):
        goal = self.prompts["original", "original"]
        original = {
            "observations": [{"goal": goal, "stage": i} for i in range(4)],
            "trace": [{"choice": i} for i in [3, 8, 7, None]],
            "stopped_correctly": True,
            "case": {"params": self.params},
        }

        def policy(record):
            if record["stage"] == 0 and record["goal"].endswith("without starting."):
                return None
            return [3, 8, 7, None][record["stage"]]

        counts, grid = replay(policy, {0: {"original": original}})
        self.assertEqual(counts["reproduced"], 4)
        self.assertEqual(sum(c["same_path"] for c in grid.values()), 6)
        self.assertEqual(sum(c["same_keypad"] for c in grid.values()), 9)
        self.assertEqual(sum(c["stop_at_launcher"] for c in grid.values()), 3)
        self.assertEqual(original["observations"][0]["goal"], goal)
