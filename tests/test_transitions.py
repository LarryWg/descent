import unittest

from transitions import (
    clarification_pairs,
    paired_goals,
    unchanged_after_wait,
    waypoint_pairs,
)


class TransitionTests(unittest.TestCase):
    def setUp(self):
        self.before = {
            "episode_id": 1,
            "step": 0,
            "app": "library",
            "rows": [[9, "Recent", "tab", "tap"]],
        }
        self.after = {
            "episode_id": 1,
            "step": 1,
            "app": "library",
            "id": "1_1",
            "target": 3,
            "rows": [[3, "Poetry", "tab", "tap"]],
            "history": [{"action_type": "click", "label": "Recent"}],
        }

    def test_identical_state_opposite_answers(self):
        stop, act = paired_goals([self.before, self.after], 1, 4)
        self.assertEqual(stop["rows"], act["rows"])
        self.assertEqual(stop["history"], act["history"])
        self.assertNotEqual(stop["goal"], act["goal"])
        self.assertEqual(act["target"], 3)
        self.assertIsNone(stop["target"])

    def test_wait_history_does_not_change_target(self):
        stable = dict(
            self.after, actions=[{"tap": 3}, {"wait": True}], history=["Last"], target=0
        )
        stopped = dict(stable, id="done", target=None)
        after_wait = unchanged_after_wait([stable, stopped], 1, 48)
        self.assertEqual([r["target"] for r in after_wait], [None, 0])
        self.assertEqual(stable["history"], ["Last"])
        self.assertTrue(all(r["history"][-1] == "Wait" for r in after_wait))

    def test_unrelated_prior_action(self):
        for changes in ({"app": "other"}, {"episode_id": 2}, {"step": 3}):
            self.assertFalse(
                paired_goals([dict(self.before, **changes), self.after], 1, 1)
            )

    def test_confirmation_pairs(self):
        ignored = [
            dict(self.after, rows=[[3, text, "tab", "tap"]])
            for text in ("Send", "Buy now", "Password", "<|image_pad|>")
        ]
        pairs = clarification_pairs(ignored + [self.after], 10, 3)
        self.assertEqual([r["target"] for r in pairs], [None, 3])
        self.assertEqual(pairs[0]["rows"], pairs[1]["rows"])
        self.assertNotEqual(pairs[0]["goal"], pairs[1]["goal"])

    def test_waypoints_require_new_visible_context(self):
        before = dict(
            self.before,
            id="lab-train-1-0",
            history=[],
            rows=[[9, "Recent", "tab", "tap", []]],
        )
        after = dict(
            self.after,
            id="lab-train-1-1",
            history=["Recent"],
            rows=[[1, "Recent", "TextView", "", []], [3, "Poetry", "tab", "tap", []]],
        )
        examples = waypoint_pairs([before, after], 5, 1)
        self.assertEqual([r["target"] for r in examples], [9, None])
        self.assertEqual(examples[0]["goal"], examples[1]["goal"])
        self.assertEqual(after["target"], 3)
        self.assertEqual(
            waypoint_pairs([before, dict(after, rows=after["rows"][1:])], 5, 1), []
        )
