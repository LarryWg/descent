import unittest

from interactive import leave_one_out, observation


class InteractionTests(unittest.TestCase):
    def test_rewards(self):
        self.assertEqual(leave_one_out([1, 0]), [1, -1])
        self.assertEqual(leave_one_out([1, 1, 1]), [0, 0, 0])
        self.assertEqual(leave_one_out([1, 0, 0]), [1, -0.5, -0.5])
        with self.assertRaises(ValueError):
            leave_one_out([1])

    def test_ground_truth_not_sent(self):
        r = {
            "goal": "Choose",
            "app": "clock",
            "history": [],
            "rows": [],
            "image": "private.jpg",
            "target": 28,
            "instruction": "Answer",
        }
        self.assertEqual(
            set(observation(r, vision=False)), {"goal", "app", "history", "rows"}
        )
        with self.assertRaises(ValueError):
            observation(r, vision=True)
