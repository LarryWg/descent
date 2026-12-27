"""Check digit states, rollouts and the budget of each training pair."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from compact.digit_audit import audit, probe_cases
from compact.digit_policy import ERASE, STOP, DigitPolicy, encode
from compact.digit_study import (
    Net,
    change,
    labels,
    matched,
    metrics,
    split,
    teacher,
    trajectories,
)


class DigitStudy(unittest.TestCase):
    def test_invalid_observations(self):
        for current, goal in (
            ("", ""),
            ("٣٤", "34"),
            (".1", "10"),
            ("01", "1"),
            ("0", 0),
            ("-1", "12"),
            ("123456789", "000000000"),
        ):
            with (
                self.subTest(current=current, goal=goal),
                self.assertRaises(ValueError),
            ):
                encode([(current, goal)])

    def test_padding_preserves_trailing_zero(self):
        x = encode([("01", "10"), ("0001", "0010")])
        self.assertEqual(x.shape, (2, 23, 9))
        np.testing.assert_array_equal(x[0], x[1])
        self.assertEqual(x[0, :11, 1].argmax(), 10)
        self.assertEqual(x[0, 11:22, 1].argmax(), 0)
        self.assertEqual(x[0, 22, :3].tolist(), [1, 0, 1])

    def test_teacher_repairs_and_stops(self):
        cases = [("0123", "0120"), ("0000", "1000"), ("8888", "0000"), ("20", "20")]
        paths = trajectories(cases, None)
        self.assertEqual(
            [[key for _, key, _ in path] for path in paths],
            [[ERASE, 0, STOP], [1, 0, 0, 0, STOP], [ERASE] * 4 + [STOP], [STOP]],
        )
        self.assertEqual(change("9999", 4), "9999")
        self.assertEqual(change("000", ERASE), "000")
        self.assertEqual(metrics(paths)["exact"], len(cases))

    def test_student_corrections_keep_labels_on_actual_states(self):
        cases = [("0000", "0003"), ("44", "44"), ("333", "234")]
        wrong = trajectories(cases, lambda states: [7] * len(states))
        expert = trajectories(cases, None)
        self.assertEqual([len(path) for path in wrong], [10, 6, 8])
        self.assertIn((("0007", "0003"), ERASE), labels(wrong))
        self.assertEqual(metrics(wrong)["finished"], 0)
        self.assertEqual(metrics(wrong)["extra"], 6)
        replay = matched(wrong, expert, 17)
        self.assertEqual(len(replay), len(labels(wrong)))
        self.assertTrue(set(replay) <= set(labels(expert)))
        for _, goal in cases:
            for sample in (replay, labels(wrong)):
                self.assertEqual(
                    sum(s[1] == goal for s, _ in sample), 2 * len(goal) + 2
                )
        with self.assertRaises(ValueError):
            matched(wrong, expert[::-1], 17)

    def test_late_success_is_distinct_from_exact(self):
        chosen = iter([8, ERASE, 2, STOP])
        paths = trajectories([("00", "02")], lambda states: [next(chosen)])
        self.assertEqual(metrics(paths)["finished"], 1)
        self.assertEqual(metrics(paths)["exact"], 0)
        self.assertEqual(metrics(paths)["errors"], 1)
        stopped = trajectories([("00", "02")], lambda states: [STOP])
        self.assertEqual(metrics(stopped)["finished"], 0)

    def test_goals_are_disjoint_after_removing_padding(self):
        groups = split()
        all_goals = [int(g) for rows in groups.values() for _, g in rows]
        self.assertEqual(len(all_goals), len(set(all_goals)))
        self.assertEqual({len(g) for _, g in groups["long"]}, {7, 8})
        self.assertTrue(all(len(g) <= 6 for _, g in groups["initial"]))

    def test_audit_excludes_known_goals_and_scores_false_stops(self):
        cases = probe_cases({"earlier": [("000000", "001233")]})
        self.assertEqual(len(cases["empty"]), 8999)
        self.assertEqual(len(cases["prefix"]), 8999)
        self.assertEqual(len(cases["wrong"]), 8999 * 8)
        self.assertTrue(all(g != "1233" and a[-1] != g[0] for a, g in cases["wrong"]))
        tasks = cases["wrong"][:3]
        self.assertEqual(audit(tasks, None)["exact"], 3)
        result = audit(tasks, lambda states: [STOP] * len(states))
        self.assertEqual(result["first_error"], 3)
        self.assertEqual(result["false_stop"], 3)
        self.assertEqual(result["finished"], 0)
        timeout = audit(tasks, lambda states: [ERASE] * len(states))
        self.assertEqual(timeout["timeout"], 3)
        self.assertEqual(timeout["false_stop"], 0)

    def test_numpy_uses_same_action_order_as_training(self):
        states = [
            ("00", "00"),
            ("0234", "0284"),
            ("000", "700"),
            ("30", "33"),
            ("03", "33"),
        ]
        self.assertEqual([teacher(s) for s in states], [STOP, ERASE, 7, ERASE, 3])
        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(44)
            net = Net()
            path = Path(tmp) / "model.npz"
            np.savez(path, **{k: v.numpy() for k, v in net.state_dict().items()})
            policy = DigitPolicy(path)
            self.assertEqual(policy.predict(states), net.predict(states))
            self.assertEqual(policy(*states[1]), net.predict(states)[1])
