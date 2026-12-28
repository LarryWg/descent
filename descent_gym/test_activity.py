import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

import world_eval

from .activity import FEATURES, Activity, panel, parse
from .activity_study import TAB_NAMES, Panels, task
from .calibrate import pick
from .corrections import cases
from .paired import PairPhone
from .phrases import BASE, fragments, predict
from .pilot import allowed, arrived
from .replay import run
from .tasks import make_task
from .test_runtime import timer
from .world import Phone, teacher


def clock(tab, action):
    return {
        "app": world_eval.CLOCK,
        "rows": [[1, tab, "Tab", "selected"], [2, action, "Button", "tap"]],
        "goal": "Run the stopwatch.",
    }


class ActivityTests(unittest.TestCase):
    def test_explicit_instruction(self):
        self.assertEqual(parse("Resume the workout please."), ("on", "workout"))
        self.assertEqual(parse("Please suspend music"), ("off", "music"))
        self.assertEqual(parse("Open Timer!"), ("view", "timer"))
        for goal in (
            "Don't run it",
            "Run the stopwatch and reset",
            "Start pause",
            "Begin",
        ):
            self.assertIsNone(parse(goal))

    def test_duplicate_candidates_and_contradictory_state(self):
        goal = "Run the stopwatch"
        rows = clock("Stopwatch", "Start")["rows"]
        ids, features = panel(goal, rows)
        self.assertEqual(ids, [None, 2])
        self.assertEqual(features.shape, (2, FEATURES))
        for bad in (
            [1, "Workout", "Tab", "tap"],
            [3, "Workout", "Tab", "selected"],
            [4, "Resume", "Button", "tap"],
            [5, "Pause", "Button", "tap"],
            [False, "Reset", "Button", "tap"],
        ):
            self.assertIsNone(panel(goal, rows + [bad]))
        self.assertIsNone(panel(goal, clock("Other", "Start")["rows"]))
        self.assertEqual(
            panel(goal, rows + [[3, "Pause", "Button", "disabled tap"]])[0], ids
        )

    def test_rejects_missing_scores_before_selecting(self):
        m = Activity.__new__(Activity)
        m.net = Mock()
        m.net.run.return_value = [np.array([0.0])]
        rows = clock("Stopwatch", "Start")["rows"]
        with self.assertRaises(ValueError):
            m.predict("Run Stopwatch", rows)
        self.assertTrue(m.predict("Don't do it", rows)["unsupported"])
        self.assertEqual(m.net.run.call_count, 1)

    def test_verifier_checks_unchanged_state(self):
        for i in range(60):
            case = task("dev", i)
            env = Panels(case)
            for _ in range(4):
                rows = env.read()
                uid = env.correct(rows)
                if uid is None:
                    break
                env.apply(rows, uid)
            self.assertTrue(env.passed())
            if case.mode == 2 or case.running == (case.mode == 0):
                env.touched = True
                self.assertFalse(env.passed())
        names = Counter(n for split in TAB_NAMES.values() for n in split.split())
        self.assertEqual(max(names.values()), 1)

    def test_start_requires_explicit_request_on_selected_stopwatch(self):
        tap = {"action_type": "click"}
        old = clock("Stopwatch", "Start")
        self.assertTrue(allowed(old, tap, "Start"))
        self.assertFalse(allowed(clock("Timer", "Start"), tap, "Start"))
        self.assertFalse(
            allowed({**old, "goal": "Run stopwatch. No taps."}, tap, "Start")
        )
        self.assertFalse(allowed(old, tap, "Allow"))
        self.assertFalse(allowed(old, {"action_type": "input_text"}, "Start"))
        self.assertFalse(arrived(old, "Start", old))
        self.assertFalse(arrived(old, "Start", clock("Timer", "Pause")))
        self.assertTrue(arrived(old, "Start", clock("Stopwatch", "Pause")))
        self.assertFalse(
            arrived(old, "Start", {**clock("Stopwatch", "Pause"), "app": "Other"})
        )

    def test_key_requires_new_value_on_complete_pad(self):
        old = {**timer(), "app": world_eval.CLOCK}
        self.assertFalse(arrived(old, "3", old))
        new = {**timer(), "app": world_eval.CLOCK}
        new["rows"][0][1] = "00h 00m 03s"
        self.assertTrue(arrived(old, "3", new))
        new["rows"].pop(2)
        self.assertFalse(arrived(old, "3", new))


class StudyTests(unittest.TestCase):
    def test_replay_starts_with_observed_request(self):
        task = next(
            t for t in (make_task("test", i) for i in range(100)) if t.cancel_at == 0
        )
        policy = Mock()
        policy.start.return_value.evaluate.return_value = (0, 1.0, 1.0)
        self.assertEqual(run(policy, Phone(task)), "passed")
        policy.start.assert_called_once_with(task.request + " " + task.interruption)
        policy.start.return_value.close.assert_called_once()

    def test_matched_pairs_have_the_same_environment(self):
        goals = set()
        for k, a, b in cases("test"):
            self.assertEqual(a.seed, b.seed)
            self.assertEqual(PairPhone(a).screen(), PairPhone(b).screen())
            self.assertNotEqual(a.request, b.request)
            self.assertEqual(b.cancel_at, 0)
            goals.update([a.request, b.request])
        self.assertFalse(
            goals.intersection(t.request for _, a, b in cases("dev") for t in (a, b))
        )
        self.assertEqual(k, 23)

    def test_calibration_requires_available_controls(self):
        y = np.array([0] * 20 + [1] * 10)
        scores = np.array([0.1] * 19 + [0.88] + [0.82] * 10)
        chosen = pick(scores, y)
        self.assertEqual(chosen["missed"], 0)
        self.assertEqual(chosen["blocked"], 1)
        self.assertIsNone(pick(np.ones_like(y), y))

    def test_phrase_scoring_preserves_stop_and_routes(self):
        query = 'Find "red apple" and show a list of nearby shops.'
        self.assertIn("red apple", fragments(query))
        m = Mock()
        m.tokenizer.encode.return_value = SimpleNamespace(ids=[101, 1002, 102])
        m.net.run.return_value = (np.array([6.0, 1.0, 2.0]), None, None, None)
        record = {
            "app": "Store",
            "goal": query,
            "history": [],
            "rows": [[1, "Open", "Button", "tap"], [2, "More", "Button", "tap"]],
        }
        methods = (BASE, ("phrase", 5))
        self.assertEqual(predict(m, record, methods), dict.fromkeys(methods))
        m.predict.return_value = {"prediction": 4}
        self.assertEqual(predict(m, timer(), methods), dict.fromkeys(methods, 4))
        m.net.run.assert_called_once()

    def test_fresh_goals_do_not_change_the_oracle(self):
        for _, a, b in list(cases("dev"))[:12]:
            for t in (a, b):
                env = PairPhone(t)
                while not env.done:
                    f = env.observe()
                    env.step(teacher(env, f))
                self.assertTrue(env.passed())


if __name__ == "__main__":
    unittest.main()
