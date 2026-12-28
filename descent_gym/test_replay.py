import io
import json
import struct
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from . import clock_transfer, device_clock, timing
from .comparison import compare
from .features import duration
from .paired import PairPhone
from .runtime import Policy
from .world import teacher


class ClockChecks(unittest.TestCase):
    def test_transfer_has_disjoint_durations_and_opposite_intent(self):
        cases = list(clock_transfer.tasks())
        self.assertEqual(len(cases), 64)
        self.assertEqual(len({t.answer for _, _, t, _ in cases}), len(cases))
        previous = json.loads(Path(__file__).with_name("clock_cases.json").read_text())
        observed = {row["prompt"] for row in previous}
        for _, _, task, hold in cases:
            self.assertNotIn(task.request, observed)
            self.assertEqual(task.seed, hold.seed)
            self.assertIn(task.request, hold.request)
            self.assertEqual(task.answer, duration(task.request))
            self.assertEqual(task.answer, duration(hold.request))
            for t in (task, hold):
                env = PairPhone(t)
                while not env.done:
                    env.step(teacher(env, env.observe()))
                self.assertTrue(env.passed())
                if t is hold:
                    self.assertEqual(len(env.history), 1)

    def test_balanced_schedule(self):
        cases = device_clock.schedule()
        self.assertEqual(device_clock.schedule(), cases)
        self.assertEqual(len({r["prompt"] for r in cases}), 64)
        self.assertEqual({tuple(r["order"]) for r in cases}, {(0, 1), (1, 0)})
        for row in cases:
            self.assertEqual(
                duration(row["prompt"]),
                "".join(f"{n:02d}" for n in row["params"].values()),
            )


class TimingTests(unittest.TestCase):
    def test_timing_metrology(self):
        text = "first 3 12 15 45\nrepeated 8 7 8 60\ncached 8 2 3 25"
        stats = timing.summarize(text, 3, 11)
        self.assertAlmostEqual(stats["speedup"], 1.5)
        for invalid in (
            text.replace("cached 8", "cached 7"),
            text.replace("cached", "repeated"),
            text.replace("12 15", "12 0"),
            text.splitlines()[0],
        ):
            with self.assertRaises(ValueError):
                timing.summarize(invalid, 3, 11)

    def test_replay_frame_order(self):
        policy = Policy.__new__(Policy)
        policy.tokens = Mock(return_value=[101, 20, 102])
        session = Mock()
        session.evaluate.return_value = (0, 1.0, 1.0)
        policy.start = Mock(return_value=session)
        result = io.BytesIO()
        self.assertEqual(timing.fixture(policy, result, n=9, warmup=3), (9, 9))
        result.seek(0)
        self.assertEqual(struct.unpack(">ii", result.read(8)), (12, 3))
        for _ in range(12):
            count, expected, n, width, features, valid = struct.unpack(
                ">6i", result.read(24)
            )
            self.assertEqual((count, expected, width, valid), (1, 0, 3, n))
            ids = np.frombuffer(result.read(n * width * 8), dtype=">i8")
            mask = np.frombuffer(result.read(n * width * 8), dtype=">i8")
            self.assertEqual(list(ids[:3]), [101, 20, 102])
            np.testing.assert_array_equal(ids != 0, mask)
            self.assertEqual(len(result.read(n * features * 4)), n * features * 4)
        self.assertEqual(result.read(), b"")

    def test_timing_refuses_any_other_device(self):
        with (
            patch.dict("os.environ", {"ANDROID_SERIAL": "unrelated"}),
            patch.object(timing.device_eval, "check_device") as access,
        ):
            with self.assertRaises(RuntimeError):
                timing.check()
            access.assert_not_called()


class StatisticsTests(unittest.TestCase):
    def test_repeats_share_a_family(self):
        def report(outcomes):
            return {
                "pairs": {"pairs": 8, "active_passed": sum(outcomes)},
                "by_family": {
                    i: {"pairs": 4, "active_passed": n} for i, n in enumerate(outcomes)
                },
            }

        old = report([4, 0])
        new = report([0, 4])
        effect = compare(old, new, draws=1000)["active_passed"]
        self.assertEqual(effect["points"], 0)
        self.assertEqual(effect["interval"], [-100.0, 100.0])
        new["pairs"]["pairs"] = 7
        with self.assertRaises(ValueError):
            compare(old, new)
        with self.assertRaises(ValueError):
            compare(old, {"pairs": {"pairs": 0}})
