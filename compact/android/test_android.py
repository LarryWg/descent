"""Check the tensor protocol with synthetic controls and no Android device."""

import io
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from compact.android import AndroidPolicy, on_device, pack
from compact.runtime import Runtime


def inputs(obs):
    return {
        "ids": np.array([[11], [15], [2], [7]]),
        "mask": np.ones((4, 1)),
        "features": np.ones((4, 2)),
        "counts": np.array([2]),
    }


class AndroidTest(unittest.TestCase):
    def setUp(self):
        self.record = {
            "goal": "Open the guide",
            "app": "Trails",
            "rows": [[19, "Guide", "Button", "tap"]],
        }
        host = SimpleNamespace(
            inputs=inputs,
            choose=Runtime.choose,
            net=SimpleNamespace(run=lambda *args: [np.array([5.0, 0.0])]),
        )
        self.pipe = io.BytesIO()
        self.policy = AndroidPolicy(
            host, SimpleNamespace(stdin=self.pipe), io.StringIO()
        )

    def test_android_choice_wins_over_host(self):
        with patch("compact.android.receive", return_value=b"2.5 0.0 1.0"):
            result = self.policy.predict(self.record)
        self.assertFalse(result["host_agrees"])
        self.assertEqual(result["prediction"], 19)
        self.assertEqual(result["android_ms"], 2.5)
        payload = self.pipe.getvalue()
        self.assertEqual(struct.unpack(">4i", payload[:16]), (4, 1, 2, 2))
        self.assertEqual(len(payload), 16 + 8 * 8 + 8 * 4)
        self.assertEqual(struct.unpack(">q", payload[16:24])[0], 11)

    def test_reject_incomplete_or_nonfinite_scores(self):
        for reply in [b"0 4", b"nan 1 2", b"1 nan 0", b"1 1 0 2"]:
            with (
                self.subTest(reply=reply),
                patch("compact.android.receive", return_value=reply),
                self.assertRaises(ValueError),
            ):
                self.policy(self.record)

    def test_reject_mismatched_inputs(self):
        sample = inputs(None)
        sample["mask"] = np.zeros((1, 3))
        with self.assertRaises(ValueError):
            pack(sample)

    def test_reject_wrong_device_or_model(self):
        with self.assertRaises(ValueError), on_device(None, "unknown", None):
            self.fail()
        with (
            patch(
                "subprocess.check_output", side_effect=[b"DescentEval35", b"wrong sha"]
            ),
            self.assertRaises(ValueError),
            on_device(SimpleNamespace(sha="abc"), "emulator-5674", None),
        ):
            self.fail()
