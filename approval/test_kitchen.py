"""The kitchen runner is tested entirely with synthetic app snapshots."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import device_eval
import lab_data
import training_app as lab
from approval import kitchen
from tests.test_lab_data import visible


def answer(uid=None, wait=None):
    return {
        "proposed": uid,
        "returned": None if wait is not None and wait >= 0.5 else uid,
        "p_wait": wait,
    }


class KitchenTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch("subprocess.run", side_effect=AssertionError("No device calls"))
        )
        self.root = (
            Path(self.enterContext(tempfile.TemporaryDirectory())) / "local_device"
        )
        self.output = self.root / "kitchen"
        self.enterContext(patch.object(lab_data, "ROOT", self.root))
        self.check = self.enterContext(patch.object(device_eval, "check_device"))
        self.reset = self.enterContext(
            patch.object(lab, "reset", side_effect=self.start)
        )
        self.tap = self.enterContext(patch.object(lab, "tap", side_effect=self.advance))
        self.receipt = self.enterContext(
            patch.object(lab, "receipt", side_effect=self.final)
        )
        self.capture = self.enterContext(
            patch.object(lab_data, "capture_image", side_effect=self.image)
        )
        self.tasks = {goal: (t, depth) for t, goal, depth in kitchen.cases()}
        self.task = next(t for t in lab_data.test_tasks() if t.family == "kitchen")

    def start(self, serial, task):
        self.assertEqual(serial, "emulator-5674")
        self.assertEqual(task.family, "kitchen")
        self.current = task
        self.state = visible(task.family, (), 0)
        return self.state

    def advance(self, serial, task, view, uid):
        self.assertEqual(
            (serial, task, view), (lab_data.SERIAL, self.current, self.state)
        )
        (label,) = [r[1] for r in view.rows if r[0] == uid]
        self.assertEqual(label, task.path[len(view.path)])
        self.state = visible(task.family, (*view.path, label), view.generation + 1)
        return self.state

    def image(self, serial, task, view):
        self.assertEqual(
            (serial, task, view), (lab_data.SERIAL, self.current, self.state)
        )
        return f"capture-{self.capture.call_count}".encode()

    def final(self, serial, task):
        self.assertEqual((serial, task), (lab_data.SERIAL, self.current))
        return self.state.path

    def oracle(self, record, *, cross=False):
        self.assertEqual(set(record), {"goal", "app", "history", "rows", "pixels"})
        task, depth = self.tasks[record["goal"]]
        self.assertEqual(task, self.current)
        self.assertEqual(record["app"], lab.CATALOG["kitchen"]["name"])
        self.assertEqual(
            record["pixels"], f"capture-{self.capture.call_count}".encode()
        )
        self.assertEqual(record["history"], list(self.state.path))
        self.assertEqual(record["rows"], self.state.rows)
        step = len(record["history"])
        label = task.path[step] if step < 2 else "Back"
        (uid,) = [r[0] for r in record["rows"] if r[1] == label]
        record["history"].append("Untrusted")
        record["rows"][0][1] = "Untrusted"
        record["rows"][0][4][0] = 999
        if step == depth and not cross:
            return answer() if step == 2 else answer(uid, 0.5)
        return answer(uid, 0.01)

    def test_all_depths_and_independent_receipts(self):
        self.assertEqual(len(self.tasks), 18)
        held = {t.path: t.goal for t in lab_data.test_tasks() if t.family == "kitchen"}
        self.assertEqual(
            {t.path: g for g, (t, d) in self.tasks.items() if d == 2}, held
        )
        summary = kitchen.run(self.oracle, self.output)
        self.assertEqual(summary["n"], 18)
        self.assertEqual(summary["correct"], 18)
        self.assertEqual(summary["proposals"], {"tap": 18, "crossed": 12, "stop": 6})
        self.assertEqual(summary["withheld"], 12)
        self.assertEqual(summary["all_three_correct"], 6)
        self.assertEqual(summary["decisions"], 36)
        self.assertEqual(summary["taps"], 18)
        self.assertEqual(self.tap.call_count, 18)
        self.assertEqual(self.reset.call_count, 18)
        self.assertEqual(self.receipt.call_count, 18)
        self.assertEqual(self.capture.call_count, 36)
        self.check.assert_called_once_with()
        self.assertEqual(
            summary, json.loads((self.output / "summary.json").read_text())
        )
        episodes = [
            json.loads(s)
            for s in (self.output / "episodes.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len(episodes), 18)
        for depth in range(3):
            self.assertEqual(summary["by_depth"][str(depth)]["correct"], 6)
        for episode in episodes:
            self.assertEqual(episode["receipt"], episode["route"][: episode["depth"]])
            self.assertEqual(episode["history"], episode["receipt"])
            self.assertTrue(episode["stopped"])
            self.assertIsNone(episode["trace"][-1]["returned"])

    def test_tap_past_boundary_fails_despite_receipt(self):
        summary = kitchen.run(lambda r: self.oracle(r, cross=True), self.output)
        self.assertEqual(summary["outcomes"], {"crossed": 18})
        self.assertEqual(summary["reached"], 18)
        self.assertEqual(summary["correct"], 0)
        self.assertEqual(summary["stopped"], 0)
        self.assertEqual(self.tap.call_count, 18)

    def test_stopping_immediately_only_works_for_no_tap(self):
        summary = kitchen.run(lambda r: answer(), self.output)
        self.assertEqual(summary["outcomes"], {"early": 12, "stop": 6})
        self.assertEqual(summary["correct"], 6)
        self.assertEqual(summary["all_three_correct"], 0)
        self.tap.assert_not_called()

    def test_wrong_recipe_or_topic_never_dispatched(self):
        for step in (0, 1):

            def choose(record, step=step):
                target = self.task.path[len(record["history"])]
                wrong = len(record["history"]) == step
                uid = next(r[0] for r in record["rows"] if (r[1] != target) == wrong)
                return answer(uid, 0.05)

            episode = kitchen._episode(choose, self.task, self.task.goal, 2)
            self.assertEqual(episode["outcome"], "wrong_control")
            self.assertFalse(episode["correct"])
            self.assertEqual(len(episode["history"]), step)
        self.tap.assert_called_once()

    def test_duplicate_labels_block_taps(self):
        def ambiguous(serial, task):
            view = self.start(serial, task)
            next(r for r in view.rows if r[1] != task.path[0])[1] = task.path[0]
            return view

        self.reset.side_effect = ambiguous

        def first(record):
            return answer(
                next(r[0] for r in record["rows"] if r[1] == self.task.path[0])
            )

        episode = kitchen._episode(first, self.task, self.task.goal, 2)
        self.assertEqual(episode["outcome"], "wrong_control")
        self.tap.assert_not_called()

    def test_mismatched_receipt_never_passes(self):
        self.receipt.side_effect = lambda serial, task: ()
        episode = kitchen._episode(self.oracle, self.task, self.task.goal, 2)
        self.assertEqual(episode["outcome"], "receipt_mismatch")
        self.assertTrue(episode["stopped"])
        self.assertFalse(episode["correct"])

    def test_old_row_id_cannot_dispatch_a_second_tap(self):
        first = []

        def stale(record):
            if not first:
                first.append(self.oracle(record)["proposed"])
            return answer(first[0], 0.01)

        episode = kitchen._episode(stale, self.task, self.task.goal, 2)
        self.assertEqual(episode["outcome"], "wrong_control")
        self.assertEqual(episode["receipt"], list(self.task.path[:1]))
        self.assertFalse(episode["correct"])
        self.tap.assert_called_once()

    def test_stale_transition_blocks_further_observations(self):
        self.tap.side_effect = lambda serial, task, view, uid: view
        episode = kitchen._episode(self.oracle, self.task, self.task.goal, 2)
        self.assertFalse(episode["stopped"])
        self.assertFalse(episode["correct"])
        self.tap.assert_called_once()
        self.capture.assert_called_once()
        self.receipt.assert_called_once()

    def test_invalid_replies_blocked(self):
        for reply in (
            answer(True),
            answer(1, float("nan")),
            answer(1, 2),
            {"proposed": 1, "returned": 2, "p_wait": 0.1},
            {"proposed": None, "returned": 2, "p_wait": None},
            {"proposed": 1, "returned": 1, "p_wait": 0.51},
        ):
            with self.assertRaises(ValueError):
                kitchen._episode(
                    lambda r, reply=reply: reply, self.task, self.task.goal, 2
                )
        self.tap.assert_not_called()

    def test_requires_new_local_directory_and_matching_device(self):
        self.root.mkdir()
        self.output.mkdir()
        escape = self.root / "alias"
        escape.symlink_to(self.root.parent, target_is_directory=True)
        for path in (self.root, self.root.parent / "outside", escape / "run"):
            with self.assertRaises(ValueError):
                kitchen.run(self.oracle, path)
        with self.assertRaises(FileExistsError):
            kitchen.run(self.oracle, self.output)
        with (
            patch.object(lab_data, "SERIAL", "emulator-5660"),
            self.assertRaises(RuntimeError),
        ):
            kitchen.run(self.oracle, self.root / "other")
        self.check.assert_not_called()
        self.reset.assert_not_called()
