import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import lab_data as data
import training_app as lab
from policy import describe


def visible(family, path, generation):
    labels = [*lab.labels(family, path)]
    if path:
        labels.append("Back")
    rows = [
        [
            generation * 10 + i + 1,
            label,
            "Button",
            "tap",
            [0, i * 100, 400, i * 100 + 90],
        ]
        for i, label in enumerate(labels)
    ]
    return lab.Snapshot(
        path,
        not lab.labels(family, path),
        generation,
        rows,
        {r[0]: (20, r[4][1] + 30) for r in rows},
    )


class TestLabData(unittest.TestCase):
    def test_routes(self):
        train, dev, test = data.train_tasks(), data.dev_tasks(), data.test_tasks()
        self.assertEqual([t.seed for t in dev], list(range(100000, 100009)))
        self.assertEqual(test, data.test_tasks())
        self.assertEqual(train, data.train_tasks())
        self.assertEqual([len(train), len(dev), len(test)], [185, 9, 18])
        self.assertEqual(
            Counter(t.family for t in test), {name: 6 for name in lab.CATALOG}
        )
        self.assertEqual(len({t.seed for t in train + dev + test}), 212)
        all_paths = {(name, path) for name in lab.CATALOG for path in lab.paths(name)}
        self.assertEqual({(t.family, t.path) for t in train + dev + test}, all_paths)
        self.assertEqual(len(all_paths), 212)
        self.assertTrue(
            {lab.task(i).path for i in range(100, 112)} <= {t.path for t in train}
        )
        self.assertEqual(len({t.goal for t in train + dev + test}), 212)

    def test_back_and_stop_labels(self):
        train = data.train_tasks()
        turns = Counter()

        def reset(serial, t):
            self.assertEqual(serial, data.SERIAL)
            self.history = []
            self.state = visible(t.family, (), 0)
            return self.state

        def tap(serial, t, view, uid):
            self.assertEqual(view, self.state)
            (label,) = [r[1] for r in view.rows if r[0] == uid]
            self.history.append(label)
            path = view.path[:-1] if label == "Back" else (*view.path, label)
            self.state = visible(t.family, path, view.generation + 1)
            return self.state

        def success(serial, t):
            return self.state.terminal and self.state.path == t.path

        def record(t, view, history, target):
            self.assertEqual(history, self.history)
            self.assertEqual(view, self.state)
            if target is None:
                self.assertTrue(success(data.SERIAL, t))
                turns["stop"] += 1
                return
            (label,) = [r[1] for r in view.rows if r[0] == target]
            if label == "Back":
                self.assertNotEqual(t.path[: len(view.path)], view.path)
                self.assertTrue(
                    any(
                        other.family == t.family
                        and other.path[: len(view.path)] == view.path
                        for other in train
                    )
                )
                turns["terminal_back" if view.terminal else "back"] += 1
            else:
                self.assertEqual((*view.path, label), t.path[: len(view.path) + 1])
                turns["forward"] += 1

        with patch.multiple(lab, reset=reset, tap=tap, success=success):
            for t in train:
                data.demonstrate(t, train, record)
            self.assertEqual(turns["stop"], 185)
            self.assertEqual(turns["forward"], sum(len(t.path) for t in train))
            self.assertGreater(turns["terminal_back"], 0)
            self.assertGreater(turns["back"], 0)
            turns.clear()
            for t in data.dev_tasks() + data.test_tasks():
                data.demonstrate(t, [], record)
            self.assertEqual(turns, {"stop": 27, "forward": 81})

    def test_split_files_exclude_held_observations(self):
        t = lab.task(29)
        held = visible(t.family, (), 4)
        duplicate_layout = visible(t.family, (), 9)
        other = visible(t.family, t.path[:1], 11)
        terminal = visible(t.family, t.path, 12)

        def run(task, training, record):
            if not training:
                record(task, held, [], held.rows[0][0])
            else:
                record(task, duplicate_layout, [], duplicate_layout.rows[0][0])
                record(task, other, [t.path[0]], other.rows[0][0])
                record(task, terminal, list(t.path), None)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(data, "ROOT", Path(tmp)),
            patch.object(data, "demonstrate", run),
            patch.object(data, "capture_image", side_effect=[b"held", b"held", b"new"]),
        ):
            keys, digests = set(), set()
            for split in ("dev", "train"):
                data._capture_split(split, [t], Path(tmp), keys, digests)
            record = json.loads(Path(tmp, "lab_train.jsonl").read_text())
            self.assertEqual(record["goal"], t.goal)
            self.assertEqual(record["instruction"], t.goal)
            self.assertEqual(record["history"], list(t.path))
            self.assertIsNone(record["target"])
            self.assertEqual(Path(record["image"]).read_bytes(), b"new")
            self.assertEqual(
                set(record),
                {
                    "id",
                    "app",
                    "goal",
                    "instruction",
                    "history",
                    "rows",
                    "target",
                    "image",
                },
            )
            online = {k: record[k] for k in ["goal", "app", "rows", "history"]}
            self.assertEqual(describe(online), describe(record))

    @patch("training_app.snapshot")
    @patch("training_app._adb")
    def test_stale_or_background(self, adb, observed):
        t = lab.task(19)
        view = visible(t.family, (), 54)
        with self.assertRaises(ValueError):
            data._check_focus("unknown", t, view)
        adb.assert_not_called()
        adb.return_value = "mCurrentFocus=other"
        with self.assertRaises(RuntimeError):
            data._check_focus(data.SERIAL, t, view)
        observed.assert_not_called()
        adb.return_value = f"mCurrentFocus={lab.PACKAGE}/.MainActivity"
        observed.return_value = visible(t.family, (), 55)
        with self.assertRaises(RuntimeError):
            data._check_focus(data.SERIAL, t, view)
        observed.return_value = view
        data._check_focus(data.SERIAL, t, view)
