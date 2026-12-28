"""Calculator tests use synthetic receipts only and never require a device."""

from collections import Counter
from dataclasses import replace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import calculator as env
from policy import describe


def nodes(formula="", result="0"):
    prefix = env.PACKAGE + ":id/"
    raw = [
        [prefix + "formula", formula, False, [0, 296, 1080, 481]],
        [prefix + "result", result, False, [0, 481, 1080, 923]],
    ]
    for i, (name, label) in enumerate({**env.KEYS, **env.OTHER}.items()):
        x = 20 + (i % 4) * 270
        y = 945 + (i // 4) * 270
        raw.append([prefix + "btn_" + name, label, True, [x, y, x + 220, y + 220]])
    return raw


def replay(task, keys):
    display = ""
    trace = []
    for key in keys:
        if key == "=":
            trace.append((key, display, task.result))
        else:
            display = display[:-1] if key == "C" else display + key
            trace.append((key, "", display or "0"))
    _, formula, result = trace[-1]
    return env.Screen(task, env._decode(nodes(formula, result), "window"), tuple(trace))


class TestCalculator(TestCase):
    def setUp(self):
        self.task = env.tasks("train")[0]
        self.serial = env.device.SERIAL
        self.blank = env.Screen(self.task, env._decode(nodes(), "window"), ())

    def test_reset_rechecks_clear_after_a_short_press(self):
        full = env._decode(nodes("9+11", "20"), "window")
        partial = env._decode(nodes("9+11", "2"), "window")
        empty = self.blank.snapshot
        with (
            patch("calculator._guard"),
            patch("calculator._SESSION", MagicMock()),
            patch(
                "calculator._observe", side_effect=[full, full, partial, partial, empty]
            ),
            patch("calculator.time.sleep"),
            patch("calculator.device.shell") as shell,
        ):
            self.assertEqual(env.reset(self.serial, self.task), self.blank)
            self.assertEqual(shell.call_count, 2)
        with (
            patch("calculator._guard"),
            patch("calculator._SESSION", MagicMock()),
            patch(
                "calculator._observe",
                side_effect=[full, full, replace(partial, window="other")],
            ),
            patch("calculator.time.sleep"),
            patch("calculator.device.shell") as shell,
        ):
            with self.assertRaisesRegex(RuntimeError, "Window changed"):
                env.reset(self.serial, self.task)
            self.assertEqual(shell.call_count, 1)

    def test_splits(self):
        pairs, goals, seeds = set(), set(), set()
        for split, n in (("train", 96), ("dev", 8), ("test", 16)):
            tasks = env.tasks(split)
            self.assertEqual(tasks, env.tasks(split))
            self.assertEqual(len(tasks), n)
            families = Counter(t.family for t in tasks)
            self.assertEqual(
                set(families), {"addition", "subtraction", "multiplication"}
            )
            self.assertLessEqual(max(families.values()) - min(families.values()), 1)
            for t in tasks:
                unordered = tuple(sorted((t.left, t.right)))
                self.assertNotIn(unordered, pairs)
                self.assertNotIn(t.seed, seeds)
                self.assertNotIn(t.goal, goals)
                pairs.add(unordered)
                seeds.add(t.seed)
                goals.add(t.goal)
                self.assertGreater(int(t.result), 0)
                self.assertLess(int(t.result), 1000)
                if split != "train":
                    with self.assertRaises(ValueError):
                        env.reference_labels(t)

    def test_complete_and_incomplete_traces(self):
        for task in env.tasks("train"):
            labels = env.reference_labels(task)
            self.assertEqual("".join(labels), task.expression + "=")
            self.assertTrue(env._verified(task, replay(task, labels)))
            self.assertTrue(env._verified(task, replay(task, ("9", "C", *labels))))
            for i in range(1, len(labels)):
                self.assertFalse(env._verified(task, replay(task, labels[:i])))
            self.assertFalse(env._verified(task, replay(task, task.result)))
            self.assertFalse(env._verified(task, replay(task, task.result + "=")))
            self.assertFalse(env._verified(task, replay(task, (*labels, "="))))
            self.assertFalse(
                env._verified(task, replay(task, f"{task.right}{task.op}{task.left}="))
            )

    def test_mismatched_readouts(self):
        t = self.task
        screen = replay(t, env.reference_labels(t))
        for i, (key, formula, result) in enumerate(screen.trace):
            altered = list(screen.trace)
            altered[i] = (key, formula, result + "1")
            self.assertFalse(env._verified(t, replace(screen, trace=tuple(altered))))
        self.assertFalse(
            env._verified(
                t, replace(screen, snapshot=replace(screen.snapshot, formula=""))
            )
        )
        self.assertFalse(
            env._verified(
                t, replace(screen, snapshot=replace(screen.snapshot, result="99"))
            )
        )

    def test_visible_rows_without_answer(self):
        rows = self.blank.rows
        other = replace(self.blank, task=env.tasks("train")[1])
        self.assertEqual(rows, other.rows)
        self.assertEqual([r[1] for r in rows if r[3] == "result"], ["0"])
        self.assertFalse(any(r[3] == "formula" for r in rows))
        self.assertEqual({r[1] for r in rows if r[3] == "tap"}, set("0123456789+-×=C"))
        prompt, choices = describe(
            {"app": env.NAME, "goal": self.task.goal, "history": [], "rows": rows}
        )
        self.assertEqual(len(choices), 16)
        self.assertNotIn(self.task.expression + "=", prompt)
        rows[0][4][0] = 900
        self.assertNotEqual(rows, self.blank.rows)

    def test_navigation_insets_move_the_keypad(self):
        for offset in (-45, 20):
            raw = nodes()
            raw[1][3][3] += offset
            for row in raw[2:]:
                row[3][1] += offset
                row[3][3] += offset
            snapshot = env._decode(raw, "window")
            self.assertEqual(snapshot.result, "0")
            self.assertEqual(snapshot.controls[1].bounds[1], 945 + offset)

    def test_reject_overlapping_readouts_or_keys(self):
        for source, target in ((0, 1), (1, 2), (3, 2)):
            raw = nodes()
            raw[target][3] = raw[source][3]
            with self.assertRaisesRegex(RuntimeError, "Overlapping"):
                env._decode(raw, "window")

    def test_invalid_keypad(self):
        for modified in (nodes()[:-1], nodes() + nodes()[2:3]):
            with self.assertRaises(RuntimeError):
                env._decode(modified, "window")
        for index, value in (
            (0, "other:id/btn_0"),
            (1, "wrong"),
            (2, False),
            (3, [0, 0, 200, 200]),
        ):
            raw = nodes()
            raw[2][index] = value
            with self.assertRaises(RuntimeError):
                env._decode(raw, "window")

    @patch("calculator.device.shell")
    @patch("calculator.device.check_device")
    def test_device_guard(self, check, shell):
        with self.assertRaises(ValueError):
            env._guard("other-device")
        check.assert_not_called()
        shell.assert_not_called()
        shell.return_value = "unexpected service"
        with self.assertRaises(RuntimeError):
            env._guard(self.serial)
        check.assert_called_once()
        shell.return_value = "mCurrentFocus=another.window"
        with self.assertRaises(RuntimeError):
            env._focus()

    @patch("calculator.device.shell")
    @patch("calculator._guard")
    @patch("calculator._observe")
    def test_stale_or_invalid_never_dispatched(self, observe, guard, shell):
        screen = self.blank
        uid = next(r[0] for r in screen.rows if r[1] == "4" and r[3] == "tap")
        invalid = [r[0] for r in screen.rows if r[3] != "tap"]
        for bad in [None, True, -1, 0, 500, *invalid]:
            with self.assertRaises(ValueError):
                env.tap(self.serial, self.task, screen, bad)
        guard.assert_not_called()
        with patch.object(env, "_SESSION", env._Session(MagicMock(), screen)):
            with self.assertRaises(RuntimeError):
                env.tap(self.serial, self.task, replace(screen), uid)
            observe.assert_not_called()
            observe.return_value = replace(screen.snapshot, result="4")
            with self.assertRaises(RuntimeError):
                env.tap(self.serial, self.task, screen, uid)
            with self.assertRaises(RuntimeError):
                env.success(self.serial, self.task, screen)
        shell.assert_not_called()
