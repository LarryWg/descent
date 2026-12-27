import unittest
from unittest.mock import patch

from training_app import CATALOG, _decode, labels, paths, reset, success, tap, task


class MenuTests(unittest.TestCase):
    def test_goal_coverage(self):
        self.assertEqual({task(i).family for i in range(3)}, set(CATALOG))
        for family, n in {"library": 80, "kitchen": 24, "gallery": 108}.items():
            routes = set(paths(family))
            self.assertEqual(len(routes), n)
            self.assertEqual({task(i, family).path for i in range(n)}, routes)
            for i in range(n):
                t = task(i, family)
                self.assertEqual(t, task(i, family))
                self.assertIn(t.path[-2], t.goal)
                self.assertEqual(len(t.path), len(CATALOG[family]["headings"]))
                self.assertEqual(labels(family, t.path), ())
                for j, name in enumerate(t.path):
                    choices = labels(family, t.path[:j])
                    self.assertIn(name, choices)
                    self.assertGreater(len(choices), 1)
                    self.assertNotIn("Back", choices)
                    self.assertEqual(len(choices), len(set(choices)))

    def setUp(self):
        self.t = task(29, "kitchen")
        self.data = {
            "family": self.t.family,
            "seed": self.t.seed,
            "width": 1000,
            "height": 2000,
            "generation": 43210,
            "offset": 26,
            "path": [],
            "terminal": False,
            "rows": [
                ["Recipes", False, [20, 30, 500, 120]],
                ["Lemon rice", True, [40, 200, 300, 340]],
            ],
        }

    def test_readback(self):
        view = _decode(self.data, self.t)
        self.assertEqual(view.points, {28: (170, 270)})
        self.assertEqual(
            view.rows[1], [28, "Lemon rice", "Button", "tap", [40, 100, 300, 170]]
        )
        for bad in [{"terminal": True}, {"seed": 123}, {"family": "library"}]:
            with self.assertRaises(RuntimeError):
                _decode({**self.data, **bad}, self.t)
        with self.assertRaises(ValueError):
            _decode({**self.data, "path": ["invented"]}, self.t)

    @patch("training_app.snapshot")
    def test_wrong_terminal(self, mock):
        for route in paths(self.t.family):
            mock.return_value = _decode(
                {**self.data, "path": route, "terminal": True}, self.t
            )
            self.assertEqual(success("emulator-1", self.t), route == self.t.path)

    @patch("training_app._adb")
    @patch("training_app.snapshot")
    def test_stale_and_non_actionable(self, snap, adb):
        view = _decode(self.data, self.t)
        snap.return_value = _decode({**self.data, "generation": 43211}, self.t)
        for uid in (None, False, 27, 29):
            with self.assertRaises(ValueError):
                tap("emulator-1", self.t, view, uid)
        with self.assertRaises(RuntimeError):
            tap("emulator-1", self.t, view, 28)
        adb.assert_not_called()
        snap.return_value = view
        adb.return_value = "Another app"
        with self.assertRaises(RuntimeError):
            tap("emulator-1", self.t, view, 28)
        self.assertEqual(adb.call_count, 1)

    @patch("training_app._adb")
    @patch("training_app.snapshot")
    def test_reset_keeps_goal_off_device(self, snap, adb):
        snap.return_value = _decode(self.data, self.t)
        adb.side_effect = ["DescentEval35", "Status: ok"]
        reset("emulator-1", self.t)
        args = adb.call_args.args
        self.assertEqual(
            args[-6:], ("--es", "family", self.t.family, "--ei", "seed", self.t.seed)
        )
        self.assertNotIn(self.t.goal, args)
        for label in self.t.path:
            self.assertNotIn(label, args)
