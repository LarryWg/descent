import unittest
from collections import Counter
from dataclasses import replace
from itertools import combinations
from unittest.mock import patch

import navigation_data as nav
import search_lab as env
from policy import action_prompt


def screen(t, page="search", **kwargs):
    fields = {
        "query": "",
        "order": "",
        "returned": "",
        "returnedOrder": "",
        "item": "",
        "topic": "",
    }
    fields.update(kwargs)
    rows = [
        ["Search catalog", "field", "type focused"],
        ["Search tips", "Button", "tap"],
        ["Search", "Button", "tap" if fields["query"] else ""],
    ]
    if page == "results":
        rows = [
            ["Sort A to Z", "Button", "tap"],
            ["Sort Z to A", "Button", "tap"],
            ["Results", "pane", "forward/backward"],
            [t.first, "Button", "tap"],
            [t.item, "Button", "tap"],
        ]
    elif page in ("item", "detail"):
        rows = [[title, "Button", "tap"] for title in env.CATALOG[t.family]["topics"]]
    raw = {
        "family": t.family,
        "seed": t.seed,
        "generation": 17,
        "page": page,
        **fields,
        "rows": [
            [*row, [10, 90 + i * 60, 1050, 140 + i * 60]] for i, row in enumerate(rows)
        ],
    }
    return env._decode(raw, t)


class TestSearchLab(unittest.TestCase):
    def setUp(self):
        self.t = next(t for t in env.tasks("train") if t.order and t.first)

    def test_catalogs_and_goals(self):
        groups = []
        ids = set()
        for split, n in [("train", 96), ("dev", 12), ("test", 12)]:
            tasks = env.tasks(split)
            self.assertEqual(tasks, env.tasks(split))
            self.assertEqual(len(tasks), n)
            self.assertEqual(len({t.goal for t in tasks}), n)
            self.assertEqual(sum(bool(t.order) for t in tasks), n // 2)
            self.assertEqual(sum(bool(t.first) for t in tasks), n // 3)
            self.assertEqual(sum(bool(t.topic) for t in tasks), n // 2)
            self.assertEqual(
                Counter(len(nav.literals(t.goal)) for t in tasks),
                {2: n * 2 // 3, 1: n // 3},
            )
            groups.append({t.family for t in tasks})
            for t in tasks:
                self.assertNotIn(t.seed, ids)
                ids.add(t.seed)
                self.assertIn(t.query, nav.literals(t.goal))
                self.assertIn(t.item, env._ordered(t))
                if t.first:
                    self.assertIn(t.first, env._ordered(t))
                    self.assertNotEqual(t.first, t.item)
                view = screen(t)
                obs = env.observation(env.SERIAL, t, view, [])
                self.assertEqual(
                    set(obs), {"app", "goal", "rows", "history", "actions"}
                )
                self.assertEqual(obs["actions"], nav.available(view.rows, t.goal))
                choice = env._expert(t, view)
                self.assertEqual(obs["actions"][choice]["type"], t.query)
                self.assertIn(choice, action_prompt(obs)[1])
        for a, b in combinations(groups, 2):
            self.assertTrue(a.isdisjoint(b))

    def test_route_and_receipt(self):
        t = self.t
        view = screen(t, "results", query=t.query)

        def chosen(v):
            return env.actions(t, v)[env._expert(t, v)]

        sort = chosen(view)
        self.assertEqual(view.rows[sort["tap"] - 1][1], t.order)
        sorted_view = replace(view, order=t.order)
        self.assertEqual(chosen(sorted_view)["tap"], 4)
        first = screen(t, "item", query=t.query, item=t.first, order=t.order)
        self.assertEqual(chosen(first), nav.BACK)
        returned = replace(sorted_view, returned=t.first, returned_order=t.order)
        self.assertEqual(chosen(returned)["tap"], 5)
        item = replace(first, item=t.item, returned=t.first, returned_order=t.order)
        self.assertEqual(item.rows[chosen(item)["tap"] - 1][1], t.topic)
        done = replace(item, topic=t.topic, page="detail")
        self.assertIsNone(env._expert(t, done))
        for key in (
            "page",
            "query",
            "order",
            "returned",
            "returned_order",
            "item",
            "topic",
        ):
            self.assertFalse(env._reached(t, replace(done, **{key: ""})))
        with (
            patch.object(env, "observe", return_value=done),
            patch.object(env, "_fresh"),
        ):
            self.assertTrue(env.reached(env.SERIAL, t))
            self.assertTrue(env.success(env.SERIAL, t, True))
            self.assertFalse(env.success(env.SERIAL, t, False))

    def test_search_requires_an_entered_query(self):
        t = self.t
        self.assertFalse(any(a.get("tap") == 3 for a in env.actions(t, screen(t))))
        with self.assertRaisesRegex(RuntimeError, "without a query"):
            env._decode(
                {
                    "seed": t.seed,
                    "family": t.family,
                    "page": "search",
                    "query": "",
                    "rows": [["Search", "Button", "tap", [0, 0, 50, 50]]],
                },
                t,
            )

    def test_direction_and_visible_candidates(self):
        t = self.t
        items = env._ordered(t)
        view = screen(t, "results", query=t.query, order=t.order)
        view.rows[3][1] = items[5]
        view.rows[4][1] = items[6]
        for returned, direction in (("", "forward"), (t.first, "backward")):
            changed = replace(view, returned=returned, returned_order=t.order)
            a = env.actions(t, changed)[env._expert(t, changed)]
            self.assertEqual(a["scroll"], direction)
            self.assertEqual(a["ref"], 3)
        view.rows[2][3] = "backward"
        self.assertFalse(
            any(a.get("scroll") == "forward" for a in env.actions(t, view))
        )

    @patch("search_lab.lab._adb")
    @patch("search_lab.observe")
    def test_reject_invalid_background_and_stale(self, read, adb):
        t = self.t
        view = screen(t)
        for choice in (None, True, -1, 55):
            with self.assertRaises(ValueError):
                env.execute(env.SERIAL, t, view, choice)
        adb.assert_not_called()
        adb.return_value = "mCurrentFocus=some.other.activity"
        with self.assertRaises(RuntimeError):
            env.execute(env.SERIAL, t, view, 0)
        read.assert_not_called()
        adb.return_value = (
            f"mCurrentFocus={env.lab.PACKAGE}/{env.lab.PACKAGE}.SearchActivity"
        )
        read.return_value = replace(view, generation=18)
        with self.assertRaises(RuntimeError):
            env.execute(env.SERIAL, t, view, 0)
        self.assertFalse(any("input" in c.args for c in adb.call_args_list))

    @patch("search_lab.lab._adb")
    @patch("search_lab.observe")
    def test_reset_has_no_answer(self, read, adb):
        t = self.t
        read.return_value = screen(t)
        adb.side_effect = ["DescentEval35", "Status: ok"]
        env.reset(env.SERIAL, t)
        args = adb.call_args.args
        self.assertEqual(
            args[-6:], ("--es", "family", t.family, "--ei", "seed", t.seed)
        )
        for secret in (t.goal, t.query, t.item, t.topic):
            self.assertNotIn(secret, args)
