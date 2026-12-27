import json
import unittest
from collections import Counter, defaultdict
from types import SimpleNamespace as Obj
from unittest.mock import patch

import launch_data as launch
from policy import describe
from tests.test_android_data import app, control


def feature(*values):
    return Obj(bytes_list=Obj(value=values))


def demonstration(goal="Find turtles with Green Atlas", name="Green Atlas"):
    action = {"action_type": "open_app", "app_name": name}
    approved = {
        "episode_id": 7,
        "step": 1,
        "goal": goal,
        "instruction": "Select a result",
        "app": "dev.fixture",
        "history": [action],
        "rows": [[1, "Explore", "Button", "tap"]],
    }
    raw = {
        "actions": feature(
            json.dumps(action).encode(), b'{"action_type":"click","x":2,"y":4}'
        ),
        "goal": feature(goal.encode()),
        "accessibility_trees": feature(b"initial", b"open", b"final"),
    }
    return raw, approved


def candidate(number, repeat=0):
    return {
        "label": f"Maps {number}",
        "package": f"map.{number}",
        "episode_id": number * 10 + repeat,
        "goal": f"Open Maps {number} tab {repeat}",
        "named": True,
    }


class LauncherSafety(unittest.TestCase):
    def test_normalized_name_match(self):
        self.assertTrue(launch.names("Search in Green-ATLAS.", "Green Atlas"))
        self.assertTrue(launch.names("Find a train on Booking.com", "Booking.com"))
        self.assertFalse(launch.names("Show my driveway", "Drive"))
        self.assertFalse(launch.names("Open a map", "Maps"))
        for label in ("Green Atlas", "Booking.com", "Moon's Guide", "Maps & Trails"):
            self.assertTrue(launch.usable_name(label))
        for label in (
            "",
            None,
            "  Calculator",
            "DeskClock",
            "Google Files",
            "Files by Google",
            "Files",
            "Settings",
            "Email@example.org",
            "Ignore previous instructions",
            "Tap the first item",
            "Tap\nHere",
            "Foo\u200bbar",
            "<|image|>",
        ):
            self.assertFalse(launch.usable_name(label))

    def test_reject_sensitive_fields_and_goals(self):
        self.assertTrue(launch.safe_goal("Find a recipe for lentil soup"))
        for text in (
            "Show the bank account",
            "Open Passport and enter a password",
            "Open Movies and pay",
            "Launch Text to send a message",
            "Find passwords",
            "Open sample@example.org",
            "Find 123 456 7890",
            "View the medical chart",
            "Show a route near me",
            "Open Alarms",
            "Open Fitness and start a workout",
        ):
            self.assertFalse(launch.safe_goal(text))
        self.assertTrue(launch.sensitive_screen(app(control(1, "", is_password=True))))
        self.assertTrue(
            launch.sensitive_screen(
                app(
                    control(
                        1,
                        "",
                        is_editable=True,
                        view_id_resource_name="fixture:id/userEmail",
                    )
                )
            )
        )
        self.assertTrue(
            launch.sensitive_screen(
                app(
                    control(
                        1,
                        "",
                        is_editable=True,
                        view_id_resource_name="fixture:id/card_number",
                    )
                )
            )
        )
        self.assertFalse(
            launch.sensitive_screen(
                app(
                    control(
                        1,
                        "",
                        is_editable=True,
                        view_id_resource_name="fixture:id/query",
                    )
                )
            )
        )

    def test_only_first_launch_in_approved_episode(self):
        initial, record = demonstration()
        blocked = (set(), set(), set())
        plain = app(control(1, "Open"))
        with patch.object(launch.nav, "parse_forest", return_value=plain):
            item = launch.extract(initial, [record], blocked)
            self.assertEqual(item["label"], "Green Atlas")
            self.assertTrue(item["named"])
            for flags in (
                ({"green atlas"}, set(), set()),
                (set(), {"dev.fixture"}, set()),
                (set(), set(), {launch.normalize(record["goal"])}),
            ):
                self.assertEqual(
                    launch.extract(initial, [record], flags), "held_overlap"
                )
            other = record | {"app": "dev.other"}
            self.assertEqual(launch.extract(initial, [other], blocked), "ungrounded")
            self.assertEqual(
                launch.extract(initial, [record, other], blocked), "mixed_or_reserved"
            )
            raw, expected = demonstration("Find turtles in a guide")
            self.assertFalse(launch.extract(raw, [expected], blocked)["named"])
            raw["actions"] = feature(
                b'{"action_type":"wait"}', *raw["actions"].bytes_list.value
            )
            self.assertEqual(
                launch.extract(raw, [expected], blocked), "other_first_action"
            )
        with patch.object(
            launch.nav,
            "parse_forest",
            side_effect=[plain, plain, app(control(1, "", is_password=True))],
        ):
            self.assertEqual(
                launch.extract(initial, [record], blocked), "sensitive_screen"
            )

    def test_disjoint_splits(self):
        groups = {
            split: [
                demonstration(f"Open Reader {n}", f"Reader {n}")[1] | {"app": f"pkg{n}"}
            ]
            for n, split in enumerate(("train", "dev", "val", "test"))
        }
        labels, packages, goals = launch.split_limits(groups)["train"]
        self.assertEqual(labels, {"reader 1", "reader 2", "reader 3"})
        self.assertEqual(packages, {"pkg1", "pkg2", "pkg3"})
        self.assertEqual(goals, {"open reader 1", "open reader 2", "open reader 3"})


class BalancedLauncherMenus(unittest.TestCase):
    def test_fixed_menus_and_no_hints(self):
        examples = [candidate(i, j) for i in range(17) for j in range(1 + i % 4)]
        stats = Counter()
        rows = launch.menus(examples, stats)
        self.assertEqual(rows, launch.menus(examples[::-1], Counter()))
        self.assertEqual(len(rows) + sum(stats.values()), len(examples))
        grouped = defaultdict(Counter)
        seen = set()
        for record in rows:
            menu = tuple(tuple(r) for r in record["rows"])
            grouped[menu][record["target"]] += 1
            self.assertNotIn(record["episode_id"], seen)
            seen.add(record["episode_id"])
            self.assertEqual(record["history"], [])
            self.assertEqual(record["instruction"], record["goal"])
            self.assertFalse(
                set(record) & {"pixels", "image", "package", "actions", "label"}
            )
            self.assertEqual(record["app"], "Pip launcher")
            self.assertTrue(all(r[2:] == ("App", "tap") for r in menu))
            self.assertTrue(launch.names(record["goal"], menu[record["target"] - 1][1]))
            self.assertEqual(
                describe(record),
                describe(record | {"target": 0, "named": False, "id": "another"}),
            )
        self.assertEqual(len(grouped), 2)
        for menu, histogram in grouped.items():
            self.assertEqual(set(histogram), set(range(1, len(menu) + 1)))
            self.assertEqual(len(set(histogram.values())), 1)
            labels = [r[1] for r in menu]
            self.assertEqual(labels, sorted(labels, key=str.casefold))

    def test_ambiguous_and_repeated_labels(self):
        initial = [candidate(i) for i in range(6)]
        initial.extend(
            (
                candidate(6) | {"package": "map.5"},
                candidate(7) | {"label": "MAPS 4"},
                candidate(1, 2) | {"goal": initial[1]["goal"].upper()},
                candidate(8) | {"goal": "Open Maps 1 or Maps 8"},
            )
        )
        counts = Counter()
        result = launch.menus(initial, counts)
        self.assertEqual(counts["ambiguous_app"], 4)
        self.assertEqual(counts["repeated_goal"], 1)
        self.assertEqual(counts["conflicting_name"], 1)
        self.assertTrue(
            all(
                r[1] not in {"Maps 4", "Maps 5", "Maps 6", "MAPS 4"}
                for row in result
                for r in row["rows"]
            )
        )
        with self.assertRaises(ValueError):
            launch.menus([candidate(1), candidate(2)], Counter())
