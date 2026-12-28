import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import world_eval
from navigation_data import DO, available

from .bridge import Bridge, controls, propose, visible
from .features import WIDTH, duration, operands
from .joint import remap, skill_menu
from .mobilegym import KEYS, cases, decode, serve, verdict
from .pilot import allowed
from .runtime import Policy, Session, decision
from .settled import Pending, readback
from .transfer import field_is_bound
from .world import STOP, Choice, Frame, Screen


def timer():
    rows = [[1, "00h 00m 00s", "TextView", ""]]
    keys = [*"0123456789", "00", "⌫", "Start", "Clock"]
    rows.extend([i, key, "Button", "tap"] for i, key in enumerate(keys, 2))
    return {
        "app": "Clock",
        "goal": "Set a timer to 0h 2m 1s. Do not start it.",
        "history": ["Open Clock", "Timer"],
        "rows": rows,
    }


def calculator():
    keys = [*"0123456789", "AC", "+", "-", "×", "="]
    rows = [[1, "0", "TextView", "result"]]
    rows.extend([i, key, "Button", "tap"] for i, key in enumerate(keys, 2))
    return {"app": "Calculator", "goal": "Add 47 and 96", "rows": rows, "history": []}


class BridgeTests(unittest.TestCase):
    def test_numeric_scope(self):
        self.assertEqual(operands("Subtract 12 from 47."), ("47", "-", "12"))
        self.assertEqual(operands("23 * 17"), ("23", "×", "17"))
        self.assertEqual(duration("Timer 04:12:15 (hh:mm:ss)"), "041215")
        self.assertEqual(duration("Countdown 2 hrs 3 mins 4 secs"), "020304")
        for goal in (
            "0:50",
            "Timer 23:56:44",
            "Timer 0h 99m 1s",
            "Timer 24h 0m 1s",
            "Timer 0h 0m 0s",
            "Timer 0h 01m 1s, then 2",
        ):
            self.assertIsNone(duration(goal))
        for goal in ("2 / 3", "2.5 + 1", "2 + 4 + 1", "001 + 3", "-2 + 4", "3 - -4"):
            self.assertIsNone(operands(goal))

    def test_duplicate_disabled_and_invalid_targets(self):
        for rows in (
            [[1, "A", "Tab", "tap"], [1, "B", "Button", "tap"]],
            [[1, "A", "Tab", "tap"], [2, "A", "Button", "tap"]],
            [[False, "A", "Tab", "tap"]],
            [[0, "A", "Tab", "tap"]],
            [[1, " ", "Tab", "tap"]],
        ):
            with self.assertRaises(ValueError):
                controls(rows)
        self.assertEqual(controls([[1, "A", "Tab", "tap disabled"]]), {})
        record = timer()
        record["rows"][1][-1] = "disabled"
        self.assertIsNone(visible(record))

    def test_out_of_scope_cannot_score(self):
        bridge = Bridge.__new__(Bridge)
        bridge.score = Mock(side_effect=AssertionError)
        for data in (
            {},
            None,
            [],
            {**calculator(), "app": "Fake"},
            {**timer(), "secret": "solution"},
            {**timer(), "history": ["Start"]},
            {**timer(), "rows": [[1, "broken"]]},
            {**calculator(), "history": "1"},
            {**calculator(), "rows": calculator()["rows"] + [calculator()["rows"][0]]},
        ):
            result = bridge.predict(data)
            self.assertIsNone(result["prediction"])
            self.assertTrue(result["unsupported"])

    def test_guarded_proposals_are_distinct_from_stop(self):
        menu = visible(timer())
        for label in ("Start", "Clock"):
            scores = np.zeros(len(menu.ids))
            scores[menu.frame.choices.index(Choice("tap", label))] = 1
            reply = propose(menu, scores)
            self.assertIsNone(reply["prediction"])
            self.assertEqual(reply["blocked"], label)
        self.assertNotIn("blocked", propose(menu, np.zeros(len(menu.ids))))
        scores = np.zeros(len(menu.ids))
        scores[1] = 1
        self.assertEqual(propose(menu, scores)["prediction"], 2)
        with self.assertRaises(ValueError):
            propose(menu, [1])

    def test_only_goal_supplies_numeric_target(self):
        data = timer()
        data["rows"].append([99, "Set timer 7h 7m 7s", "TextView", ""])
        menu = visible(data)
        self.assertEqual(duration(menu.frame.goal), "000201")
        self.assertNotIn(99, menu.ids)
        data["rows"].append([100, "07h 07m 07s", "TextView", ""])
        self.assertIsNone(visible(data))

    def test_launcher_and_mixed_menu_alignment(self):
        record = {
            **timer(),
            "app": "Pip launcher",
            "history": [],
            "actions": [{**DO, "tap": 409}, {**DO, "tap": 22}],
        }
        record["rows"] = [[22, "clock", "App", "tap"], [409, "Maps", "App", "tap"]]
        self.assertEqual(skill_menu(record).ids, (None, 22, 409))
        self.assertEqual(remap(record, {"prediction": 22})["prediction"], 1)
        record["actions"].append({**DO, "tap": 22})
        self.assertIn("blocked", remap(record, {"prediction": 22}))
        self.assertIn("blocked", remap(record, {"prediction": 9}))
        record["rows"].append([23, "Clock", "App", "tap"])
        self.assertIsNone(skill_menu(record))

    def test_native_action_contract(self):
        rows = [[33, "Clock", "App", "tap", None]]
        data = {"actions": available(rows, "Timer")}
        self.assertEqual(remap(data, {"prediction": 33})["prediction"], 0)
        for ambiguous in (
            [{"tap": 33}],
            [{**DO, "tap": 33, "type": "not a tap"}],
            [{**DO, "tap": True}],
        ):
            self.assertIn("blocked", remap({"actions": ambiguous}, {"prediction": 33}))

    def test_prior_app_action_casing(self):
        menu = {
            **timer(),
            "actions": [{**DO, "tap": 3}],
            "history": ["Open clock", "Timer"],
        }
        self.assertIsNotNone(skill_menu(menu))
        menu["history"] = ["Open Settings"]
        self.assertIsNone(skill_menu(menu))

    def test_display_and_keys_are_separate(self):
        menu = visible({**calculator(), "history": ["9", "AC", "4", "7", "+"]})
        self.assertEqual(menu.frame.keys, "47+")
        self.assertEqual(menu.frame.screen.display, "0")

    def test_invalid_or_nonfinite_scores(self):
        for x in ([], [[0]], [0, float("nan")], [float("inf"), 0]):
            with self.assertRaises(ValueError):
                decision(x)
        self.assertEqual(decision([1, 1])[0], 0)


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.frame = visible(timer()).frame
        scores = np.zeros(len(self.frame.choices), dtype=np.float32)
        scores[1] = 2
        self.raw = Mock(return_value=[scores])
        self.model = SimpleNamespace(
            actions=SimpleNamespace(run=self.raw),
            threshold=0.5,
            hold_score=Mock(return_value=0.1),
            validate=Policy.validate,
        )
        self.session = Session(self.model, self.frame.goal)

    def test_change_and_restoration_do_not_restart(self):
        self.assertEqual(self.session.evaluate(self.frame)[0], 1)
        self.assertEqual(self.session.evaluate(self.frame)[0], 1)
        self.model.hold_score.assert_called_once_with(self.frame.goal)
        self.assertEqual(self.session.evaluate(replace(self.frame, goal="Stop"))[0], 0)
        self.assertEqual(self.session.evaluate(self.frame)[0], 0)
        self.assertEqual(self.raw.call_count, 2)

    def test_hold_and_explicit_cancellation(self):
        self.model.hold_score.return_value = 0.5
        held = Session(self.model, self.frame.goal)
        self.assertEqual(held.evaluate(self.frame)[0], 0)
        self.assertEqual(self.session.evaluate(replace(self.frame, changed=True))[0], 0)
        self.raw.assert_not_called()

    def test_bad_menu_closes_the_session(self):
        for choices in (
            (),
            (STOP, STOP),
            (Choice("key", "7"),),
            (STOP, *(Choice("key", str(i)) for i in range(WIDTH))),
        ):
            with self.assertRaises(ValueError):
                Policy.validate(replace(self.frame, choices=choices))
        with self.assertRaises(ValueError):
            self.session.evaluate(replace(self.frame, choices=()))
        self.assertEqual(self.session.evaluate(self.frame)[0], 0)

    def test_integrity_before_inference(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "model.int8.onnx").write_bytes(b"changed")
            (root / "manifest.json").write_text(
                json.dumps({"files": {"model.int8.onnx": "invalid"}})
            )
            with self.assertRaisesRegex(ValueError, "Unexpected artifact"):
                Policy(root)


class DeviceContracts(unittest.TestCase):
    def test_keypad_readback_requires_unique_digits(self):
        rows = timer()["rows"]
        self.assertEqual(readback(rows), "00h 00m 00s")
        self.assertIsNone(readback(rows[1:]))
        self.assertIsNone(readback(rows + [rows[1]]))

    def test_wait_for_acknowledgement_without_an_extra_dispatch(self):
        env = Mock()
        waiting = Pending(env)
        waiting.before = "00h 00m 00s"
        rows = timer()["rows"]
        fresh = [[1, "00h 00m 02s", "TextView", ""], *rows[1:]]
        with (
            patch("world_eval.active", return_value=world_eval.CLOCK),
            patch("world_eval.controls", side_effect=[(rows, {}), (fresh, {})]),
            patch("descent_gym.settled.time.sleep"),
        ):
            waiting.get_state()
        self.assertEqual(waiting.retries, 1)
        self.assertIsNone(waiting.before)
        env.execute_action.assert_not_called()

    def test_unchanged_keypad_and_lost_focus_timeout(self):
        env = Mock()
        waiting = Pending(env)
        waiting.before = "00h 00m 00s"
        with (
            patch("world_eval.active", return_value=world_eval.CLOCK),
            patch("world_eval.controls", return_value=(timer()["rows"], {})),
            patch("descent_gym.settled.time.sleep"),
            self.assertRaises(world_eval.TabTimeout),
        ):
            waiting.get_state()
        with (
            patch("world_eval.active", return_value="other"),
            self.assertRaises(world_eval.TabTimeout),
        ):
            waiting.get_state()
        env.execute_action.assert_not_called()

    def test_timed_out_input_permits_grading_and_no_more_actions(self):
        env = Mock()
        waiting = Pending(env)
        waiting.before = "00h 00m 00s"
        with (
            patch("world_eval.active", return_value=world_eval.CLOCK),
            patch("world_eval.controls", return_value=(timer()["rows"], {})),
            patch("descent_gym.settled.time.sleep"),
        ):
            with self.assertRaises(world_eval.TabTimeout):
                waiting.get_state()
            self.assertIs(waiting.get_state(), env.get_state.return_value)
            with self.assertRaises(world_eval.TabTimeout):
                waiting.execute_action(Mock())
        env.execute_action.assert_not_called()
        self.assertEqual(env.get_state.call_count, 9)

    def test_pilot_does_not_start_a_timer(self):
        record = {**timer(), "app": world_eval.CLOCK}
        action = {"action_type": "click"}
        record["rows"].append([99, "Timer", "Tab", "selected"])
        for name in ("Start", "Delete", "Allow", "Send", "Save"):
            self.assertFalse(allowed(record, action, name))
        record["rows"][-1][1] = "Stopwatch"
        record["goal"] = "Do not start the stopwatch."
        self.assertFalse(allowed(record, action, "Start"))
        record["goal"] = "Run the stopwatch."
        self.assertTrue(allowed(record, action, "Start"))

    def test_draft_needs_one_value_and_correct_recipient(self):
        goal = "Copy the work number for Iris from Contacts into a Messages draft for Neil."
        facts = (("Contacts", "Iris", "work", "4567"),)
        frame = Frame(goal, Screen("Messages", "draft", "Neil"), facts, "", (STOP,))
        self.assertTrue(field_is_bound(frame, "4567"))
        self.assertFalse(field_is_bound(frame, "1234"))
        for invalid in (
            replace(frame, changed=True),
            replace(frame, facts=facts * 2),
            replace(frame, screen=replace(frame.screen, title="Lee")),
            replace(frame, screen=replace(frame.screen, display="existing")),
        ):
            self.assertFalse(field_is_bound(invalid, "4567"))

    def test_display_only_is_not_sufficient(self):
        case = cases("reserved")[0]
        self.assertFalse(verdict(case, [], case.result, True)["verified"])
        keys = list(case.expression + "=")
        self.assertFalse(verdict(case, keys, case.result, False)["verified"])
        self.assertTrue(verdict(case, keys, case.result, True)["verified"])

    def test_browser_rejects_obstructions_and_other_origins(self):
        display = ["0", [0, 1, 40, 20], False]
        keys = [[k, [0, 2, 12, 20], False] for k in KEYS]
        self.assertEqual(len(decode((100, 100, display, keys))), len(keys) + 1)
        with self.assertRaises(ValueError):
            decode((100, 100, display, [*keys[:-1], None]))
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            (root / "index.html").write_text("fixture")
            for url in (
                "https://example.com/",
                "http://localhost/../file",
                "http://localhost/%2e%2e/file",
                "http://localhost:80/",
            ):
                route = Mock()
                route.request.url = url
                route.request.method = "GET"
                serve(root, route)
                route.abort.assert_called_once()
                route.fulfill.assert_not_called()
