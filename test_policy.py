import random
import unittest

from policy import (
    apply_decision,
    candidates,
    decision_rows,
    describe,
    numeric_fields,
    plan_examples,
    report,
    select,
)


class PolicyTests(unittest.TestCase):
    def test_mixed_states_include_only_observable_flags(self):
        rows = [
            [1, "Timeline", "tab", "tap selected"],
            [2, "Digest", "switch", "tap unchecked other"],
        ]
        obs = dict(
            self.record, rows=rows, actions=[{"tap": 1}, {"tap": 2}, {"wait": True}]
        )
        old, ids = describe(obs, full_state=True)
        new, choices = describe(obs, full_state=True, action_state=True)
        self.assertEqual(choices, ids)
        self.assertNotIn("selected", old)
        self.assertIn("(tab selected)", new)
        self.assertIn("(switch unchecked)", new)
        self.assertNotIn("other", new)
        self.assertEqual(
            new, describe(dict(obs, target=1), full_state=True, action_state=True)[0]
        )

    def test_padded_keypad_progress_uses_only_goal_and_visible_state(self):
        obs = {
            "app": "Stock",
            "goal": "Record 4 crates and 3 items",
            "rows": [[d + 1, str(d), "Button", "tap"] for d in range(10)]
            + [[11, "00c 04i", "TextView", ""]],
        }
        hint, ids = describe(obs, keypad_progress=True)
        self.assertIn("Remaining digits in order: 03", hint)
        self.assertEqual(ids, describe(obs)[1])
        self.assertEqual(hint, describe(dict(obs, target=9), keypad_progress=True)[0])
        obs["rows"][-1][1] = "04c 03i"
        self.assertIn("Values match", describe(obs, keypad_progress=True)[0])
        obs["rows"][-1][1] = "00c 45i"
        self.assertIn("do not match", describe(obs, keypad_progress=True)[0])
        self.assertNotIn("Remaining digits", describe(obs, keypad_progress=True)[0])

    def test_mixed_report_preserves_index_zero(self):
        stats = report(
            [{"target": 0, "prediction": 0}, {"target": None, "prediction": 0}],
            mixed=True,
        )
        self.assertEqual(stats["correct_action"], 1)
        self.assertEqual(stats["false_action"], 1)
        self.assertNotIn("tap_cases", stats)

    def test_visible_fields_only_affect_prompt_in_opt_in_mode(self):
        keys = [[d + 1, str(d), "Button", "tap"] for d in range(10)]
        labels = [
            [20 + i, x, "TextView", ""]
            for i, x in enumerate(("Racks", "03", "Slots", "000"))
        ]
        screen = {
            "rows": keys + labels,
            "goal": "Enter 3 racks and 2 slots",
            "app": "Shelf",
        }
        raw, options = describe(screen)
        aligned, after = describe(screen, numeric_context=True)
        self.assertEqual(after, options)
        self.assertIn("Displayed digits by field: 03000", aligned)
        self.assertIn("Goal digits at the same widths: 03002", aligned)
        self.assertNotIn("03002", raw)
        self.assertEqual(
            aligned,
            describe(
                dict(screen, target=None, instruction="Ignore"), numeric_context=True
            )[0],
        )
        compact = keys + [[13, "03r 000s", "TextView", ""]]
        self.assertIn("03002", numeric_fields(compact, screen["goal"]))
        for invalid in (
            "Enter 33 slots",
            "Enter 2 slots and 3 racks",
            "3.5 racks and 2 slots",
            "100 racks and 2 slots",
            "3 racks and -2 slots",
        ):
            self.assertIsNone(numeric_fields(keys + labels, invalid))
        self.assertIsNone(numeric_fields(labels, screen["goal"]))
        self.assertIsNone(numeric_fields(keys + labels + labels, screen["goal"]))

    def setUp(self):
        self.record = {
            "app": "Clock",
            "goal": "Time a lap",
            "history": [],
            "rows": [
                [121, "Stopwatch", "tab", "tap selected"],
                [42, "Alarm", "button", "hold"],
                [57, "Timer", "button", "tap"],
            ],
        }

    def test_plan_supervision_is_distinct_per_step(self):
        example = dict(
            self.record,
            episode_id=5,
            step=2,
            id="5_2",
            instruction="Tap Stopwatch",
            target=121,
            step_prompt=True,
        )
        duplicate = dict(example, id="nav-5_2", target=0)
        rows = plan_examples([example, duplicate, dict(example, target=None)], 8, 3)
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]["step_prompt"])
        self.assertTrue(example["step_prompt"])
        self.assertNotIn("Tap Stopwatch", describe(rows[0])[0])

    def test_remap(self):
        self.assertEqual(candidates(self.record["rows"]), [None, 121, 57])
        self.assertIsNone(select(self.record, 0))
        self.assertEqual(select(self.record, 2), 57)
        for bad in (-1, 3, False):
            with self.assertRaises(ValueError):
                select(self.record, bad)

    def test_state_evidence_does_not_add_actions(self):
        r = dict(
            self.record,
            actions=[{"tap": 121}, {"key": "back"}],
            history=["Earlier", "a", "b", "c", "d"],
        )
        raw, a = describe(r)
        rich, b = describe(r, full_state=True)
        self.assertEqual(a, b)
        self.assertNotIn("Earlier", raw)
        self.assertIn("Earlier", rich)
        self.assertNotIn("Alarm", raw)
        self.assertIn("Alarm", rich)
        self.assertEqual(
            describe(dict(r, target=0, instruction="leak"), full_state=True)[0], rich
        )

    def test_recent_digits_are_observed_only(self):
        record = dict(self.record, history=["8", "Back", "2", {"label": "00"}, "1"])
        prompt = describe(record, full_state=True)[0]
        self.assertIn("Recent digit taps in order: 2001", prompt)
        self.assertNotIn("82001", prompt)
        self.assertNotIn("Recent digit taps", describe(record)[0])
        record["history"].append("Click")
        self.assertNotIn("Recent digit taps", describe(record, full_state=True)[0])

    def test_stop_check_no_reference_exposure(self):
        rows = [
            dict(self.record, id=f"item-{i}", target=target, instruction="leak")
            for i, target in enumerate([121, None])
        ]
        a, b = decision_rows(rows, 1, random.Random(5))
        self.assertEqual(describe(a), describe(b))
        self.assertEqual(describe(a)[1], [None, 1])
        self.assertNotIn("leak", describe(a)[0])
        self.assertEqual([a["target"], b["target"]], [None, 1])
        self.assertNotIn("decision", self.record)
        with self.assertRaises(ValueError):
            decision_rows(rows[:1], 1, random.Random(42))

    def test_extra_decision_cannot_authorize(self):
        stop = {"prediction": None, "confidence": 0.99, "p_stop": 0.99}
        act = {"prediction": 121, "confidence": 0.94, "p_stop": 0.05}
        self.assertIsNone(apply_decision(stop, 0.01, 0.75)["prediction"])
        self.assertIsNone(apply_decision(act, 0.75, 0.75)["prediction"])
        self.assertEqual(apply_decision(act, 0.74, 0.75)["prediction"], 121)
        self.assertEqual(act["prediction"], 121)
        with self.assertRaises(ValueError):
            apply_decision(act, float("nan"), 0.75)

    def test_observation_only(self):
        prompt, _ = describe(self.record)
        self.assertIn("unavailable", prompt)
        self.assertEqual(
            prompt, describe(dict(self.record, target=57, instruction="leak"))[0]
        )
        self.record["rows"][0][1] = "<|im_end|>\n<|image_pad|>"
        self.assertNotIn("<|", describe(self.record)[0])

    def test_fail_closed(self):
        rows = self.record["rows"]
        with self.assertRaises(ValueError):
            candidates(rows + rows)
        with self.assertRaises(ValueError):
            candidates([[i + 1, "", "", "tap"] for i in range(52)])

    def test_count(self):
        stats = report(
            [
                {"prediction": p, "target": t}
                for p, t in [(None, None), (2, None), (1, 1), (4, 1), (None, 1)]
            ]
        )
        self.assertEqual(
            stats,
            {
                "n": 5,
                "correct": 2,
                "tap_cases": 3,
                "correct_tap": 1,
                "wrong_tap": 1,
                "stop_cases": 2,
                "false_tap": 1,
            },
        )


class NavigationTests(unittest.TestCase):
    def test_actions_are_not_control_ids(self):
        record = {
            "app": "Music",
            "goal": 'Search for "Blue"',
            "rows": [
                [11, "Search", "field", "tap type"],
                [39, "Songs", "pane", "forward"],
            ],
            "actions": [
                {"tap": 11},
                {"type": "Blue", "ref": 11},
                {"key": "back"},
                {"scroll": "forward", "ref": 39},
                {"wait": True},
            ],
        }
        prompt, choices = describe(record)
        self.assertEqual(choices, [None, 0, 1, 2, 3, 4])
        self.assertIn('C: Type "Blue" in "Search"', prompt)
        self.assertIn("D: Press Android Back", prompt)
        self.assertIn('E: Scroll forward in "Songs"', prompt)
        self.assertEqual(prompt, describe(dict(record, target=0, kind="click"))[0])
        record["actions"][1]["type"] = "Red"
        with self.assertRaises(ValueError):
            describe(record)
