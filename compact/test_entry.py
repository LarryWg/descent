"""Protect existing action IDs and Stop when adapting a fixed-width keypad."""

import copy
import unittest

import numpy as np

from compact.entry import implicit_launcher, rank_apps, single_keys
from compact.state import keypad_state, observe


class KeyTest(unittest.TestCase):
    def setUp(self):
        self.example = {
            "app": "Parcel scale",
            "goal": "Enter 4 kilograms and 18 grams.",
            "rows": [
                [23, "00k 000g", "TextView", ""],
                [22, "25", "Button", "tap"],
                [21, "000", "Button", "tap"],
                [24, "Help", "Button", "tap"],
                *[[j + 30, str(j), "Button", "tap"] for j in range(10)],
            ],
        }

    def test_does_not_relabel_keys(self):
        original = copy.deepcopy(self.example)
        before = observe(self.example)
        self.assertIsNone(keypad_state(original["rows"], original["goal"], []))
        output = single_keys(self.example)
        self.assertEqual(self.example, original)
        self.assertEqual(
            observe(output).ids, [i for i in before.ids if i not in (21, 22)]
        )
        keys = keypad_state(output["rows"], output["goal"], [])
        self.assertEqual(keys[3], "4018")
        self.assertEqual(single_keys(output), output)

    def test_ambiguous_keys(self):
        for j in (0, 4, 9):
            altered = copy.deepcopy(self.example)
            altered["rows"][4 + j][3] = "tap disabled"
            self.assertIs(single_keys(altered), altered)
            duplicate = copy.deepcopy(self.example)
            duplicate["rows"].append([83, str(j), "Button", "tap"])
            self.assertIs(single_keys(duplicate), duplicate)

    def test_unrelated_numeric_choices(self):
        for extra in (
            {"actions": []},
            {"goal": "Open page 25."},
            {"goal": "Enter 4 kilograms."},
        ):
            record = {**self.example, **extra}
            self.assertIs(single_keys(record), record)
        self.example["rows"][1][2] = "Tab"
        self.assertIn(22, observe(single_keys(self.example)).ids)


class LaunchTest(unittest.TestCase):
    def setUp(self):
        self.menu = {
            "app": "Pip launcher",
            "goal": "Find the forecast for Saturday",
            "rows": [[3, "Guide", "App", "tap"], [9, "Weather", "App", "tap"]],
        }
        self.obs = observe(self.menu)
        self.emb = np.asarray(
            [[0, 0], [0, 1], [1, 0], [1, 0], [0, 0]], dtype=np.float32
        )
        self.proposal = {"prediction": 3, "p_stop": 0.02, "confidence": 0.9}

    def test_implicit_app(self):
        self.assertTrue(implicit_launcher(self.menu))
        result = rank_apps(self.obs, self.emb, self.proposal)
        self.assertEqual(result["prediction"], 9)
        self.assertEqual(result["p_stop"], self.proposal["p_stop"])
        self.assertEqual(result["cosine"], 1)

    def test_no_general_reranking(self):
        for item in (
            {"app": "Simulated app"},
            {"actions": []},
            {"rows": []},
            {"goal": "Open Guide."},
            {"rows": [[1, "A", "App", "tap"], [2, "a", "App", "tap"]]},
            {"rows": [[1, "A", "App", "tap disabled"]]},
            {"rows": [[1, "A", "Button", "tap"]]},
        ):
            self.assertFalse(implicit_launcher({**self.menu, **item}))

    def test_tie_no_match_and_abstention(self):
        stop = {"prediction": None, "p_stop": 0.78, "confidence": 0.78}
        self.assertIs(rank_apps(self.obs, self.emb, stop), stop)
        for goal in ([1, 1], [0, 0], [-1, -2]):
            self.emb[3] = goal
            self.assertIsNone(
                rank_apps(self.obs, self.emb, self.proposal)["prediction"]
            )

    def test_invalid_embedding(self):
        self.emb[2, 1] = np.nan
        with self.assertRaises(ValueError):
            rank_apps(self.obs, self.emb, self.proposal)
