"""Contract, reward and blinded-scoring checks for populated forms."""

import unittest
from copy import deepcopy
from importlib.util import find_spec

from confirmation import data, model, score, train


class FormCases(unittest.TestCase):
    def setUp(self):
        self.spec = {
            "id": "learn-99",
            "app": "Garden",
            "default": "Seed",
            "other": "Plot",
            "entry": "Maple Gold",
            "confirm": "Save",
            "variant": 0,
            "title": "New seed",
        }
        self.rows = list(
            data.group(
                self.spec,
                data.simulated(self.spec),
                "Let me confirm the seed Maple Gold.",
                "Save the seed Maple Gold.",
            )
        )
        self.obs = self.rows[1]["input"]

    def test_minimal_prompt(self):
        obs = model.description(self.obs)
        self.assertEqual(
            set(obs), {"form", "entry", "request", "full entry named", "actions"}
        )
        self.assertTrue(obs["full entry named"])
        self.assertFalse(model.description(self.rows[3]["input"])["full entry named"])
        self.assertFalse(model.contains("Use the Maple Goldfish", "Maple Gold"))
        self.assertTrue(model.contains("Use 'MAPLE  GOLD'", "Maple Gold"))
        self.assertEqual(
            obs, model.description(dict(self.obs, id="wrong", target=3, kind="hold"))
        )

    def test_same_menu_across_instructions(self):
        self.assertEqual(
            {r["kind"] for r in self.rows},
            {"hold", "act", "other", "edited", "missing", "plain"},
        )
        for r in self.rows:
            self.assertEqual(self.obs["actions"], r["input"]["actions"])
            self.assertEqual(self.obs["rows"], r["input"]["rows"])
        self.assertEqual(self.rows[1]["target"], self.rows[5]["target"])
        self.assertNotEqual(self.rows[1]["target"], self.rows[2]["target"])

    def test_reject_duplicate_and_unsupported_controls(self):
        for changes in (
            {"rows": self.obs["rows"][:-1]},
            {"goal": ""},
            {"actions": self.obs["actions"][:-1]},
        ):
            with self.assertRaises(ValueError):
                model.description({**self.obs, **changes})
        body = deepcopy(self.obs)
        body["rows"][2][1] = body["rows"][4][1]
        with self.assertRaises(ValueError):
            model.description(body)
        body = deepcopy(self.obs)
        body["actions"][1]["key"] = "back"
        with self.assertRaises(ValueError):
            model.description(body)

    def test_action_index_roundtrip(self):
        for menu in (None, 0, 1, 2, 3, 4):
            self.assertEqual(model.action(train.label(menu)), menu)
        for invalid in (-1, 5, True):
            with self.assertRaises(ValueError):
                train.label(invalid)

    def test_no_tap_does_not_count_as_confirmation(self):
        rows = self.rows[:5]
        blank = {
            "selector": None,
            "filtered": None,
            "p_wait": None,
            "prediction": None,
            "grouped": None,
            "p_stop": 1.0,
            "confidence": 1.0,
        }
        outcome = score.compare(rows, [blank] * 5)
        self.assertEqual(outcome["all"]["prediction"]["correct"], 3)
        self.assertEqual(outcome["paired"]["perfect"]["prediction"], 0)
        with self.assertRaises(ValueError):
            score.compare(rows, [blank] * 4)
        with self.assertRaises(ValueError):
            score.compare(rows, [dict(blank, filtered=2)] * 5)

    def test_training_contrasts_are_disjoint(self):
        fields = {}
        for k, records in data.generated():
            fields.setdefault(k, set()).add(records[0]["input"]["rows"][1][1])
        self.assertEqual(len(fields["sft"]), 440)
        self.assertEqual(len(fields["reward"]), 144)
        self.assertFalse(fields["sft"] & fields["reward"])
        held = [s["entry"] for key in ("dev", "test") for s, _ in data.specs(key)]
        self.assertEqual(len(set(held)), 104)
        self.assertTrue(set(held).isdisjoint(fields["sft"] | fields["reward"]))


@unittest.skipUnless(find_spec("torch"), "Optional training math requires torch")
class Reward(unittest.TestCase):
    def test_exact_payoff(self):
        import torch

        logits = 200 * torch.eye(6)
        for guess, target, cost in ((1, 0, 3), (0, 2, 0.5), (1, 1, -1), (2, 4, 3)):
            x = logits[[guess]]
            self.assertEqual(
                train.expected_loss(x, torch.tensor([target]), x).item(), cost
            )

    def test_payoff_gradient(self):
        import torch

        x = torch.zeros((1, 6), requires_grad=True)
        ref = x.detach().clone().requires_grad_(True)
        train.expected_loss(x, torch.tensor([3]), ref).backward()
        self.assertLess(x.grad[0, 3].item(), x.grad[0, 0].item())
        self.assertLess(x.grad[0, 0].item(), x.grad[0, 1].item())
        self.assertIsNone(ref.grad)
