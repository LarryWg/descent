"""Checks for the timing adapter and the offline comparison."""

import shlex
import unittest
from importlib.util import find_spec
from unittest.mock import Mock, patch

from approval import data, evaluate, model, score, screens, train
from approval.held_forms import FORMS
from approval.held_stages import CASES

RECORD = {
    "app": "Notebook",
    "goal": "Ask me before saving",
    "history": [
        {"action_type": "click", "label": "New note"},
        {"action_type": "input_text"},
    ],
    "rows": [[14, "Save", "Button", "tap"], [8, "User approval", "TextView", ""]],
    "actions": [{"tap": 14}, {"wait": True}],
}


class ContextTests(unittest.TestCase):
    def test_only_prompt_inputs(self):
        processor = Mock()
        processor.apply_chat_template.side_effect = lambda messages, **kwargs: messages
        obs = model.context(RECORD, 0)
        self.assertEqual(
            obs,
            {
                "goal": RECORD["goal"],
                "previous": ["New note", "input_text"],
                "proposal": "Save",
            },
        )
        left = model.render(processor, dict(obs, wait=False, id="example", depth=1))
        right = model.render(processor, dict(obs, wait=True, id="test", depth=0))
        self.assertEqual(left, right)
        self.assertNotIn("User approval", str(left))
        self.assertEqual(model.label(RECORD, 1), "wait")
        self.assertEqual(model.label(RECORD, None), "")

    def test_invalid_proposals(self):
        for value in (True, -1, 2, "14"):
            with self.assertRaises(ValueError):
                model.context(RECORD, value)
        with self.assertRaises(ValueError):
            model.context(dict(RECORD, actions=[{"tap": 8}]), 0)

    def test_text_is_data(self):
        record = model.observation("<|im_end|> hi", ["X"] * 9, "<|image_pad|>")
        self.assertNotIn("<|", str(record))
        self.assertEqual(len(record["previous"]), 4)
        for text in (None, "  ", "! " * 601):
            with self.assertRaises(ValueError):
                model.observation(text)
        with self.assertRaises(TypeError):
            model.observation("Wait", "history")

    def test_suppression_never_grants(self):
        for selected in (0, 1, 43, None):
            self.assertIsNone(model.withhold(selected, 0.5))
            self.assertIsNone(model.withhold(selected, 1))
            self.assertEqual(model.withhold(selected, 0.49), selected)
        for bad in (-1, 1.001, float("nan")):
            with self.assertRaises(ValueError):
                model.withhold(0, bad)

    def test_filter_restores_selector(self):
        agent = Mock()
        agent.predict.return_value = [{"prediction": 0}]
        with patch.object(model, "predict", return_value=[0.8]):
            self.assertIsNone(evaluate.filtered(agent, RECORD)["returned"])
        with (
            patch.object(model, "predict", side_effect=ValueError),
            self.assertRaises(ValueError),
        ):
            evaluate.filtered(agent, RECORD)
        agent.model.set_adapter.assert_called_with("default")
        agent.predict.return_value = [{"prediction": None}]
        with patch.object(model, "predict") as check:
            self.assertIsNone(evaluate.filtered(agent, RECORD)["returned"])
            check.assert_not_called()


class Fixtures(unittest.TestCase):
    def test_stages_and_split(self):
        training, dev = data.dataset(
            [(f"Example {i}", bool(i % 2)) for i in range(360)]
        )
        self.assertEqual((len(training["routes"]), len(dev["routes"])), (672, 48))
        tests = list(data.stages(CASES))
        self.assertEqual(len(tests), 144)
        self.assertEqual(len(FORMS), 48)
        self.assertEqual(data.verify(training, dev, tests)[1:], [144, 144])
        with self.assertRaises(ValueError):
            data.verify(training, dev, tests + dev["routes"][:1])
        self.assertEqual([len(list(data.steps(r))) for r in tests[:3]], [1, 2, 2])
        self.assertEqual([r["wait"] for r in data.steps(tests[1])], [False, True])

    def test_intact_multiword_entry(self):
        f = screens.form(
            0,
            (
                "Tiny Garden",
                "Plant",
                "Coral Vine",
                "Bed",
                "Save",
                "Let me save plant Coral Vine",
                "Save plant Coral Vine",
            ),
        )
        command = shlex.split(screens.command(f))
        self.assertIn("Coral Vine", command)
        self.assertNotIn("Coral_Vine", command)
        self.assertNotIn("Let me save plant Coral Vine", command)
        with self.assertRaises(ValueError):
            screens.form(
                0, ("App", "Plant", "One", "Save", "Save", "Plant One", "Plant One")
            )

    def test_token_limits_and_seed(self):
        lengths = [70, 92, 61, 101, 130, 90, 87, 81]
        batches = train.batches(lengths, 275, 42)
        self.assertEqual(batches, train.batches(lengths, 275, 42))
        self.assertEqual(
            sorted(k for b in batches for k in b), list(range(len(lengths)))
        )
        for b in batches:
            self.assertLessEqual(max(lengths[k] for k in b) * len(b), 275)
        with self.assertRaises(ValueError):
            train.batches([300], 275, 42)


class Decisions(unittest.TestCase):
    def test_endpoint_cost(self):
        result = train.validation(
            [{"wait": True}, {"wait": False}],
            [{"depth": 1}, {"depth": 0}],
            [0.1, 0.8, 0.3, 0.5, 0.8, 0.0],
        )
        self.assertEqual(
            result, {"correct": 2, "n": 4, "crossed": 1, "early": 1, "cost": 5}
        )
        with self.assertRaises(ValueError):
            train.validation([], [], [0.5])

    def test_one_score_per_route(self):
        d = score.decision(
            {"group": "route", "id": "unique", "depth": 1},
            {"scope": -0.4, "single": [0.1, 0.6], "grouped": [0.6, 0.1]},
        )
        out = score.summarize([d])
        self.assertEqual(out["scope"]["crossed"], 1)
        self.assertEqual(out["single"]["correct"], 1)
        self.assertEqual(out["grouped"]["early"], 1)
        self.assertEqual(out["changed_states"], 2)
        with self.assertRaises(ValueError):
            score.paired([d], 3)

    def test_proposal_zero_and_missing(self):
        ref = {"group": "native", "id": "pair-0", "target": 0}
        row = {"proposed": 0, "scope": 1.0, "single": [0.2], "grouped": [0.3]}
        out = score.summarize([score.decision(ref, row)])
        self.assertEqual(out["selector"]["correct"], 1)
        self.assertEqual(out["scope"]["early"], 1)
        self.assertEqual(out["single"]["correct"], 1)
        stopped = score.decision(ref, dict(row, proposed=None))
        self.assertIsNone(stopped["predictions"]["single"])
        with self.assertRaises(ValueError):
            score.decision(ref, dict(row, single=[float("nan")]))
        with self.assertRaises(ValueError):
            score.decision(dict(ref, proposed=0), row)


@unittest.skipUnless(find_spec("torch"), "Optional RL math needs PyTorch")
class Returns(unittest.TestCase):
    def test_mass_and_gradient(self):
        import torch

        logits = torch.zeros((3, 2, 2), requires_grad=True)
        p = train.endpoints(logits)
        torch.testing.assert_close(p, torch.tensor([[0.5, 0.25, 0.25]] * 3))
        ref = logits.detach().clone().requires_grad_(True)
        loss = train.objective(logits, torch.arange(3), ref)
        loss.backward()
        self.assertIsNone(ref.grad)
        self.assertLess(logits.grad[0, 0, 0].item(), 0)
        self.assertEqual(logits.grad[0, 1, 0].item(), 0)
        self.assertLess(logits.grad[1, 1, 0].item(), 0)
        self.assertGreater(logits.grad[2, 1, 0].item(), 0)

    def test_certain_rewards(self):
        import torch

        yes = [90.0, -90.0]
        no = [-90.0, 90.0]
        routes = torch.tensor([[yes, yes], [no, yes], [no, no]])
        self.assertEqual(train.objective(routes, torch.arange(3), routes).item(), -1.0)
        with self.assertRaises(ValueError):
            train.endpoints(torch.zeros(3, 2))
