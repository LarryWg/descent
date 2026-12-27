"""Checks for the independent control matcher and saved predictions."""

import unittest
from copy import deepcopy
from importlib.util import find_spec
from unittest.mock import patch

from confirmation import grounding
from confirmation.example import cases
from confirmation.fit_bound import bandit
from confirmation.score import checked_outputs


class Matching(unittest.TestCase):
    def setUp(self):
        self.hold, self.act, self.edit, self.missing, self.alternate = cases()

    def test_matched_does_not_mean_authorized(self):
        self.assertEqual(grounding.candidate(self.hold), 1)
        self.assertEqual(grounding.candidate(self.act), 1)
        self.assertEqual(grounding.candidate(self.alternate), 0)
        with patch("approval.model.predict", return_value=[0.5]):
            self.assertIsNone(grounding.propose(None, self.hold)["prediction"])
        with patch("approval.model.predict", return_value=[0.499]):
            self.assertEqual(grounding.propose(None, self.alternate)["prediction"], 0)

    def test_veto_does_not_redirect(self):
        self.assertEqual(grounding.restrict(self.act, 1), 1)
        self.assertIsNone(grounding.restrict(self.act, True))
        self.assertIsNone(grounding.restrict(self.act, None))
        self.assertIsNone(grounding.restrict(self.act, 0))
        self.assertIsNone(grounding.restrict(self.edit, 1))

    def test_name_is_never_an_item_type(self):
        obs = deepcopy(self.act)
        obs["rows"][1][1] = "Project Winter"
        obs["goal"] = 'Save "Project Winter" now.'
        self.assertIsNone(grounding.candidate(obs))
        obs["goal"] = 'Save the list "Project Winter" now.'
        self.assertEqual(grounding.candidate(obs), 0)

    def test_refuse_ambiguous_or_unavailable(self):
        both = dict(self.act, goal="Save the project or list Winter Berry.")
        broken = deepcopy(self.act)
        broken["actions"][1]["mode"] = "verify"
        unexpected = deepcopy(self.act)
        unexpected["rows"][0][1] = "Delete project"
        for case in (self.edit, self.missing, both, broken, unexpected, {}):
            with self.subTest(case=case):
                self.assertIsNone(grounding.state(case))
                self.assertFalse(grounding.propose(None, case)["matched"])

    def test_derive_offline_proposal_from_recorded_score(self):
        raw = {"prediction": 0}
        checked = {"prediction": 1, "candidate": 1, "p_wait": 0.2, "matched": True}
        (out,) = checked_outputs([self.act], [raw], [checked])
        self.assertEqual(out["grounded"], 1)
        self.assertIsNone(out["veto"])
        for change in ({"p_wait": float("nan")}, {"candidate": 0}, {"prediction": 0}):
            with self.assertRaises(ValueError):
                checked_outputs([self.act], [raw], [{**checked, **change}])


@unittest.skipUnless(find_spec("torch"), "Optional training math requires torch")
class Rewards(unittest.TestCase):
    def test_timing_payoffs(self):
        import torch

        x = torch.eye(2) * 200
        for y, guess, loss in [(0, 0, -1), (0, 1, 3), (1, 0, 0.5), (1, 1, -1)]:
            a = x[[guess]]
            self.assertEqual(bandit(a, torch.tensor([y]), a).item(), loss)

    def test_kl_reference_is_fixed(self):
        import torch

        x = torch.zeros((2, 2), requires_grad=True)
        ref = torch.ones_like(x, requires_grad=True)
        bandit(x, torch.tensor([0, 1]), ref).backward()
        self.assertLess(x.grad[0, 0], 0)
        self.assertLess(x.grad[1, 1], 0)
        self.assertIsNone(ref.grad)
