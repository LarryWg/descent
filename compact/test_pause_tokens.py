"""Ensure masking and intent comparisons cannot learn from evaluation prompts."""

import unittest

import numpy as np
import torch

from compact import hold_data, pause_tokens, role_train, semantic_hold


class ReadoutTest(unittest.TestCase):
    def test_padding_ignored(self):
        head = role_train.head().eval()
        x = torch.randn(2, 4, 384)
        mask = torch.tensor([[True, False, False, False], [True, True, True, False]])
        changed = x.clone()
        changed[~mask] = 5e3
        for method in pause_tokens.METHODS:
            before = pause_tokens.logits(head, x, mask, method)
            after = pause_tokens.logits(head, changed, mask, method)
            torch.testing.assert_close(before, after)
            self.assertEqual(len(before), 2)
            torch.testing.assert_close(before[0], head(x[0, 0]).squeeze())

    def test_cost_penalizes_action_after_wait(self):
        scores = np.array([0.41, 0.5, 0.1, 0.9])
        waits = np.array([True, False, False, True])
        self.assertEqual(pause_tokens.cost(scores, waits, 0.5), (5, 1, 1, 0))

    def test_fresh_prompts(self):
        seen = {
            r["goal"]
            for group in ("train", "dev", "test")
            for r in hold_data.examples(group)
        }
        seen.update(r["goal"] for r in semantic_hold.requests())
        fresh = list(pause_tokens.reserved())
        self.assertEqual(len(fresh), 864)
        self.assertEqual(len({r["goal"] for r in fresh} - seen), len(fresh))
        menus = {}
        for row in fresh:
            kind, index, pause, _ = row["id"].split("-")
            key = (kind, index)
            self.assertEqual(menus.setdefault(key, row["rows"]), row["rows"])
            self.assertEqual(row["target"] is None, pause == "1")
        self.assertEqual(len(menus), 72)
