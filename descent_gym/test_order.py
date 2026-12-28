import unittest

import torch
from torch.nn import functional as F

from . import order_check, order_transfer, reversals
from .linear import Words, indices, phrases, vocabulary
from .ordering import objective, priority
from .paired import PairPhone


class LanguageTests(unittest.TestCase):
    def test_vocabulary_counts_documents_and_ignores_unknown_words(self):
        rows = [("Turn to 12", 0)] * 4 + [("skip skip skip skip", 1)]
        words = vocabulary(rows, 1)
        self.assertNotIn("skip", words)
        self.assertEqual(len(words), 3)
        self.assertEqual(indices("TURN to 47", words, 1), [0, 1, 2, 3])
        self.assertEqual(indices("skip", words, 1), [0])
        self.assertEqual(phrases("I’ll do it", 2), phrases("I'll do it", 2))

    def test_filter_fails_closed_with_no_features(self):
        model = Words.__new__(Words)
        model.vocab = {"act": 1}
        model.width = 1
        model.weights = [-4, 1]
        self.assertLess(model.hold_score("Act now"), 0.5)
        for invalid in (None, "", "act " * 260, "unseen"):
            self.assertEqual(model.hold_score(invalid), 1)

    def test_only_qualified_pairs_contribute_to_ranking(self):
        y = torch.tensor([0.0, 1.0, 1.0, 0.0])
        logits = torch.tensor([-1.0, 1.0, 2.0, -2.0])
        mask = torch.tensor([True, False])
        base = F.binary_cross_entropy_with_logits(logits, y)
        torch.testing.assert_close(objective(logits, y, mask, False), base)
        torch.testing.assert_close(
            objective(logits, y, mask, True),
            base + 0.5 * torch.log(torch.tensor(2.0)),
        )
        self.assertGreater(
            objective(-logits, y, mask, True), objective(logits, y, mask, True)
        )
        torch.testing.assert_close(objective(logits, y, mask & False, True), base)

    def test_development_ties_prefer_earlier_epochs(self):
        first = {"score": [32, 3], "method": "reversed", "epoch": 1}
        later = {**first, "method": "ordinary", "epoch": 2}
        self.assertLess(priority(first), priority(later))
        self.assertLess(priority({**later, "score": [32, 2]}), priority(first))


class OrderFixtures(unittest.TestCase):
    def test_reversal_pairs_share_words_but_change_order(self):
        for split, n in (("train", 4096), ("dev", 384)):
            rows = list(reversals.examples(split))
            self.assertEqual(len(rows), n * 2)
            for (a, y), (b, z) in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual((y, z), (0, 1))
                self.assertEqual(phrases(a, 1), phrases(b, 1))
                self.assertNotEqual(a.casefold(), b.casefold())

    def test_new_order_constructions_and_states(self):
        before = {t.seed for _, _, t, _ in order_check.cases()}
        self.assertEqual(len(before), 384)
        seen = set()
        for _, a, b in order_transfer.cases():
            self.assertNotIn(a.seed, before | seen)
            seen.add(a.seed)
            self.assertEqual(a.seed, b.seed)
            self.assertEqual(order_check.words(a.request), order_check.words(b.request))
            self.assertNotEqual(a.request, b.request)
            first, second = PairPhone(a), PairPhone(b)
            self.assertEqual(first.screen(), second.screen())
            self.assertFalse(first.cancelled)
            self.assertTrue(second.cancelled)
            self.assertEqual(second.observe().goal, b.request)
        self.assertEqual(len(seen), 256)
