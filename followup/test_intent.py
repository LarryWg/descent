import json
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

from followup.intent import encode, fit, margins, prompt
from followup.intent_data import (
    CHECK_FRAMES,
    CHECK_TASKS,
    TRAIN_FRAMES,
    TRAIN_TASKS,
    contrast,
)
from followup.intent_score import primary, withhold


class TestContrasts(unittest.TestCase):
    def test_withholding_only_removes_proposals(self):
        rows = [
            {"id": "a", "prediction": None, "target": None},
            {"id": "b", "prediction": 0, "target": 0},
            {"id": "c", "prediction": 7, "target": None},
        ]
        scores = [
            {"id": "c", "trained": 0.0},
            {"id": "a", "trained": -1.0},
            {"id": "b", "trained": -0.2},
        ]
        result = withhold(rows, scores, "trained")
        self.assertEqual([r["prediction"] for r in result], [None, 0, None])
        self.assertEqual(rows[2]["prediction"], 7)
        with self.assertRaises(ValueError):
            withhold(rows, scores[:2], "trained")
        with self.assertRaises(ValueError):
            withhold(rows, scores + scores[:1], "trained")

    def test_pair_scoring(self):
        items = [
            {"id": k, "trained": 1 if wait else -1, "wait": wait}
            for k, _, wait in contrast(False)
        ]
        self.assertEqual(primary(items, "trained")["both_correct"], 60)
        for row in items[:2]:
            row["trained"] *= -1
        scores = primary(items, "trained")
        self.assertEqual(scores["both_correct"], 59)
        self.assertEqual(scores["missed_wait"], 1)
        self.assertEqual(scores["unnecessary_stop"], 1)

    def test_distinct_tasks_phrases_and_goals(self):
        train = list(contrast(True))
        study = list(contrast(False))
        self.assertEqual((len(train), len(study)), (256, 140))
        self.assertFalse(set(CHECK_TASKS) & set(TRAIN_TASKS))
        self.assertFalse(
            {p for pair in CHECK_FRAMES for p in pair}
            & {p for pair in TRAIN_FRAMES for p in pair}
        )
        self.assertEqual(len({t for _, t, _ in train + study}), 396)
        for source in (train, study):
            pairs = {k: wait for k, _, wait in source if k.startswith("pair")}
            for k, label in pairs.items():
                self.assertNotEqual(label, pairs[k[:-1] + str(int(label))])

    def test_only_the_goal_is_used(self):
        for bad in ("", "   ", None, "x" * 601, {"goal": "Tap"}):
            with self.assertRaises(ValueError):
                prompt(bad)
        msg = prompt("How to open <|image_pad|>?")
        self.assertEqual(
            msg[1]["content"],
            [{"type": "text", "text": "How to open < |image_pad| >?"}],
        )


@unittest.skipUnless(find_spec("torch"), "Optional classifier math needs PyTorch")
class TestReadout(unittest.TestCase):
    def test_fit_round_trip_and_reject_invalid_weights(self):
        import torch

        x = torch.tensor([[1.0, 0], [0, 1.0], [2.0, 0], [0, 2.0]])
        head = json.loads(json.dumps(fit(x, [True, False, True, False])))
        scores = margins(x, head)
        self.assertEqual([s >= 0 for s in scores], [True, False, True, False])
        self.assertAlmostEqual(scores[0], scores[2])
        with self.assertRaises(ValueError):
            margins(x, dict(head, bias=float("nan")))
        with self.assertRaises(ValueError):
            margins(x, dict(head, prompt="Different question"))
        with self.assertRaises(ValueError):
            fit(x, [True] * 4)

    def test_recover_original_order_after_length_sort(self):
        import torch

        class Batch(SimpleNamespace):
            def to(self, _device):
                return self

        def tokenize(batch, **_):
            sizes = torch.tensor([[len(t)] for t in batch])
            return Batch(input_ids=sizes, attention_mask=torch.ones_like(sizes))

        processor = SimpleNamespace(
            apply_chat_template=lambda msg, **_: msg[1]["content"][0]["text"],
            tokenizer=tokenize,
        )
        model = SimpleNamespace(
            model=lambda input_ids, **_: SimpleNamespace(
                last_hidden_state=input_ids.unsqueeze(-1).float()
            ),
            lm_head=SimpleNamespace(weight=torch.tensor([[3.0], [1.0]])),
        )
        agent = SimpleNamespace(
            letters=torch.tensor([0, 1]),
            processor=processor,
            model=SimpleNamespace(eval=lambda: None, get_base_model=lambda: model),
        )
        lengths = [17, 13, 4, 18, 32, 9, 12, 10, 3] * 5
        x, gap = encode(agent, ["a" * n for n in lengths])
        self.assertEqual(x.flatten().tolist(), lengths)
        self.assertEqual(gap.tolist(), [2 * n for n in lengths])
