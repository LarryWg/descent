"""Small offline checks on synthetic inputs, without a device or downloaded weights."""

import copy
import json
import random
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import navigation_data as nav
from compact import data, model, text, tune
from compact.state import observe


def sample():
    return {
        "goal": 'Search for "Birch"',
        "app": "Trail guide",
        "rows": [
            [7, "Map", "Button", "tap", [0, 0, 100, 100]],
            [14, "Search", "field", "type focused", [0, 200, 100, 300]],
            [31, "List", "pane", "forward/backward", [0, 400, 100, 600]],
            [123, "Index", "Button", "tap", [0, 700, 100, 800]],
        ],
        "history": ["Discover", "Map"],
    }


def network():
    return model.Controller(width=24, layers=1, dropout=0, relational=True)


class StateTest(unittest.TestCase):
    def test_no_teacher_or_image_features(self):
        record = sample()
        reference = observe(record)
        modified = observe(
            {
                **record,
                "id": "a",
                "step": 8,
                "instruction": "tap Index",
                "image": "unused",
                "target": 123,
                "pixels": b"irrelevant",
                "_targets": [7],
                "path": ["secret"],
            }
        )
        self.assertEqual(reference.labels, modified.labels)
        self.assertEqual(reference.ids, [None, 7, 123])
        self.assertTrue((reference.features == modified.features).all())

    def test_mixed_index_zero_is_an_action(self):
        row = sample()
        row["actions"] = nav.available(row["rows"], row["goal"])
        obs = observe(row)
        self.assertEqual(obs.ids, [None, *range(len(row["actions"]))])
        self.assertEqual(obs.labels[obs.ids.index(0)], "Map")
        self.assertIn("Birch", obs.labels)
        self.assertIn("Wait", obs.labels)
        self.assertIn("Back", obs.labels)
        self.assertIn("Search", obs.labels)

    def test_disabled_overrides_tap_without_renumbering(self):
        record = sample()
        record["rows"][0][3] = "tap disabled"
        self.assertEqual(observe(record).ids, [None, 123])
        actions = [{**nav.DO, "tap": 7}, {**nav.DO, "tap": 123}, nav.WAIT]
        self.assertEqual(observe(dict(record, actions=actions)).ids, [None, 1, 2])
        self.assertEqual(observe(dict(record, actions=actions[:1])).ids, [None])

    def test_invalid_controls_and_unsupported_choices(self):
        row = sample()
        for extra in (
            [*row["rows"][0]],
            [True, "X", "Button", "tap"],
            [0, "X", "Button", "tap"],
        ):
            with self.assertRaises(ValueError):
                observe(dict(row, rows=row["rows"] + [extra]))
        for action in (
            {**nav.DO, "tap": 14},
            {**nav.DO, "tap": 999},
            {**nav.DO, "tap": True},
            {**nav.DO, "ref": 14, "type": "Beach"},
            {**nav.DO, "ref": 31, "scroll": "left"},
            {**nav.DO, "ref": 7, "type": "Birch"},
            {**nav.DO, "tap": 7, "key": "back"},
        ):
            with self.assertRaises(ValueError):
                observe(dict(row, actions=[action]))

    def test_tap_permutation_id_remap_and_padding(self):
        a = sample()
        b = dict(
            a, rows=[[uid, *r[1:]] for uid, r in enumerate(reversed(a["rows"]), 20)]
        )
        states = [observe(item) for item in [a, b, dict(a, rows=[])]]
        names = sorted({word for state in states for word in state.labels})
        lookup = {w: i for i, w in enumerate(names)}
        vectors = F.normalize(torch.randn(len(names), 384), dim=1)
        net = network().eval()
        logits = net(*model.batch(states, lookup, vectors, "cpu"))
        torch.testing.assert_close(logits[0, :3], logits[1, [0, 2, 1]])
        self.assertEqual(float(logits[2].softmax(0)[0].detach()), 1)
        self.assertTrue((logits[:2, 3:] == -1e4).all())

    def test_keypad_routing_ignores_numbered_lists_and_calendar_grids(self):
        from compact.state import KEYPAD_PRESENT

        def board(labels):
            rows = [[i + 1, str(n), "Button", "tap"] for i, n in enumerate(labels)]
            return bool(observe(dict(sample(), rows=rows)).features[0, KEYPAD_PRESENT])

        self.assertFalse(board(range(1, 32)))
        self.assertFalse(board(range(32)))
        self.assertFalse(board(range(1, 10)))
        self.assertTrue(board(reversed(range(10))))

    def test_form_features_require_a_completed_edit_and_ignore_search(self):
        from compact.state import FORM_PRESENT

        form = {
            "goal": "Save the item named Ruby Wing",
            "app": "Guide",
            "rows": [
                [2, "Ruby Wing", "field", "tap focused"],
                [5, "Back", "Button", "tap"],
                [9, "Add", "Button", "tap"],
            ],
            "history": [{"action_type": "input_text"}],
        }
        features = observe(form).features[0, FORM_PRESENT:]
        self.assertTrue(features[0] and features[1])
        self.assertFalse(observe(dict(form, history=[])).features[0, FORM_PRESENT])
        self.assertFalse(
            observe(dict(form, goal="Add a different item")).features[
                0, FORM_PRESENT + 1
            ]
        )
        form["rows"][0][3] += " type"
        self.assertFalse(observe(form).features[0, FORM_PRESENT])

    def test_recent_history(self):
        record = dict(
            sample(),
            history=[
                "old",
                "1",
                "2",
                "3",
                {"action_type": "scroll", "direction": "down"},
                {"action_type": "click", "label": "Guide"},
            ],
        )
        self.assertEqual(
            list(text.recent(record)), ["1", "2", "3", "scroll down", "Guide"]
        )


class OrderTest(unittest.TestCase):
    def test_sparse_view_cannot_use_targets_for_layout(self):
        a = dict(sample(), id="first", target=123)
        b = dict(a, target=None)
        (one,) = data.controls_only({"lab": [a], "arrival": []})
        (two,) = data.controls_only({"lab": [b], "arrival": []})
        self.assertEqual(one["rows"], two["rows"])
        self.assertEqual([r[0] for r in one["rows"]], [7, 123])
        self.assertEqual(one["history"], a["history"])
        self.assertEqual(len(a["rows"]), 4)
        self.assertTrue((observe(one).features == observe(two).features).all())

    def test_swap_and_return_only_change_goal_or_history(self):
        from compact.order import contrasts

        names = ["Ash", "Elm", "Lime", "Oak"]
        for direction, visible in (("forward", names[:2]), ("backward", names[2:])):
            rows = [
                [i, value, "Button", "tap", None] for i, value in enumerate(visible, 1)
            ]
            rows.append([10, "Garden", "pane", direction, None])
            record = dict(
                sample(),
                id="tree",
                rows=rows,
                history=["Plants"],
                actions=nav.available(rows, ""),
            )
            pairs = list(
                contrasts(record, names, "View the trees. ", "", random.Random(192))
            )
            self.assertEqual(len(pairs), 9)
            for n in range(0, 9, 3):
                direct, later, after = pairs[n : n + 3]
                selected = record["actions"][direct["target"]]["tap"]
                label = rows[selected - 1][1]
                self.assertIn(label, direct["goal"])
                self.assertEqual(direct["goal"], after["goal"])
                self.assertNotEqual(later["goal"], direct["goal"])
                self.assertEqual(later["history"], direct["history"])
                self.assertEqual(after["history"], ["Plants", label, "Back"])
                self.assertEqual(
                    record["actions"][later["target"]]["scroll"], direction
                )
                self.assertEqual(later["target"], after["target"])
                for row in (direct, later, after):
                    self.assertEqual(row["rows"], record["rows"])
                    self.assertIn(row["target"], observe(row).ids)


class CorrectionTest(unittest.TestCase):
    def write(self, folder, split):
        row = sample()
        (folder / "settings.json").write_text(json.dumps({"split": split}))
        labels = [
            dict(row, id="rollout-menus-13-0", target=123),
            dict(row, id="rollout-menus-13-1", rows=row["rows"][1:], target=None),
        ]
        (folder / "corrections.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in labels)
        )
        episode = {"suite": "menus", "seed": 13, "trace": [{}, {}]}
        (folder / "episodes.jsonl").write_text(json.dumps(episode) + "\n")
        return {
            "lab": [dict(row, id="lab-train-13-0", target=7)],
            "navigation": list(range(2000)),
        }

    def test_only_training_episodes(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            groups = self.write(folder, "dev")
            with self.assertRaisesRegex(ValueError, "training episodes"):
                data.adaptation(groups, folder, False)

    def test_same_anchor_and_excluded_screen(self):
        row = sample()
        held = data.layout(dict(row, rows=row["rows"][1:]))
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(data, "excluded_layouts", return_value={held}),
        ):
            folder = Path(folder)
            groups = self.write(folder, "train")
            a = data.adaptation(groups, folder, False)
            b = data.adaptation(groups, folder, True)
            self.assertEqual(a["navigation"], b["navigation"])
            self.assertEqual(a["lab"], b["lab"])
            self.assertEqual([r["target"] for r in a["dagger"]], [123] * 4)
            self.assertEqual([r["target"] for r in b["replay"]], [7] * 4)
            (folder / "corrections.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                data.adaptation(groups, folder, False)


class TrainingLabTest(unittest.TestCase):
    def test_retry_only_before_the_first_decision(self):
        from compact import live

        task = SimpleNamespace(seed=17, goal="Open Park", family="guide")
        view = SimpleNamespace(rows=[[8, "Park", "Button", "tap"]])
        timeout = subprocess.TimeoutExpired(["adb"], 15)
        policy = SimpleNamespace(predict=lambda obs: {"prediction": 8})
        with (
            patch.object(live.lab, "reset", side_effect=[timeout, view]) as reset,
            patch.object(live.lab, "tap", side_effect=timeout) as tap,
            patch.dict(live.lab.CATALOG, {"guide": {"name": "Guide"}}),
            self.assertRaises(subprocess.TimeoutExpired),
        ):
            live.trial(policy, task, "menus")
        self.assertEqual(reset.call_count, 2)
        tap.assert_called_once()

    def test_wrong_turn_must_be_undone(self):
        from compact.live import menu_reference

        task = SimpleNamespace(path=("Parks", "West"))
        view = SimpleNamespace(
            path=("East",),
            rows=[[7, "Back", "Button", "tap", [1, 1, 10, 10]]],
            points={7: None},
        )
        self.assertEqual(menu_reference(task, view), 7)
        view.path = task.path
        view.terminal = False
        with self.assertRaises(ValueError):
            menu_reference(task, view)
        view.terminal = True
        self.assertIsNone(menu_reference(task, view))

    def test_search_expert_handles_wrong_field(self):
        import search_lab
        from compact.live import search_reference

        task = search_lab.tasks("train")[0]
        page = search_lab.View(0, "search", "Spurious", "", "", "", "", "", [], {})
        self.assertEqual(
            search_reference(task, page), search_lab.actions(task, page).index(nav.BACK)
        )

    def test_combined_heads_share_inputs(self):
        cfg = {"width": 24, "layers": 1, "dropout": 0, "relational": True}
        net = model.build({"members": [cfg, {**cfg, "context": True}]}).eval()
        state = observe(sample())
        names = list(dict.fromkeys(state.labels))
        tokens = {w: i for i, w in enumerate(names)}
        vectors = F.normalize(torch.randn(len(names), 384), dim=1)
        args = model.batch([state], tokens, vectors, "cpu")
        torch.testing.assert_close(
            net(*args), sum(head(*args) for head in net.heads) / 2
        )

    def test_form_and_keypad_heads_never_change_other_menus(self):
        cfg = {"width": 24, "layers": 1, "dropout": 0, "relational": True}
        net = model.build(
            {
                "members": [cfg, {**cfg, "keypad": True}, {**cfg, "forms": True}],
                "keypad": True,
                "forms": True,
            }
        ).eval()
        cases = [
            sample(),
            dict(sample(), rows=[[n + 1, str(n), "Button", "tap"] for n in range(10)]),
            dict(
                sample(),
                history=[{"action_type": "input_text"}],
                rows=[
                    [1, "Birch", "field", "focused"],
                    [2, "Add", "Button", "tap"],
                    [3, "Close", "Button", "tap"],
                ],
            ),
        ]
        states = [observe(r) for r in cases]
        names = sorted({s for state in states for s in state.labels})
        args = model.batch(
            states,
            {v: i for i, v in enumerate(names)},
            F.normalize(torch.randn(len(names), 384), dim=1),
            "cpu",
        )
        actual = net(*args)
        for i, head in enumerate(net.heads):
            torch.testing.assert_close(actual[i], head(*args)[i])

    def test_user_pause_never_increases_action_probability(self):
        cfg = {"width": 24, "layers": 1, "dropout": 0, "relational": True}
        net = model.build({"members": [cfg, cfg], "pause": True}).eval()
        obs = observe(sample())
        names = sorted(set(obs.labels))
        args = model.batch(
            [obs],
            {v: i for i, v in enumerate(names)},
            F.normalize(torch.randn(len(names), 384), dim=1),
            "cpu",
        )
        base = torch.stack([head(*args) for head in net.heads]).mean(0)
        changed = net(*args)
        torch.testing.assert_close(base[:, 1:], changed[:, 1:])
        self.assertTrue((changed.softmax(-1)[:, 1:] <= base.softmax(-1)[:, 1:]).all())
        self.assertGreater(float(changed[0, 0].detach()), float(base[0, 0].detach()))

    def test_pause_pairs_do_not_change_the_controls(self):
        r = sample()
        r.update(
            id="train",
            actions=nav.available(r["rows"], "Show the map"),
            goal="Show the map",
            target=0,
        )
        active, paused = data.ask_first({"navigation": [r]})["paused"]
        self.assertEqual(active["rows"], paused["rows"])
        self.assertEqual(active["history"], paused["history"])
        self.assertIsNotNone(active["target"])
        self.assertIsNone(paused["target"])
        self.assertNotEqual(active["goal"], paused["goal"])


class RewardTest(unittest.TestCase):
    def test_receipts_are_local_to_each_task(self):
        from compact.reward import advantages

        episodes = [
            {
                "suite": "menus",
                "seed": i,
                "draw": draw,
                "stopped": bool(draw),
                "reached": i == 1,
                "verified": i == 1 and bool(draw),
            }
            for i in (1, 2)
            for draw in (0, 1)
        ]
        a = advantages(episodes, 2)
        self.assertEqual(a[("menus", 1, 1)], 0.5)
        self.assertEqual(a[("menus", 1, 0)], -0.5)
        self.assertEqual(a[("menus", 2, 1)], 0.0)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            advantages(episodes[:-1], 2)
        episodes[-1]["verified"] = True
        with self.assertRaisesRegex(ValueError, "receipt"):
            advantages(episodes, 2)

    def test_clipping_respects_sign(self):
        from compact.reward import clipped

        p = torch.tensor([0.5, 0.5, 0.9, 0.1], requires_grad=True)
        loss = clipped(p, torch.full_like(p, 0.5), torch.tensor([1.0, -1.0, 1.0, -1.0]))
        loss.backward()
        torch.testing.assert_close(p.grad, torch.tensor([-0.5, 0.5, 0.0, 0.0]))


class ConditionTest(unittest.TestCase):
    def test_other_labels_do_not_change_the_query_or_the_same_candidate(self):
        from transformers import BertConfig, BertModel

        from compact import condition

        cfg = BertConfig(
            vocab_size=40,
            hidden_size=24,
            num_hidden_layers=1,
            num_attention_heads=3,
            intermediate_size=48,
        )
        encoder = SimpleNamespace(net=BertModel(cfg).eval(), device="cpu")
        a = sample()
        b = copy.deepcopy(a)
        b["rows"][0][1] = "Guide"
        states = [observe(row) for row in (a, b)]
        tokens = {
            s: [1, i + 3, 2]
            for i, s in enumerate(sorted({s for obs in states for s in obs.labels}))
        }
        vectors, _, counts, _ = condition.inputs(encoder, tokens, states)
        torch.testing.assert_close(vectors[0, counts[0]], vectors[1, counts[1]])
        torch.testing.assert_close(vectors[0, 2], vectors[1, 2])
        self.assertFalse(torch.allclose(vectors[0, 1], vectors[1, 1]))


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(20, 384)

    def forward(self, ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.emb(ids))


class GradientTest(unittest.TestCase):
    def test_chunked_gradient_matches_full_update(self):
        torch.manual_seed(7)
        encoder = SimpleNamespace(net=TinyEncoder().eval(), device="cpu")
        other = copy.deepcopy(encoder)
        net = network()
        reference = copy.deepcopy(net)
        a = sample()
        b = dict(a, actions=nav.available(a["rows"], a["goal"]))
        states = [observe(a), observe(b)]
        labels = sorted({s for obs in states for s in obs.labels})
        tokens = {
            word: [i + 1] * size
            for i, (word, size) in enumerate(zip(labels, [2, 9, 26, 60] * 5))
        }
        targets = [0, 1]
        actual = tune.backward(net, encoder, tokens, states, targets)
        padded = torch.tensor([tokens[s] + [0] * (96 - len(tokens[s])) for s in labels])
        vectors = tune.encode(other, padded, len(labels))
        args = model.batch(states, {s: i for i, s in enumerate(labels)}, vectors, "cpu")
        expected = F.cross_entropy(reference(*args), torch.tensor(targets))
        expected.backward()
        torch.testing.assert_close(actual, expected.detach())
        for left, right in [(encoder.net, other.net), (net, reference)]:
            for p, q in zip(left.parameters(), right.parameters(), strict=True):
                torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
