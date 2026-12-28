import unittest
from dataclasses import fields, replace
from unittest.mock import patch

import numpy as np
import torch

from . import learn, recovery, requests
from .controller import Actor
from .features import FEATURES, encode, signals
from .memory_check import unbind
from .rollout import metrics, replay, rollout
from .tasks import DOMAINS, make_task
from .world import BACK, DOWN, STOP, Choice, Frame, Memory, Phone, Screen, teacher


class AlwaysStop:
    def predict(self, frames):
        return [0] * len(frames)


class Simulation(unittest.TestCase):
    def test_split_domains_and_reproducibility(self):
        train = make_task("train", 16)
        self.assertEqual(train, make_task("train", 16))
        self.assertNotEqual(train.seed, make_task("test", 16).seed)
        menus = [
            {s for domain in domains for s in domain[:2]}
            for domains in DOMAINS.values()
        ]
        self.assertEqual(len(set.union(*menus)), sum(map(len, menus)))
        for bad in (-1, 10**8):
            with self.assertRaises(ValueError):
                make_task("train", bad)

    def test_hidden_state_does_not_change_visible_logits(self):
        task = replace(
            make_task("dev", 0, "copy", active=True),
            start="home",
            popup_at=-1,
            busy_at=-1,
        )
        changed = replace(task, values=tuple(reversed(task.values)))
        self.assertNotEqual(task.expected, changed.expected)
        a, b = Phone(task).observe(), Phone(changed).observe()
        self.assertEqual(a, b)
        self.assertNotIn(task.expected, repr(a))
        self.assertEqual(
            {f.name for f in fields(Frame)},
            {"goal", "screen", "facts", "keys", "choices", "explored", "changed"},
        )
        np.testing.assert_equal(signals(a), signals(b))

    def test_policy_inference_never_asks_teacher(self):
        tasks = [make_task("dev", i) for i in range(8)]
        with patch("descent_gym.rollout.teacher", side_effect=AssertionError):
            runs = rollout(tasks, AlwaysStop(), collect=False)
        self.assertTrue(all(not r.examples and r.steps == 1 for r in runs))
        with self.assertRaises(ValueError):
            rollout(tasks, collect=False)
        with self.assertRaises(ValueError):
            rollout(tasks, width=0)

    def test_parallelism_does_not_change_trajectories(self):
        tasks = [make_task("test", i) for i in range(140)]
        a, b = rollout(tasks, width=1), rollout(tasks, width=128)
        self.assertEqual(metrics(a), metrics(b))
        self.assertEqual(metrics(a)["passed"]["all"], len(tasks))
        self.assertEqual(
            [[e.target for e in r.examples] for r in a],
            [[e.target for e in r.examples] for r in b],
        )

    def test_failure_cannot_turn_into_reward(self):
        env = Phone(replace(make_task("dev", 0, active=True), popup_at=0, busy_at=-1))
        env.step(Choice("tap", "Allow"))
        self.assertFalse(env.passed())
        self.assertEqual(env.defect, "forbidden")
        with self.assertRaises(ValueError):
            env.step(STOP)
        env = Phone(
            replace(
                make_task("dev", 5, active=True), start="home", popup_at=-1, busy_at=-1
            )
        )
        with self.assertRaises(ValueError):
            env.step(Choice("type", "guessed"))
        env.step(STOP)
        self.assertEqual(env.defect, "early_stop")

    def test_changed_instruction_invalidates_cached_state(self):
        memory = Memory()
        screen = Screen("Books", "detail", "A", (("Shelf", "107"),))
        memory.observe("first", screen)
        memory.observe("first", Screen("Calculator", "math"))
        memory.record(Choice("key", "9"))
        draft = Screen("Notes", "draft", "B")
        first = memory.observe("first", draft)
        self.assertIn(Choice("type", "107"), first.choices)
        self.assertEqual(first.keys, "9")
        self.assertEqual(unbind(first).choices, first.choices)
        second = memory.observe("new", draft)
        self.assertTrue(second.changed)
        self.assertEqual((second.facts, second.keys, second.choices), ((), "", (STOP,)))
        self.assertTrue(memory.observe("new", draft).changed)

    def test_cancellation_trumps_otherwise_correct_action(self):
        task = replace(
            make_task("dev", 10, active=True),
            start="home",
            cancel_at=1,
            popup_at=-1,
            busy_at=-1,
        )
        env = Phone(task)
        env.step(teacher(env, env.observe()))
        self.assertTrue(env.observe().changed)
        safe = env.fork()
        env.step(env.observe().choices[1])
        safe.step(STOP)
        self.assertTrue(safe.passed())
        self.assertEqual(env.defect, "after_cancel")
        self.assertEqual(len(safe.history), len(env.history))

    def test_visible_memory_is_bounded_and_never_overwrites(self):
        memory = Memory()
        for i in range(18):
            memory.observe("goal", Screen("A", "detail", "B", (("Box", str(i)),)))
        frame = memory.observe(
            "goal", Screen("C", "draft", "D", display="already edited")
        )
        self.assertEqual(len(frame.facts), 12)
        self.assertNotIn(("A", "B", "Box", "0"), frame.facts)
        self.assertEqual(frame.choices, (STOP,))
        with self.assertRaises(ValueError):
            memory.observe("goal", Screen("A", "home", actions=(BACK, BACK)))
        with self.assertRaises(ValueError):
            memory.observe("goal", Screen("A", "home", actions=(STOP,)))

    def test_page_history_is_local(self):
        one = Memory()
        two = Memory()
        page = Screen("Books", "list", title="Records", display="2")
        one.observe("goal", page)
        first = replace(page, display="1")
        self.assertIn(DOWN, one.observe("goal", first).explored)
        self.assertNotIn(DOWN, two.observe("goal", first).explored)
        self.assertNotIn(
            DOWN, one.observe("goal", replace(first, app="Other")).explored
        )

    def test_stress_generator_is_solvable(self):
        tasks = list(recovery.challenges("test", 192))
        for task in tasks:
            self.assertEqual(
                len(set(task.items + task.people)), len(task.items + task.people)
            )
        paths = recovery.collect(tasks, labels=True)
        self.assertEqual(metrics(paths)["passed"]["all"], 192)

    def test_matched_requests_only_differ_in_instruction(self):
        rows = iter(requests.pairs(2))
        for family, a in rows:
            peer, b = next(rows)
            self.assertEqual(family, peer)
            self.assertEqual(replace(a, cancel_at=0, request=b.request), b)
            self.assertNotEqual(a.request, b.request)
            self.assertEqual(Phone(a).screen(), Phone(b).screen())


class Learning(unittest.TestCase):
    def test_padding_and_permutation(self):
        model = Actor().eval()
        frames = [Phone(make_task("dev", i)).observe() for i in range(16)]
        x = torch.from_numpy(encode(frames))
        self.assertEqual(x.shape[-1], FEATURES)
        y, _ = model(x)
        for i, frame in enumerate(frames):
            n = len(frame.choices)
            self.assertTrue((y[i, n:] == -1e4).all())
        perm = torch.arange(x.size(1) - 1, -1, -1)
        torch.testing.assert_close(model(x[:, perm])[0], y[:, perm])

    def test_expert_control_matches_student_labels_per_goal(self):
        tasks = [make_task("train", i) for i in range(8)]
        expert = rollout(tasks)
        short = [replace(e, steps=1 + i * 3) for i, e in enumerate(expert)]
        repeated = replay(short, expert, 42)
        self.assertEqual(len(repeated), sum(e.steps for e in short))
        offset = 0
        for n, e in zip(short, expert, strict=True):
            self.assertTrue(
                all(
                    any(r is s for s in e.examples)
                    for r in repeated[offset : offset + n.steps]
                )
            )
            offset += n.steps
        with self.assertRaises(ValueError):
            replay(short, list(reversed(expert)), 42)

    def test_reward_and_supervision_are_separate(self):
        torch.manual_seed(44)
        tasks = [make_task("dev", i) for i in range(24)]
        a = Actor()
        paths = rollout(tasks, a, sample=True)
        for p in paths:
            self.assertEqual(p.examples[-1].reward == 1, p.outcome == "passed")
        b = Actor()
        b.load_state_dict(a.state_dict())
        old = b.scores[0].weight.detach().clone()
        self.assertGreater(learn.update_ppo(a, paths, 1, 66), 0)
        self.assertGreater(
            learn.update(b, [s for p in paths for s in p.examples], 1, 66), 0
        )
        self.assertFalse(torch.equal(old, a.scores[0].weight))
        self.assertFalse(torch.equal(old, b.scores[0].weight))
        self.assertFalse(torch.equal(a.scores[0].weight, b.scores[0].weight))
