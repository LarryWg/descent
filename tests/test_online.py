import unittest
from types import SimpleNamespace

import training_app
from online import rollout


class OnlineTests(unittest.TestCase):
    def test_demonstrations_require_verified_results_and_unique_controls(self):
        from calculator_data import demonstrate

        task = SimpleNamespace(seed=5, goal="Calculate one plus one")
        view = SimpleNamespace(
            rows=[
                [1, "1", "Button", "tap"],
                [2, "+", "Button", "tap"],
                [3, "=", "Button", "tap"],
            ]
        )
        env = SimpleNamespace(
            NAME="Calculator",
            reference_labels=lambda _: ["1", "+", "1", "="],
            reset=lambda *_: view,
            tap=lambda *_: view,
            success=lambda *_: True,
            capture_image=lambda *_: b"jpeg",
        )
        records = [r for r, _ in demonstrate(env, "test", task)]
        self.assertEqual([r["target"] for r in records], [1, 2, 1, 3, None])
        self.assertEqual(records[-1]["history"], ["1", "+", "1", "="])
        self.assertEqual(records[0]["history"], [])
        self.assertNotIn("result", records[0])
        view.rows.extend([[4, "6", "Button", "tap"], [5, "C", "Button", "tap"]])
        edited = [r for r, _ in demonstrate(env, "test", task, correction=True)]
        self.assertEqual([r["target"] for r in edited], [1, 5, 2, 1, 3, None])
        self.assertEqual(edited[1]["history"], ["1", "6"])
        self.assertEqual(edited[2]["history"], ["1", "6", "C"])
        env.success = lambda *_: False
        with self.assertRaisesRegex(RuntimeError, "result"):
            demonstrate(env, "test", task)
        view.rows.append([6, "1", "Button", "tap"])
        with self.assertRaisesRegex(RuntimeError, "one available"):
            demonstrate(env, "test", task)

    def test_calculator_requires_a_verified_expression_and_policy_stop(self):
        task = SimpleNamespace(seed=7, family="sum", goal="Calculate 3 + 1")
        keypad = SimpleNamespace(rows=[[7, "=", "Button", "tap"]])
        receipt = SimpleNamespace(rows=[[8, "4", "TextView", ""]])
        observed = []

        def choose(obs, *_):
            self.assertEqual(set(obs), {"app", "goal", "rows", "history", "pixels"})
            self.assertEqual(obs["app"], "Calculator")
            self.assertEqual(obs["pixels"], b"jpeg")
            return (None if obs["history"] else 7), 0.9, 0.1

        def verify(serial, current, screen):
            observed.append(screen)
            return screen is receipt

        env = SimpleNamespace(
            NAME="Calculator",
            reset=lambda *_: keypad,
            tap=lambda *_: receipt,
            capture_image=lambda *_: b"jpeg",
            success=verify,
        )
        session = SimpleNamespace(choose=SimpleNamespace(remote=choose))
        args = env, "test", task, session, 0, 0
        short, _ = rollout(*args, 1, vision=True, calculator=True)
        full, report = rollout(*args, 2, vision=True, calculator=True)
        self.assertEqual(observed, [receipt, receipt])
        self.assertEqual(short["reward"], 0)
        self.assertEqual(full["reward"], 1)
        self.assertEqual(report["actions"], ["="])
        self.assertEqual([r["image_bytes"] for r in report["trace"]], [4, 4])
        env.success = lambda *_: False
        wrong, _ = rollout(*args, 2, vision=True, calculator=True)
        self.assertEqual(wrong["reward"], 0)

    def test_mixed_actions_hide_oracle_and_require_a_stop(self):
        task = training_app.task(1)
        state = object()
        calls = []

        def observation(serial, task, screen, history, vision=False):
            self.assertIs(screen, state)
            return {
                "app": "Shelf",
                "goal": task.goal,
                "history": history,
                "rows": [[3, "Search", "Button", "tap"]],
                "actions": [{"tap": 3}, {"key": "back"}, {"wait": True}],
                "target": 0,
                "instruction": "must stay local",
            }

        def execute(serial, task, screen, choice):
            calls.append(choice)
            return state, "Search"

        def choose(obs, *args):
            self.assertNotIn("target", obs)
            self.assertNotIn("instruction", obs)
            return (0 if not obs["history"] else None), 0.9, 0.1

        env = SimpleNamespace(
            reset=lambda *_: state,
            observation=observation,
            execute=execute,
            reached=lambda serial, task: True,
        )
        session = SimpleNamespace(choose=SimpleNamespace(remote=choose))
        short, _ = rollout(env, "test", task, session, 0, 0, 1, mixed=True)
        self.assertEqual(short["reward"], 0)
        full, report = rollout(env, "test", task, session, 0, 0, 2, mixed=True)
        self.assertEqual([r["image_bytes"] for r in report["trace"]], [0, 0])
        self.assertEqual(calls, [0, 0])
        self.assertEqual(full["reward"], 1)
        self.assertEqual(full["actions"][0][0]["history"], [])
        session.choose.remote = lambda *args: (False, 0.9, 0.1)
        with self.assertRaises(RuntimeError):
            rollout(env, "test", task, session, 0, 0, 1, mixed=True)

    def test_recovery_forced_prefix_is_not_a_policy_sample(self):
        task = training_app.task(11)
        state = SimpleNamespace(
            rows=[[4, task.path[0], "Button", "tap"], [8, "Other", "Button", "tap"]]
        )
        env = SimpleNamespace(
            CATALOG=training_app.CATALOG,
            reset=lambda *_: state,
            tap=lambda *args: state,
            success=lambda *_: False,
        )
        session = SimpleNamespace(
            choose=SimpleNamespace(remote=lambda *_: (None, 0.9, 0.9))
        )
        episode, info = rollout(env, "test", task, session, 0, 0, 1, recovery=True)
        self.assertEqual(info["forced_prefix"], 1)
        self.assertEqual(len(episode["actions"]), 1)
        self.assertEqual(episode["actions"][0][0]["history"], ["Other"])
        self.assertFalse(info["verified"])

    def test_reaching_a_page_is_not_a_stop(self):
        state = SimpleNamespace(rows=[[7, "go", "Button", "tap", [0, 0, 10, 10]]])
        task = training_app.task(1)
        env = SimpleNamespace(
            CATALOG=training_app.CATALOG,
            reset=lambda *_: state,
            tap=lambda *_: state,
            success=lambda *_: True,
        )

        def chosen(obs, *args):
            self.assertEqual(set(obs), {"goal", "app", "rows", "history"})
            return (7 if not obs["history"] else None), 0.8, 0.2

        session = SimpleNamespace(choose=SimpleNamespace(remote=chosen))
        truncated, trace = rollout(env, "test", task, session, 0, 0, 1)
        self.assertTrue(trace["reached"])
        self.assertEqual(truncated["reward"], 0)
        completed, _ = rollout(env, "test", task, session, 0, 0, 2)
        self.assertEqual(completed["reward"], 1)
        env.success = lambda *_: False
        wrong, _ = rollout(env, "test", task, session, 0, 0, 2)
        self.assertEqual(wrong["reward"], 0)
