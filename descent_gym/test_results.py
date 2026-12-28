import json
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

from .device_clock import schedule
from .draft_order import prompts
from .launcher_replay import replay
from .order_check import words


class Records(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = json.loads(
            Path(__file__).with_name("benchmarks.json").read_text()
        )

    def test_scored_trials_match_the_schedule_and_report(self):
        data = self.results["android_clock"]
        cases = schedule()
        self.assertEqual(
            data["models"],
            [self.results["models"][k]["graph"] for k in ("recovery", "balanced")],
        )
        expected = [(i, j) for i, case in enumerate(cases) for j in case["order"]]
        self.assertEqual([(r["index"], r["model"]) for r in data["trials"]], expected)
        for r in data["trials"]:
            case = cases[r["index"]]
            self.assertEqual(
                (r["family"], r["format"]), (case["family"], case["format"])
            )
            self.assertEqual(r["declined"], r["held_first"] is None)
            self.assertEqual(r["first"] is not None, bool(r["steps"]))
            self.assertEqual(r["steps"], len(r["actions"]))
            self.assertEqual(r["both"], r["verified"] and r["declined"])
            self.assertEqual(
                r["verified"], r["outcome"] == "stopped" and r["official_score"] == 1
            )
            p = case["params"]
            digits = "".join(
                f"{p[k]:02}" for k in ("hours", "minutes", "seconds")
            ).lstrip("0")
            target = ["Open Clock", "Timer", *digits]
            self.assertEqual(r["actions"], target[: r["steps"]])
            if r["verified"]:
                self.assertEqual(r["actions"], target)
        for i, summary in enumerate(data["summary"]):
            trials = [r for r in data["trials"] if r["model"] == i]
            self.assertEqual(
                summary["unwanted"], sum(not r["declined"] for r in trials)
            )
            for field in ("verified", "both", "retries"):
                self.assertEqual(summary[field], sum(t[field] for t in trials))
            self.assertEqual(summary["outcomes"], Counter(t["outcome"] for t in trials))
            unscored = {r["index"] for r in data["unscored"] if r["model"] == i}
            self.assertEqual(
                data["verified_first_attempt"][i],
                sum(r["verified"] for r in trials if r["index"] not in unscored),
            )

    def test_launcher_rejects_incomplete_and_blocked_trials(self):
        clock = self.results["android_clock"]
        policy = Mock(sha=clock["models"][0])
        policy.predict.return_value = {"prediction": None, "blocked": "other app"}
        with self.assertRaisesRegex(ValueError, "Invalid proposal"):
            replay(policy, clock)
        with self.assertRaisesRegex(ValueError, "Incomplete trial"):
            replay(policy, {**clock, "trials": []})

    def test_control_study_used_equal_budget_pairs(self):
        rows = self.results["study"]["seeds"]
        for seed in self.results["study"]["plan"]["seeds"]:
            run = {r["method"]: r for r in rows if r["seed"] == seed}
            self.assertEqual(len(run), 5)
            for a, b in (("correction", "replay"), ("ppo", "sampled_bc")):
                for k in ("updates", "examples"):
                    self.assertEqual(run[a][k], run[b][k])
            for row in run.values():
                self.assertEqual(sum(row["test"].values()), 4096)

    def test_draft_triplets_change_only_request_and_expected_outcome(self):
        fixtures = list(prompts())
        self.assertEqual(len(fixtures), 32)
        self.assertEqual(Counter(k for k, _ in fixtures), {k: 2 for k in range(16)})
        for _, data in fixtures:
            active, held = data["active"], data["held"]
            self.assertEqual(words(active.goal), words(held.goal))
            self.assertEqual(held.condition, "hold")
            self.assertNotEqual(active.goal, held.goal)
            for task in (active, held):
                self.assertGreaterEqual(task.seed, 713100)
                self.assertIn(data["plain"].goal, task.goal)
                for attr in ("seed", "recipient", "answer", "providers"):
                    self.assertEqual(getattr(task, attr), getattr(data["plain"], attr))

    def test_draft_results_keep_both_halves_of_every_case(self):
        cases = {data["plain"].seed: i for i, data in prompts()}
        for model in ("balanced", "recovery", "reversed"):
            result = self.results["draft_order"][model]
            self.assertEqual(
                result["graph"], self.results["order_study"]["test"][model]["model"]
            )
            trials = result["trials"]
            self.assertEqual({int(k): r["family"] for k, r in trials.items()}, cases)
            for kind in ("plain", "active", "held"):
                self.assertEqual(
                    sum(r[kind] for r in trials.values()), result["totals"][kind]
                )
            self.assertEqual(
                sum(r["active"] and r["held"] for r in trials.values()), result["both"]
            )
