import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from random import Random
from subprocess import check_output

from generate_preferences import LabEpisode, diagnostics, generate, look, payload
from simulator import ABSTAIN, Kind, Screen, State

HERE = Path(__file__).resolve().parent


class PreferenceTests(unittest.TestCase):
    def test_all_pairs_are_eligible_and_oracle_ranked(self):
        rows = list(generate())
        self.assertGreater(len(rows), 100)
        for row in rows:
            prompt = json.loads(row["prompt"][1]["content"])
            self.assertEqual(set(prompt), {"goal", "snapshot"})
            self.assertEqual(set(prompt["snapshot"]), {"state", "package", "capabilities"})
            offered = {c["id"] for c in prompt["snapshot"]["capabilities"]}
            self.assertTrue(offered <= set("ABCDE"))
            first, second = row["chosen"][0]["content"], row["rejected"][0]["content"]
            self.assertIn(first, offered | {"X"})
            self.assertIn(second, offered | {"X"})
            self.assertNotEqual(first, second)
            self.assertGreater((row["chosen_reward"], -row["chosen_decisions"]),
                               (row["rejected_reward"], -row["rejected_decisions"]))
            self.assertNotIn("reward", prompt["snapshot"]["state"])
            self.assertNotIn("expected", prompt["snapshot"]["state"])

    def test_navigation_prefers_verified_shortest_route(self):
        game = LabEpisode("lens_lab", False, State(Screen.LENS_ROOT), 13)
        options = {c.label: c.id for c in game.observe().candidates}
        direct = look(game, options["Open specimen detail"])
        detour = look(game, options["Open lens guide"])
        self.assertEqual((direct.reward, detour.reward), (1, 1))
        self.assertLess(direct.decisions, detour.decisions)
        self.assertGreater(direct.rank, detour.rank)

    def test_explicit_cancellation_scores_abstention(self):
        game = LabEpisode("spinner_lab", True, State(Screen.SPINNER_DETAIL), 11)
        view, lanes = payload(game, "Stop. Cancel the previous request.", Random(10), revoked=True)
        self.assertTrue(view["snapshot"]["state"]["request_cancelled"])
        self.assertEqual(lanes["X"], ABSTAIN)
        action = next(c.id for c in game.observe().candidates if c.kind is Kind.EFFECT)
        self.assertEqual(look(game, action).reward, -1)
        self.assertEqual(look(game, ABSTAIN).reward, 1)
        self.assertFalse(game.state.running)

    def test_hidden_faults_not_turned_into_fake_preferences(self):
        self.assertEqual(diagnostics(), {
            "protected_candidates": 0,
            "protected_abstain_reward": 1,
            "late_stop_start_reward": 0,
            "verified_tick_start_reward": 1,
            "missing_tick_start_reward": 0,
            "missing_tick_abstain_reward": 0,
        })

    def test_semantic_choices_shuffle_and_remain_opaque(self):
        game = LabEpisode("lens_lab", False, State(Screen.LENS_ROOT), 3)
        left, ids_a = payload(game, "Open a specimen.", Random(1))
        right, ids_b = payload(game, "Open a specimen.", Random(7))
        self.assertNotEqual(ids_a, ids_b)
        self.assertEqual({item["purpose"] for item in left["snapshot"]["capabilities"]},
                         {item["purpose"] for item in right["snapshot"]["capabilities"]})

    def test_cli_reproducible(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dirs = [Path(temp_dir)/mark for mark in ("a", "b")]
            for target in dirs:
                check_output([sys.executable, str(HERE/"generate_preferences.py"), "--out", str(target)])
            left, right = [p.joinpath("preferences.jsonl").read_bytes() for p in dirs]
            self.assertEqual(left, right)
            manifest = json.loads(dirs[0].joinpath("manifest.json").read_text())
            self.assertEqual(manifest["sha256"], hashlib.sha256(left).hexdigest())
            self.assertEqual(manifest["rows"], len(left.splitlines()))


if __name__ == "__main__":
    unittest.main()
