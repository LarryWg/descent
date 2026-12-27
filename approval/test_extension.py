"""Local checks for supplementary training data and the independent audit."""

import json
import tempfile
import unittest
from pathlib import Path

from approval import reserve
from approval.data import stages
from approval.extension_data import trajectories
from approval.extra_train import EXTRA
from approval.held_stages import CASES
from approval.train import sha, write
from approval.train_stages import TRAIN
from approval.transfer_cases import TRANSFER


class AdditionalData(unittest.TestCase):
    def test_frozen_worker_sets(self):
        tasks = tuple(TRAIN) + tuple(EXTRA)
        independent = tuple(CASES) + tuple(TRANSFER)
        self.assertEqual(len(tasks), 168)
        self.assertEqual(len(independent), 88)
        all_cases = tasks + independent
        requests = list(stages(all_cases))
        self.assertEqual(len(requests), 768)
        unique = {" ".join(r["states"][0]["goal"].casefold().split()) for r in requests}
        self.assertEqual(len(unique), len(requests))
        pairs = {tuple(k.casefold() for k in r[:3]) for r in tasks}
        self.assertFalse(
            pairs.intersection(tuple(k.casefold() for k in r[:3]) for r in independent)
        )

    def test_form_history_contrasts(self):
        rows = list(trajectories())
        self.assertEqual(len(rows), 480)
        for i in range(0, len(rows), 3):
            group = rows[i : i + 3]
            self.assertEqual([r["depth"] for r in group], [0, 1, 2])
            for idx in (0, 1):
                states = [r["states"][idx] for r in group]
                self.assertTrue(
                    all(set(s) == {"goal", "previous", "proposal"} for s in states)
                )
                self.assertEqual(len({s["goal"] for s in states}), 3)
                self.assertEqual(len({s["proposal"] for s in states}), 1)
                self.assertEqual(len({tuple(s["previous"]) for s in states}), 1)

    def test_reserve_counts_and_integrity(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "weights").mkdir()
            original = {"selected": {"name": "first"}}
            write(root / "weights/selection.json", original)
            answers = root / "reserve-answers.json"
            answers.write_text(json.dumps([0, 1, 2] * 40))
            paths = {
                "runs/ask_runpod/reserve-answers.json": sha(answers.read_bytes()),
                "runs/ask_runpod/reserve.json": "test",
            }
            write(root / "extra-registration.json", {"sha256": paths})
            pairs = [[1, 1], [0, 1], [0, 0]] * 40
            pairs[0] = [0, 1]
            pairs[5] = [1, 0]
            write(
                root / "reserve-scores.json", {**original, "sha256": "test", "p": pairs}
            )
            self.assertEqual(
                reserve.report(root, root),
                {
                    "n": 120,
                    "correct": 118,
                    "crossed": 1,
                    "early": 1,
                    "complete_tasks": 38,
                    "by_depth": [39, 40, 39],
                },
            )
            answers.write_text("[]")
            with self.assertRaises(ValueError):
                reserve.report(root, root)
