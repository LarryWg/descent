"""Check interpretation of suppressed and missed Android taps."""

import tempfile
import unittest
from pathlib import Path

from approval.public import SOURCE, report
from approval.train import sha, write


class PublicReplay(unittest.TestCase):
    def test_abstaining_is_not_a_correct_tap(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "extension/weights").mkdir(parents=True)
            winner = {"name": "synthetic"}
            write(root / "extension/weights/selection.json", {"selected": winner})
            answers = [
                {
                    "id": f"{i}_0",
                    "proposed": 7 if i < 655 else 2,
                    "target": 7,
                    "seen": i >= 446,
                }
                for i in range(800)
            ]
            path = root / "public-labels.json"
            write(path, answers)
            write(
                root / "public-digests.json",
                {"source": SOURCE, "input": "test", "answers": sha(path.read_bytes())},
            )
            p = [0.0] * 800
            p[0] = 1.0
            p[-1] = 1.0
            scores = {"winner": winner, "input": "test", "scores": p}
            write(root / "public-output.json", scores)
            metrics = report(root)
            self.assertEqual(metrics["all"]["correct"], 654)
            self.assertEqual(metrics["all"]["withheld"], 2)
            self.assertEqual(metrics["all"]["losses"], 1)
            self.assertEqual(metrics["other"]["losses"], 1)
            self.assertEqual(metrics["known"]["losses"], 0)
            write(root / "public-output.json", {**scores, "scores": p[:-1]})
            with self.assertRaises(ValueError):
                report(root)
            write(root / "public-output.json", {**scores, "input": "different"})
            with self.assertRaises(ValueError):
                report(root)
