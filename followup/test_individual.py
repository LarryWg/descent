import json
import tempfile
import unittest
from pathlib import Path

from followup.individual import previous_rows
from followup.mixed_head import digest


class IndividualTests(unittest.TestCase):
    def test_only_matching_partial_results_can_resume(self):
        cfg = {
            "inputs": "same order",
            "requests": 2,
            "gpu": "L4",
            "batch": 1,
            "comparison_batch": 32,
            "first": "a",
            "second": "b",
            "adapter": "ref",
        }
        rows = [
            ("public", "first", "Example one", True),
            ("public", "last", "Example two", False),
        ]
        item = {"group": "public", "id": "first", "wait": True}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(cfg))
            saved = root / "metrics.json"
            saved.write_text(json.dumps({"outcomes": [item]}))
            current = cfg.copy()
            self.assertEqual(previous_rows(root, current, rows), [item])
            self.assertEqual(current["previous_sha256"], digest(saved.read_bytes()))
            self.assertEqual(rows[current["completed"]][1], "last")
            self.assertEqual(previous_rows(None, cfg, rows), [])
            for field in cfg:
                with self.assertRaises(ValueError):
                    previous_rows(root, {**cfg, field: "changed"}, rows)
            with self.assertRaises(ValueError):
                previous_rows(root, cfg, list(reversed(rows)))
            for invalid in ([], [item, item]):
                saved.write_text(json.dumps({"outcomes": invalid}))
                with self.assertRaises(ValueError):
                    previous_rows(root, cfg, rows)
