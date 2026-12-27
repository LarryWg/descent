import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from experiment import (
    arguments,
    fresh_rows,
    make_sets,
    navigation,
    navigation_history,
    previous_six,
)
from platform_modal import REVISIONS, read_adapter


class ExperimentTests(unittest.TestCase):
    def test_navigation_history_has_no_future_or_other_episode_labels(self):
        def frame(episode, step):
            return {
                "goal": "Browse the catalog",
                "instruction": "Next step",
                "step": step,
                "episode_id": episode,
                "target": 1,
                "rows": [[8, f"Catalog {episode} {step}", "tab", "tap"]],
                "actions": [{"key": "back"}, {"tap": 8}],
                "history": [{"action_type": "click"} for _ in range(step)],
            }

        rows = [frame(7, 2), frame(3, 1), frame(7, 0), frame(7, 1)]
        other = navigation_history(rows)
        self.assertEqual(
            [a["label"] for a in other[0]["history"]], ["Catalog 7 0", "Catalog 7 1"]
        )
        self.assertNotIn("label", other[1]["history"][0])
        self.assertEqual(other[2]["history"], [])
        self.assertNotIn("label", rows[0]["history"][0])
        self.assertEqual(other[0]["target"], 1)

    def config(self, *flags):
        with patch("sys.argv", ["experiment.py", "test", *flags]):
            return arguments()

    def test_final_split_and_nonempty_scoring(self):
        for args in (
            ("--final", "--real-train", "1"),
            ("--final", "--endpoints"),
            ("--final", "--destinations"),
            ("--final", "--destinations20"),
            ("--synthetic-eval", "1", "--continuations"),
            ("--final", "--destinations20", "--continuations"),
            ("--final", "--arrival-train", "7"),
            ("--final", "--consent-train", "4"),
            ("--final", "--calc-train", "2"),
            ("--final", "--preview-train", "4"),
            ("--final", "--dialog-train", "4"),
            ("--final", "--contrast-train", "4"),
            ("--final", "--report-train", "5"),
            ("--final", "--panel-train", "8"),
            ("--blind-eval", "1"),
            ("--synthetic-eval", "1", "--no-baseline"),
            (),
        ):
            with self.assertRaises(ValueError):
                make_sets(self.config(*args))
        with redirect_stdout(StringIO()):
            rows, views = make_sets(self.config("--final", "--synthetic-eval", "5"))
        self.assertFalse(rows)
        self.assertTrue(all("-test-" in row["id"] for row in views["menus"]))

    def test_synthetic_training_seed_changes_only_training(self):
        flags = (
            "--synthetic-train",
            "4",
            "--consent-train",
            "4",
            "--grouped-train",
            "4",
            "--synthetic-eval",
            "4",
            "--consent-eval",
            "4",
            "--grouped-eval",
            "4",
            "--no-vision",
        )
        with redirect_stdout(StringIO()):
            first, held = make_sets(self.config(*flags, "--seed", "1"))
            second, repeat = make_sets(self.config(*flags, "--seed", "2"))
        self.assertEqual(len(first), 12)
        self.assertNotEqual(first, second)
        self.assertEqual(repeat, held)
        self.assertEqual(set(held), {"menus", "consent", "grouped"})
        self.assertTrue(all("pixels" not in r for r in first))

    def test_public_vision_check_only_removes_pixels(self):
        tap = {"id": "blind-1", "pixels": b"image", "target": 2, "history": ["Tap"]}
        mixed = {
            "id": "mixed-1",
            "pixels": b"image",
            "target": 0,
            "actions": [{"tap": 2}],
        }
        with (
            patch("experiment.navigation", return_value=[mixed]),
            patch("experiment.load_rows", return_value=[tap]),
            redirect_stdout(StringIO()),
        ):
            args = ("--final", "--blind-eval", "1", "--nav-eval", "1")
            train, views = make_sets(self.config(*args))
            _, fewer = make_sets(self.config(*args, "--no-ablate"))
        self.assertFalse(train)
        for name in ("blind", "navigation"):
            self.assertEqual(views[name][0]["pixels"], b"image")
            self.assertEqual(views[name + "_text"], [dict(views[name][0], pixels=None)])
            self.assertNotIn(name + "_text", fewer)

    def test_data_exclusions_are_always_checked(self):
        cfg = self.config("--synthetic-train", "2", "--synthetic-eval", "2")
        with (
            patch("experiment.curriculum.examples", return_value=[{"id": "same"}]),
            self.assertRaisesRegex(ValueError, "overlap"),
        ):
            make_sets(cfg)

    def test_incremental_sampling_preserves_coverage(self):
        def example(i, app, kind="click"):
            return {"app": app, "episode_id": i, "step": 0, "kind": kind}

        old = [example(1, "A")]
        taps = [example(2, "A"), example(3, "A"), example(4, "B")]
        self.assertEqual(fresh_rows(old + taps, old, 2), [taps[0], taps[2]])
        mixed = taps + [example(5, "A", "scroll"), example(6, "A", "wait")]
        self.assertEqual(
            fresh_rows(mixed, old, 3, mixed=True, used=[taps[0]]),
            [mixed[3], taps[2], taps[1]],
        )
        all_new = fresh_rows(old + mixed, old, 20, mixed=True, used=taps)
        self.assertCountEqual(all_new, mixed)
        with self.assertRaises(ValueError):
            fresh_rows(old, old, 5)
        with self.assertRaises(ValueError):
            previous_six("local_data", "test")

    def test_adapter_matches_pinned_revision(self):
        repo, revision = REVISIONS["2b"]
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / "test.zip"
            cfg = {
                "base_model_name_or_path": repo,
                "revision": revision,
                "task_type": "CAUSAL_LM",
            }
            with zipfile.ZipFile(archive, "w") as out:
                out.writestr("adapter_config.json", json.dumps(cfg))
                out.writestr("adapter_model.safetensors", b"fixture")
            self.assertEqual(read_adapter(archive, "2b"), archive.read_bytes())
            with self.assertRaises(ValueError):
                read_adapter(archive, "8b")
            archive.with_name("config.json").write_text(
                json.dumps({"config": {"size": "8b"}})
            )
            with self.assertRaises(ValueError):
                read_adapter(archive, "2b")

    def test_reject_out_of_tree_images(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            obs = {
                "actions": [{"wait": True}],
                "goal": "Wait",
                "app": "demo",
                "target": 0,
                "rows": [],
                "image": "../outside.jpg",
            }
            (root / "dev.jsonl").write_text(json.dumps(obs))
            with self.assertRaisesRegex(ValueError, "image"):
                navigation("dev", 1, 42, True, root)
