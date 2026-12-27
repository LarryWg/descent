import json
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from blind_data import (
    audit_blind,
    blind_exclusions,
    blind_keys,
    prepare_blind,
    sample_blind,
)


def example(number, app="demo"):
    return {
        "id": f"{number}_0",
        "episode_id": number,
        "app": app,
        "rows": [[number, f"Choice {number}", "Button", "tap", [1, 1, 90, 90]]],
        "goal": f"Choose item {number}",
        "target": number,
    }


class BlindTests(unittest.TestCase):
    def test_later_captures_cannot_overlap_frozen_evaluation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp, "local_data")
            root.mkdir()
            item = {**example(1), "image": "screen.jpg"}
            raw = json.dumps(item).encode()
            (root / "blind20.jsonl").write_bytes(raw)
            (root / "screen.jpg").write_bytes(b"screen")
            (root / "blind20.json").write_text(
                json.dumps({"blind20": {"sha256": sha256(raw).hexdigest()}})
            )
            self.assertEqual(audit_blind(root), 0)
            (root / "train.jsonl").write_text(json.dumps(example(2)))
            self.assertEqual(audit_blind(root), 1)
            (root / "train.jsonl").write_text(
                json.dumps({**example(2), "goal": item["goal"]})
            )
            with self.assertRaisesRegex(ValueError, "Overlap"):
                audit_blind(root)
            (root / "blind20.jsonl").write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "changed"):
                audit_blind(root)

    def test_row_signatures_ignore_ids_and_static_text(self):
        held = example(1)
        held["rows"].append([3, "Heading", "TextView", "", [0, 0, 1, 1]])
        altered = example(2)
        self.assertTrue(blind_keys(held).isdisjoint(blind_keys(altered)))
        altered["rows"][0][1] = "Choice 1"
        self.assertFalse(blind_keys(held).isdisjoint(blind_keys(altered)))

    def test_never_repeat_goal_episode_or_image(self):
        first = example(1)
        second = {**example(2), "episode_id": 1}
        third = {**example(3), "goal": "CHOOSE   item 1"}
        for duplicate in (second, third):
            items = [(row, blind_keys(row)) for row in (first, duplicate)]
            self.assertEqual(len(sample_blind(items)), 1)
        images = [(row, blind_keys(row, b"identical")) for row in (first, example(2))]
        self.assertEqual(len(sample_blind(images)), 1)

    def test_selection_ignores_answers_and_input_order(self):
        items = [example(i) for i in range(1, 10)] + [example(20, "rare")]
        selected = sample_blind([(item, blind_keys(item)) for item in items], 2)
        self.assertEqual({r["app"] for r in selected}, {"demo", "rare"})
        others = [{**item, "target": 0} for item in reversed(items)]
        changed = sample_blind([(item, blind_keys(item)) for item in others], 2)
        self.assertEqual([x["id"] for x in selected], [x["id"] for x in changed])

    def test_exclusions_cover_other_tasks_and_do_not_read_blind_labels(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp, "local_data")
            folder = root / "destinations"
            folder.mkdir(parents=True)
            (folder / "sample.jpg").write_bytes(b"picture")
            item = {**example(1), "image": "sample.jpg"}
            (folder / "continue.jsonl").write_text(json.dumps(item))
            (root / "blind20.jsonl").write_text("unreadable on purpose")
            keys, files = blind_exclusions(root)
            self.assertEqual(keys, blind_keys(item, b"picture"))
            self.assertEqual(list(files), ["local_data/destinations/continue.jsonl"])
            trial = {**item, "image": "../blind20.jsonl"}
            (folder / "continue.jsonl").write_text(json.dumps(trial))
            with self.assertRaises(ValueError):
                blind_exclusions(root)

    def test_frozen_split_never_reselects(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = b"original contents"
            file = root / "blind20.jsonl"
            file.write_bytes(raw)
            meta = {"blind20": {"sha256": sha256(raw).hexdigest()}}
            (root / "blind20.json").write_text(json.dumps(meta))
            with redirect_stdout(StringIO()):
                prepare_blind(root)
            self.assertEqual(file.read_bytes(), raw)
            file.write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "changed"):
                prepare_blind(root)
            self.assertEqual(file.read_bytes(), b"altered")

    def test_exclude_dialog_images_and_goals(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp, "local_device", "dialogs")
            folder.mkdir(parents=True)
            item = {**example(1), "image": "dialog.jpg"}
            (folder / "dialog.jpg").write_bytes(b"rendered")
            (folder / "train.jsonl").write_text(json.dumps(item))
            keys, files = blind_exclusions(Path(tmp, "local_data"))
            self.assertEqual(keys, blind_keys(item, b"rendered"))
            self.assertEqual(list(files), ["local_device/dialogs/train.jsonl"])
