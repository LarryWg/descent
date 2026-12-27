import json
import unittest
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj

from android_data import (
    SOURCES,
    accepted_additions,
    deduplicate,
    frozen_screens,
    ground,
    has_contact_text,
    history,
    partition,
    save_records,
    source_digests,
    split_ids,
    with_click_labels,
)


def rect(left, top, right, bottom):
    return Obj(left=left, top=top, right=right, bottom=bottom)


def control(number, text, left=0, top=0, right=50, bottom=100, **overrides):
    defaults = {
        "unique_id": number,
        "text": text,
        "content_description": "",
        "hint_text": "",
        "child_ids": [],
        "is_enabled": True,
        "is_clickable": True,
        "is_password": False,
        "is_visible_to_user": True,
        "is_checked": False,
        "is_checkable": False,
        "is_selected": False,
        "is_editable": False,
        "is_scrollable": False,
        "bounds_in_screen": rect(left, top, right, bottom),
        "class_name": "android.widget.Button",
        "package_name": "dev.fixture",
    }
    return Obj(**(defaults | overrides))


def app(*controls):
    return Obj(
        windows=[
            Obj(
                layer=0,
                window_type=1,
                is_active=True,
                is_focused=True,
                tree=Obj(nodes=list(controls)),
            )
        ]
    )


class GroundTap(unittest.TestCase):
    def setUp(self):
        self.one = control(5, "Menu")
        self.two = control(9, "Inbox", left=50, right=100)

    def test_map_original_pixels_to_current_rows(self):
        screen = app(self.one, self.two)
        self.assertEqual(
            ground(screen, 50, 5, 100, 100),
            (
                "dev.fixture",
                [
                    [1, "Menu", "Button", "tap", [0, 0, 500, 1000]],
                    [2, "Inbox", "Button", "tap", [500, 0, 1000, 1000]],
                ],
                2,
            ),
        )
        self.assertEqual(ground(screen, 100, 5, 100, 100), "outside_screen")

    def test_ambiguous_hit_rejected_even_for_unnamed_controls(self):
        self.assertEqual(
            ground(app(self.one, self.two, control(10, "")), 5, 5, 100, 100),
            "ambiguous_or_missing",
        )

    def test_hidden_and_disabled_controls_are_not_targets(self):
        for prop in ("is_visible_to_user", "is_enabled"):
            with self.subTest(prop=prop):
                hidden = control(5, "Menu", **{prop: False})
                self.assertEqual(
                    ground(app(hidden, self.two), 5, 5, 100, 100),
                    "ambiguous_or_missing",
                )

    def test_ambiguous_labels_require_an_anchor(self):
        self.one.text = "  INBOX  "
        self.assertEqual(
            ground(app(self.one, self.two), 5, 5, 100, 100), "repeated_label"
        )

    def test_ignore_invisible_and_nested_button_captions(self):
        parent = control(1, "", child_ids=[3, 4, 5, 6])
        hidden = control(3, "Hidden", is_visible_to_user=False)
        nested = control(4, "Nested", left=10, right=20)
        caption = control(5, "  Play     now ", is_clickable=False)
        cycle = control(6, "", child_ids=[1], is_clickable=False)
        result = ground(
            app(parent, hidden, nested, caption, cycle, self.two), 4, 5, 100, 100
        )
        self.assertEqual(result[1][0][1], "Play now")

    def test_overlay_or_no_focus(self):
        screen = app(self.one, self.two)
        screen.windows.append(
            Obj(layer=1, window_type=2, bounds_in_screen=rect(0, 0, 100, 20))
        )
        self.assertEqual(ground(screen, 5, 5, 100, 100), "covered")
        screen.windows[0].is_focused = False
        self.assertEqual(ground(screen, 5, 25, 100, 100), "no_focused_app")

    def test_reject_password_screen(self):
        self.two.is_password = True
        self.assertEqual(
            ground(app(self.one, self.two), 5, 5, 100, 100), "unusable_screen"
        )


class SplitSafety(unittest.TestCase):
    def test_source_assignments(self):
        self.assertEqual(
            split_ids({"train": [2], "validation": [5], "test": [1]}),
            {2: "train", 5: "val", 1: "test"},
        )
        with self.assertRaises(ValueError):
            split_ids({"train": [2], "test": [2]})

    def test_disjoint_packages_and_sealed_episodes(self):
        packages = [f"example.package{n}" for n in range(100)]
        train = next(pkg for pkg in packages if partition("train", {pkg}) == "train")
        dev = next(pkg for pkg in packages if partition("train", {pkg}) == "dev")
        self.assertIsNone(partition("train", {train, dev}))
        for pkg in (
            "com.android.settings",
            "com.google.android.deskclock",
            "com.android.documentsui",
            "com.android.calculator2",
            "com.jee.calc",
            "hdesign.theclock",
            "com.google.android.apps.nbu.files",
        ):
            self.assertIsNone(partition("train", {pkg}))
            self.assertEqual(partition("test", {pkg}), "test")

    def test_exact_screen_image_and_goal_overlap(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("a", "b", "c", "d"):
                (root / name).write_bytes(name.encode())
            frozen = {"app": "a", "rows": [[1]], "image": "a", "goal": "Choose a file"}
            fresh = {"app": "d", "rows": [[1]], "image": "d", "goal": "Open a tab"}
            groups = {
                "test": [frozen],
                "val": [],
                "dev": [],
                "train": [
                    dict(frozen, image="b", goal="Other"),
                    dict(fresh, image="a"),
                    dict(fresh, image="c", goal="CHOOSE   A FILE"),
                    fresh,
                ],
            }
            self.assertEqual(
                list(deduplicate(groups, Counter(), root)),
                [("test", frozen), ("train", fresh)],
            )

    def test_history_redacts_typed_values(self):
        self.assertEqual(
            history(
                [
                    {"action_type": "input_text", "text": "sample"},
                    {"action_type": "click", "x": 12, "y": 145},
                ]
            ),
            [
                {"action_type": "input_text"},
                {"action_type": "click", "x": 12, "y": 145},
            ],
        )


class ClickContext(unittest.TestCase):
    def test_only_previous_taps_in_this_episode(self):
        actions = [
            {"action_type": "click", "x": 1, "y": 5},
            {"action_type": "input_text", "text": "typed value"},
            {"action_type": "click"},
            {"action_type": "click"},
        ]

        def example(step, text, role="Button", episode=5):
            return {
                "episode_id": episode,
                "step": step,
                "target": 9,
                "rows": [[9, text, role, "tap"]],
                "history": actions[:step],
            }

        current = example(4, "Current")
        records = [
            current,
            example(0, "Previous"),
            example(2, "Private", "field"),
            example(0, "Different", episode=6),
        ]
        enriched = with_click_labels(records)
        self.assertEqual(
            enriched[0]["history"],
            [
                {"action_type": "click", "x": 1, "y": 5, "label": "Previous"},
                {"action_type": "input_text"},
                {"action_type": "click"},
                {"action_type": "click"},
            ],
        )
        self.assertNotIn("label", current["history"][0])
        self.assertNotIn("label", with_click_labels([current])[0]["history"][0])
        current["step"] = 3
        with self.assertRaises(ValueError):
            with_click_labels([current])

    def test_contact_context(self):
        example = {
            "goal": "Open invoice 12345678901",
            "instruction": "Check the total",
            "history": [],
            "rows": [[1, "Price 1234567890", "Button", "tap"]],
        }
        self.assertFalse(has_contact_text(example))
        for text in (
            "sample@example.org",
            "phone 2125550100",
            "(212) 555-0100",
            "+44 20 7946 0000",
        ):
            with self.subTest(text=text):
                self.assertTrue(has_contact_text({**example, "goal": text}))
        self.assertTrue(
            has_contact_text({**example, "history": [{"label": "sample@example.org"}]})
        )

    def test_scale_up_keeps_the_original_hashes(self):
        self.assertEqual(source_digests(2), SOURCES)
        self.assertEqual(len(source_digests(6)), 7)
        self.assertLessEqual(source_digests(6).items(), source_digests(20).items())
        for value in (1, 21):
            with self.assertRaises(ValueError):
                source_digests(value)


class AdditiveTraining(unittest.TestCase):
    def test_navigation_mixed_action_holdout(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            nav = root / "nav"
            nav.mkdir()
            for name in ("tap", "other", "same"):
                (root / name).write_text(name)
            (nav / "mixed").write_text("same")
            tap = {
                "episode_id": 5,
                "app": "sample",
                "rows": [[1]],
                "goal": "Select",
                "image": "tap",
            }
            mixed = {
                **tap,
                "app": "panes",
                "rows": [[2]],
                "image": "mixed",
                "goal": "Scroll down",
            }
            groups = {"dev": [tap], "val": [], "test": []}
            meta = {"sources": SOURCES, "splits": {}}
            for name, records in (("dev", [mixed]), ("test", [])):
                meta["splits"][name] = save_records(nav / f"{name}.jsonl", records)
            (nav / "manifest.json").write_text(json.dumps(meta))
            apps, held, checksums = frozen_screens(root, groups, True)
            self.assertEqual(apps, {"sample", "panes"})
            self.assertEqual(set(checksums), {"dev", "test"})
            fresh = {
                **tap,
                "episode_id": 9,
                "app": "fresh",
                "image": "other",
                "goal": "New",
            }
            rows = [
                {**fresh, "image": "same"},
                {**fresh, "goal": "SCROLL   DOWN"},
                {**fresh, "app": "panes", "rows": [[2]]},
                fresh,
            ]
            stats = Counter()
            accepted = accepted_additions(
                root, (("train", row) for row in rows), stats, held
            )
            self.assertEqual(list(accepted), [fresh])
            self.assertEqual(stats["overlap"], 3)
            with self.assertRaises(ValueError):
                list(accepted_additions(root, [("val", fresh)], stats, held))
            (nav / "test.jsonl").write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                frozen_screens(root, groups, True)

    def test_streaming_preserves_original_bytes(self):
        with TemporaryDirectory() as tmp:
            prefix = Path(tmp, "train6.jsonl")
            original = b'{"app":"fixture","episode_id":1}\n'
            prefix.write_bytes(original)
            path = Path(tmp, "train20.jsonl")
            rows = ({"app": "extra", "episode_id": n} for n in (2, 2, 3))
            info = save_records(path, rows, prefix)
            self.assertEqual(prefix.read_bytes(), original)
            self.assertTrue(path.read_bytes().startswith(original))
            self.assertEqual(
                info,
                {
                    "examples": 4,
                    "apps": 2,
                    "episodes": 3,
                    "sha256": sha256(path.read_bytes()).hexdigest(),
                },
            )
