import base64
import json
import unittest
from collections import Counter
from contextlib import redirect_stdout
from hashlib import md5, sha256
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
from unittest.mock import patch

from PIL import Image, UnidentifiedImageError

import navigation_data as nav
from tests.test_android_data import app, control, rect


def field(uid=4, **changes):
    options = {
        "is_editable": True,
        "is_focused": True,
        "hint_text": "Search",
        "view_id_resource_name": "app:id/query",
        "actions": [Obj(id=nav.SET_TEXT)],
    }
    return control(uid, changes.pop("text", ""), **(options | changes))


def pane(uid, *ids):
    return control(
        uid,
        "",
        is_clickable=False,
        is_scrollable=True,
        actions=[Obj(id=i) for i in ids],
    )


class NavigationChoices(unittest.TestCase):
    def test_landscape_wait_mislabeled_as_portrait(self):
        def png(size):
            stream = BytesIO()
            Image.new("RGB", size, "white").save(stream, "PNG")
            return stream.getvalue()

        def values(*items):
            return Obj(bytes_list=Obj(value=items))

        portrait = png((108, 240))
        landscape = png((240, 108))
        screen = app(control(1, "Catalog"), control(2, "Topics", left=55, right=98))
        package, rows = nav.view(screen, 108, 240, taps_only=True)
        known = {0: {"app": package, "target": 1, "rows": rows, "image": "tap.jpg"}}
        features = {
            "goal": values(b"Browse the catalog"),
            "actions": values(
                b'{"action_type":"click","x":3,"y":4}',
                b'{"action_type":"wait"}',
                b'{"action_type":"navigate_back"}',
            ),
            "step_instructions": values(b"Open the catalog", b"Wait", b"Go back"),
            "accessibility_trees": values(*[b"screen"] * 4),
            "screenshot_widths": Obj(int64_list=Obj(value=[108] * 4)),
            "screenshot_heights": Obj(int64_list=Obj(value=[240] * 4)),
            "screenshots": values(portrait, landscape, portrait, portrait),
        }
        stats = Counter()
        with (
            TemporaryDirectory() as temp,
            patch.object(nav, "parse_forest", return_value=screen),
            redirect_stdout(StringIO()) as log,
        ):
            folder = Path(temp) / "nav"
            (folder.parent / "tap.jpg").write_bytes(nav.jpeg(portrait, 108, 240))
            accepted = [
                row for row, _ in nav.extract(features, 11, known, stats, folder)
            ]
            self.assertEqual([r["step"] for r in accepted], [0, 2])
            self.assertEqual(accepted[-1]["history"][-1], {"action_type": "wait"})
            self.assertEqual(
                stats, {"considered": 3, "mismatched_screenshot_dimensions": 1}
            )
            self.assertIn("nav-11_1 (wait)", log.getvalue())
            self.assertIn("observed (240, 108)", log.getvalue())
            self.assertIn("declared (108, 240)", log.getvalue())
            features["screenshots"] = values(
                portrait, b"not an image", portrait, portrait
            )
            with self.assertRaises(UnidentifiedImageError):
                list(nav.extract(features, 11, known, Counter(), folder))
        with self.assertRaises(nav.ScreenshotSizeMismatch):
            nav.jpeg(landscape, 108, 240)

    def test_all_candidates_before_target(self):
        screen = app(pane(1, 0x102003A, 4096), control(2, "News"), field())
        _, rows = nav.view(screen, 100, 100)
        self.assertEqual(rows[0][1], "News")
        self.assertEqual(rows[1][2:4], ["field", "type focused"])
        self.assertEqual(rows[2][2:4], ["pane", "down"])
        actions = nav.available(rows, "Search for apples in the catalog")
        self.assertEqual(
            actions,
            [
                {"tool": "do", "mode": "act", "tap": 1},
                {"tool": "do", "mode": "act", "scroll": "down", "ref": 3},
                {"tool": "do", "mode": "act", "key": "back"},
                {"tool": "look", "wait": True},
                {"tool": "do", "mode": "act", "type": "apples", "ref": 2},
            ],
        )
        examples = [
            {"action_type": "click"},
            {"action_type": "scroll", "direction": "down"},
            {"action_type": "navigate_back"},
            {"action_type": "wait"},
            {"action_type": "input_text", "text": "apples"},
        ]
        for index, action in enumerate(examples):
            self.assertEqual(nav.target_index(actions, action, 1), index)
        self.assertIsNone(
            nav.target_index(actions, {"action_type": "input_text", "text": "Apples"})
        )
        self.assertIsNone(nav.target_index(actions, {"action_type": "click"}, 2))
        self.assertIsNone(nav.target_index(actions, {"action_type": "open_app"}))
        self.assertEqual(
            actions, nav.available(rows, "Search for apples in the catalog")
        )

    def test_native_directions_and_ambiguity(self):
        self.assertEqual(nav.directions(pane(1, 4096, 8192)), ["forward", "backward"])
        self.assertEqual(nav.directions(pane(1, 0x1020048, 4096)), ["left"])
        self.assertEqual(
            nav.directions(pane(1, 0x1020038, 0x1020039, 0x102003A, 0x102003B)),
            ["up", "down", "left", "right"],
        )
        self.assertEqual(
            nav.directions(pane(1, 0x1020046, 0x1020047, 0x1020048, 0x1020049)),
            ["up", "down", "left", "right"],
        )
        _, rows = nav.view(app(pane(1, 4096), pane(2, 0x102003A)), 100, 100)
        action = {"action_type": "scroll", "direction": "down"}
        self.assertIsNone(nav.target_index(nav.available(rows, "Browse"), action))
        self.assertEqual(nav.target_index(nav.available(rows[:1], "Browse"), action), 0)
        self.assertIsNone(
            nav.target_index(
                nav.available(rows, "Browse"),
                {"action_type": "scroll", "direction": "right"},
            )
        )

    def test_no_private_or_ambiguous_entry(self):
        for inputs in [
            [field(), field(9)],
            [field(text="Already entered")],
            [field(is_focused=False)],
            [field(hint_text="Bank account")],
            [field(hint_text="Username", view_id_resource_name="mail")],
            [field(actions=[])],
            [field(is_enabled=False)],
        ]:
            _, rows = nav.view(app(*inputs), 100, 100)
            choices = nav.available(rows, "Search for apples")
            self.assertEqual(choices, [nav.BACK, nav.WAIT])
        self.assertIsNone(nav.view(app(field(is_password=True)), 100, 100))

    def test_labels_from_goal_only(self):
        self.assertEqual(
            nav.literals('Find "Red carrots" or "Green beans"'),
            ["Red carrots", "Green beans"],
        )
        self.assertEqual(nav.literals("Search for puzzles on map"), ["puzzles"])
        for text in (
            'Change password to "Private"',
            "Enter 111999",
            "Find phone 1234567",
            "Search for my name",
            'Find "abc@example.org"',
            "Find https://example.org",
            "Use the field",
            "Search for a personal token",
            "Find user@site.io",
        ):
            self.assertEqual(nav.literals(text), [])

    def test_only_live_targets(self):
        hidden = pane(1, 4096)
        hidden.is_visible_to_user = False
        covered = app(field(), hidden, control(2, "Visible", left=60, right=95))
        covered.windows.append(
            Obj(window_type=2, layer=1, bounds_in_screen=rect(0, 0, 50, 100))
        )
        _, rows = nav.view(covered, 100, 100)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1], "Visible")
        covered.windows[0].is_focused = False
        self.assertIsNone(nav.view(covered, 100, 100))


class NavigationSplit(unittest.TestCase):
    def test_frozen_episodes(self):
        item = {"episode_id": 3, "app": "example.app"}
        self.assertEqual(nav.baseline_ids({"dev": [item]}, {3: "train"}), {3: "dev"})
        for groups in [
            {"train": [item], "dev": [item]},
            {"test": [item]},
            {"train": [item | {"app": "com.android.deskclock"}]},
        ]:
            with self.assertRaises(ValueError):
                nav.baseline_ids(groups, {3: "train"})


class NavigationExtension(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = self.root = Path(temp.name)
        self.folder = root / "nav"
        self.folder.mkdir()
        self.official = {
            1: "train",
            2: "train",
            3: "val",
            4: "test",
            5: "train",
            6: "train",
        }
        splits = {"train": [1, 2, 5, 6], "validation": [3], "test": [4]}
        (root / "splits.json").write_text(json.dumps(splits))
        for name in ("orig", "extra", "latest"):
            (root / name).write_bytes(name.encode())
        self.sources = {
            name: base64.b64encode(md5((root / name).read_bytes()).digest()).decode()
            for name in ("splits.json", "orig", "extra")
        }
        self.original = {k: v for k, v in self.sources.items() if k != "extra"}
        self.twenty = self.sources | {
            "latest": base64.b64encode(md5(b"latest").digest()).decode()
        }
        self.enterContext(patch.object(nav.taps, "SOURCES", self.original))
        self.enterContext(
            patch.object(
                nav.taps,
                "source_digests",
                side_effect={2: self.original, 6: self.sources, 20: self.twenty}.get,
            )
        )
        self.groups = {
            name: [self.item(eid)] for eid, name in enumerate(("train", *nav.HELD), 1)
        }
        self.added = self.item(5)
        self.write_group(root, self.groups)
        self.write_group(
            self.folder, {k: v for k, v in self.groups.items() if k != "val"}
        )
        self.extend(self.added)

    def item(self, eid):
        return {
            "id": f"nav-{eid}_0",
            "episode_id": eid,
            "step": 0,
            "app": f"app.{eid}",
            "image": f"{eid}.jpg",
            "rows": [[1, f"Button {eid}", "Button", "tap", [0, 0, 100, 200]]],
            "goal": f"Show page {eid}",
            "kind": "click",
            "actions": [{**nav.DO, "tap": 1}, nav.BACK, nav.WAIT],
            "target": 0,
        }

    def write_group(self, folder, groups, suffix=""):
        manifest = {
            "sources": {"": self.original, "6": self.sources, "20": self.twenty}[
                suffix
            ],
            "counts": {"considered": sum(map(len, groups.values()))},
            "splits": {},
        }
        for split, items in groups.items():
            data = "".join(json.dumps(item) + "\n" for item in items).encode()
            file_suffix = suffix if split == "train" else ""
            (folder / f"{split}{file_suffix}.jsonl").write_bytes(data)
            for item in items:
                (folder / item["image"]).write_bytes(item["image"].encode())
            manifest["splits"][split] = {"sha256": sha256(data).hexdigest()}
        (folder / f"manifest{suffix}.json").write_text(json.dumps(manifest))

    def extend(self, added):
        self.write_group(self.root, self.groups | {"train": [self.item(1), added]}, "6")

    def load(self):
        return nav.load_extension(self.root, self.groups, self.official, self.sources)

    def test_only_additive_files(self):
        frozen = {p: p.read_bytes() for p in self.folder.iterdir()}

        def extract(features, eid, known, stats, folder):
            self.assertEqual(eid, 5)
            self.assertEqual(known, {0: self.added})
            stats["considered"] += 3
            yield self.added, b"unique"
            yield self.added | {"goal": "  SHOW  page 2  "}, b"unique"
            yield self.added, b"4.jpg"

        with (
            patch.object(
                nav, "source_examples", return_value=[(4, {}), (5, {})]
            ) as scan,
            patch.object(nav, "extract", extract),
            redirect_stdout(StringIO()),
        ):
            nav.prepare(self.root, shards=6)
        scan.assert_called_once_with(self.root / "extra")
        self.assertTrue(all(p.read_bytes() == data for p, data in frozen.items()))
        original = self.folder / "train.jsonl"
        expanded = self.folder / "train6.jsonl"
        self.assertTrue(expanded.read_bytes().startswith(original.read_bytes()))
        manifest = json.loads((self.folder / "manifest6.json").read_text())
        self.assertEqual(manifest["counts"]["original_overlap"], 2)
        self.assertEqual(manifest["splits"]["train"]["examples"], 2)
        self.assertEqual(
            sha256(expanded.read_bytes()).hexdigest(),
            manifest["splits"]["train"]["sha256"],
        )

    def test_reject_reserved_held_apps_and_old_ids(self):
        for added in (
            self.added | {"app": "com.google.android.deskclock"},
            self.added | {"app": "app.3"},
            self.added | {"app": "app.2"},
            self.added | {"app": "app.4"},
            self.item(1),
            self.item(2),
            self.item(3),
            self.item(4),
        ):
            with self.subTest(added=added), self.assertRaises(ValueError):
                self.extend(added)
                self.load()

    def test_reject_changed_prefix_and_frozen_split(self):
        self.write_group(self.root, self.groups | {"train": [self.added]}, "6")
        with self.assertRaisesRegex(ValueError, "prefix"):
            self.load()
        self.extend(self.added)
        for path in (
            self.folder / "train.jsonl",
            self.folder / "dev.jsonl",
            self.folder / "test.jsonl",
            self.root / "val.jsonl",
            self.root / "train6.jsonl",
        ):
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "split changed"):
                self.load()
            path.write_bytes(original)

    def twenty_fixture(self):
        nav_six = {k: v for k, v in self.groups.items() if k != "val"}
        nav_six["train"] = [self.item(1), self.added]
        self.write_group(self.folder, nav_six, "6")
        screen = app(
            control(1, "Books"),
            control(2, "News", left=55, right=95),
            field(),
            pane(5, 0x102003A),
        )
        _, rows = nav.view(screen, 100, 100, taps_only=True)
        fresh = self.item(6) | {
            "app": "dev.fixture",
            "rows": rows,
            "target": 1,
            "goal": "Search for apples",
        }
        self.write_group(
            self.root, self.groups | {"train": [self.item(1), self.added, fresh]}, "20"
        )
        return screen

    def test_twenty_adds_every_supported_action_and_keeps_both_prefixes(self):
        screen = self.twenty_fixture()
        old = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.folder.iterdir()}
        duplicate = app(control(1, "Button 2", right=10, bottom=20), pane(2, 4096))
        actions = [
            {"action_type": "click", "x": 5, "y": 10},
            {"action_type": "scroll", "direction": "down"},
            {"action_type": "navigate_back"},
            {"action_type": "wait"},
            {"action_type": "input_text", "text": "apples"},
            {"action_type": "wait"},
        ]

        def values(data):
            return Obj(bytes_list=Obj(value=data))

        dimensions = Obj(int64_list=Obj(value=[100] * 7))
        features = {
            "goal": values([b"Search for apples"]),
            "actions": values([json.dumps(a).encode() for a in actions]),
            "step_instructions": values([b"synthetic step"] * 6),
            "accessibility_trees": values([b"current"] * 5 + [b"duplicate", b"final"]),
            "screenshot_widths": dimensions,
            "screenshot_heights": dimensions,
            "screenshots": values([f"frame{i}".encode() for i in range(7)]),
        }
        forests = {b"current": screen, b"duplicate": duplicate}
        with (
            patch.object(
                nav, "source_examples", return_value=[(4, {}), (6, features)]
            ) as scan,
            patch.object(nav, "parse_forest", side_effect=forests.get),
            patch.object(nav, "jpeg", side_effect=lambda data, width, height: data),
            redirect_stdout(StringIO()),
        ):
            nav.prepare(self.root, shards=20)
        scan.assert_called_once_with(self.root / "latest")
        for path, content in old.items():
            self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), content)
        manifest = json.loads((self.folder / "manifest20.json").read_text())
        full = nav.checked_split(self.folder, manifest, "train", "20")
        prefix = (self.folder / "train6.jsonl").read_bytes()
        self.assertTrue(full.startswith(prefix))
        self.assertEqual(sha256(prefix).hexdigest(), manifest["prefix_sha256"])
        self.assertEqual(manifest["counts"]["projection_overlap"], 1)
        self.assertEqual(manifest["coverage"]["scroll_directions"], {"down": 1})
        self.assertEqual(manifest["coverage"]["with_input_candidate"], 5)
        self.assertEqual(manifest["added_kinds"], dict.fromkeys(nav.KINDS, 1))
        self.assertFalse((self.folder / "images" / "nav-6_5.jpg").exists())
        additions = [json.loads(line) for line in full[len(prefix) :].splitlines()]
        self.assertEqual(len(additions), 5)
        for row in additions:
            self.assertEqual(row["episode_id"], 6)
            self.assertEqual(nav.available(row["rows"], row["goal"]), row["actions"])
            self.assertNotIn("text", row["history"][-1] if row["history"] else {})
        self.assertEqual(
            additions[-1]["actions"][additions[-1]["target"]]["type"], "apples"
        )

    def test_twenty_rejects_foreign_split_or_modified_prefix(self):
        self.twenty_fixture()

        def check():
            return nav.load_extension(
                self.root, dict(self.groups), self.official, self.twenty, 20
            )

        self.assertEqual(check()[0][0]["episode_id"], 6)
        for file in (
            self.root / "train6.jsonl",
            self.folder / "train6.jsonl",
            self.folder / "dev.jsonl",
        ):
            original = file.read_bytes()
            file.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "split changed"):
                check()
            file.write_bytes(original)
        manifest = self.root / "manifest20.json"
        actual = json.loads(manifest.read_text())
        manifest.write_text(
            json.dumps(actual | {"navigation_holdout_sha256": {"test": "changed"}})
        )
        with self.assertRaisesRegex(ValueError, "holdouts"):
            check()
        for addition in (self.item(5), self.item(2), self.item(6) | {"app": "app.4"}):
            self.write_group(
                self.root,
                self.groups | {"train": [self.item(1), self.added, addition]},
                "20",
            )
            with self.assertRaises(ValueError):
                check()

    def test_image_collision_does_not_rewrite_a_frozen_frame(self):
        path = self.folder / "1.jpg"
        original = path.read_bytes()
        stamp = path.stat().st_mtime_ns
        nav.save_image(path, original)
        self.assertEqual(path.stat().st_mtime_ns, stamp)
        with self.assertRaisesRegex(ValueError, "image changed"):
            nav.save_image(path, b"different")
        self.assertEqual(path.read_bytes(), original)

    def test_missing_tap_manifest_does_not_start_a_scan(self):
        with (
            patch.object(nav, "load_sources") as load,
            self.assertRaisesRegex(FileNotFoundError, "android_data"),
        ):
            nav.prepare(self.root, 20)
        load.assert_not_called()


class HumanEndpoints(unittest.TestCase):
    def setUp(self):
        self.before = app(
            control(1, "Sports"), control(2, "Weather", left=50, right=100)
        )
        self.after = app(
            control(1, "Sports", is_selected=True),
            control(2, "Weather", left=50, right=100),
        )
        self.goal = "Open the Sports section"
        self.item = {
            "episode_id": 7,
            "step": 0,
            "target": 1,
            "app": "dev.fixture",
            "rows": nav.view(self.before, 100, 100, taps_only=True)[1],
            "goal": self.goal,
            "instruction": "Tap the first button",
            "history": [],
            "image": "before.jpg",
        }

    def evidence(self):
        return nav.endpoint_evidence(
            nav.endpoint_view(self.before, 100, 100),
            nav.endpoint_view(self.after, 100, 100),
            self.item,
        )

    def test_visible_destination(self):
        self.assertEqual(self.evidence(), "selected")
        self.after = app(
            control(1, "Highlights"),
            control(2, "News", left=50, right=100),
            control(3, "Sports", bottom=20, is_clickable=False),
        )
        self.assertEqual(self.evidence(), "heading")
        self.after.windows[0].tree.nodes[-1].text = "News"
        self.assertIsNone(self.evidence())
        self.after.windows[0].tree.nodes[-1].text = "Sports"
        self.after.windows[0].tree.nodes[-1].is_visible_to_user = False
        self.assertIsNone(self.evidence())

    def test_reject_unchanged_or_blocked_state(self):
        for label in (
            "Try again",
            "Sign in",
            "Loading",
            "Confirm",
            "Order",
            "No results",
            "a@b.com",
        ):
            with self.subTest(label=label):
                self.after.windows[0].tree.nodes[1].text = label
                self.assertIsNone(self.evidence())
        self.after.windows[0].tree.nodes[1].text = "Weather"
        self.after.windows[0].tree.nodes[0].package_name = "another.app"
        self.assertIsNone(self.evidence())
        self.after = self.before
        self.assertIsNone(self.evidence())

    def test_matched_training_pair(self):
        def byte_values(*values):
            return Obj(bytes_list=Obj(value=values))

        sizes = Obj(int64_list=Obj(value=[100, 100]))
        features = {
            "actions": byte_values(b'{"action_type":"click","x":1,"y":10}'),
            "goal": byte_values(self.goal.encode()),
            "screenshot_widths": sizes,
            "screenshot_heights": sizes,
            "screenshots": byte_values(b"old", b"new"),
            "accessibility_trees": byte_values(b"first", b"last"),
        }
        trees = {b"first": self.before, b"last": self.after}
        with (
            TemporaryDirectory() as temp,
            patch.object(nav, "parse_forest", side_effect=trees.get),
            patch.object(nav, "jpeg", return_value=b"last JPEG"),
        ):
            root = Path(temp)
            (root / self.item["image"]).write_bytes(b"first JPEG")
            known = {0: self.item}
            first, last, pixels, evidence = nav.endpoint_pair(
                features, known, root, set()
            )
            self.assertEqual(evidence, "selected")
            self.assertEqual(first["target"], 1)
            self.assertIsNone(last["target"])
            self.assertEqual(first["goal"], last["goal"])
            self.assertEqual(first["instruction"], last["instruction"])
            self.assertEqual(last["step"], first["step"] + 1)
            self.assertEqual(len(last["history"]), 1)
            labeled = nav.taps.with_click_labels([first, last])
            self.assertEqual(labeled[-1]["history"][0]["label"], "Sports")
            for collision in nav.fingerprints(last, root, pixels) | nav.fingerprints(
                first, root
            ):
                self.assertEqual(
                    nav.endpoint_pair(features, known, root, {collision}), "overlap"
                )
            for goal in (
                "Open Sports and buy tickets",
                "Open my account",
                "Delete Sports",
            ):
                features["goal"] = byte_values(goal.encode())
                known[0] = self.item | {"goal": goal}
                self.assertEqual(
                    nav.endpoint_pair(features, known, root, set()), "ineligible_goal"
                )
            features["goal"] = byte_values(self.goal.encode())
            known[0] = self.item
            features["screenshots"] = byte_values(b"old")
            self.assertEqual(
                nav.endpoint_pair(features, known, root, set()), "unaligned_episode"
            )
            features["actions"] = byte_values(b'{"action_type":"wait"}')
            self.assertEqual(
                nav.endpoint_pair(features, known, root, set()),
                "no_grounded_last_click",
            )
