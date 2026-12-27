import json
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
from unittest.mock import patch

from PIL import Image

import destinations as dest
from policy import candidates, describe
from tests.test_android_data import app, control


def text(uid, label, *, top=5, bottom=15, **changes):
    attrs = {
        "is_clickable": False,
        "class_name": "android.widget.TextView",
        "view_id_resource_name": "fixture:id/title",
    }
    return control(uid, label, 20, top, 95, bottom, **(attrs | changes))


def listing(name="Sports"):
    return app(control(1, name), control(2, "Travel", left=50, right=100))


def opened(name="Sports", **changes):
    return app(
        control(1, "Teams", left=0, top=30, right=45, bottom=90),
        control(2, "Leagues", left=55, top=30, right=100, bottom=90),
        text(3, name, **changes),
        text(
            4,
            "Browse teams",
            top=18,
            bottom=25,
            view_id_resource_name="fixture:id/subtitle",
        ),
    )


def tabs(switched):
    return app(
        control(1, "Sports", 0, 86, 45, 98, is_selected=switched),
        control(2, "Travel", 55, 86, 100, 98, is_selected=not switched),
        control(3, "Explore", 20, 20, 80, 70),
    )


def observation(forest):
    return dest.observe(forest, 100, 100)


def source(screen, step=0):
    return {
        "id": f"1_{step}",
        "app": screen.app,
        "episode_id": 1,
        "step": step,
        "goal": "Browse sections",
        "instruction": "Go further",
        "rows": screen.controls,
        "history": [],
        "target": 1,
        "image": f"{step}.jpg",
    }


def picture(shade):
    stream = BytesIO()
    Image.new("RGB", (100, 100), shade).save(stream, format="PNG")
    return stream.getvalue()


class DestinationEvidence(unittest.TestCase):
    def test_static_heading_is_noninteractive_context(self):
        before, after = observation(listing()), observation(opened())
        item = source(before)
        self.assertEqual(dest.evidence(item, before, after), "heading")
        self.assertEqual([row[1] for row in after.text], ["Sports", "Browse teams"])
        self.assertEqual(candidates(after.rows), [None, 1, 2])
        row = dest.record(item, after, 1, "Open Sports.", None, "after", "heading")
        self.assertEqual(
            describe(row),
            describe(row | {"target": 1, "pair": "other", "evidence": "tab"}),
        )
        self.assertIn("Sports", describe(row)[0])
        self.assertEqual(row["history"], [])

    def test_not_just_matching_text(self):
        before = observation(listing())
        for invalid in (
            opened("Sports news"),
            opened(top=45, bottom=55),
            opened(view_id_resource_name="fixture:id/item_title"),
            opened(is_clickable=True),
            opened(is_visible_to_user=False),
            opened(is_password=True),
            opened("Loading"),
        ):
            self.assertIsNone(
                dest.evidence(source(before), before, observation(invalid))
            )
        page = opened()
        page.windows[0].tree.nodes[0].child_ids = [3]
        self.assertIsNone(dest.evidence(source(before), before, observation(page)))
        page = opened()
        page.windows[0].tree.nodes[0].package_name = "another.app"
        self.assertIsNone(dest.evidence(source(before), before, observation(page)))
        page = opened()
        page.windows[0].tree.nodes[1].text = "Sports"
        self.assertIsNone(dest.evidence(source(before), before, observation(page)))

    def test_preexisting_heading_disqualifies_transition(self):
        page = listing()
        page.windows[0].tree.nodes.append(text(5, "Sports"))
        before = observation(page)
        self.assertIsNone(dest.evidence(source(before), before, observation(opened())))

    def test_tab_requires_selection_transfer(self):
        before, after = observation(tabs(False)), observation(tabs(True))
        self.assertEqual(dest.evidence(source(before), before, after), "tab")
        after.controls[1][3] = "tap selected"
        self.assertIsNone(dest.evidence(source(before), before, after))
        after.controls[1][3] = "tap"
        after.controls[0][4] = [200, 500, 600, 600]
        self.assertIsNone(dest.evidence(source(before), before, after))

    def test_unsafe_or_generic_targets(self):
        for name in (
            "Buy",
            "Search",
            "Send",
            "My profile",
            "Account",
            "Settings",
            "Transfer",
            "Share",
            "Phone",
            "Fixture",
            "Travel",
        ):
            self.assertIsNone(dest.safe_target(source(observation(listing(name)))))
        item = source(observation(listing()))
        self.assertIsNone(dest.safe_target(item | {"app": "com.android.settings"}))
        self.assertIsNone(
            dest.safe_target(item | {"history": [{"app_name": "Sports"}]})
        )

    def test_panel_change_excludes_status_bar(self):
        first = picture("white")
        self.assertFalse(dest.changed_panel(first, first))
        self.assertTrue(dest.changed_panel(first, picture("black")))


class DestinationEpisode(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pages = {b"before": listing(), b"after": opened()}
        self.enterContext(
            patch.object(dest.nav, "parse_forest", side_effect=self.pages.get)
        )
        self.known = {
            0: source(observation(self.pages[b"before"])),
            1: source(observation(self.pages[b"after"]), 1),
        }
        self.first = picture("white")
        self.last = picture("black")
        (self.root / "0.jpg").write_bytes(dest.nav.jpeg(self.first, 100, 100))

        def values(*items):
            return Obj(bytes_list=Obj(value=items))

        dims = Obj(int64_list=Obj(value=[100] * 3))
        self.features = {
            "actions": values(
                json.dumps({"action_type": "click", "x": 20, "y": 50}).encode(),
                json.dumps({"action_type": "click", "x": 20, "y": 50}).encode(),
            ),
            "screenshots": values(self.first, self.last, self.first),
            "accessibility_trees": values(b"before", b"after", b"last"),
            "screenshot_widths": dims,
            "screenshot_heights": dims,
        }

    def run_extract(self, blocked=(), goals=()):
        return list(
            dest.episode(
                self.features,
                self.known,
                self.root,
                set(blocked),
                set(goals),
                Counter(),
            )
        )

    def test_balanced_pair_and_continue(self):
        ((a, b, first, last, c),) = self.run_extract()
        self.assertEqual(a["goal"], b["goal"])
        self.assertEqual(a["target"], 1)
        self.assertIsNone(b["target"])
        self.assertEqual((c["target"], c["goal"]), (1, "Tap Teams."))
        self.assertEqual(c["rows"], b["rows"])
        self.assertEqual(c["image"], b["image"])
        self.assertEqual(self.run_extract(goals=[dest.launch.normalize(a["goal"])]), [])
        for row, image in ((a, first), (b, last)):
            for digest in dest.taps.fingerprints(row, None, image):
                self.assertEqual(self.run_extract(blocked=[digest]), [])
            for digest in dest.taps.projected_rows(row):
                self.assertEqual(self.run_extract(blocked=[digest]), [])
        self.assertIsNone(self.run_extract(goals=["tap teams"])[0][-1])

    def prior_data(self, target):
        earlier = self.root / "destinations"
        earlier.mkdir()
        old = self.known[0] | {"episode_id": 90, "target": target}
        name = old["rows"][target - 1][1]
        goal = f"Open {name}."
        rows = [
            dest.record(
                old, observation(listing()), 0, goal, target, "before", "heading"
            ),
            dest.record(
                old, observation(opened(name)), 1, goal, None, "after", "heading"
            ),
        ]
        info = dest.taps.save_records(earlier / "train.jsonl", rows)
        manifest = {
            "sources": dest.taps.source_digests(6),
            "pairs": 1,
            "splits": {"train": info},
        }
        (earlier / "manifest.json").write_text(json.dumps(manifest))
        return old

    def test_expansion_only_new_training_episodes(self):
        for old_target, expected in ((1, 0), (2, 1)):
            with self.subTest(old_target=old_target), TemporaryDirectory() as sub:
                root = Path(sub)
                (root / "0.jpg").write_bytes((self.root / "0.jpg").read_bytes())
                with patch.object(self, "root", root):
                    old = self.prior_data(old_target)
                    prior = root / "destinations" / "train.jsonl"
                    frozen = prior.read_bytes()
                    (root / "manifest20.json").write_text("{}")
                    (root / "train20.jsonl").write_bytes(b"test taps")
                    sources = dest.taps.source_digests(6) | {"new": "new"}
                    groups = {"train": [old], "dev": [], "val": [], "test": []}
                    with (
                        patch.object(
                            dest.nav, "load_sources", return_value=(sources, groups, {})
                        ),
                        patch.object(
                            dest.nav,
                            "load_extension",
                            return_value=(list(self.known.values()), None, None, None),
                        ),
                        patch.object(
                            dest.taps, "frozen_screens", return_value=(set(), set(), {})
                        ) as holds,
                        patch.object(
                            dest.nav,
                            "source_examples",
                            return_value=[(90, {}), (1, self.features)],
                        ) as scan,
                        redirect_stdout(StringIO()),
                    ):
                        dest.prepare(root, 20)
                    scan.assert_called_once_with(root / "new")
                    holds.assert_called_once_with(root, groups, True, projections=True)
                    self.assertEqual(prior.read_bytes(), frozen)
                    folder = root / "destinations20"
                    manifest = json.loads((folder / "manifest.json").read_text())
                    self.assertEqual(manifest["pairs"], expected)
                    self.assertEqual(
                        manifest["splits"]["continue"]["examples"], expected
                    )
                    rows = [
                        json.loads(line)
                        for line in dest.taps.checked_split(
                            folder, manifest, "train"
                        ).splitlines()
                    ]
                    self.assertEqual(len(rows), expected * 2)
                    if expected:
                        self.assertEqual([r["episode_id"] for r in rows], [1, 1])
                        self.assertEqual([r["target"] for r in rows], [1, None])
                        self.assertTrue(
                            all((folder / r["image"]).is_file() for r in rows)
                        )

    def test_expansion_checks_six_shard_training_and_prefix(self):
        old = self.prior_data(1)
        self.assertEqual(
            dest.earlier_destinations(self.root, [old]), {("dev.fixture", "sports")}
        )
        with self.assertRaisesRegex(ValueError, "outside"):
            dest.earlier_destinations(self.root, [])
        (self.root / "destinations" / "train.jsonl").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "split changed"):
            dest.earlier_destinations(self.root, [old])
        with self.assertRaisesRegex(FileNotFoundError, "android_data"):
            dest.prepare(self.root, 20)

    def test_stale_click_and_image(self):
        self.features["actions"].bytes_list.value = (
            b'{"action_type":"click","x":75,"y":60}',
            self.features["actions"].bytes_list.value[1],
        )
        with self.assertRaisesRegex(ValueError, "grounds"):
            self.run_extract()
        (self.root / "0.jpg").write_bytes(b"unexpected")
        self.features["actions"].bytes_list.value = (
            b'{"action_type":"click","x":20,"y":60}',
            self.features["actions"].bytes_list.value[1],
        )
        with self.assertRaisesRegex(ValueError, "differs"):
            self.run_extract()
