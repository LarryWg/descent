import json
import unittest
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import arrival
import consent
import curriculum
import grouped_entry
import panels
import sequences
from policy import describe


def previous_labels():
    for apps in curriculum.APPS.values():
        for app, entries in apps.items():
            yield app
            yield from (label for label, _ in entries)
    for apps in consent.APPS.values():
        for app, names in apps.items():
            yield app
            yield from names.split()
    for contexts in sequences.CONTEXTS.values():
        for context in contexts:
            yield from context[:3]
    for forms in grouped_entry.FORMS.values():
        for form in forms:
            yield form.app
            yield form.title
            yield from (label for label, _ in form.fields)

    def catalog_labels(tree):
        if isinstance(tree, dict):
            yield from tree
            tree = list(tree.values())
        if isinstance(tree, list):
            for item in tree:
                yield from catalog_labels(item)
        elif isinstance(tree, str):
            yield tree

    assets = Path(__file__).parents[1] / "training_app/src/main/assets"
    for path in assets.glob("*.json"):
        yield from catalog_labels(json.loads(path.read_text()))


def chosen(record):
    (control,) = [r for r in record["rows"] if r[0] == record["target"]]
    return control[1]


class TestArrival(unittest.TestCase):
    def test_panels_change_only_the_current_grouping(self):
        apps = []
        for split, expected in (("train", 384), ("val", 96), ("test", 96)):
            rows = list(panels.examples(split))
            self.assertEqual(len(rows), expected)
            self.assertEqual(rows, list(panels.examples(split)))
            self.assertEqual(len({r["id"] for r in rows}), expected)
            apps.append({r["app"] for r in rows})
            for i in range(0, expected, 8):
                a, b = rows[i : i + 4], rows[i + 4 : i + 8]
                self.assertEqual([r["goal"] for r in a], [r["goal"] for r in b])
                for view in (a, b):
                    self.assertEqual(sum(r["target"] is None for r in view), 2)
                    for r in view:
                        self.assertEqual(r["history"], a[0]["history"])
                        self.assertEqual(r["rows"], view[0]["rows"])
                        self.assertIn(r["target"], describe(r, full_state=True)[1])
                        if r["target"] is not None:
                            label = next(
                                row[1] for row in r["rows"] if row[0] == r["target"]
                            )
                            self.assertNotIn("automatic recording", label)
                    self.assertIsNone(view[2]["target"])
                    self.assertIsNotNone(view[3]["target"])
                self.assertEqual(a[0]["target"], b[1]["target"])
                self.assertEqual(a[1]["target"], b[0]["target"])
                self.assertNotEqual(a[0]["target"], a[1]["target"])
                changes = [
                    r[2]
                    for r, s in zip(a[0]["rows"], b[0]["rows"], strict=True)
                    if r != s
                ]
                self.assertEqual(changes, ["Spinner"])
        for a, b in combinations(apps, 2):
            self.assertFalse(a & b)

    def test_isolation_and_repeatability(self):
        names = {v.casefold() for v in previous_labels()}
        layouts = set()
        for split, size in (("train", 630), ("val", 140), ("test", 140)):
            for app in arrival.CATALOGS[split]:
                for name in [
                    app.app,
                    app.section,
                    *app.pages,
                    app.indicator,
                    *(link for link, _ in app.links),
                ]:
                    self.assertNotIn(name.casefold(), names)
                    names.add(name.casefold())
            self.assertTrue(layouts.isdisjoint(arrival.BANDS[split]))
            layouts.update(arrival.BANDS[split])
            records = list(arrival.examples(split))
            self.assertEqual(len(records), size)
            self.assertEqual(len({r["id"] for r in records}), size)
            self.assertEqual(len({describe(r)[0] for r in records}), size)
            self.assertEqual(
                records, list(arrival.examples(split, samples=size + 7))[:-7]
            )
            self.assertEqual(records[:13], list(arrival.examples(split, samples=13)))
            self.assertNotEqual(
                records[:13], list(arrival.examples(split, seed=9, samples=13))
            )
            records[0]["rows"][0][4][0] = -1
            self.assertGreater(records[1]["rows"][0][4][0], 0)

    def test_proposals_and_prompts(self):
        for split in arrival.SIZE:
            for r in arrival.examples(split):
                self.assertEqual(r["instruction"], r["goal"])
                visible = {k: r[k] for k in ("app", "goal", "history", "rows")}
                prompt, options = describe(r)
                self.assertEqual((prompt, options), describe(visible))
                self.assertIn(r["target"], options)
                if r["target"] is not None:
                    (choice,) = [row for row in r["rows"] if row[0] == r["target"]]
                    self.assertEqual(choice[3], "tap")
                    self.assertIn(choice[2], ("Button", "tab"))
                hidden = dict(
                    r,
                    tags=["sentinel"],
                    target=-1,
                    id="sentinel",
                    rows=[[10000 + i, *row[1:]] for i, row in enumerate(r["rows"])],
                )
                self.assertEqual(describe(hidden)[0], prompt)
                self.assertEqual(
                    describe(r, full_state=True)[0],
                    describe(hidden, full_state=True)[0],
                )
                boxes = [row[4] for row in r["rows"]]
                self.assertTrue(
                    all(
                        0 <= l < r <= 1000 and 0 <= t < b <= 1000
                        for l, t, r, b in boxes
                    )
                )
                for a, b in combinations(boxes, 2):
                    self.assertTrue(
                        a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]
                    )

    def test_replay_and_stop(self):
        for split, size in arrival.SIZE.items():
            apps = {c.app: c for c in arrival.CATALOGS[split]}
            examples = list(arrival.examples(split))
            coverage = Counter()
            visibility = Counter()
            slots = defaultdict(Counter)
            for start in range(0, size, 7):
                group = examples[start : start + 7]
                self.assertEqual(len({r["id"].rsplit("-", 1)[0] for r in group}), 1)
                self.assertEqual(len({r["app"] for r in group}), 1)
                catalog = apps[group[0]["app"]]
                parents, views, last = group[:3], group[3:6], group[-1]
                for phase, batch in [("parent", parents), ("destination", views)]:
                    self.assertEqual(
                        {r["tags"][1] for r in batch}, {"page", "status", "link"}
                    )
                    self.assertEqual(len({r["goal"] for r in batch}), 3)
                    for r in batch:
                        self.assertEqual(r["rows"], batch[0]["rows"])
                        self.assertEqual(r["history"], batch[0]["history"])
                        self.assertEqual(r["tags"][0], phase)
                title = chosen(parents[0])
                self.assertIn(title, catalog.pages)
                self.assertEqual(views[0]["rows"][0][1], title)
                (active,) = [
                    row[1] for row in views[0]["rows"] if "selected" in row[3].split()
                ]
                self.assertEqual(active, title)
                (status,) = [
                    row
                    for row in views[0]["rows"]
                    if row[1].startswith(catalog.indicator)
                ]
                if status[2] == "Switch":
                    self.assertIn(status[3], ("tap checked", "tap unchecked"))
                    shown = status[3] == "tap checked"
                    form = "switch"
                else:
                    self.assertEqual(status[2:4], ["TextView", ""])
                    self.assertIn(status[1].split()[-1], ("visible", "hidden"))
                    shown = status[1].endswith(" visible")
                    form = "text"
                visibility[form, shown] += 1
                coverage[title, form] += 1
                for p in parents:
                    self.assertEqual(chosen(p), title)
                    self.assertIn(title, p["goal"])
                    (view,) = [r for r in views if r["goal"] == p["goal"]]
                    self.assertEqual(view["history"], p["history"] + [title])
                    self.assertEqual(view["tags"][1:], p["tags"][1:])
                    self.assertEqual(view["tags"][2], form)
                    if catalog.indicator.lower() in p["goal"].lower():
                        self.assertEqual(view["tags"][1], "status")
                        self.assertIsNone(view["target"])
                        continue
                    hits = [
                        name
                        for name, meaning in catalog.links
                        if name in p["goal"] or meaning in p["goal"]
                    ]
                    if not hits:
                        self.assertEqual(view["tags"][1], "page")
                        self.assertIsNone(view["target"])
                        continue
                    self.assertEqual(view["tags"][1], "link")
                    self.assertEqual(hits, [chosen(view)])
                    options = describe(view)[1][1:]
                    slots[len(options)][options.index(view["target"])] += 1
                    self.assertEqual(last["goal"], p["goal"])
                    self.assertEqual(last["history"], view["history"] + hits)
                    self.assertEqual(last["rows"][0][1], hits[0])
                    self.assertEqual(last["rows"][1][1], title)
                    self.assertEqual(last["tags"], ["detail", "link", form])
                    self.assertIsNone(last["target"])
            self.assertEqual(len(coverage), size // 7)
            self.assertEqual(set(coverage.values()), {1})
            self.assertEqual(len(visibility), 4)
            self.assertLessEqual(max(visibility.values()) - min(visibility.values()), 1)
            self.assertEqual(set(slots), {4, 5})
            for width, positions in slots.items():
                self.assertEqual(len(positions), width)
                self.assertLessEqual(
                    max(positions.values()) - min(positions.values()), 1
                )
