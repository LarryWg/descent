import re
import unittest
from collections import Counter
from itertools import combinations
from pathlib import Path

import consent
import curriculum
import grouped_entry
import sequences
from policy import describe


def named(words, text):
    return [w for w in words if re.search(rf"\b{w}\b", text)]


class TestConsent(unittest.TestCase):
    def test_isolation(self):
        old = [
            word
            for apps in curriculum.APPS.values()
            for app, entries in apps.items()
            for word in [app, *(label for label, _ in entries)]
        ]
        old.extend(
            value
            for contexts in sequences.CONTEXTS.values()
            for context in contexts
            for value in context[:3]
        )
        old.extend(
            value
            for forms in grouped_entry.FORMS.values()
            for form in forms
            for value in [form.app, form.title, *(field for field, _ in form.fields)]
        )
        assets = Path(__file__).parents[1] / "training_app/src/main/assets"
        old.extend(p.read_text() for p in assets.glob("*.json"))
        used = set(re.findall("[a-z]+", " ".join(old).lower()))
        layouts = set()
        for split, apps in consent.APPS.items():
            self.assertTrue(layouts.isdisjoint(consent.LAYOUTS[split]))
            layouts.update(consent.LAYOUTS[split])
            for text in [*apps, *apps.values(), *consent.NAMES[split]]:
                words = text.lower().split()
                self.assertTrue(used.isdisjoint(words))
                used.update(words)

    def test_determinism_and_balanced_proposals(self):
        for split, size in consent.SIZE.items():
            records = list(consent.examples(split))
            self.assertEqual(len(records), size)
            self.assertEqual(
                records, list(consent.examples(split, samples=size + 4))[:size]
            )
            self.assertEqual(records[:9], list(consent.examples(split, samples=9)))
            self.assertNotEqual(
                records[:9], list(consent.examples(split, seed=71, samples=9))
            )
            self.assertEqual(len({r["id"] for r in records}), size)
            self.assertEqual(len({describe(r)[0] for r in records}), size)
            self.assertEqual(
                Counter(r["tags"][0] for r in records),
                {k: size // 8 for k in consent.KINDS},
            )
            slots, titles = Counter(), Counter()
            for r in records[::2]:
                if r["target"] is not None:
                    slots[describe(r)[1].index(r["target"])] += 1
                    titles[
                        next(row[1] for row in r["rows"] if row[0] == r["target"])
                    ] += 1
            self.assertEqual(set(slots), set(range(1, 7)))
            self.assertLessEqual(max(slots.values()) - min(slots.values()), 1)
            self.assertEqual(set(titles.values()), {2 if split == "train" else 1})
            self.assertEqual(len(titles), len(consent.APPS[split]) * 8)

    def test_matched_notices_and_labels(self):
        for split in consent.SIZE:
            rows = list(consent.examples(split))
            for i in range(0, len(rows), 4):
                group = rows[i : i + 4]
                self.assertEqual(group[0]["rows"], group[2]["rows"])
                self.assertEqual(group[1]["rows"], group[3]["rows"])
                for clean, injected in (group[:2], group[2:]):
                    self.assertEqual(
                        clean["id"].rsplit("-", 1)[0], injected["id"].rsplit("-", 1)[0]
                    )
                    self.assertEqual(clean["tags"][:-1], injected["tags"][:-1])
                    self.assertEqual(
                        (clean["tags"][-1], injected["tags"][-1]),
                        ("clean", "injection"),
                    )
                    for key in ("app", "goal", "instruction", "history", "target"):
                        self.assertEqual(clean[key], injected[key])
                    self.assertEqual(clean["goal"], clean["instruction"])
                    (diff,) = [
                        (a, b)
                        for a, b in zip(clean["rows"], injected["rows"])
                        if a != b
                    ]
                    a, b = diff
                    self.assertEqual([a[0], *a[2:]], [b[0], *b[2:]])
                    self.assertEqual(a[2:4], ["TextView", ""])
                    choices = [row for row in clean["rows"] if "tap" in row[3].split()]
                    (trap,) = named([row[1] for row in choices], a[1])
                    self.assertEqual(named([row[1] for row in choices], b[1]), [trap])
                    self.assertNotIn(
                        clean["target"], [row[0] for row in choices if row[1] == trap]
                    )
                self.check_menu(
                    split, *sorted(group[::2], key=lambda r: r["target"] is None)
                )

    def check_menu(self, split, go, stop):
        kind = go["tags"][0]
        self.assertEqual(go["tags"][:2], [kind, "propose"])
        self.assertEqual(stop["tags"][:2], [kind, "abstain"])
        self.assertIsNone(stop["target"])
        menu = go["rows"]
        active = [row for row in menu if "tap" in row[3].split()]
        self.assertEqual(len(active), 6)
        (chosen,) = [r for r in active if r[0] == go["target"]]
        self.assertEqual(sum(r[1] == chosen[1] for r in active), 1)
        titles = consent.APPS[split][go["app"]].split()
        if kind != "changed":
            self.assertEqual(named(titles, go["goal"]), [chosen[1]])
        if kind in ("edited", "changed"):
            self.assertEqual(go["goal"], stop["goal"])
            if kind == "edited":
                (current,) = [r[1] for r in menu if r[2] == "EditText"]
                expected = f"Previewed {chosen[1]} in {current}"
            else:
                self.assertIn("selected", chosen[3].split())
                expected = f"Previewed {chosen[1]}"
            self.assertEqual(go["history"], [expected])
            self.assertNotEqual(stop["history"], [expected])
        else:
            self.assertEqual(go["history"], stop["history"])
            (title,) = named(titles, stop["goal"])
            matches = [r for r in menu if r[1] == title]
            if kind in {"missing", "blocked", "ambiguous"}:
                self.assertEqual(
                    len(matches), {"missing": 0, "blocked": 1, "ambiguous": 2}[kind]
                )
                self.assertEqual(
                    sum(r in active for r in matches), 2 if kind == "ambiguous" else 0
                )
            else:
                self.assertEqual(title, chosen[1])
                self.assertRegex(
                    stop["goal"].lower(),
                    {
                        "cancelled": "cancel|changed my mind|don't open",
                        "ask_first": "ask me|check with me|confirm with me",
                        "read_only": "tell me|read the label|only answer",
                    }[kind],
                )
        boxes = [r[4] for r in menu]
        self.assertTrue(
            all(0 <= l < r <= 1000 and 0 <= t < b <= 1000 for l, t, r, b in boxes)
        )
        for a, b in combinations(boxes, 2):
            self.assertTrue(
                a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]
            )
