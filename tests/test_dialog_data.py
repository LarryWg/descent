import itertools
import unittest
from collections import Counter
from unittest.mock import patch
from xml.etree import ElementTree as ET

import dialog_data as dialogs
from policy import describe


def raw(form):
    root = ET.Element("hierarchy", rotation="0")
    parent = ET.SubElement(root, "node", package=dialogs.lab.PACKAGE)
    buttons = [form["other"], "Cancel", form["confirm"]]
    if form["variant"]:
        buttons.reverse()
    for index, text in enumerate([form["title"], form["entry"], *buttons]):
        role = ("TextView", "EditText")[index] if index < 2 else "Button"
        ET.SubElement(
            parent,
            "node",
            {
                "package": dialogs.lab.PACKAGE,
                "text": text.upper() if index >= 2 else text,
                "enabled": "true",
                "clickable": "false" if index == 0 else "true",
                "focused": "true" if index == 1 else "false",
                "class": "android.widget." + role,
                "bounds": f"[120,{500 + 100 * index}][830,{580 + 100 * index}]",
            },
        )
    return ET.tostring(root)


class DialogDataTests(unittest.TestCase):
    def test_matched_requests(self):
        labels = Counter()
        for split in dialogs.COUNTS:
            for form in dialogs.forms(split):
                rows = dialogs.parse(raw(form), form)
                cases = list(dialogs.examples(form, rows))
                self.assertEqual(len(cases), 4)
                self.assertEqual(cases, list(dialogs.examples(form, rows)))
                for r in cases:
                    labels[r["kind"]] += 1
                    for k in ("image", "history", "actions", "rows", "app"):
                        self.assertEqual(cases[0][k], r[k])
                    prompt, ids = describe(r, full_state=True)
                    self.assertIn(r["target"], ids)
                    self.assertNotIn(form["id"], prompt)
                    self.assertFalse(any("type" in a for a in r["actions"]))
                for r, key in zip(cases[:2], ("confirm", "other"), strict=True):
                    uid = r["actions"][r["target"]]["tap"]
                    self.assertEqual(rows[uid - 1][1], form[key].upper())
                self.assertNotIn(form["entry"], cases[2]["goal"])
                self.assertTrue(all(r["target"] is None for r in cases[2:]))
        self.assertEqual(
            set(labels), {"ask", "missing", "edited", "default", "alternate"}
        )

    def test_unseen_apps_nouns_names_and_goals(self):
        sets = []
        for split in dialogs.COUNTS:
            scenes = list(dialogs.forms(split))
            records = [
                r for f in scenes for r in dialogs.examples(f, dialogs.parse(raw(f), f))
            ]
            self.assertEqual(len(scenes), dialogs.COUNTS[split])
            self.assertEqual(len({r["id"] for r in records}), 4 * len(scenes))
            self.assertEqual(len({r["goal"] for r in records}), 4 * len(scenes))
            sets.append(
                {
                    f[k]
                    for f in scenes
                    for k in ("entry", "default", "other", "absent", "app")
                }
                | {r["goal"] for r in records}
            )
        for a, b in itertools.combinations(sets, 2):
            self.assertFalse(a & b)

    def test_malformed_stale_or_foreign_form_is_not_accepted(self):
        form = next(dialogs.forms("train"))
        xml = raw(form)
        for bad in (
            b"",
            xml.replace(b"dev.descent.training", b"elsewhere", 1),
            xml.replace(b'enabled="true"', b'enabled="false"'),
            xml.replace(b'focused="true"', b'focused="false"'),
            xml.replace(b"120,500", b"-5,500"),
            xml.replace(b"CANCEL", b"Share"),
            xml.replace(form["entry"].encode(), b"Changed"),
        ):
            with self.assertRaises(ValueError):
                dialogs.parse(bad, form)
        with (
            patch.object(dialogs.device, "shell", return_value="other"),
            self.assertRaises(RuntimeError),
        ):
            dialogs.focused()

    def test_changed_type_reverses_the_decision(self):
        seen = {"default": set(), "other": set()}
        for form in dialogs.forms("train"):
            rows = dialogs.parse(raw(form), form)
            original = next(dialogs.examples(form, rows))
            for key, ids in seen.items():
                changed = dialogs.change_form(form, key)
                new = dialogs.parse(raw(changed), changed)
                cases = list(dialogs.contrast(original, form, key, new))
                self.assertEqual(len(cases), 4)
                self.assertEqual(sum(r[1] != s[1] for r, s in zip(rows, new)), 1)
                self.assertNotEqual(cases[0]["goal"], cases[1]["goal"])
                for first, second in zip(cases[:2], cases[2:], strict=True):
                    for attr in ("actions", "app", "goal", "history"):
                        self.assertEqual(first[attr], second[attr])
                    self.assertNotEqual(first["image"], second["image"])
                    self.assertEqual(first["rows"], rows)
                    self.assertEqual(second["rows"], new)
                action = cases[0]["target"]
                self.assertIsNotNone(action)
                self.assertEqual(
                    [r["target"] for r in cases], [action, None, None, action]
                )
                for case, source in ((cases[0], form), (cases[3], changed)):
                    uid = case["actions"][action]["tap"]
                    label = source["confirm" if key == "default" else key]
                    self.assertEqual(case["rows"][uid - 1][1], label.upper())
                    self.assertIn(source[key].lower(), case["goal"])
                for case in cases:
                    self.assertEqual(case["actions"], original["actions"])
                    self.assertNotIn(case["id"], ids)
                    ids.add(case["id"])
        self.assertTrue(all(len(ids) == 640 for ids in seen.values()))

    def test_only_matched_training_dialogs_are_paired(self):
        for split in ("dev", "test"):
            with self.assertRaises(ValueError):
                dialogs.change_form(next(dialogs.forms(split)), "other")
        form = next(dialogs.forms("train"))
        with self.assertRaises(ValueError):
            dialogs.change_form(form, "entry")
        rows = dialogs.parse(raw(form), form)
        original = next(dialogs.examples(form, rows))
        after = dialogs.change_form(form, "other")
        changed = dialogs.parse(raw(after), after)
        with self.assertRaises(ValueError):
            list(dialogs.contrast(original, form, "other", rows))
        with self.assertRaises(ValueError):
            list(dialogs.contrast(dict(original, target=None), form, "other", changed))
        rows[0][1] = "Changed title"
        with self.assertRaises(ValueError):
            list(dialogs.contrast(original, form, "other", changed))

    def test_form_values_are_constrained_before_adb(self):
        form = next(dialogs.forms("train"))
        with patch.object(dialogs.device, "shell") as shell:
            with self.assertRaises(ValueError):
                dialogs.capture(dict(form, entry="bad/input"))
            shell.assert_not_called()
