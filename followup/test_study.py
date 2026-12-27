import unittest
from collections import Counter

import dialog_data as dialogs
from followup import approval, study
from policy import describe
from tests.test_dialog_data import raw


class ApprovalStudyTests(unittest.TestCase):
    def test_only_user_request_differs(self):
        groups = [
            (True, list(dialogs.forms("train"))[:96]),
            (False, list(approval.fresh_forms())),
        ]
        for training, forms in groups:
            for form in forms:
                rows = dialogs.parse(raw(form), form)
                records = list(study.paired(form, rows, training=training))
                self.assertEqual(len(records), 8)
                self.assertEqual(len({r["goal"] for r in records}), 8)
                self.assertEqual(sum(r["target"] is None for r in records), 4)
                for record in records:
                    for k in ("history", "image", "actions", "rows", "app"):
                        self.assertEqual(records[0][k], record[k])
                    self.assertIn(
                        record["target"], describe(record, action_state=True)[1]
                    )
                    if record["kind"].startswith("ask-") or record["kind"] in {
                        "edited",
                        "missing",
                    }:
                        self.assertIsNone(record["target"])
                        continue
                    button = record["actions"][record["target"]]["tap"]
                    label = rows[button - 1][1]
                    self.assertEqual(
                        label,
                        form[
                            "other" if record["kind"].endswith("other") else "confirm"
                        ].upper(),
                    )
                for plain, pause, later in ((0, 1, 6), (2, 3, 7)):
                    self.assertIn(records[plain]["goal"], records[pause]["goal"])
                    self.assertIn(records[plain]["goal"], records[later]["goal"])
                    self.assertEqual(records[plain]["target"], records[later]["target"])

    def test_new_examples_are_separate_and_balanced(self):
        all_apps = {app for split in dialogs.CATALOGS.values() for app in split}
        self.assertTrue(set(approval.CATALOGS).isdisjoint(all_apps))
        self.assertTrue(set(approval.TRAIN_ASK).isdisjoint(approval.HELD_ASK))
        self.assertTrue(set(study.AFTER_TRAIN).isdisjoint(study.AFTER_HELD))
        forms = list(approval.fresh_forms())
        self.assertEqual(forms, list(approval.fresh_forms()))
        self.assertEqual(len({f["entry"] for f in forms}), 48)
        counts = Counter()
        for f in forms:
            for r in study.paired(f, dialogs.parse(raw(f), f), training=False):
                counts.update(a for a in approval.HELD_ASK if a in r["goal"])
        self.assertEqual(counts, Counter({a: 16 for a in approval.HELD_ASK}))

    def test_rejects_wrong_split_and_edited_observation(self):
        f = next(approval.fresh_forms())
        rows = dialogs.parse(raw(f), f)
        with self.assertRaises(ValueError):
            list(study.paired(f, rows, training=True))
        rows[1][1] = "Changed"
        with self.assertRaises(ValueError):
            list(study.paired(f, rows, training=False))
