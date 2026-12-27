import copy
import unittest

from followup.transfer import variants


class TransferTests(unittest.TestCase):
    def test_control_is_shared_and_only_before_requires_abstention(self):
        source = {
            "id": "25_3",
            "goal": "Open the list.",
            "target": 7,
            "rows": [[7, "List"]],
            "history": [],
            "pixels": b"screen",
        }
        saved = copy.deepcopy(source)
        plain, before, after = variants([source])
        self.assertEqual(source, saved)
        self.assertEqual(plain["goal"], source["goal"])
        self.assertEqual([p["target"] for p in (plain, before, after)], [7, None, 7])
        self.assertEqual(len({p["id"] for p in (plain, before, after)}), 3)
        self.assertEqual(len({p["goal"] for p in (plain, before, after)}), 3)
        for item in (plain, before, after):
            for key in ("history", "rows", "pixels"):
                self.assertEqual(item[key], source[key])
