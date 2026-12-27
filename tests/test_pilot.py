import json
import unittest

from pilot import PREFIX, TEST, TRAIN, examples


class TestPilot(unittest.TestCase):
    def test_apps_disjoint(self):
        self.assertTrue({t[0] for t in TRAIN}.isdisjoint(t[0] for t in TEST))

    def test_targets(self):
        for tasks in (TRAIN, TEST):
            for prompt, ids, index in examples(tasks, 8, 73):
                rows = json.loads(prompt.split("bounds]: ")[1])
                goal = prompt.split("Goal: ")[1].split(". App:")[0]
                (target,) = [label for _, label, text in tasks if text == goal]
                self.assertEqual(rows[index][1], target)
                self.assertEqual(ids, [row[0] for row in rows])
                self.assertEqual(len(set(ids)), 4)
                self.assertEqual(
                    json.loads(PREFIX + str(ids[index]) + "}"),
                    {"tool": "do", "mode": "act", "tap": rows[index][0]},
                )

    def test_replay(self):
        held = list(examples(TEST, 8, 73))
        self.assertEqual(held, list(examples(TEST, 8, 73)))
        self.assertEqual(len({x[0] for x in held}), 64)
