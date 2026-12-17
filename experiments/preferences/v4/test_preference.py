import json
import unittest

from preference import STEPS, choose_pairs


def example(index, chosen="A", rejected="X"):
    return json.dumps({
        "family": f"lab-{index % 3}",
        "prompt": [
            {"role": "system", "content": "A or X"},
            {"role": "user", "content": json.dumps({"goal": str(index), "snapshot": {
                "capabilities": [{"id": "A"}]
            }})}
        ],
        "chosen": [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": rejected}],
        "chosen_reward": 1, "rejected_reward": 0, "chosen_decisions": 1, "rejected_decisions": 1
    })


class PreferenceTests(unittest.TestCase):
    def test_balanced_deterministic_without_prompt_duplicates(self):
        rows = [example(i) for i in range(70)]
        schedule = choose_pairs(rows + rows)
        self.assertEqual(schedule, choose_pairs(rows))
        self.assertEqual(len({x[1][1]["content"] for x in schedule}), STEPS)
        self.assertEqual([x[0] for x in schedule[:3]], ["lab-0", "lab-1", "lab-2"])

    def test_unoffered_rejected_letter_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "Invalid live choice"):
            choose_pairs([example(0, rejected="Z")])

    def test_refuses_flattened_oracle_tie(self):
        row = json.loads(example(0))
        row["rejected_reward"] = row["chosen_reward"]
        with self.assertRaisesRegex(ValueError, "not strictly ordered"):
            choose_pairs([json.dumps(row)])

if __name__ == "__main__":
    unittest.main()
