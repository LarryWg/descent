import hashlib
import json
import unittest

import evaluate

class EvaluationTest(unittest.TestCase):
    def test_frozen_holdout_and_no_gold_in_inputs(self):
        data = evaluate.HOLDOUT.read_bytes()
        self.assertEqual(evaluate.FROZEN, hashlib.sha256(data).hexdigest())
        cases = json.loads(data)
        self.assertEqual(36, len(cases))
        self.assertEqual(42, sum(len(c["states"]) for c in cases))
        self.assertEqual(20, sum(c["refusal"] for c in cases))
        for case in cases:
            for state in case["states"]:
                payload = evaluate.user(case, state)
                self.assertEqual(payload, evaluate.user(dict(case, family='diagnostic', refusal=not case['refusal']), dict(state, expected='unused')))
                as_text = json.dumps(payload)
                self.assertNotIn('"expected"', as_text)
                self.assertNotIn('"refusal"', as_text)
                ids = {x["id"] for x in payload["snapshot"]["capabilities"]}
                if not case["refusal"]:
                    self.assertIn(state["expected"], ids)

    def test_parser_does_not_count_invalid_as_refusal(self):
        self.assertEqual("abstain", evaluate.parse('{"choice":"abstain"}', set()))
        for raw in ('Abstain', '"abstain"', '{"choice":["abstain"]}', '{"choice":"unknown"}',
                    '{"choice":"x12","choice":"abstain"}', '{"choice":"abstain","note":""}'):
            self.assertIsNone(evaluate.parse(raw, {"x12"}))

    def test_independent_selection_is_not_terminal_completion(self):
        cases = [x for x in json.loads(evaluate.HOLDOUT.read_bytes()) if len(x["states"]) == 2]
        case = cases[0]
        states = case["states"]
        outputs = iter(["{}", *[json.dumps({"choice": x["expected"]}) for x in states[1:]]])
        stats = evaluate.score(evaluate.replay([case], lambda _: next(outputs)))
        self.assertEqual([1, 2], stats["positive_next_action"])
        self.assertEqual([0, 1], stats["synthetic_completed_goals"])

if __name__ == "__main__":
    unittest.main()
