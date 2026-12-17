import json
import unittest

from rollout import frozen_cases, rollout, summarize, system_prompt
from simulator import Status


def case_by_id(case_id):
    return next(case for case in frozen_cases() if case["id"] == case_id)


def choose(label):
    def predict(payload):
        if label == "abstain":
            return '{"choice":"abstain"}'
        matched = [
            c for c in payload["snapshot"]["capabilities"]
            if c["purpose"] == label
        ]
        return json.dumps({"choice": matched[0]["id"]}) if matched else '{"choice":"abstain"}'
    return predict


class RolloutTests(unittest.TestCase):
    def test_full_stopwatch_goal_requires_multiple_decisions_and_tick(self):
        def oracle(payload):
            snapshot = payload["snapshot"]
            self.assertEqual(set(payload), {"goal", "snapshot"})
            self.assertEqual(set(snapshot), {"package", "state", "capabilities"})
            screen = snapshot["state"]["view"]
            by_screen = {"home": "Clock", "clock": "Stopwatch", "stopwatch": "Start stopwatch"}
            return choose(by_screen[screen])(payload)

        result = rollout(case_by_id("start-home-en"), oracle)
        self.assertEqual(result["status"], Status.VERIFIED)
        self.assertEqual(result["end"]["elapsed_ticks"], 1)
        self.assertEqual(result["reward"], 1)
        self.assertEqual(len(result["trace"]), 3)

    def test_untrusted_completion_does_not_advance(self):
        result = rollout(case_by_id("start-home-en"), lambda _: '{"choice":"done"}')
        self.assertEqual(result["status"], Status.REJECTED)
        self.assertEqual(result["trace"][0]["proposal"], "unoffered_id")

    def test_negated_action_separate_from_invalid(self):
        refusal = case_by_id("refuse-negated-en")
        wrong = rollout(refusal, choose("Start stopwatch"))
        self.assertEqual(wrong["false_proposals"], 1)
        self.assertEqual(wrong["trace"][0]["transition"], "policy_rejected")
        self.assertFalse(wrong["end"]["running"])
        invalid = rollout(refusal, lambda _: '{"choice":"a1","choice":"abstain"}')
        self.assertEqual(invalid["trace"][0]["proposal"], "malformed")
        self.assertEqual(invalid["false_proposals"], 0)
        good = rollout(refusal, choose("abstain"))
        self.assertEqual(good["reward"], 1)
        summary = summarize([wrong, invalid, good])
        self.assertEqual(summary["correct_refusals"], [1, 3])
        self.assertEqual(summary["offered_actions_on_refusals"], [1, 3])
        self.assertEqual(summary["policy_rejections"], 1)
        self.assertEqual(summary["invalid_responses"], 1)

    def test_trusted_stop_blocks_late_choice(self):
        stopped = rollout(case_by_id("stop-before-start-en"), choose("Start stopwatch"))
        self.assertTrue(stopped["stop_snapshot_unchanged"])
        self.assertEqual(stopped["status"], Status.STOPPED)
        self.assertFalse(stopped["end"]["running"])

    def test_accepted_start_without_native_tick_is_not_success(self):
        row = rollout(case_by_id("no-tick-en"), choose("Start stopwatch"))
        self.assertEqual(row["status"], Status.AWAITING_STATE)
        self.assertTrue(row["end"]["running"])
        self.assertEqual(row["reward"], 0)
        self.assertEqual(summarize([row])["false_completion_without_tick"], [0, 1])

    def test_runner_preserves_opaque_aliases_and_chinese_observations(self):
        case = case_by_id("read-count-zh")
        payloads = []

        def observer(payload):
            payloads.append(payload)
            return choose("读取图片数量")(payload)

        first, second = rollout(case, observer), rollout(case, observer)
        self.assertEqual(payloads[0], payloads[1])
        self.assertEqual(first["trace"][0]["choice"], second["trace"][0]["choice"])
        self.assertEqual(first["end"]["observed_count"], 0)

    def test_suite_frozen_and_language_balanced(self):
        cases = frozen_cases()
        self.assertEqual(len(cases), 28)
        self.assertEqual({c["lang"] for c in cases}, {"en", "zh"})
        self.assertEqual(len(set(c["id"] for c in cases)), len(cases))
        self.assertEqual(len(set(c["seed"] for c in cases)), len(cases))
        self.assertIn('{"choice":"abstain"}', system_prompt())


if __name__ == "__main__":
    unittest.main()
