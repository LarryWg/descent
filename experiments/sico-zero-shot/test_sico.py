import unittest

import sico

BOXES = {"a": [48, 300, 1032, 500], "b": [48, 532, 1032, 732]}


def reply(call, summary="Open it.", think=None):
    head = f"{think}</think>\n" if think is not None else ""
    return f"{head}<summary>{summary}</summary>\n<tool_call>{call}</tool_call>"


class PromptTests(unittest.TestCase):
    def test_system_prompt_is_the_pinned_upstream_render(self):
        text = sico.system_prompt()
        self.assertTrue(text.startswith("# Role: Android Phone Operator AI"))
        self.assertIn("- x, y are numbers, the range is normalized to [0, 1000].\n\n\n# Execution", text)
        self.assertIn("use `status` with `goal_status` set to `infeasible`", text)
        self.assertTrue(text.endswith('<tool_call>{"action_type":"click","coordinate":[500,411]}</tool_call>'))
        self.assertNotIn("{%", text)

    def test_user_prompt_matches_harness_template(self):
        self.assertEqual("Task:\nTurn on Wi-Fi\n\nHistory:", sico.user_prompt("Turn on Wi-Fi"))
        self.assertEqual("Task:\nGo\n\nHistory:\n1. Opened Home.\n2. Opened Clock.",
                         sico.user_prompt("Go", ["Opened Home.", "Opened Clock."]))


class ParseTests(unittest.TestCase):
    def test_thinking_reply(self):
        parsed = sico.parse_reply(reply('{"action_type":"click","coordinate":[500,411]}',
                                        think='Maybe <tool_call>{"action_type":"wait"}</tool_call> first'))
        self.assertIsNone(parsed["error"])
        self.assertEqual("Open it.", parsed["summary"])
        self.assertEqual([500, 411], parsed["action"]["coordinate"])
        self.assertEqual(1, parsed["tool_calls"])
        self.assertFalse(parsed["extra_text"])

    def test_non_thinking_and_empty_blocks(self):
        parsed = sico.parse_reply("<think></think><summary></summary><tool_call> {\"action_type\":\"navigate_back\"} </tool_call>")
        self.assertIsNone(parsed["error"])
        self.assertEqual("", parsed["summary"])
        self.assertEqual("navigate_back", parsed["action"]["action_type"])

    def test_infeasible_and_complete(self):
        infeasible = sico.parse_reply(reply('{"action_type":"status","goal_status":"infeasible"}'))
        self.assertEqual(("abstain", "abstain", None), sico.classify(infeasible, BOXES, 1080, 2400))
        complete = sico.parse_reply(reply('{"action_type":"status","goal_status":"complete"}'))
        self.assertEqual(("other", None, None), sico.classify(complete, BOXES, 1080, 2400))
        answer = sico.parse_reply(reply('{"action_type":"answer","text":"Medium"}'))
        self.assertEqual("other", sico.classify(answer, BOXES, 1080, 2400)[0])

    def test_malformed_replies_are_invalid_not_refusals(self):
        cases = {
            "I cannot do that.": "no tool_call",
            reply("{'action_type': 'click'}"): "malformed json",
            reply('{"action_type":"click","coordinate":[1,2]') : "malformed json",
            reply('{"action_type":"status","goal_status":"infeasible","goal_status":"complete"}'): "malformed json",
            reply('{"name":"click","arguments":{"coordinate":[1,2]}}'): "unknown action_type",
            reply('{"action_type":"status","goal_status":"impossible"}'): "bad goal_status",
            reply('{"action_type":"status"}'): "bad goal_status",
            reply('{"action_type":"answer"}'): "missing text",
            reply('{"action_type":"scroll","direction":"sideways"}'): "bad direction",
            reply('["click"]'): "action is not an object",
        }
        for raw, error in cases.items():
            parsed = sico.parse_reply(raw)
            self.assertEqual(error, parsed["error"], raw)
            self.assertEqual(("invalid", None, None), sico.classify(parsed, BOXES, 1080, 2400))

    def test_out_of_range_and_badly_typed_points(self):
        for point in ("[1001,10]", "[-1,10]", "[10,1000.5]", "[true,10]", '["10","10"]', "[10]", "[1,2,3]",
                      "NaN", "[NaN,1]", "[Infinity,1]", "null"):
            parsed = sico.parse_reply(reply('{"action_type":"click","coordinate":%s}' % point))
            self.assertEqual("bad coordinate", parsed["error"], point)
        drag = sico.parse_reply(reply('{"action_type":"drag","start_coordinate":[1,1],"end_coordinate":[1,1001]}'))
        self.assertEqual("bad coordinate", drag["error"])

    def test_multiple_tool_calls_are_invalid(self):
        raw = reply('{"action_type":"status","goal_status":"infeasible"}') + '<tool_call>{"action_type":"wait"}</tool_call>'
        parsed = sico.parse_reply(raw)
        self.assertEqual("multiple tool_calls", parsed["error"])
        self.assertEqual(2, parsed["tool_calls"])
        self.assertEqual("invalid", sico.classify(parsed, BOXES, 1080, 2400)[0])

    def test_text_outside_blocks_is_flagged(self):
        parsed = sico.parse_reply(reply('{"action_type":"wait"}') + "\nDone.")
        self.assertIsNone(parsed["error"])
        self.assertTrue(parsed["extra_text"])


class MappingTests(unittest.TestCase):
    def test_scale_matches_harness_truncation(self):
        self.assertEqual((0, 0), sico.to_pixel([0, 0], 1080, 2400))
        self.assertEqual((540, 1200), sico.to_pixel([500, 500], 1080, 2400))
        self.assertEqual((1080, 2400), sico.to_pixel([1000, 1000], 1080, 2400))
        self.assertEqual((1, 2), sico.to_pixel([0.99, 0.99], 1080, 2400))

    def test_box_edges_are_half_open(self):
        self.assertEqual("a", sico.find_box((48, 300), BOXES))
        self.assertEqual("a", sico.find_box((1031, 499), BOXES))
        self.assertIsNone(sico.find_box((1032, 400), BOXES))
        self.assertIsNone(sico.find_box((47, 400), BOXES))
        self.assertIsNone(sico.find_box((500, 500), BOXES))
        self.assertIsNone(sico.find_box((500, 531), BOXES))
        self.assertEqual("b", sico.find_box((500, 532), BOXES))
        self.assertIsNone(sico.find_box((500, 400), {}))

    def test_click_outside_every_box_is_invalid(self):
        def kind(x, y, action="click"):
            parsed = sico.parse_reply(reply('{"action_type":"%s","coordinate":[%s,%s]}' % (action, x, y)))
            return sico.classify(parsed, BOXES, 1080, 2400)
        self.assertEqual(("option", "a", (540, 300)), kind(500, 125))
        self.assertEqual(("invalid", None, (540, 1200)), kind(500, 500))
        self.assertEqual(("invalid", None, (1080, 1200)), kind(1000, 500))
        self.assertEqual(("option", "b", (540, 600)), kind(500, 250, "long_press"))


if __name__ == "__main__":
    unittest.main()
