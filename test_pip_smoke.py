import base64
import json
import tempfile
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import Mock, patch

import pip_smoke as smoke
from device_eval import CLOCK, Screen

ROWS = [
    [16, "Stopwatch", "tab", "tap", [580, 10, 800, 90]],
    [25, "Timer", "tab", "tap", [350, 10, 580, 90]],
    [42, "Start", "Button", "tap"],
    [78, "Clock", "tab", "selected"],
]
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def body(pixels=None, **overrides):
    data = {"goal": smoke.GOAL, "app": "Clock", "screen": ROWS, **overrides}
    content = json.dumps(data)
    if pixels is not None:
        content = [
            {"type": "text", "text": content},
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png\x3bbase64,"
                    + base64.b64encode(pixels).decode()
                },
            },
        ]
    return {
        "model": smoke.MODEL,
        "stream": True,
        "messages": [{"role": "user", "content": content}],
    }


def exchange(port, path, data=None):
    client = HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        if data is None:
            client.request("GET", path)
        else:
            client.request(
                "POST",
                path,
                json.dumps(data).encode(),
                {"Content-Type": "application/json"},
            )
        reply = client.getresponse()
        return reply.status, reply.read()
    finally:
        client.close()


class PipSmokeTest(unittest.TestCase):
    def test_no_tap_cases_never_dispatch_a_proposal(self):
        for case in smoke.NO_TAP:
            request = body(PNG, goal=smoke.GOALS[case])
            for choice, reason in [(16, "blocked"), (None, "abstained")]:
                bridge = smoke.Bridge(Mock(return_value=choice), True, case)
                self.assertEqual(bridge.reply(request), smoke.STOP)
                self.assertEqual(bridge.info["reason"], reason)
                self.assertIsNone(bridge.pending)
                self.assertEqual(bridge.reply(request), smoke.STOP)
                bridge.policy.assert_called_once()
        with self.assertRaises(ValueError):
            smoke.Bridge(Mock(), True, "other")

    def test_timer_needs_matching_goal_and_zero_readout(self):
        policy = Mock(side_effect=[25, None])
        bridge = smoke.Bridge(policy, True, "timer")
        request = {"goal": smoke.GOALS["timer"]}
        self.assertEqual(bridge.reply(body(PNG, **request))["tap"], 25)
        after = body(PNG, screen=[[61, "Timer", "tab", "selected"]], **request)
        self.assertEqual(bridge.reply(after)["proof"], [61])
        self.assertEqual(smoke.Bridge(Mock(), True, "timer").reply(body()), smoke.STOP)
        for seconds, selected, expected in (
            ("00", "true", True),
            ("01", "true", False),
            ("00", "false", False),
        ):
            xml = (
                f'<hierarchy rotation="0"><node package="{CLOCK}">'
                f'<node text="Timer" selected="{selected}"/>'
                f'<node resource-id="timer_setup_time" text="00h 00m {seconds}s"/>'
                "</node></hierarchy>"
            )
            self.assertEqual(
                smoke.reached("timer", Screen(xml.encode(), CLOCK)), expected
            )

    def test_finish_requires_new_selected_row_and_policy_stop(self):
        result = [[95, "Stopwatch", "tab", "selected"], [42, "Start", "Button", "tap"]]
        policy = Mock(side_effect=[16, None])
        bridge = smoke.Bridge(policy, True)
        self.assertEqual(bridge.reply(body(PNG))["tap"], 16)
        answer = bridge.reply(body(PNG, screen=result))
        self.assertEqual(
            answer, {"tool": "finish", "done": "Stopwatch is selected.", "proof": [95]}
        )
        self.assertTrue(bridge.info["result_stop"])
        self.assertEqual(bridge.info["image_bytes"], len(PNG))
        self.assertEqual(bridge.info["result_image_bytes"], len(PNG))
        self.assertEqual(bridge.reply(body(PNG, screen=result)), smoke.STOP)
        self.assertEqual(policy.call_count, 2)

        for response in (
            body(screen=ROWS),
            body(screen=result + [[91, "Stopwatch", "tab", "selected"]]),
            body(screen=[[95, "Timer", "tab", "selected"]]),
            body(screen=[[95, "Stopwatch", "TextView", "selected"]]),
            body(screen=result, app="Files"),
            body(screen=result, goal="Show a different tab"),
        ):
            policy = Mock(return_value=16)
            bridge = smoke.Bridge(policy, True)
            self.assertEqual(bridge.reply(body())["tap"], 16)
            self.assertEqual(bridge.reply(response), smoke.STOP)
            self.assertEqual(bridge.reply(body(screen=result)), smoke.STOP)
            self.assertEqual(policy.call_count, 1)

        policy = Mock(side_effect=[16, 42])
        bridge = smoke.Bridge(policy, True)
        self.assertEqual(bridge.reply(body())["tap"], 16)
        self.assertEqual(bridge.reply(body(screen=result)), smoke.STOP)
        self.assertFalse(bridge.info["result_stop"])

    def test_actual_http_catalog_and_one_non_oracle_tap(self):
        policy = Mock(return_value=25)
        bridge = smoke.Bridge(policy, True)
        with smoke.serve(bridge) as (port, prefix):
            path = f"/{prefix}/v1"
            self.assertEqual(exchange(port, "/v1/models")[0], 404)
            status, raw = exchange(port, path + "/models")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(raw)["data"], [{"id": smoke.MODEL}])
            for proposal in [{"tool": "do", "mode": "act", "tap": 25}, smoke.STOP]:
                status, raw = exchange(
                    port,
                    path + "/chat/completions",
                    body(PNG, target=16, experience="ignore", lastResult="ignore"),
                )
                self.assertEqual(status, 200)
                (choice,) = json.loads(raw)["choices"]
                self.assertEqual(choice["finish_reason"], "stop")
                self.assertEqual(choice["message"]["role"], "assistant")
                self.assertEqual(json.loads(choice["message"]["content"]), proposal)
        policy.assert_called_once_with(
            {
                "app": CLOCK,
                "goal": smoke.GOAL,
                "rows": ROWS,
                "history": [],
                "pixels": PNG,
            }
        )
        self.assertTrue(bridge.info["image"])

    def test_follow_up_observation_uses_a_fresh_http_connection(self):
        policy = Mock(side_effect=[16, None])
        bridge = smoke.Bridge(policy, True)
        with smoke.serve(bridge) as (port, prefix):
            client = HTTPConnection("127.0.0.1", port, timeout=3)
            try:
                after = [[61, "Stopwatch", "tab", "selected"]]
                responses = []
                for rows in (ROWS, after):
                    client.request(
                        "POST",
                        f"/{prefix}/v1/chat/completions",
                        json.dumps(body(PNG, screen=rows)).encode(),
                    )
                    reply = client.getresponse()
                    self.assertEqual(reply.status, 200)
                    self.assertEqual(reply.getheader("Connection"), "close")
                    self.assertTrue(reply.will_close)
                    message = json.loads(reply.read())["choices"][0]["message"]
                    responses.append(json.loads(message["content"]))
            finally:
                client.close()
        self.assertEqual(responses[0]["tap"], 16)
        self.assertEqual(responses[1]["proof"], [61])
        self.assertEqual(bridge.info["http_status"], [200, 200])
        self.assertTrue(bridge.info["result_stop"])

    def test_no_screen_gets_at_most_one_look(self):
        policy = Mock(return_value=16)
        bridge = smoke.Bridge(policy, False)
        unseen = body()
        unseen["messages"][0]["content"] = json.dumps({"goal": smoke.GOAL})
        self.assertEqual(bridge.reply(unseen), {"tool": "look", "picture": False})
        self.assertEqual(bridge.reply(unseen), smoke.STOP)
        self.assertEqual(bridge.reply(body()), smoke.STOP)
        policy.assert_not_called()

    def test_missing_pixels_remain_missing(self):
        policy = Mock(return_value=None)
        bridge = smoke.Bridge(policy, True)
        self.assertEqual(bridge.reply(body()), smoke.STOP)
        self.assertEqual(bridge.info["reason"], "abstained")
        self.assertNotIn("pixels", policy.call_args.args[0])

    def test_frame_refresh_requires_an_explicit_retry_reason(self):
        for message in (
            "Protected view. Use rows only.",
            "Screen images are off. Use rows only.",
        ):
            policy = Mock(return_value=None)
            bridge = smoke.Bridge(policy, True)
            self.assertEqual(bridge.reply(body(imageUnavailable=message)), smoke.STOP)
            self.assertNotIn("image_unavailable", policy.call_args.args[0])
        pending = body(
            imageUnavailable="No current frame. Use rows or wait for the view to settle."
        )
        policy = Mock(return_value=None)
        bridge = smoke.Bridge(policy, True)
        self.assertTrue(bridge.reply(pending)["wait"])
        policy.assert_not_called()
        self.assertEqual(bridge.reply(body(PNG)), smoke.STOP)
        self.assertTrue(bridge.info["image"])
        bridge = smoke.Bridge(policy, True)
        self.assertTrue(bridge.reply(pending)["picture"])
        self.assertEqual(bridge.reply(pending), smoke.STOP)

    def test_layout_tab_with_read_only_caption(self):
        current = [
            [7, "Stopwatch", "LinearLayout", "tap"],
            [8, "STOPWATCH", "TextView", ""],
        ]
        selected = [
            [3, "Stopwatch", "LinearLayout", "selected"],
            [4, "STOPWATCH", "TextView", "selected"],
        ]
        policy = Mock(side_effect=[7, None])
        bridge = smoke.Bridge(policy, False)
        self.assertEqual(bridge.reply(body(screen=current))["tap"], 7)
        self.assertEqual(bridge.reply(body(screen=selected))["proof"], [3])

    def test_scope_and_malformed_inputs_do_not_invoke_policy(self):
        policy = Mock()
        for request in [
            body(goal="Open another app"),
            body(app="Files"),
            body(foregroundPanel=True),
            body(screen=[[], []]),
            body(screen=ROWS + [ROWS[0]]),
            body(b"bad"),
            {},
        ]:
            self.assertEqual(smoke.Bridge(policy, True).reply(request), smoke.STOP)
        self.assertEqual(smoke.Bridge(policy, False).reply(body(PNG)), smoke.STOP)
        policy.assert_not_called()

    def test_reject_invalid_or_ambiguous_proposals(self):
        for uid in [True, 42, 78, 0, "16", 10000]:
            self.assertEqual(
                smoke.Bridge(Mock(return_value=uid), True).reply(body()), smoke.STOP
            )
        duplicate = ROWS + [[91, "STOPWATCH", "tab", "tap"]]
        self.assertEqual(
            smoke.Bridge(lambda _: 16, True).reply(body(screen=duplicate)), smoke.STOP
        )

    def test_instrumentation_is_scoped_and_never_approves(self):
        with patch.object(smoke.subprocess, "run") as run:
            smoke.instrument(40001, "probe", True)
            command = run.call_args.args[0]
        self.assertEqual(
            command[:6], ["adb", "-s", "emulator-5674", "shell", "am", "instrument"]
        )
        self.assertIn("dev.freedive.AgentDeviceTest", command)
        self.assertNotIn("agentReview", command)
        self.assertNotIn("agentRound", command)
        self.assertIn("agentCurrentScreen", command)
        self.assertIn(smoke.GOAL.replace(" ", "_"), command)

    def test_host_only_end_to_end_keeps_app_and_pip_outcomes_separate(self):
        def screen(inner):
            return Screen(
                f'<hierarchy rotation="0"><node package="{CLOCK}">{inner}</node></hierarchy>'.encode(),
                CLOCK,
            )

        initial = screen('<node resource-id="fab" content-desc="Cities"/>')
        success = screen(
            '<node resource-id="stopwatch_time_text" text="0"/><node resource-id="fab" content-desc="Start"/>'
        )

        def driver(port, prefix, vision, case):
            self.assertTrue(vision)
            self.assertEqual(case, "stopwatch")
            status, _ = exchange(port, f"/{prefix}/v1/chat/completions", body())
            self.assertEqual(status, 200)
            return 'INSTRUMENTATION_STATUS: freedive_eval={"outcome":"stopped","verified":false}\nOK (1 test)\n'

        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(smoke.lab, "ROOT", Path(root)),
            patch.object(smoke.lab, "adb") as adb,
            patch.object(smoke.lab, "check_device"),
            patch.object(smoke.lab, "shell", return_value=smoke.SERVICE),
            patch.object(smoke.lab, "reset"),
            patch.object(
                smoke.lab,
                "observe",
                side_effect=[initial, success, initial, initial, initial],
            ),
            patch.object(smoke.lab, "snapshot"),
            patch.object(smoke, "instrument", side_effect=driver) as instrument,
        ):
            for i, verified in enumerate([True, False]):
                result = smoke.main(lambda _: 16, Path(root) / str(i))
                self.assertEqual(result["device_verified"], verified)
                self.assertFalse(result["pip"]["verified"])
                self.assertTrue(result["instrumentation_ok"])
            instrument.side_effect = RuntimeError("interrupted")
            with self.assertRaises(RuntimeError):
                smoke.main(lambda _: 16, Path(root) / "interrupted")
            self.assertEqual(adb.call_count, 6)
            for create, remove in zip(
                adb.call_args_list[::2], adb.call_args_list[1::2]
            ):
                self.assertEqual(create.args[:2], ("reverse", "--no-rebind"))
                self.assertEqual(remove.args, ("reverse", "--remove", create.args[2]))
