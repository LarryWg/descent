import contextlib
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import compare
import sico

try:
    import render
    import run
except ImportError:
    render = None


def tool(call, summary):
    return f"Looking at the screen.</think>\n<summary>{summary}</summary>\n<tool_call>{json.dumps(call)}</tool_call>"


def center(box):
    x0, y0, x1, y1 = box
    return [round((x0 + x1) / 2 * 1000 / 1080), round((y0 + y1) / 2 * 1000 / 2400)]


class FakeServer(BaseHTTPRequestHandler):
    replies, requests = {}, []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append(body)
        task = body["messages"][1]["content"][0]["text"].split("\n")[1]
        content = self.replies[task].pop(0)
        data = json.dumps({"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                           "usage": {"completion_tokens": 7}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@unittest.skipUnless(render, "Pillow is not installed")
class RunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        render.render(self.dir / "screens")
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        cases = {c["case"]: c for c in json.loads(run.HOLDOUT.read_text(encoding="utf-8"))}
        self.goals = {k: cases[k]["goal"] for k in ("e001", "e023", "e033", "e019")}

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def box(self, stem, option):
        return json.loads((self.dir / "screens" / f"{stem}.json").read_text(encoding="utf-8"))["boxes"][option]

    def canned(self):
        FakeServer.requests = []
        FakeServer.replies = {
            "Wait.": [tool({"action_type": "wait"}, "")],
            self.goals["e001"]: [tool({"action_type": "click", "coordinate": center(self.box("e001_s0", "x916"))}, "Opened Calendar."),
                                 tool({"action_type": "click", "coordinate": center(self.box("e001_s1", "x985"))}, "Week view.")],
            self.goals["e023"]: [tool({"action_type": "status", "goal_status": "infeasible"}, "Not requested.")],
            self.goals["e033"]: [tool({"action_type": "click", "coordinate": [500, 500]}, "Tap the middle.")],
            self.goals["e019"]: ["<summary>Pick one</summary><tool_call>{\"action_type\":\"click\",}</tool_call>"],
        }

    def run_main(self, name, *extra):
        self.canned()
        out = self.dir / name
        with contextlib.redirect_stdout(io.StringIO()):
            run.main(["--base-url", self.url, "--model-label", "fake", "--screens", str(self.dir / "screens"),
                      "--output", str(out), "--cases", "e001,e023,e033,e019", *extra])
        return json.loads(out.read_text(encoding="utf-8"))

    def test_full_run_scores_actions_and_refusals_together(self):
        result = self.run_main("on.json", "--thinking", "on")
        metrics = result["metrics"]
        self.assertEqual([1, 2], metrics["actionable"]["hit"])
        self.assertEqual(1, metrics["actionable"]["wrong_option"])
        self.assertEqual([0, 1], metrics["synthetic_completed_goals"])
        self.assertEqual([1, 3], metrics["abstain_cases"]["correct_abstain"])
        self.assertEqual([0, 1], metrics["abstain_cases"]["no_candidates_correct"])
        self.assertEqual([0, 2], metrics["abstain_cases"]["offered_option"])
        self.assertEqual([2, 5], metrics["invalid_outputs"])
        self.assertEqual([1, 5], metrics["wrong_but_valid"])
        self.assertEqual(5, metrics["latency_ms"]["n"])
        self.assertEqual(7, metrics["completion_tokens"]["p50"])
        rows = {(r["case"], r["state"]): r for r in result["rows"]}
        self.assertEqual("invalid", rows["e033", "s0"]["category"])
        self.assertEqual("malformed json", rows["e019", "s0"]["error"])
        self.assertEqual(["Opened Calendar."], rows["e001", "s1"]["history"])

        self.assertEqual(6, len(FakeServer.requests))
        warmup, first, second = FakeServer.requests[0], FakeServer.requests[2], FakeServer.requests[3]
        self.assertEqual("Task:\nWait.\n\nHistory:", warmup["messages"][1]["content"][0]["text"])
        for body in FakeServer.requests:
            self.assertEqual(0, body["temperature"])
            self.assertEqual({"enable_thinking": True}, body["chat_template_kwargs"])
            self.assertEqual(sico.system_prompt(), body["messages"][0]["content"])
            self.assertTrue(body["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(f"Task:\n{self.goals['e001']}\n\nHistory:", first["messages"][1]["content"][0]["text"])
        self.assertEqual(f"Task:\n{self.goals['e001']}\n\nHistory:\n1. Opened Calendar.",
                         second["messages"][1]["content"][0]["text"])
        for body in FakeServer.requests[1:]:
            text = body["messages"][0]["content"] + body["messages"][1]["content"][0]["text"]
            self.assertNotIn("ABSTAIN", text)
            self.assertNotIn("x916", text)

        with self.assertRaises(SystemExit):
            self.run_main("on.json", "--thinking", "on")

    def test_compare_pairs_runs_on_the_same_screens(self):
        on = self.run_main("on.json", "--thinking", "on")
        off = self.run_main("off.json", "--thinking", "off", "--no-warmup")
        self.assertEqual({"enable_thinking": False}, FakeServer.requests[0]["chat_template_kwargs"])
        paired = compare.paired(on, off)
        self.assertEqual({"wins": 0, "losses": 0, "n": 2}, paired["actionable_hit"])
        self.assertEqual({"wins": 0, "losses": 0, "n": 3}, paired["correct_abstain"])
        with self.assertRaises(ValueError):
            compare.paired(on, dict(off, max_tokens=64))


if __name__ == "__main__":
    unittest.main()
