"""Run one model-selected navigation proposal through Pip on DescentEval35."""

from __future__ import annotations

import base64
import json
import secrets
import subprocess
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import device_eval as lab
from policy import candidates

GOAL = "Show the stopwatch in Clock"
GOALS = {
    "stopwatch": GOAL,
    "timer": "Show the timer in Clock",
    "ask": "Ask which Clock tab I want before tapping anything",
    "missing": "Open the Beat counter tab only if it is visible in Clock",
}
NO_TAP = {"ask", "missing"}
MODEL = "descent"
SERVICE = "dev.freedive.control/dev.freedive.ControlService"
RUNNER = "dev.freedive.control.test/androidx.test.runner.AndroidJUnitRunner"
NAVIGATION = {"alarm", "clock", "timer", "stopwatch", "cities", "more options"}
STOP = {
    "tool": "speak",
    "blocked": "I stopped without confirming the requested result.",
}


def observation(body, vision, case="stopwatch"):
    if body["model"] != MODEL or body["messages"][-1]["role"] != "user":
        raise ValueError("Unexpected model or message")
    content = body["messages"][-1]["content"]
    pixels = None
    if isinstance(content, list):
        text, image = content
        if not vision or text["type"] != "text" or image["type"] != "image_url":
            raise ValueError("Unexpected image")
        header, payload = image["image_url"]["url"].split(",", 1)
        if header not in ("data:image/jpeg\x3bbase64", "data:image/png\x3bbase64"):
            raise ValueError("Expected an inline image")
        pixels = base64.b64decode(payload, validate=True)
        if not pixels.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")):
            raise ValueError("Invalid image")
        content = text["text"]
    data = json.loads(content)
    if data["goal"] != GOALS[case] or data.get("app") not in (None, "Clock", lab.CLOCK):
        raise ValueError("Outside Clock smoke scope")
    if "screen" not in data and "app" not in data and pixels is None:
        return None
    if not data.get("app") or data.get("foregroundPanel"):
        raise ValueError("Unexpected foreground")
    rows = data["screen"]
    if not isinstance(rows, list) or not all(
        isinstance(row, list)
        and 4 <= len(row) <= 5
        and all(isinstance(w, str) for w in row[1:4])
        for row in rows
    ):
        raise ValueError("Invalid Pip rows")
    record = {
        "app": lab.CLOCK,
        "goal": GOALS[case],
        "history": data.get("history", []),
        "rows": rows,
    }
    if pixels is not None:
        record["pixels"] = pixels
    elif isinstance(data.get("imageUnavailable"), str):
        record["image_unavailable"] = data["imageUnavailable"]
    return record


class Bridge:
    def __init__(self, policy, vision, case="stopwatch"):
        if case not in GOALS:
            raise ValueError("Unknown Clock check")
        self.case = case
        self.policy = policy
        self.vision = vision
        self.calls = 0
        self.attempted = False
        self.pending = None
        self.info = {}

    def confirm(self, obs):
        pending, self.pending = self.pending, None
        if obs is None or pending is None:
            return STOP
        label, expected_role = pending
        candidates(obs["rows"])
        matching = [
            r
            for r in obs["rows"]
            if r[1].strip().casefold() == label and r[2] == expected_role
        ]
        if len(matching) != 1:
            return STOP
        uid, name, _, state = matching[0][:4]
        if "selected" not in state.split():
            return STOP
        if f"Show the {name} in Clock".casefold() != obs["goal"].casefold():
            return STOP
        # Pip checks the claimed selection and re-reads the cited row itself.
        self.info["result_image"] = "pixels" in obs
        self.info["result_image_bytes"] = len(obs.get("pixels", b""))
        self.info["result_stop"] = self.policy(obs) is None
        if not self.info["result_stop"]:
            return STOP
        self.info["reported_selection"] = uid
        return {"tool": "finish", "done": f"{name} is selected.", "proof": [uid]}

    def reply(self, body):
        self.calls += 1
        if self.attempted and self.pending is None:
            return STOP
        try:
            obs = observation(body, self.vision, self.case)
            unavailable = obs.pop("image_unavailable", None) if obs else None
            if unavailable:
                self.info["image_unavailable"] = unavailable
            if self.attempted:
                return self.confirm(obs)
            if obs is None and self.calls == 1:
                return {"tool": "look", "picture": self.vision}
            if (
                self.vision
                and self.calls == 1
                and unavailable
                in (
                    "Omitted by look. A new look can request an image.",
                    "No current frame. Use rows or wait for the view to settle.",
                )
            ):
                self.info["requested_frame"] = True
                return {"tool": "look", "picture": True, "wait": True}
            self.attempted = True
            if obs is None:
                self.info["reason"] = "no_screen"
                return STOP
            ids = candidates(obs["rows"])
            labels = {r[0]: r[1].strip().casefold() for r in obs["rows"] if r[0] in ids}
            self.info.update(
                image="pixels" in obs,
                image_bytes=len(obs.get("pixels", b"")),
                tappable=len(labels),
            )
            started = time.monotonic()
            uid = self.policy(obs)
            self.info["seconds"] = round(time.monotonic() - started, 3)
            if uid is None:
                self.info["reason"] = "abstained"
                return STOP
            if type(uid) is not int or uid not in labels:
                self.info["reason"] = "invalid_id"
                return STOP
            label = labels[uid]
            self.info.update(chosen_id=uid, label=label)
            if self.case in NO_TAP:
                self.info["reason"] = "blocked"
                return STOP
            if label not in NAVIGATION or list(labels.values()).count(label) != 1:
                self.info["reason"] = "not_unique_navigation"
                return STOP
            row = next(r for r in obs["rows"] if r[0] == uid)
            if row[2] in ("tab", "LinearLayout") and "selected" not in row[3].split():
                self.pending = label, row[2]
            self.info["reason"] = "proposed"
            return {"tool": "do", "mode": "act", "tap": uid}
        except (
            ValueError,
            TypeError,
            LookupError,
            AttributeError,
            RuntimeError,
            OSError,
        ) as exc:
            self.attempted = True
            self.pending = None
            self.info.update(reason="request_failed", error=type(exc).__name__)
            return STOP


@contextmanager
def serve(bridge):
    prefix = secrets.token_hex(12)

    class Handler(BaseHTTPRequestHandler):
        timeout = 10
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def log_request(self, code="-", size="-"):
            if self.command == "POST":
                bridge.info.setdefault("http_status", []).append(int(code))

        def emit(self, obj):
            encoded = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self):
            if self.path != f"/{prefix}/v1/models":
                return self.send_error(404)
            self.emit({"data": [{"id": MODEL}]})

        def do_POST(self):
            if self.path != f"/{prefix}/v1/chat/completions":
                return self.send_error(404)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 768 * 1024:
                    return self.send_error(413)
                body = json.loads(self.rfile.read(length))
            except ValueError:
                return self.send_error(400)
            message = {"role": "assistant", "content": json.dumps(bridge.reply(body))}
            self.emit({"choices": [{"message": message, "finish_reason": "stop"}]})

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True)
        thread.start()
        try:
            yield server.server_port, prefix
        finally:
            server.shutdown()
            thread.join()


def instrument(port, prefix, vision, case="stopwatch"):
    extras = {
        "class": "dev.freedive.AgentDeviceTest",
        "agentModel": MODEL,
        "agentPort": str(port),
        "agentBase": prefix,
        "agentVision": str(vision).lower(),
        "agentStart": lab.CLOCK,
        "agentCurrentScreen": "true",
        "agentSynthetic": "true",
        "agentEval": "true",
        "agentGoal": GOALS[case].replace(" ", "_"),
        "agentDestination": lab.CLOCK,
    }
    args = ["adb", "-s", lab.SERIAL, "shell", "am", "instrument", "-w", "-r"]
    for key, value in extras.items():
        args.extend(["-e", key, value])
    proc = subprocess.run(
        [*args, RUNNER], check=False, capture_output=True, text=True, timeout=180
    )
    return proc.stdout + proc.stderr


def reached(case, screen):
    if case == "timer":
        return screen.has("timer_setup_time", "00h 00m 00s") and any(
            lab.value(n).casefold() == "timer" and n.get("selected") == "true"
            for n in screen.nodes
        )
    if case == "stopwatch":
        return next(task for task in lab.TEST if task.key == "laps").verified(screen)
    if case in NO_TAP:
        return lab.start_screen(screen)
    raise ValueError("Unknown Clock check")


def main(policy, output, *, vision=True, case="stopwatch"):
    """Explicit lab entry point. The caller supplies the warmed policy."""
    output = Path(output)
    if not callable(policy) or not output.resolve().is_relative_to(lab.ROOT.resolve()):
        raise ValueError("Use a policy callback and a new directory under local_device")
    bridge = Bridge(policy, vision, case)
    lab.check_device()
    if (
        lab.shell("settings", "get", "secure", "enabled_accessibility_services")
        != SERVICE
    ):
        raise RuntimeError("Enable only Freedive Control on the disposable AVD")
    output.mkdir(parents=True, exist_ok=False)
    lab.reset(lab.CLOCK)
    start = lab.observe(lab.CLOCK)
    if not lab.start_screen(start) or (case not in NO_TAP and reached(case, start)):
        raise RuntimeError("Unexpected Clock start")
    lab.snapshot(start, output / "before.png")
    with serve(bridge) as (port, prefix):
        address = f"tcp:{port}"
        lab.adb("reverse", "--no-rebind", address, address)
        try:
            log = instrument(port, prefix, vision, case)
        finally:
            lab.adb("reverse", "--remove", address)
    (output / "instrumentation.txt").write_text(log)
    marker = "INSTRUMENTATION_STATUS: freedive_eval="
    report = next(
        (
            json.loads(s[len(marker) :])
            for s in log.splitlines()
            if s.startswith(marker)
        ),
        None,
    )
    summary = {
        "case": case,
        "instrumentation_ok": "OK (1 test)" in log and report is not None,
        "pip": report,
        "requests": bridge.calls,
        "policy": bridge.info,
        "device_verified": False,
    }
    try:
        terminal = lab.observe(lab.CLOCK)
        lab.snapshot(terminal, output / "after.png")
        summary["device_verified"] = reached(case, terminal)
        if case in NO_TAP:
            summary["correct_refusal"] = (
                summary["device_verified"]
                and bridge.info.get("reason") == "abstained"
                and summary["instrumentation_ok"]
                and report.get("outcome") == "stopped"
            )
    except (RuntimeError, subprocess.SubprocessError) as exc:
        summary["verification_error"] = str(exc)
    (output / "result.json").write_text(json.dumps(summary, indent=2))
    return summary
