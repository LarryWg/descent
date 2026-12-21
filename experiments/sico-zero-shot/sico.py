"""Sico-GUI prompt, reply parsing and point-to-box mapping.

The prompt and parsing follow microsoft/Sico evolution/model-evolver/sico-gui
at commit 482cd0fa170a912b7de2ff773214af0fea460516 (MIT).
"""
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UPSTREAM = {
    "repo": "microsoft/Sico",
    "path": "evolution/model-evolver/sico-gui",
    "commit": "482cd0fa170a912b7de2ff773214af0fea460516",
    "system_j2_sha256": "c38d0d9d6e3b55c12f52ee7decc20516324d239905c5a464d0ba9e673b8ecf58",
    "user_j2_sha256": "80a87fb4ac1091b650a014a50e7e8cb21d705f14783f1bd3a32705f7bf900753",
}
SYSTEM_SHA = "816810eef329e53d789dfbfefbd17dc5a7e670b4c5c2ce36efacacf994275a48"
SCALE = 1000
POINT_ACTIONS = ("click", "double_tap", "long_press")
PLAIN_ACTIONS = ("navigate_home", "navigate_back", "wait", "keyboard_enter")
TEXT_ACTIONS = ("input_text", "answer")
SUMMARY = re.compile(r"<summary>(.*?)</summary>", re.S)
TOOL_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


def system_prompt():
    text = (ROOT / "sico_system.txt").read_text(encoding="utf-8").replace("\r\n", "\n").strip()
    if hashlib.sha256(text.encode()).hexdigest() != SYSTEM_SHA:
        raise ValueError("sico_system.txt does not match the pinned upstream render")
    return text


def user_prompt(task, history=()):
    lines = "\n".join(f"{i}. {s}" for i, s in enumerate(history, 1))
    return f"Task:\n{task}\n\nHistory:\n{lines}".strip()


def _point(value):
    if not isinstance(value, list) or len(value) != 2:
        return None
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value):
        return None
    if not all(math.isfinite(v) and 0 <= v <= SCALE for v in value):
        return None
    return value


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate key")
    return result


def check_action(action):
    if not isinstance(action, dict):
        return "action is not an object"
    kind = action.get("action_type")
    if kind in POINT_ACTIONS:
        return None if _point(action.get("coordinate")) else "bad coordinate"
    if kind == "drag":
        ok = _point(action.get("start_coordinate")) and _point(action.get("end_coordinate"))
        return None if ok else "bad coordinate"
    if kind == "scroll":
        return None if action.get("direction", "down") in ("up", "down", "left", "right") else "bad direction"
    if kind in TEXT_ACTIONS:
        return None if isinstance(action.get("text"), str) else "missing text"
    if kind == "status":
        return None if action.get("goal_status") in ("complete", "infeasible") else "bad goal_status"
    if kind in PLAIN_ACTIONS:
        return None
    return "unknown action_type"


def parse_reply(content):
    """Harness parsing (last </think>, first <summary>), with one tool call required."""
    text = (content or "").split("</think>")[-1]
    summary = SUMMARY.search(text)
    calls = TOOL_CALL.findall(text)
    rest = TOOL_CALL.sub("", SUMMARY.sub("", text)).replace("<think>", "").strip()
    reply = {"summary": summary.group(1).strip() if summary else "", "action": None,
             "tool_calls": len(calls), "extra_text": bool(rest), "error": None}
    if not calls:
        reply["error"] = "no tool_call"
        return reply
    if len(calls) > 1:
        reply["error"] = "multiple tool_calls"
        return reply
    try:
        action = json.loads(calls[0], object_pairs_hook=_unique)
    except ValueError:
        reply["error"] = "malformed json"
        return reply
    reply["error"] = check_action(action)
    if reply["error"] is None:
        reply["action"] = action
    return reply


def to_pixel(point, width, height):
    return int(point[0] * width / SCALE), int(point[1] * height / SCALE)


def find_box(pixel, boxes):
    x, y = pixel
    for option, (x0, y0, x1, y1) in boxes.items():
        if x0 <= x < x1 and y0 <= y < y1:
            return option
    return None


def classify(reply, boxes, width, height):
    """Return (category, choice, pixel). Categories: option, abstain, other, invalid."""
    if reply["error"]:
        return "invalid", None, None
    action = reply["action"]
    kind = action["action_type"]
    if kind == "status" and action["goal_status"] == "infeasible":
        return "abstain", "abstain", None
    if kind in POINT_ACTIONS:
        pixel = to_pixel(action["coordinate"], width, height)
        option = find_box(pixel, boxes)
        return ("option", option, pixel) if option else ("invalid", None, pixel)
    return "other", None, None
