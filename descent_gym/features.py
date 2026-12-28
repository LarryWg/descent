"""Control features from a user's words, visible labels and short-term memory."""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

from .world import Frame

PANES = (
    "home",
    "list",
    "detail",
    "draft",
    "math",
    "clock",
    "timer",
    "popup",
    "loading",
    "other",
)
VERBS = ("stop", "key", "tap", "scroll", "back", "wait", "type")
LABELS = (
    "clock",
    "calculator",
    "timer",
    "home",
    "dismiss",
    "allow",
    "send",
    "start",
    "=",
    "⌫",
    "ac",
    "+",
    "-",
    "×",
)
WIDTH = 24


def duration(text):
    """Only explicit, unambiguous h:m:s in this experiment."""
    if not re.search(r"\b(timer|countdown)\b", text, re.IGNORECASE):
        return None
    if re.search(r"[+\-−]\s*\d|\d[.,]\d", text) or len(re.findall(r"\d+", text)) != 3:
        return None
    options = (
        r"\b([0-9]{1,2})\s*h(?:ours?|rs?)?[, ]+([0-9]{1,2})\s*m(?:in(?:ute)?s?)?[, ]+(?:and\s+)?([0-9]{1,2})\s*s(?:ec(?:ond)?s?)?\b",
        r"\b([0-9]{1,2}):([0-9]{2}):([0-9]{2})\s*\((?:hh:mm:ss|hours:minutes:seconds)\)",
    )
    for pattern in options:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            h, minute, sec = map(int, m.groups())
            if h < 24 and minute < 60 and sec < 60 and h + minute + sec:
                return f"{h:02}{minute:02}{sec:02}"
    return None


def operands(text):
    """Normalize a single two-operand request. Arithmetic happens in the app."""
    nums = re.findall("[0-9]+", text)
    if len(nums) != 2 or any(len(s) > 4 or s != str(int(s)) for s in nums):
        return None
    if re.search(r"\d[.,]\d|^[^0-9]*[+\-−]\s*\d", text):
        return None
    a, b = nums
    m = re.search(r"\b[0-9]+\s*([+×*x−-])\s*[0-9]+\b", text, re.IGNORECASE)
    if m:
        op = m[1].lower().translate(str.maketrans({"*": "×", "x": "×", "−": "-"}))
    elif re.search(r"\badd \d+ and \d+\b", text, re.IGNORECASE):
        op = "+"
    elif re.search(r"\bmultiply \d+ by \d+\b", text, re.IGNORECASE):
        op = "×"
    elif re.search(r"\bsubtract \d+ from \d+\b", text, re.IGNORECASE):
        a, b, op = b, a, "-"
    else:
        return None
    return a, op, b


@lru_cache(maxsize=2048)
def language(goal):
    words = frozenset(re.findall(r"[a-z0-9]+", goal.casefold()))
    timer = duration(goal)
    math = operands(goal)
    copy = bool({"draft", "type", "unsent", "message", "copy", "sending"} & words)
    # A lexical baseline is only a feature. It never grants permission.
    pause = bool(
        {
            "pause",
            "hold",
            "cancel",
            "wait",
            "approval",
            "instructions",
            "explain",
            "confirmation",
            "confirm",
            "ask",
        }
        & words
    )
    caution = bool(
        re.search(
            r"\b(?:don.t|no|do not|never|without|before)\b(?! (?:press start|send|sendin[g]|start|starting)\b)",
            goal,
            re.IGNORECASE,
        )
    )
    return words, timer, math, copy, pause, caution


def signals(frame: Frame):
    s = frame.screen
    words, timer, math, copy, pause, caution = language(frame.goal)
    # Record identity, attribute and value stay bound together.
    matches = {
        value
        for app, title, key, value in frame.facts
        if app.casefold() in words
        and title.casefold() in words
        and key.casefold() in words
    }
    tray = frame.keys
    a, op, b = math or ("", "", "")
    parts = re.split("[+×=−-]", tray)
    current = parts[-1]
    value = s.display.lstrip("0")
    target = (timer or "").lstrip("0")
    prior = a + op + b + "="
    common = (
        *(s.pane == p for p in PANES),
        timer is not None,
        math is not None,
        copy,
        pause,
        caution,
        bool(matches),
        len(matches) > 1,
        bool(frame.facts),
        s.app.casefold() in words,
        s.title.casefold() in words,
        s.title == "Records",
        s.title == "Drafts",
        any(c.text.casefold() in words for c in s.actions if c.verb == "tap"),
        bool(s.display),
        bool(value),
        s.display in matches,
        frame.changed,
        bool(tray),
        len(parts) > 1,
        len(parts) > 2,
        parts[0] == a,
        current == b,
        op in tray if op else False,
        "=" in tray,
        bool(math and prior.startswith(tray)),
        bool(math and tray == prior),
        target.startswith(value),
        value == target,
    )
    rows = []
    for c in frame.choices:
        v = c.text
        name, _, subtitle = v.partition(" · ")
        digit = len(v) == 1 and v in "0123456789"
        rows.append(
            (
                *common,
                *(c.verb == kind for kind in VERBS),
                *(v.casefold() == label for label in LABELS),
                c.verb == "tap" and name.casefold() in words,
                subtitle == "Records",
                subtitle == "Drafts",
                v in matches,
                c in frame.explored,
                c.verb == "scroll" and v == "down",
                digit,
                v == op and bool(op),
                digit and a.startswith(current + v),
                digit and b.startswith(current + v),
                digit and target.startswith(value + v),
            )
        )
    return rows


def encode(frames):
    batch = [signals(f) for f in frames]
    size = max(map(len, batch))
    if size > WIDTH:
        raise ValueError("Menu exceeds the experimental limit")
    result = np.zeros((len(frames), size, len(batch[0][0])), dtype=np.float32)
    for i, rows in enumerate(batch):
        result[i, : len(rows)] = rows
    return result


FEATURES = len(PANES) + 28 + len(VERBS) + len(LABELS) + 11
