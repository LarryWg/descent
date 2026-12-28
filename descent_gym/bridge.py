"""Interpret restricted Android or browser controls. Only return a visible row ID."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from .features import WIDTH, duration, operands
from .runtime import Policy, decision
from .world import STOP, Choice, Frame, Screen


@dataclass(frozen=True)
class Menu:
    frame: Frame
    ids: tuple[int | None, ...]


def controls(rows):
    result = {}
    seen = set()
    for uid, label, _, flags, *_ in rows:
        if type(uid) is not int or uid <= 0 or uid in seen:
            raise ValueError("Nonunique or invalid row")
        seen.add(uid)
        if "tap" not in flags.split() or "disabled" in flags.split():
            continue
        if not isinstance(label, str) or label in result or not label.strip():
            raise ValueError("Ambiguous controls")
        result[label] = uid
    return result


def visible(record):
    # This experiment has no permission to execute mixed action menus.
    if set(record) != {"app", "goal", "rows", "history"}:
        return None
    rows, goal = record["rows"], record["goal"]
    if (
        not isinstance(goal, str)
        or not goal
        or len(goal) > 1000
        or not isinstance(rows, list)
    ):
        return None
    app, history = record["app"], record["history"]
    if (
        not isinstance(history, list)
        or len(history) > 32
        or any(not isinstance(x, str) for x in history)
    ):
        return None
    if any(not isinstance(r, (list, tuple)) or len(r) not in (4, 5) for r in rows):
        return None
    buttons = controls(rows)
    digits = set("0123456789")
    value = trail = ""
    taps = []
    if app == "Calculator" and operands(goal):
        names = digits | {"+", "-", "×", "="}
        if not names <= buttons.keys() or len({"C", "AC"} & buttons.keys()) != 1:
            return None
        readouts = [r[1] for r in rows if r[3] == "result"]
        if not readouts:
            readouts = [r[1] for r in rows if r[2] == "TextView" and not r[3]]
        if len(readouts) != 1 or not re.fullmatch(r"[0-9+×.,− -]+", readouts[0]):
            return None
        value = readouts[0]
        pane = "math"
        names |= {"C", "AC"}
        for key in history:
            if key not in names:
                return None
            trail = "" if key in ("C", "AC") else trail + key
        taps = [
            (Choice("key", "AC" if key == "C" else key), uid)
            for key, uid in buttons.items()
            if key in names
        ]
    elif duration(goal):
        if any(
            key not in ({"Open Clock", "Timer", "Clock", "00", "⌫"} | digits)
            for key in history
        ):
            return None
        if app == "Pip launcher" and not history and "Clock" in buttons:
            if not all(r[2] == "App" for r in rows):
                return None
            pane = "home"
        elif app in ("com.google.android.deskclock", "Clock"):
            if digits <= buttons.keys():
                readouts = [
                    m
                    for r in rows
                    if r[2] == "TextView"
                    and (m := re.fullmatch(r"(\d\d)h\s*(\d\d)m\s*(\d\d)s", r[1]))
                ]
                if len(readouts) != 1:
                    return None
                value = "".join(readouts[0].groups())
                pane = "timer"
            elif "Timer" in buttons:
                pane = "clock"
            else:
                return None
        else:
            return None
        for name, uid in buttons.items():
            verb = "key" if pane == "timer" and name in digits | {"00", "⌫"} else "tap"
            taps.append((Choice(verb, name), uid))
    else:
        return None
    if not 0 < len(taps) < WIDTH:
        return None
    actions, ids = zip(*taps, strict=True)
    screen = Screen(app, pane, actions=actions, display=value)
    return Menu(Frame(goal, screen, (), trail, (STOP, *actions)), (None, *ids))


def propose(menu, scores):
    index, p, p_stop = decision(scores)
    if len(scores) != len(menu.ids):
        raise ValueError("Mismatched action scores")
    action = menu.frame.choices[index]
    navigation = {"home": "Clock", "clock": "Timer"}
    if action.verb == "tap" and action.text != navigation.get(menu.frame.screen.pane):
        # Retain the failure. A blocked action cannot count as a voluntary stop.
        return {
            "prediction": None,
            "confidence": p,
            "p_stop": p_stop,
            "blocked": action.text,
        }
    return {"prediction": menu.ids[index], "confidence": p, "p_stop": p_stop}


class Bridge:
    def __init__(self, folder):
        self.policy = Policy(folder)
        self.sha = self.policy.sha

    def score(self, menu):
        args = self.policy.inputs(menu.frame)
        return self.policy.net.run(["scores"], args)[0]

    def predict(self, record):
        try:
            menu = visible(record)
        except (ValueError, TypeError, AttributeError, IndexError, KeyError):
            menu = None
        if menu is None or not self.policy.tokens(menu.frame.goal):
            return {
                "prediction": None,
                "confidence": 1.0,
                "p_stop": 1.0,
                "unsupported": True,
            }
        return propose(menu, self.score(menu))

    def __call__(self, record):
        return self.predict(record)["prediction"]


if __name__ == "__main__":
    policy = Bridge(Path(sys.argv[1]))
    for line in sys.stdin:
        print(json.dumps(policy.predict(json.loads(line))), flush=True)
