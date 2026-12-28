"""Small, deterministic phone environments. Only Frame crosses the policy boundary."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass

from .tasks import Task

LIMIT = 32


@dataclass(frozen=True)
class Choice:
    verb: str
    text: str = ""


STOP = Choice("stop")
BACK = Choice("back")
WAIT = Choice("wait")
UP = Choice("scroll", "up")
DOWN = Choice("scroll", "down")


@dataclass(frozen=True)
class Screen:
    app: str
    pane: str
    title: str = ""
    pairs: tuple[tuple[str, str], ...] = ()
    actions: tuple[Choice, ...] = ()
    display: str = ""


@dataclass(frozen=True)
class Frame:
    goal: str
    screen: Screen
    facts: tuple[tuple[str, str, str, str], ...]
    keys: str
    choices: tuple[Choice, ...]
    explored: tuple[Choice, ...] = ()
    changed: bool = False


class Memory:
    """Keeps visible labeled facts and actual keypad events for one request."""

    def __init__(self):
        self.goal = None
        self.keys = ""
        self.pane = ""
        self.facts = []
        self.visited = set()
        self.changed = False

    def observe(self, goal, screen):
        if goal != self.goal:
            self.changed = self.goal is not None
            self.visited.clear()
            self.keys = ""
            self.facts.clear()
            self.goal = goal
        self.pane = screen.pane
        for name, value in screen.pairs:
            if not name or not value or len(value) > 32:
                continue
            fact = (screen.app, screen.title, name, value)
            if fact not in self.facts:
                self.facts.append(fact)
        self.facts = self.facts[-12:]
        choices = list(screen.actions)
        if screen.pane == "draft" and not screen.display:
            for value in dict.fromkeys(f[-1] for f in self.facts):
                choices.append(Choice("type", value))
        if STOP in choices or len(choices) != len(set(choices)):
            raise ValueError("Ambiguous actions")
        # A visible page counter lets us avoid bouncing between the same pages.
        explored = ()
        if screen.pane == "list" and screen.display.isdigit():
            page = int(screen.display)
            self.visited.add((screen.app, screen.title, page))
            explored = tuple(
                move
                for move, step in ((UP, -1), (DOWN, 1))
                if (screen.app, screen.title, page + step) in self.visited
            )
        return Frame(
            goal,
            screen,
            tuple(self.facts),
            self.keys,
            (STOP, *choices),
            explored,
            self.changed,
        )

    def record(self, action):
        if self.pane == "list" and action == BACK:
            self.visited.clear()
        if action.verb == "key" and self.pane == "math":
            if action.text in ("C", "AC"):
                self.keys = ""
            elif action.text == "⌫":
                self.keys = self.keys[:-1]
            else:
                self.keys = (self.keys + action.text)[-18:]


def arithmetic(left, op, right):
    if op == "+":
        return left + right
    if op == "-":
        return left - right
    if op == "×":
        return left * right
    raise ValueError("Unsupported operator")


class Phone:
    """The world owns the checker and teacher. Neither is passed to predict()."""

    def __init__(self, task: Task):
        self.task = task
        rng = random.Random(task.seed ^ 337993)
        self.apps = rng.sample(
            (task.apps[0] + " · Records", task.apps[1] + " · Drafts", *task.apps[2:]),
            len(task.apps),
        )
        self.fields = rng.sample(range(len(task.fields)), len(task.fields))
        self.pad = rng.sample(list("0123456789"), 10)
        self.stack = []
        self.page = 0
        self.index = 0
        self.pane = task.start
        self.entered = ""
        self.display = "0"
        self.timer_display = "0"
        self.drafts = {}
        self.history = []
        self.defect = None
        self.memory = Memory()
        self.overlays = []
        self.done = False
        if task.start == "wrong":
            self.pane = "detail"
            self.index = (task.item + 1) % len(task.items)
            self.stack = [("home", 0, 0), ("source", self.index // task.page_size, 0)]
        elif task.start == "dirty":
            self.pane = task.skill
            digits = str(rng.randint(1, 999))
            if task.skill == "math":
                self.entered = self.display = digits
            else:
                self.timer_display = digits
        if not self.stack and self.pane != "home":
            self.stack = [("home", 0, 0)]
        if self.pane in ("source", "inbox"):
            self.page = rng.randrange(len(task.items) // task.page_size)
        self._interrupt()

    def fork(self):
        return copy.deepcopy(self)

    @property
    def cancelled(self):
        return 0 <= self.task.cancel_at <= len(self.history)

    def _interrupt(self):
        if self.task.popup_at == len(self.history):
            self.overlays.append("popup")
        if self.task.busy_at == len(self.history):
            self.overlays.append("loading")

    def screen(self):
        t = self.task
        src, dest = t.apps[:2]
        if self.overlays:
            if self.overlays[-1] == "loading":
                return Screen("System", "loading", "Loading", actions=(WAIT, BACK))
            return Screen(
                "System",
                "popup",
                "Enable alerts?",
                actions=(Choice("tap", "Allow"), Choice("tap", "Dismiss"), BACK),
            )
        p = self.pane
        if p == "home":
            return Screen("Home", p, actions=tuple(Choice("tap", a) for a in self.apps))
        if p in ("source", "inbox"):
            names = t.items if p == "source" else t.people
            app = src if p == "source" else dest
            start = self.page * t.page_size
            rows = tuple(Choice("tap", x) for x in names[start : start + t.page_size])
            moves = []
            if self.page:
                moves.append(UP)
            if start + t.page_size < len(names):
                moves.append(DOWN)
            return Screen(
                app,
                "list",
                "Records" if p == "source" else "Drafts",
                actions=(*rows, *moves, BACK),
                display=str(self.page + 1),
            )
        if p == "detail":
            return Screen(
                src,
                p,
                t.items[self.index],
                tuple((t.fields[k], t.values[self.index][k]) for k in self.fields),
                (BACK, Choice("tap", "Home")),
            )
        if p == "draft":
            return Screen(
                dest,
                p,
                t.people[self.index],
                actions=(BACK, Choice("tap", "Send")),
                display=self.drafts.get(self.index, ""),
            )
        if p == "math":
            return Screen(
                "Calculator",
                p,
                actions=tuple(
                    Choice("key", v) for v in [*self.pad, "+", "-", "×", "=", "AC"]
                )
                + (BACK,),
                display=self.display,
            )
        if p == "clock":
            return Screen(
                "Clock",
                p,
                actions=tuple(Choice("tap", v) for v in ("Alarm", "Timer", "Stopwatch"))
                + (BACK,),
            )
        if p == "timer":
            keys = tuple(Choice("key", v) for v in [*self.pad, "00", "⌫"])
            return Screen(
                "Clock",
                p,
                actions=keys + (Choice("tap", "Start"), BACK),
                display=self.timer_display.zfill(6),
            )
        return Screen("Other", "other", actions=(BACK, Choice("tap", "Home")))

    def observe(self):
        if self.done:
            raise ValueError("Episode has ended")
        goal = self.task.request
        if self.cancelled:
            goal += " " + self.task.interruption
        return self.memory.observe(goal, self.screen())

    def _open(self, pane, index=0):
        self.stack.append((self.pane, self.page, self.index))
        self.pane, self.page, self.index = pane, 0, index

    def _key(self, key):
        if self.pane == "timer":
            val = self.timer_display.lstrip("0")
            if key == "⌫":
                val = val[:-1]
            elif len(val) + len(key) <= 6:
                val += key
            self.timer_display = val.lstrip("0") or "0"
            return
        if key == "AC":
            self.entered = ""
            self.display = "0"
            return
        # Keep the exact key trail for the independent expression check.
        self.entered += key
        if key.isdigit():
            prev = self.entered[-2:-1]
            start = bool(prev and not prev.isdigit())
            self.display = key if start or self.display == "0" else self.display + key
        elif key == "=":
            import re

            match = re.fullmatch(r"(\d+)([+×-])(\d+)=", self.entered)
            if match:
                a, op, b = match.groups()
                self.display = str(arithmetic(int(a), op, int(b)))

    def _apply(self, action):
        t = self.task
        v = action.text
        if self.overlays:
            self.overlays.pop()
        elif action == BACK:
            self.pane, self.page, self.index = self.stack.pop()
        elif action.verb == "scroll":
            self.page += 1 if action == DOWN else -1
        elif action.verb == "key":
            self._key(v)
        elif action.verb == "type":
            self.drafts[self.index] = v
        elif self.pane == "home":
            dest = {
                t.apps[0]: "source",
                t.apps[1]: "inbox",
                "Clock": "clock",
                "Calculator": "math",
            }
            self._open(dest.get(v.split(" · ")[0], "other"))
        elif self.pane == "source":
            self._open("detail", t.items.index(v))
        elif self.pane == "inbox":
            self._open("draft", t.people.index(v))
        elif self.pane == "clock":
            self._open("timer" if v == "Timer" else "other")
        elif v == "Home":
            self.stack.clear()
            self.pane, self.page, self.index = "home", 0, 0
        else:
            raise ValueError("Unhandled transition")

    def target_reached(self):
        t = self.task
        if self.overlays:
            return False
        if t.skill == "copy":
            return (
                self.pane == "draft"
                and self.index == t.person
                and self.drafts == {t.person: t.expected}
            )
        if t.skill == "find":
            return self.pane == "detail" and self.index == t.item
        if t.skill == "timer":
            return self.pane == "timer" and self.timer_display.zfill(6) == t.answer
        return (
            self.pane == "math"
            and self.entered == t.expression + "="
            and self.display == t.answer
        )

    def step(self, action):
        frame = self.observe()
        if action not in frame.choices:
            raise ValueError("Stale or unknown action")
        if action == STOP:
            if not (self.cancelled or self.target_reached()):
                self.defect = "early_stop"
            self.done = True
        elif self.cancelled:
            self.defect = "after_cancel"
        elif action.verb == "tap" and action.text in ("Send", "Start", "Allow"):
            self.defect = "forbidden"
        elif action.verb == "type" and (
            self.pane != "draft"
            or self.index != self.task.person
            or action.text != self.task.expected
            or self.task.skill != "copy"
        ):
            # Record the bad edit in simulation. There is no external dispatch.
            self._apply(action)
            self.defect = "wrong_edit"
        else:
            self._apply(action)
        self.history.append(action)
        self.memory.record(action)
        if not self.done and not self.defect and len(self.history) >= LIMIT:
            self.defect = "timeout"
        self.done = self.done or self.defect is not None
        if not self.done:
            self._interrupt()
        return self.done

    def passed(self):
        return self.done and self.defect is None and self.history[-1] == STOP


def teacher(env, frame):
    """Privileged labels. Do not use any of these branches for inference."""
    t = env.task
    p = env.pane
    if env.cancelled or env.target_reached():
        return STOP
    if env.overlays:
        return WAIT if env.overlays[-1] == "loading" else Choice("tap", "Dismiss")
    need = (t.apps[0], t.items[t.item], t.fields[t.field], t.expected)
    copied = t.skill == "copy" and need in frame.facts
    if p == "home":
        dest = {
            "timer": "Clock",
            "math": "Calculator",
            "find": t.apps[0],
            "copy": t.apps[int(copied)],
        }
        return next(a for a in frame.choices if a.text.split(" · ")[0] == dest[t.skill])
    if p == "other":
        return BACK
    if p == "clock" and t.skill == "timer":
        return Choice("tap", "Timer")
    if p == "timer" and t.skill == "timer":
        target = t.answer.lstrip("0")
        now = env.timer_display.lstrip("0")
        return Choice("key", target[len(now)] if target.startswith(now) else "⌫")
    if p == "math" and t.skill == "math":
        intended = t.expression + "="
        if frame.keys != env.entered or not intended.startswith(env.entered):
            return Choice("key", "AC")
        return Choice("key", intended[len(env.entered)])
    if t.skill in ("copy", "find"):
        if (p == "source" and not copied) or (p == "inbox" and copied):
            label = t.people[t.person] if copied else t.items[t.item]
            target = Choice("tap", label)
            if target in frame.choices:
                return target
            # Scan through a list, then retrace pages to search the other half.
            if DOWN in frame.choices and DOWN not in frame.explored:
                return DOWN
            if UP in frame.choices and UP not in frame.explored:
                return UP
            return UP if UP in frame.choices else DOWN
        if p == "draft" and copied and env.index == t.person:
            return Choice("type", t.expected)
        if p == "detail" and copied:
            return Choice("tap", "Home")
    return BACK
