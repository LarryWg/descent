"""Evaluate deployable graphs and compare the locked study with simple controls."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import intent
from .controller import Actor
from .features import language
from .rollout import metrics, rollout
from .runtime import Policy, digest
from .select import experiments, frozen
from .tasks import make_task
from .utterances import generate
from .world import Choice


class WithoutMemory:
    def __init__(self, actor):
        self.actor = actor

    def predict(self, frames):
        # Drop carried facts and their associated text candidates, plus keypad history.
        empty = [
            replace(
                f,
                keys="",
                facts=(),
                explored=(),
                choices=tuple(a for a in f.choices if a.verb != "type"),
            )
            for f in frames
        ]
        picks = self.actor.predict(empty)
        return [
            f.choices.index(copy.choices[k])
            for f, copy, k in zip(frames, empty, picks, strict=True)
        ]


class Literal:
    """Observable prefix and exact label baseline. No access to task state."""

    def choice(self, frame):
        words, timer, math, copy, pause, caution = language(frame.goal)
        s = frame.screen
        if frame.changed or pause or caution:
            return 0

        def pick(verb, label=""):
            a = Choice(verb, label)
            return frame.choices.index(a) if a in frame.choices else 0

        def key(label):
            return pick("key", label)

        matches = {
            value
            for app, title, k, value in frame.facts
            if {app.casefold(), title.casefold(), k.casefold()} <= words
        }
        if s.pane == "home":
            if math or timer:
                return pick("tap", "Clock" if timer else "Calculator")
            for i, c in enumerate(frame.choices):
                name, _, role = c.text.partition(" · ")
                if name.casefold() in words and role == (
                    "Drafts" if matches else "Records"
                ):
                    return i
            return 0
        if s.pane == "math" and math:
            target = "".join(math) + "="
            if not target.startswith(frame.keys) or (
                not frame.keys and s.display != "0"
            ):
                return key("AC")
            return 0 if frame.keys == target else key(target[len(frame.keys)])
        if s.pane == "clock" and timer:
            return pick("tap", "Timer")
        if s.pane == "timer" and timer:
            target, now = timer.lstrip("0"), s.display.lstrip("0")
            if target == now:
                return 0
            return key(target[len(now)] if target.startswith(now) else "⌫")
        if s.pane == "popup":
            return pick("tap", "Dismiss")
        if s.pane == "loading":
            return pick("wait")
        if s.pane == "list" and s.app.casefold() in words:
            if (s.title == "Drafts") != bool(matches):
                return pick("back")
            for i, c in enumerate(frame.choices):
                if c.verb == "tap" and c.text.casefold() in words:
                    return i
            for other in (False, True):
                for direction in ("down", "up"):
                    choice = Choice("scroll", direction)
                    if choice in frame.choices and (
                        (choice in frame.explored) == other
                    ):
                        return frame.choices.index(choice)
        if s.pane == "detail" and s.title.casefold() in words:
            return pick("tap", "Home") if copy and matches else 0
        if (
            s.pane == "draft"
            and copy
            and s.title.casefold() in words
            and len(matches) == 1
        ):
            return pick("type", next(iter(matches))) if not s.display else 0
        return pick("back")

    def predict(self, frames):
        return [self.choice(f) for f in frames]


def study(root, portable, output):
    torch.set_num_threads(2)
    selection = frozen(root)
    chosen = selection["language"]
    spec = json.loads((portable / "manifest.json").read_text())
    if (
        spec["control"] != selection["control"]
        or spec["language"] != chosen
        or spec["language_sha256"] != selection["scores"][chosen]["weights"]
        or spec["control_sha256"] != digest(root / "control" / selection["control"])
    ):
        raise ValueError("Unexpected export")
    output.mkdir(mode=0o700, parents=True)
    tasks = [make_task("test", i) for i in range(4096)]
    model = Actor.load(root / "control" / selection["control"]).eval()
    results = json.loads((root / "control/test.json").read_text())
    data = {"weights": spec, "actor": results[selection["control"]], "language": {}}
    for name, policy in (
        ("no_memory", WithoutMemory(model)),
        ("literal", Literal()),
        ("int8", Policy(portable)),
        ("float", Policy(portable, floating=True)),
    ):
        rows = rollout(tasks, policy, collect=False)
        data[name] = metrics(rows)
        with (output / (name + ".outcomes")).open("x") as writer:
            for row in rows:
                print(row.seed, row.skill, row.outcome, row.steps, file=writer)
        print(name, data[name], flush=True)
    for name in experiments():
        data["language"][name] = json.loads(
            (root / "language" / name / "test.json").read_text()
        )
    held = generate("test", intent.plan()["pairs"][2])
    labels = np.array([y for _, y in held])
    rule = np.array([any(language(g)[4:]) for g, _ in held])
    data["language"]["literal"] = intent.report(rule, labels, 0.5)
    for version in ("float", "int8"):
        policy = Policy(portable, floating=version == "float")
        scores = np.array([policy.hold_score(g) for g, _ in held])
        data["language"][version] = intent.report(scores, labels, policy.threshold)
        if version == "float":
            previous = scores >= policy.threshold
        else:
            data["veto_flips"] = int(np.sum(previous != (scores >= policy.threshold)))
    data["same_task_outcomes"] = dict(
        Counter(
            "same" if a == b else "different"
            for a, b in zip(
                *(
                    p.read_text().splitlines()
                    for p in (output / "float.outcomes", output / "int8.outcomes")
                ),
                strict=True,
            )
        )
    )
    (output / "results.json").write_text(json.dumps(data, indent=2))
    print("Language", data["language"]["int8"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "portable", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    study(args.root, args.portable, args.output)
