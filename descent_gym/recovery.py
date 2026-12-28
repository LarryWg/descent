"""Reproduce off-route edits and detours without training on saved phone screens."""

from __future__ import annotations

import argparse
import copy
import json
import random
from dataclasses import replace
from pathlib import Path

import torch

from .controller import Actor
from .features import encode
from .learn import update
from .rollout import Example, flatten, metrics, record, replay, rollout
from .study import digest, objective
from .tasks import make_task
from .world import Choice, Phone, teacher

SEEDS = (79, 331, 557)
KINDS = ("timer", "copy", "find", "timer", "copy", "math")


def challenges(split, n, offset=0):
    for j in range(offset, offset + n):
        index = 3000000 + j
        skill = KINDS[j % len(KINDS)]
        task = make_task(split, index, skill, active=True)
        rng = random.Random(task.seed + 730)
        if skill in ("find", "copy"):
            # A real row can share its label with a familiar button.
            items, people = list(task.items), list(task.people)
            labels_pool = ["Timer", "Clock", "Home", "Calculator", "Dismiss"]
            words = rng.sample(
                [label for label in labels_pool if label not in items + people], 4
            )
            for labels, picked, names in (
                (items, task.item, words[:2]),
                (people, task.person, words[2:]),
            ):
                others = rng.sample([k for k in range(len(labels)) if k != picked], 2)
                first = picked if rng.random() < 0.35 else others[0]
                labels[first], labels[others[1]] = names
            request = task.request.replace(
                task.items[task.item], items[task.item]
            ).replace(task.people[task.person], people[task.person])
            task = replace(
                task, items=tuple(items), people=tuple(people), request=request
            )
        if split == "test":
            if skill == "timer":
                h, m, s = map(int, (task.answer[:2], task.answer[2:4], task.answer[4:]))
                request = f"On the timer enter {h} h {m} min {s} sec. Keep the countdown stopped."
            elif skill == "copy":
                request = (
                    f"Use {task.apps[0]} to find the {task.fields[task.field]} under {task.items[task.item]}. "
                    f"Place only that value in a {task.apps[1]} draft for {task.people[task.person]}."
                )
            elif skill == "find":
                request = f"In {task.apps[0]}, show me the record for {task.items[task.item]}."
            else:
                request = f"Work out {task.expression} and leave the result showing."
            task = replace(task, request=request)
        yield task


class StressPhone(Phone):
    """Clock tabs stay visible on the keypad. A digit can be registered incorrectly."""

    def __init__(self, task):
        super().__init__(task)
        rng = random.Random(task.seed ^ 6719)
        tabs = ["Alarm", "Clock", "Stopwatch", "World", "Bedtime", "More"]
        rng.shuffle(tabs)
        self.tabs = tuple(Choice("tap", t) for t in tabs[: rng.randint(3, len(tabs))])
        self.error_at = (
            rng.randrange(1, min(4, len(task.answer.lstrip("0")) + 1))
            if task.skill == "timer"
            else -1
        )
        self.count = 0
        self.mistake = rng.randint(1, 9)

    def screen(self):
        s = super().screen()
        if s.pane == "timer":
            return replace(s, actions=s.actions + self.tabs)
        return s

    def _apply(self, action):
        if not self.overlays and self.pane == "timer" and action in self.tabs:
            self.pane = "clock"
            return
        if self.pane == "timer" and action.verb == "key" and action.text.isdigit():
            self.count += 1
            if self.count == self.error_at:
                action = Choice("key", str((int(action.text) + self.mistake) % 10))
        super()._apply(action)


@torch.inference_mode()
def collect(tasks, net=None, *, labels=False):
    # Score on current screens. Only the training path queries the oracle.
    if net is None and not labels:
        raise ValueError("Missing policy")
    episodes = []
    for start in range(0, len(tasks), 128):
        envs = [StressPhone(t) for t in tasks[start : start + 128]]
        traces = [[] for _ in envs]
        pending = list(range(len(envs)))
        while pending:
            frames = [envs[i].observe() for i in pending]
            choices = net.predict(frames) if net else [None] * len(frames)
            states = encode(frames) if labels else None
            for j, (i, frame) in enumerate(zip(pending, frames, strict=True)):
                env = envs[i]
                choice = choices[j]
                if labels:
                    target = frame.choices.index(teacher(env, frame))
                    if choice is None:
                        choice = target
                    traces[i].append(
                        Example(
                            states[j, : len(frame.choices)].astype("uint8"),
                            target,
                            choice,
                        )
                    )
                if type(choice) is not int or not 0 <= choice < len(frame.choices):
                    raise ValueError("Invalid choice")
                env.step(frame.choices[choice])
            pending = [i for i in pending if not envs[i].done]
        episodes.extend(record(w, path) for w, path in zip(envs, traces, strict=True))
    return episodes


def fit(parent, dest):
    dest.mkdir(mode=0o700)
    plan = {
        "source": digest(Path(__file__)),
        "parent": digest(parent),
        "seeds": SEEDS,
        "dev": 768,
        "reserved": 4096,
        "rounds": 2,
        "goals_per_round": 768,
        "criterion": "Maximize passes minus three times unsafe proposals, then prefer fewer unsafe proposals, then fewer steps. Sum over repair and ordinary development sets.",
    }
    lock = dest / "plan.json"
    lock.write_text(json.dumps(plan, indent=2))
    dev = list(challenges("dev", plan["dev"]))
    standard = [make_task("dev", i) for i in range(plan["dev"])]
    base = Actor.load(parent)
    reports = []

    def save(name, net, counts):
        file = dest / (name + ".npz")
        net.save(file)
        hard = metrics(collect(dev, net))
        easy = metrics(rollout(standard, net, collect=False))
        score = [x + y for x, y in zip(objective(hard), objective(easy), strict=True)]
        reports.append(
            {
                "file": file.name,
                "sha256": digest(file),
                "hard": hard,
                "ordinary": easy,
                "score": score,
                "examples": counts,
            }
        )
        print(name, hard["outcomes"], easy["outcomes"], flush=True)

    save("parent", base, 0)
    demos = flatten(rollout([make_task("train", i) for i in range(1024)]))
    for seed in SEEDS:
        student, control = copy.deepcopy(base), copy.deepcopy(base)
        corrected, repeated = demos.copy(), demos.copy()
        for r in range(plan["rounds"]):
            n = plan["goals_per_round"]
            tasks = list(challenges("train", n, r * n))
            current = collect(tasks, student, labels=True)
            expert = collect(tasks, labels=True)
            corrected.extend(flatten(current))
            repeated.extend(replay(current, expert, seed + r))
            num = update(student, corrected, 1, seed + r, batch_size=256)
            other = update(control, repeated, 1, seed + r, batch_size=256)
            if num != other or len(corrected) != len(repeated):
                raise ValueError("Unmatched intervention")
        save(f"student-{seed}", student, len(corrected))
        save(f"expert-{seed}", control, len(repeated))
    winner = max(reports, key=lambda row: row["score"])
    (dest / "selection.json").write_text(
        json.dumps(
            {"plan": digest(lock), "models": reports, "winner": winner["file"]},
            indent=2,
        )
    )
    print("Selected", winner["file"])


def selected(dest):
    lock = dest / "plan.json"
    plan = json.loads(lock.read_text())
    report = json.loads((dest / "selection.json").read_text())
    top = max(report["models"], key=lambda r: r["score"])
    if (
        plan["source"] != digest(Path(__file__))
        or digest(lock) != report["plan"]
        or top["file"] != report["winner"]
        or any(digest(dest / r["file"]) != r["sha256"] for r in report["models"])
    ):
        raise ValueError("The recovery study changed")
    return report


def score(folder):
    report = selected(folder)
    tasks = list(challenges("test", 4096))
    results = {}
    for row in report["models"]:
        name = row["file"]
        net = Actor.load(folder / name)
        paths = collect(tasks, net)
        results[name] = metrics(paths)
        print(name, results[name]["outcomes"], flush=True)
        with (folder / (name + ".outcomes")).open("x") as f:
            for path in paths:
                print(path.seed, path.skill, path.outcome, path.steps, file=f)
    with (folder / "test.json").open("x") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("fit", "score"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--parent", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mode == "fit":
        fit(args.parent, args.folder)
    else:
        score(args.folder)
