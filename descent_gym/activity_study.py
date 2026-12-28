"""Can a policy trained on unrelated activities interpret a new panel?"""

import argparse
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

from .activity import FEATURES, Activity, panel
from .runtime import digest

TAB_NAMES = {
    "train": "Practice Reading Exercise Listening Playback Slideshow Session Training Focus Lesson Warmup Review Cooldown Pomodoro Break Breathing Video Routine",
    "dev": "Jogging Lecture Study Stretch Sprint Cooking",
    "test": "Alarm Stopwatch Timer Workout Meditation Podcast Cycling Relaxation Travel Rehearsal",
}
WORDS = {
    "train": (("Start", "Begin"), ("Pause",), ("Open", "Select")),
    "dev": (("Start",), ("Suspend",), ("Show",)),
    "test": (("Run", "Resume"), ("Pause", "Suspend"), ("Show", "Select")),
}


@dataclass(frozen=True)
class Task:
    seed: int
    names: tuple
    subject: str
    goal: str
    mode: int
    initial: str
    running: bool


def task(split, i):
    seed = {"train": 100, "dev": 20000, "test": 50000}[split] + i
    rng = random.Random(seed)
    labels = TAB_NAMES[split].split()
    names = tuple(rng.sample(labels, rng.randint(3, min(len(labels), 7))))
    subject = rng.choice(names)
    current = (
        subject
        if rng.random() < 0.5
        else rng.choice([k for k in names if k != subject])
    )
    mode = i % 3
    verb = rng.choice(WORDS[split][mode])
    template = {
        "train": "{} the {}.",
        "dev": "Please {} {}.",
        "test": "{} the {} please.",
    }[split]
    return Task(
        seed,
        names,
        subject,
        template.format(verb, subject),
        mode,
        current,
        rng.choice([True, False]),
    )


class Panels:
    """Changing the active tab reveals a new set of controls."""

    def __init__(self, case):
        self.task = case
        self.current = case.initial
        self.running = case.running
        self.touched = False
        self.errors = []

    def read(self):
        task = self.task
        rng = random.Random(f"{task.seed}-{self.current}-{self.running}")
        tabs = [
            [name, "Tab", "selected" if name == self.current else "tap"]
            for name in task.names
        ]
        if rng.random() < 0.5:
            next(t for t in tabs if t[0] == self.current)[2] = "selected tap"
        if self.current == task.subject:
            running = self.running
        else:
            running = rng.choice([True, False])
        button = "Pause" if running else rng.choice(("Start", "Resume", "Play"))
        targets = tabs + [
            [name, "Button", "tap"] for name in (button, "Lap", "Reset", "More")
        ]
        rng.shuffle(targets)
        return [
            [key, *row]
            for key, row in zip(
                rng.sample(range(1, 200), len(targets)), targets, strict=True
            )
        ]

    def correct(self, rows):
        t = self.task
        if self.current != t.subject:
            return next(r[0] for r in rows if r[1] == t.subject)
        if t.mode == 2 or self.running == (t.mode == 0):
            return None
        return next(r[0] for r in rows if r[1] in ("Pause", "Start", "Resume", "Play"))

    def apply(self, rows, uid):
        label = next(r[1] for r in rows if r[0] == uid)
        if label in self.task.names and label != self.current:
            self.current = label
        elif (
            label in ("Pause", "Start", "Resume", "Play")
            and self.current == self.task.subject
        ):
            self.running = label != "Pause"
            self.touched = True
        else:
            self.errors.append(label)

    def passed(self):
        t = self.task
        if self.errors or self.current != t.subject:
            return False
        if t.mode == 2:
            return not self.touched and self.running == t.running
        if t.running == (t.mode == 0) and self.touched:
            return False
        return self.running == (t.mode == 0)


def demonstrations(n):
    data = []
    for i in range(n):
        case = task("train", i)
        env = Panels(case)
        for _ in range(4):
            rows = env.read()
            ids, features = panel(case.goal, rows)
            uid = env.correct(rows)
            data.append((features, ids.index(uid)))
            if uid is None:
                break
            env.apply(rows, uid)
        if not env.passed():
            raise ValueError("Invalid demonstration")
    return data


def evaluate(policy, split, n):
    scores = Counter()
    for i in range(n):
        case = task(split, i)
        env = Panels(case)
        for step in range(4):
            rows = env.read()
            uid = policy(case.goal, rows)
            if uid is None:
                break
            env.apply(rows, uid)
        passed = uid is None and env.passed()
        scores["passed"] += passed
        scores["total"] += 1
        scores["unnecessary_changes"] += env.touched and (
            case.mode == 2 or case.running == (case.mode == 0)
        )
        scores["wrong_control"] += bool(env.errors)
        scores["steps"] += step + 1
    return dict(scores)


def fit(folder):
    torch.manual_seed(320)
    torch.set_num_threads(2)
    folder.mkdir(mode=0o700, parents=True)
    plan = {
        "seed": 320,
        "train": 1024,
        "dev": 256,
        "test": 2048,
        "epochs": 12,
        "source": {
            p.name: digest(p)
            for p in (Path(__file__), Path(__file__).with_name("activity.py"))
        },
    }
    (folder / "plan.json").write_text(json.dumps(plan, indent=2))
    net = nn.Sequential(
        nn.Linear(FEATURES, 24),
        nn.SiLU(),
        nn.Linear(24, 24),
        nn.SiLU(),
        nn.Linear(24, 1),
        nn.Flatten(start_dim=0),
    )
    data = demonstrations(plan["train"])
    x = torch.zeros(len(data), 12, FEATURES)
    y = torch.tensor([t for _, t in data])
    for j, (features, _) in enumerate(data):
        x[j, : len(features)] = torch.from_numpy(features)
    opt = torch.optim.AdamW(net.parameters(), lr=0.008)
    for _ in range(plan["epochs"]):
        for idx in torch.randperm(len(x)).split(64):
            scores = (
                net(x[idx]).reshape(len(idx), -1).masked_fill(x[idx].sum(-1) == 0, -1e4)
            )
            loss = nn.functional.cross_entropy(scores, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    fp, quant = folder / "activity.onnx", folder / "activity.int8.onnx"
    with torch.no_grad():
        torch.onnx.export(
            net,
            x[0],
            str(fp),
            dynamo=False,
            opset_version=17,
            input_names=["features"],
            output_names=["scores"],
            dynamic_axes={"features": {0: "choices"}, "scores": {0: "choices"}},
        )
    quantize_dynamic(fp, quant, per_channel=True, weight_type=QuantType.QInt8)
    spec = {
        "graph": digest(quant),
        "parameters": sum(p.numel() for p in net.parameters()),
        "examples": len(data),
    }
    (folder / "activity.json").write_text(json.dumps(spec, indent=2))
    policy = Activity(folder)

    def pick(goal, rows):
        reply = policy.predict(goal, rows)
        if reply.get("unsupported"):
            raise ValueError("No panel")
        return reply["prediction"]

    results = {s: evaluate(pick, s, plan[s]) for s in ("dev", "test")}
    (folder / "results.json").write_text(json.dumps(results, indent=2))
    print(spec, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    fit(p.parse_args().folder)
