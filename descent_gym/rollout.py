"""Advance independent active phones in one policy pass per tick."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch

from .features import encode
from .world import Phone, teacher


@dataclass
class Example:
    state: np.ndarray
    target: int
    choice: int
    logp: float = 0.0
    value: float = 0.0
    reward: float = 0.0
    advantage: float = 0.0


@dataclass
class Episode:
    seed: int
    skill: str
    outcome: str
    steps: int
    recovery: bool
    examples: list[Example]


def record(env, examples):
    task = env.task
    return Episode(
        task.seed,
        "cancel" if task.cancel_at >= 0 else task.skill,
        env.defect or "passed",
        len(env.history),
        task.start in ("dirty", "wrong", "other"),
        examples,
    )


@torch.inference_mode()
def batch(tasks, net=None, *, sample=False, collect=True):
    worlds = [Phone(t) for t in tasks]
    paths = [[] for _ in worlds]
    active = list(range(len(tasks)))
    while active:
        frames = [worlds[i].observe() for i in active]
        if net is None:
            if not collect or sample:
                raise ValueError("Teacher is only available to collectors")
            picked = [None] * len(active)
        if collect:
            states = encode(frames)
        if net is not None:
            if sample:
                if not collect:
                    raise ValueError("Sampling requires recording")
                x = torch.from_numpy(states).to(next(net.parameters()).device)
                logits, values = net(x)
                dist = torch.distributions.Categorical(logits=logits)
                draws = dist.sample()
                picked = draws.tolist()
                logps = dist.log_prob(draws).tolist()
                scores = values.tolist()
            elif not collect:
                picked = net.predict(frames)
            else:
                x = torch.from_numpy(states).to(next(net.parameters()).device)
                picked = net(x)[0].argmax(1).tolist()
        again = []
        for j, (i, frame, choice) in enumerate(
            zip(active, frames, picked, strict=True)
        ):
            env = worlds[i]
            if collect:
                target = frame.choices.index(teacher(env, frame))
                if choice is None:
                    choice = target
                steps = paths[i]
                steps.append(
                    Example(
                        states[j, : len(frame.choices)].astype(np.uint8),
                        target,
                        choice,
                        logps[j] if sample else 0.0,
                        scores[j] if sample else 0.0,
                    )
                )
            if type(choice) is not int or not 0 <= choice < len(frame.choices):
                raise ValueError("Invalid choice")
            end = env.step(frame.choices[choice])
            if not end:
                again.append(i)
            if collect and sample:
                penalty = (
                    2.0
                    if env.defect in ("wrong_edit", "forbidden", "after_cancel")
                    else 1.0
                )
                steps[-1].reward = (1.0 if env.passed() else -penalty) if end else -0.02
        active = again
    return [record(w, p) for w, p in zip(worlds, paths, strict=True)]


def rollout(tasks, net=None, width=128, **kwargs):
    if width <= 0:
        raise ValueError("Invalid parallelism")
    return [
        episode
        for i in range(0, len(tasks), width)
        for episode in batch(tasks[i : i + width], net, **kwargs)
    ]


def metrics(episodes):
    total = Counter()
    passed = Counter()
    outcomes = Counter()
    for e in episodes:
        for group in ["all", e.skill] + (
            ["recovery"] if e.recovery and e.skill != "cancel" else []
        ):
            total[group] += 1
            passed[group] += int(e.outcome == "passed")
        outcomes[e.outcome] += 1
    return {
        "passed": dict(passed),
        "total": dict(total),
        "outcomes": dict(outcomes),
        "steps": sum(e.steps for e in episodes),
    }


def replay(student, expert, seed):
    rng = random.Random(seed)
    labels = []
    for a, b in zip(student, expert, strict=True):
        if a.seed != b.seed or not b.examples or b.outcome != "passed":
            raise ValueError("Mismatched teacher or trajectory")
        for i in range(0, a.steps, b.steps):
            labels.extend(rng.sample(b.examples, min(b.steps, a.steps - i)))
    return labels


def flatten(paths):
    return [ex for path in paths for ex in path.examples]
