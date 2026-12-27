"""Match expert replay to correction labels on the student's own numeric states."""

import argparse
import copy
import json
import random
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn

import grouped_entry
from compact.digit_policy import ERASE, STOP, DigitPolicy, encode

OUT = Path("runs/compact/digit-study")
SEEDS = (84, 211, 1251, 3908, 5109)
METHODS = ("correction", "replay")


def split():
    rng = random.Random(735901)
    goals = set()

    def cases(n, low=4, high=6):
        results = []
        while len(results) < n:
            width = rng.randint(low, high)
            goal = grouped_entry._number(rng, rng.randint(max(1, width - 3), width))
            if goal in goals:
                continue
            goals.add(goal)
            mode = len(results) % 8
            if mode < 4:
                current = ""
            elif mode < 6:
                current = grouped_entry._wrong(rng, goal[: rng.randint(1, len(goal))])
                current += "".join(
                    rng.choices("0123456789", k=rng.randint(0, width - len(current)))
                )
            elif mode == 6:
                current = goal[: rng.randrange(len(goal))]
            else:
                current = goal
            results.append((current.zfill(width), goal.zfill(width)))
        return results

    return {
        "initial": cases(1200),
        "round1": cases(600),
        "round2": cases(600),
        "dev": cases(384),
        "test": cases(1024),
        "long": cases(512, 7, 8),
    }


def teacher(state):
    current, goal = (s.lstrip("0") for s in state)
    choice = grouped_entry._key(current, goal, "erase")
    if choice is None:
        return STOP
    return ERASE if choice == "erase" else int(choice)


def change(current, key):
    value = current.lstrip("0")
    if key == ERASE:
        value = value[:-1]
    elif 0 <= key <= 9:
        if len(value) < len(current):
            value += str(key)
    else:
        raise ValueError("Invalid key")
    return value.zfill(len(current))


def trajectories(tasks, policy):
    paths = [[] for _ in tasks]
    current = [s[0] for s in tasks]
    active = list(range(len(tasks)))
    while active:
        states = [(current[i], tasks[i][1]) for i in active]
        targets = [teacher(s) for s in states]
        keys = targets if policy is None else policy(states)
        again = []
        for i, state, key, want in zip(active, states, keys, targets, strict=True):
            paths[i].append((state, key, want))
            if key == STOP:
                continue
            current[i] = change(current[i], key)
            if len(paths[i]) < 2 * len(current[i]) + 2:
                again.append(i)
        active = again
    return paths


def metrics(paths):
    return {
        "tasks": len(paths),
        "finished": sum(p[-1][1] == STOP and p[-1][0][0] == p[-1][0][1] for p in paths),
        "exact": sum(p[-1][1] == STOP and all(k == t for _, k, t in p) for p in paths),
        "errors": sum(k != t for p in paths for _, k, t in p),
        "extra": sum(t == STOP and k != STOP for p in paths for _, k, t in p),
        "decisions": sum(map(len, paths)),
    }


def labels(paths):
    return [(state, want) for p in paths for state, _, want in p]


def matched(paths, expert, seed):
    rng = random.Random(seed)
    samples = []
    for student, ref in zip(paths, expert, strict=True):
        if student[0][0] != ref[0][0]:
            raise ValueError("Unmatched start")
        pool = labels([ref])
        for start in range(0, len(student), len(pool)):
            more = min(len(pool), len(student) - start)
            samples.extend(rng.sample(pool, more))
    if len(samples) != sum(map(len, paths)):
        raise ValueError("Unmatched labels")
    return samples


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Conv1d(23, 48, 3, padding=1)
        self.second = nn.Conv1d(48, 48, 3, padding=1)
        self.out = nn.Linear(96, 12)

    def forward(self, x):
        x = self.second(self.first(x).relu()).relu()
        return self.out(torch.cat([x.amax(-1), x.mean(-1)], dim=-1))

    @torch.no_grad()
    def predict(self, states):
        return self(torch.from_numpy(encode(states))).argmax(-1).tolist()


def update(net, samples, epochs, seed):
    rng = random.Random(seed)
    x = torch.from_numpy(encode([s for s, _ in samples]))
    y = torch.tensor([k for _, k in samples])
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.005)
    order = list(range(len(samples)))
    for _ in range(epochs):
        rng.shuffle(order)
        for i in range(0, len(order), 128):
            idx = order[i : i + 128]
            loss = nn.functional.cross_entropy(net(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def plan(groups):
    return {
        "seeds": list(SEEDS),
        "groups": {
            k: sha256(json.dumps(v).encode()).hexdigest() for k, v in groups.items()
        },
        "files": {
            n: digest(n)
            for n in (
                "grouped_entry.py",
                "compact/digit_study.py",
                "compact/digit_policy.py",
            )
        },
        "method": "One initial epoch then two rounds of three epochs each. Compare five paired seeds. Select by exact development routes, then successful stops, then fewest errors. Report both methods for all seeds.",
    }


def train(groups):
    OUT.mkdir(mode=0o700)
    lock = OUT / "plan.json"
    lock.write_text(json.dumps(plan(groups), indent=2))
    initial = labels(trajectories(groups["initial"], None))
    entries = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        student = Net()
        update(student, initial, 1, seed)
        nets = {"correction": student, "replay": copy.deepcopy(student)}
        samples = {k: initial.copy() for k in METHODS}
        history = []
        for r in (1, 2):
            tasks = groups[f"round{r}"]
            paths = trajectories(tasks, student.predict)
            history.append(metrics(paths))
            samples["correction"].extend(labels(paths))
            samples["replay"].extend(
                matched(paths, trajectories(tasks, None), seed + r)
            )
            for k in METHODS:
                update(nets[k], samples[k], 3, seed + r)
        for k, net in nets.items():
            result = metrics(trajectories(groups["dev"], net.predict))
            path = OUT / f"{seed}-{k}.npz"
            np.savez(
                path, **{p: t.detach().numpy() for p, t in net.state_dict().items()}
            )
            row = {
                "seed": seed,
                "method": k,
                "examples": len(samples[k]),
                "student": history,
                "parameters": sum(p.numel() for p in net.parameters()),
                "file": path.name,
                "sha256": digest(path),
                "dev": result,
            }
            entries.append(row)
            print(
                seed,
                k,
                len(samples[k]),
                history[0]["errors"],
                history[1]["errors"],
                result,
                flush=True,
            )
    winner = max(
        entries,
        key=lambda r: (r["dev"]["exact"], r["dev"]["finished"], -r["dev"]["errors"]),
    )
    with (OUT / "selection.json").open("x") as f:
        json.dump(
            {
                "initial": len(initial),
                "models": entries,
                "winner": winner["file"],
                "plan": digest(lock),
            },
            f,
            indent=2,
        )
    print("Selected", winner["file"], flush=True)


def selected(groups):
    record = json.loads((OUT / "selection.json").read_text())
    lock = OUT / "plan.json"
    if digest(lock) != record["plan"] or plan(groups) != json.loads(lock.read_text()):
        raise ValueError("Changed study")
    for row in record["models"]:
        if digest(OUT / row["file"]) != row["sha256"]:
            raise ValueError("Changed weights")
    return record


def score(groups):
    record = selected(groups)
    report = {}
    for name in ("test", "long"):
        tasks = groups[name]
        report[name] = {"teacher": metrics(trajectories(tasks, None))}
        for meta in record["models"]:
            path = OUT / meta["file"]
            net = Net()
            with np.load(path, allow_pickle=False) as data:
                net.load_state_dict({k: torch.from_numpy(v) for k, v in data.items()})
            paths = trajectories(tasks, net.predict)
            report[name][meta["file"]] = metrics(paths)
            print(name, meta["file"], report[name][meta["file"]], flush=True)
            if path.name == record["winner"]:
                portable = DigitPolicy(path)
                decisions = [(s, k) for p in paths for s, k, _ in p]
                for start in range(0, len(decisions), 128):
                    states, pred = zip(*decisions[start : start + 128])
                    if portable.predict(states) != list(pred):
                        raise ValueError("NumPy and training runtime disagree")
                times = []
                for state, _ in decisions[:300]:
                    before = time.perf_counter_ns()
                    portable(*state)
                    times.append((time.perf_counter_ns() - before) / 1e6)
                report[name]["median_ms"] = float(np.median(times[20:]))
                print(
                    "Warm single example median ms",
                    report[name]["median_ms"],
                    flush=True,
                )
    with (OUT / "report.json").open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("train", "score"))
    torch.set_num_threads(1)
    args = p.parse_args()
    (train if args.mode == "train" else score)(split())
