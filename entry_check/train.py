"""Training from the frozen timing weights with literal field observations."""

import time
from pathlib import Path

from approval.extend import restore
from approval.model import scores
from approval.train import TOKENS, batches, inference, read, sha, write
from confirmation.fit_bound import bandit
from confirmation.grounding import candidate
from confirmation.train import agent_for_training, counts
from entry_check.model import context, encode

START = "d8e3e0d70254ad1dbbd3ab16d2df61b4d9c28a1979cc9423bfbed7b19899ad1a"
DATA = "3a760928bc8342d6f82ed0b3068cc7912972c6ab3a474d5c40730a59c97f3de5"
CUTOFFS = (0.02, 0.10, 0.25, 0.5)
NAMES = ("initial", "supervised-mid", "supervised", "reward-mid", "reward")


def performance(actions, targets):
    metric = counts(actions, targets)
    metric["cost"] = 8 * metric["bad_proposals"] + metric["early"]
    return metric


def sweep(options, targets, waits):
    if any(
        (a is None) != (p is None) or (p is not None and not 0 <= p <= 1)
        for a, p in zip(options, waits, strict=True)
    ):
        raise ValueError("Invalid scores")
    rows = []
    for t in CUTOFFS:
        guesses = [
            a if p is not None and p < t else None
            for a, p in zip(options, waits, strict=True)
        ]
        rows.append({"threshold": t, "dev": performance(guesses, targets)})
    return rows


def selection(records):
    if [r["name"] for r in records] != list(NAMES):
        raise ValueError("Unexpected checkpoint list")
    choices = []
    for r in records:
        if [v["threshold"] for v in r["sweep"]] != list(CUTOFFS):
            raise ValueError("Unexpected threshold")
        for v in r["sweep"]:
            choices.append({**{k: r[k] for k in ("name", "sha256", "step")}, **v})
    return min(choices, key=lambda x: x["dev"]["cost"])


def split(agent, rows):
    matched, examples, labels, options = [], [], [], []
    for i, r in enumerate(rows):
        obs = r["input"]
        option = candidate(obs)
        options.append(option)
        if option is not None:
            if r["target"] not in (None, option):
                raise ValueError("Wrong target match")
            matched.append(i)
            examples.append(context(obs))
            labels.append(int(r["target"] is not None))
    return encode(agent, examples), matched, labels, options


def validation(agent, dev, targets):
    tokens, idx, _, options = dev
    probs = inference(agent, tokens).softmax(-1)[:, 0].tolist()
    p = [None] * len(options)
    for i, v in zip(idx, probs, strict=True):
        p[i] = v
    return sweep(options, targets, p), p


def train():
    import torch

    parent = Path("parent.zip").read_bytes()
    if sha(parent) != START or sha(Path("study.json").read_bytes()) != DATA:
        raise ValueError("Different initial weights or data")
    if any(Path(x).exists() for x in ("blind.json", "answers.json", "native.json")):
        raise RuntimeError("Evaluation data must be isolated")
    root = Path("weights")
    root.mkdir(exist_ok=False)
    agent = agent_for_training()
    restore(agent, parent)
    params = [p for p in agent.model.parameters() if p.requires_grad]
    if sum(p.numel() for p in params) != 7667712:
        raise ValueError("Unexpected parameters")
    inputs = read("study.json")
    dev = split(agent, inputs["dev"])
    targets = [r["target"] for r in inputs["dev"]]
    log = {"parent": START, "data": DATA, "checkpoints": [], "steps": []}
    start = time.monotonic()

    def checkpoint(name, n):
        metrics, p = validation(agent, dev, targets)
        blob = parent if name == "initial" else agent.save()
        (root / (name + ".zip")).write_bytes(blob)
        entry = {
            "name": name,
            "step": n,
            "sha256": sha(blob),
            "sweep": metrics,
            "seconds": round(time.monotonic() - start, 2),
        }
        log["checkpoints"].append(entry)
        write(root / (name + "-development.json"), p)
        write(root / "progress.json", log)
        print("DEV", name, min(metrics, key=lambda v: v["dev"]["cost"]), flush=True)

    checkpoint("initial", 0)
    for phase, key, lr in (("supervised", "sft", 1.5e-5), ("reward", "reward", 3e-6)):
        tokens, _, labels, _ = split(agent, inputs[key])
        if len(tokens) != len(inputs[key]):
            raise ValueError("Missing training controls")
        reference = inference(agent, tokens).cuda() if phase == "reward" else None
        y = torch.tensor(labels, device="cuda")
        order = batches(
            list(map(len, tokens)), TOKENS, 787 if phase == "supervised" else 788
        )
        optimizer = torch.optim.AdamW(params, lr=lr, fused=True)
        class_weights = torch.tensor([1.8, 1.0], device="cuda")
        cumulative = 0
        print(phase, len(tokens), "inputs", len(order), "updates", flush=True)
        for n, indices in enumerate(order, 1):
            agent.model.train()
            optimizer.zero_grad(set_to_none=True)
            optimizer.param_groups[0]["lr"] = (
                lr * min(n / 5, 1) * (1 - 0.75 * n / len(order))
            )
            x = scores(agent, [tokens[i] for i in indices])
            loss = (
                torch.nn.functional.cross_entropy(x, y[indices], weight=class_weights)
                if reference is None
                else bandit(x, y[indices], reference[indices])
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            optimizer.step()
            cumulative += loss.item()
            if n == 1 or n % 12 == 0 or n == len(order):
                row = {
                    "phase": phase,
                    "n": n,
                    "of": len(order),
                    "mean_loss": round(cumulative / n, 6),
                    "grad_norm": round(norm.item(), 4),
                    "seconds": round(time.monotonic() - start, 2),
                }
                log["steps"].append(row)
                print(row, flush=True)
            if n == len(order) // 2:
                checkpoint(phase + "-mid", n)
        checkpoint(phase, len(order))
    log["selected"] = selection(log["checkpoints"])
    write(root / "selection.json", log)
    print("CHOSEN", log["selected"], flush=True)


if __name__ == "__main__":
    train()
