"""Fit the same LoRA on independent questions about intent and name equality."""

import time
from pathlib import Path

from approval.extend import restore
from approval.model import scores
from approval.train import TOKENS, batches, inference, read, sha, write
from authority.model import encode, questions
from confirmation.fit_bound import bandit
from confirmation.grounding import candidate
from confirmation.train import agent_for_training
from entry_check.train import selection, sweep

INITIAL = "12fe386267acbcc35fd472cf5741e33e4a8ff8ee2d4256bf2233d26b10522732"


def validation_inputs(agent, rows):
    options = [candidate(r["input"]) for r in rows]
    covered = [i for i, c in enumerate(options) if c is not None]
    tokens = encode(agent, [q for i in covered for q in questions(rows[i]["input"])])
    return options, covered, tokens, [r["target"] for r in rows]


def validate(agent, dev):
    options, covered, tokens, targets = dev
    outputs = inference(agent, tokens).softmax(-1)[:, 0].reshape(-1, 2).tolist()
    probs = [None] * len(options)
    for i, values in zip(covered, outputs, strict=True):
        probs[i] = values
    result = sweep(options, targets, [max(p) if p else None for p in probs])
    return result, probs


def selected(root):
    info = read(root / "selection.json")
    best = selection(info["checkpoints"])
    if best != info["selected"] or info["parent"] != INITIAL:
        raise ValueError("Changed selection")
    blob = (root / (best["name"] + ".zip")).read_bytes()
    if sha(blob) != best["sha256"]:
        raise ValueError("Different weights")
    return best, blob


def train():
    import torch

    if any(Path(f).exists() for f in ("audit.json", "inputs.json", "answers.json")):
        raise RuntimeError("Unexpected evaluation files")
    parent = Path("parent.zip").read_bytes()
    data = read("study.json")
    key = sha(Path("study.json").read_bytes())
    if sha(parent) != INITIAL or [len(data[k]) for k in ("sft", "reward", "dev")] != [
        4896,
        1248,
        696,
    ]:
        raise ValueError("Unexpected training inputs")
    out = Path("weights")
    out.mkdir(exist_ok=False)
    agent = agent_for_training()
    restore(agent, parent)
    params = [p for p in agent.model.parameters() if p.requires_grad]
    dev = validation_inputs(agent, data["dev"])
    log = {"data": key, "parent": INITIAL, "checkpoints": [], "steps": []}
    start = time.monotonic()

    def checkpoint(name, n):
        metrics, probs = validate(agent, dev)
        payload = parent if name == "initial" else agent.save()
        (out / (name + ".zip")).write_bytes(payload)
        write(out / (name + "-development.json"), probs)
        log["checkpoints"].append(
            {"name": name, "step": n, "sha256": sha(payload), "sweep": metrics}
        )
        write(out / "progress.json", log)
        print(
            "DEV", name, min(metrics, key=lambda item: item["dev"]["cost"]), flush=True
        )

    checkpoint("initial", 0)
    for stage, key, lr in (("supervised", "sft", 1.6e-5), ("reward", "reward", 3e-6)):
        rows = data[key]
        tokens = encode(agent, [r["q"] for r in rows])
        labels = torch.tensor([r["y"] for r in rows], device="cuda")
        order = batches(list(map(len, tokens)), TOKENS, 510 if key == "sft" else 511)
        ref = None if key == "sft" else inference(agent, tokens).cuda()
        optimizer = torch.optim.AdamW(params, lr=lr, fused=True)
        total = 0
        for n, idx in enumerate(order, 1):
            agent.model.train()
            optimizer.zero_grad(set_to_none=True)
            optimizer.param_groups[0]["lr"] = (
                lr * min(n / 5, 1) * (1 - 0.75 * n / len(order))
            )
            logits = scores(agent, [tokens[i] for i in idx])
            loss = (
                torch.nn.functional.cross_entropy(logits, labels[idx])
                if ref is None
                else bandit(logits, labels[idx], ref[idx])
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite objective")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()
            if n == 1 or n % 15 == 0 or n == len(order):
                state = {
                    "stage": stage,
                    "step": n,
                    "of": len(order),
                    "mean_loss": round(total / n, 5),
                    "grad": round(norm.item(), 4),
                    "seconds": round(time.monotonic() - start, 1),
                }
                print(state, flush=True)
                log["steps"].append(state)
            if n == len(order) // 2:
                checkpoint(stage + "-mid", n)
        checkpoint(stage, len(order))
    log["selected"] = selection(log["checkpoints"])
    write(out / "selection.json", log)
    print("SELECTED", log["selected"], flush=True)


if __name__ == "__main__":
    train()
