"""Train timing only where the supported Android form gives one candidate."""

import time
from pathlib import Path

from approval import model as timing
from approval.extend import restore
from approval.train import TOKENS, batches, inference, read, sha, write
from confirmation.grounding import candidate, state
from confirmation.train import agent_for_training, counts

PARENT = "7b53ca5366eb443348af7a417d745e88835bedf0e559a8e2b2246a36afe4dc7f"


def encode(agent, rows):
    candidates = [candidate(r["input"]) for r in rows]
    matched = [i for i, c in enumerate(candidates) if c is not None]
    states = [state(rows[i]["input"]) for i in matched]
    labels = [int(rows[i]["target"] is not None) for i in matched]
    if any(rows[i]["target"] not in (None, candidates[i]) for i in matched):
        raise ValueError("Unmatched target")
    return timing.encode(agent, states), labels, matched, candidates


def bandit(x, y, prior):
    import torch

    rewards = x.new_tensor([[1.0, -3.0], [-0.5, 1.0]])[y]
    q = x.softmax(-1)
    kl = (q * (x.log_softmax(-1) - prior.detach().log_softmax(-1))).sum(-1)
    return (0.08 * kl - torch.sum(q * rewards, dim=-1)).mean()


def train():
    import torch

    if Path("audit.json").exists() or Path("native.json").exists():
        raise RuntimeError("Evaluation inputs present")
    folder = Path("bound")
    folder.mkdir(exist_ok=False)
    agent = agent_for_training()
    parent = Path("timing.zip").read_bytes()
    if sha(parent) != PARENT:
        raise ValueError("Wrong timing parent")
    restore(agent, parent)
    inputs = read("optimization.json")
    params = [p for p in agent.model.parameters() if p.requires_grad]
    dev, _, which, bound = encode(agent, inputs["dev"])
    target = [r["target"] for r in inputs["dev"]]
    results = {"parent": PARENT, "checkpoints": [], "log": []}
    start = time.monotonic()

    def checkpoint(name, n):
        p = inference(agent, dev).softmax(-1)[:, 0].tolist()
        proposals = [None] * len(target)
        for i, v in zip(which, p, strict=True):
            if v < 0.5:
                proposals[i] = bound[i]
        blob = parent if name == "parent" else agent.save()
        (folder / (name + ".zip")).write_bytes(blob)
        row = {
            "name": name,
            "step": n,
            "dev": counts(proposals, target),
            "sha256": sha(blob),
            "seconds": round(time.monotonic() - start, 2),
        }
        results["checkpoints"].append(row)
        write(folder / "progress.json", results)
        print("Checkpoint", row, flush=True)

    checkpoint("parent", 0)
    for phase, lr in (("sft", 1.2e-5), ("reward", 3e-6)):
        tokens, labels, _, _ = encode(agent, inputs[phase])
        y = torch.tensor(labels, device="cuda")
        order = batches(list(map(len, tokens)), TOKENS, 449 if phase == "sft" else 450)
        prior = inference(agent, tokens).cuda() if phase == "reward" else None
        optimizer = torch.optim.AdamW(params, lr=lr, fused=True)
        weights = torch.tensor([3.0, 1.0], device="cuda")
        total = 0
        print(phase, "cases", len(tokens), "steps", len(order), flush=True)
        for step, ids in enumerate(order, 1):
            agent.model.train()
            optimizer.zero_grad(set_to_none=True)
            optimizer.param_groups[0]["lr"] = (
                lr * min(1, step / 3) * (1.0 - 0.6 * step / len(order))
            )
            logits = timing.scores(agent, [tokens[i] for i in ids])
            loss = (
                torch.nn.functional.cross_entropy(logits, y[ids], weight=weights)
                if prior is None
                else bandit(logits, y[ids], prior[ids])
            )
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()
            if step == 1 or step % 12 == 0 or step == len(order):
                row = {
                    "step": step,
                    "steps": len(order),
                    "phase": phase,
                    "loss": round(total / step, 6),
                    "seconds": round(time.monotonic() - start, 1),
                }
                print(row, flush=True)
                results["log"].append(row)
            if step == len(order) // 2:
                checkpoint(phase + "-mid", step)
        checkpoint(phase, len(order))
    winner = min(results["checkpoints"], key=lambda r: r["dev"]["cost"])
    write(folder / "selection.json", {**results, "selected": winner})
    print("SELECTED", winner, flush=True)


if __name__ == "__main__":
    train()
