"""Specialize a fresh attention LoRA for a populated Android dialog."""

import math
import time
from pathlib import Path

from approval.train import MODEL, REVISION, TOKENS, batches, read, sha, write
from confirmation import model

SEED = 316
KL = 0.08


def agent_for_training():
    import torch

    from learner import Agent

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    return Agent(
        {"rank": 8, "pixels": 262144, "model_id": MODEL, "model_revision": REVISION}
    )


def label(action):
    if action is None:
        return 0
    if type(action) is not int or not 0 <= action < 5:
        raise ValueError("Bad action index")
    return action + 1


def expected_loss(logits, labels, reference):
    import torch

    if logits.ndim != 2 or logits.shape[-1] != 6 or reference.shape != logits.shape:
        raise ValueError("Expected six decisions")
    # Prefer a missed action to a wrong tap. Evaluate every available outcome.
    choices = torch.arange(6, device=labels.device)[None, :]
    rewards = torch.where(
        choices == labels[:, None], 1.0, torch.where(choices == 0, -0.5, -3.0)
    )
    p = logits.softmax(-1)
    divergence = (
        p * (logits.log_softmax(-1) - reference.detach().log_softmax(-1))
    ).sum(-1)
    return (KL * divergence - (p * rewards).sum(-1)).mean()


def infer(agent, tokens):
    import torch

    agent.model.eval()
    out = torch.empty((len(tokens), 6), dtype=torch.float32)
    with torch.no_grad():
        for ids in batches(list(map(len, tokens)), 2 * TOKENS, SEED):
            out[ids] = model.logits(agent, [tokens[i] for i in ids]).cpu()
    if not torch.isfinite(out).all():
        raise RuntimeError("Nonfinite predicted scores")
    return out


def counts(predictions, targets):
    if not targets or len(predictions) != len(targets):
        raise ValueError("Missing development outcomes")
    pairs = list(zip(predictions, targets, strict=True))
    bad = sum(a != b and a is not None for a, b in pairs)
    early = sum(a is None and b is not None for a, b in pairs)
    return {
        "n": len(pairs),
        "correct": len(pairs) - bad - early,
        "bad_proposals": bad,
        "early": early,
        "cost": 4 * bad + early,
    }


def train():
    import torch

    if Path("audit.json").exists():
        raise RuntimeError("Hold evaluation inputs off the machine")
    root = Path("weights")
    root.mkdir(exist_ok=False)
    start = time.monotonic()
    agent = agent_for_training()
    params = [p for p in agent.model.parameters() if p.requires_grad]
    if sum(p.numel() for p in params) != 7667712 or any(
        "lora_" not in k for k, p in agent.model.named_parameters() if p.requires_grad
    ):
        raise RuntimeError("Unexpected trainable parameters")
    data = read("optimization.json")
    tokens = {
        k: model.encode(agent, [row["input"] for row in rows])
        for k, rows in data.items()
    }
    dev = [r["target"] for r in data["dev"]]
    results = {
        "base": MODEL,
        "revision": REVISION,
        "seed": SEED,
        "gpu": torch.cuda.get_device_name(),
        "data": sha(Path("optimization.json").read_bytes()),
        "checkpoints": [],
        "log": [],
    }

    def checkpoint(name, n):
        pred = [model.action(i) for i in infer(agent, tokens["dev"]).argmax(1).tolist()]
        archive = agent.save()
        (root / (name + ".zip")).write_bytes(archive)
        stats = {
            "name": name,
            "step": n,
            "dev": counts(pred, dev),
            "sha256": sha(archive),
            "elapsed": round(time.monotonic() - start, 2),
        }
        print("Checkpoint", stats, flush=True)
        results["checkpoints"].append(stats)
        write(root / "development.json", results)

    for phase, lr, offset in (("sft", 2e-5, 0), ("reward", 4e-6, 1)):
        all_tokens = tokens[phase]
        targets = torch.tensor([label(r["target"]) for r in data[phase]], device="cuda")
        order = batches(list(map(len, all_tokens)), TOKENS, SEED + offset)
        ref = infer(agent, all_tokens).cuda() if phase == "reward" else None
        optimizer = torch.optim.AdamW(params, lr=lr, fused=True, weight_decay=0.01)
        accumulated = 0.0
        elapsed = time.monotonic()
        print(
            "Starting",
            phase,
            len(all_tokens),
            "cases",
            len(order),
            "updates",
            flush=True,
        )
        for step, ids in enumerate(order, 1):
            agent.model.train()
            optimizer.zero_grad(set_to_none=True)
            warmup = min(1.0, step / max(1, len(order) * 0.05))
            optimizer.param_groups[0]["lr"] = (
                lr * warmup * (0.65 + 0.35 * math.cos(math.pi * step / len(order)))
            )
            logits = model.logits(agent, [all_tokens[i] for i in ids])
            if ref is None:
                loss = torch.nn.functional.cross_entropy(logits, targets[ids])
            else:
                loss = expected_loss(logits, targets[ids], ref[ids])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            accumulated += loss.item()
            if step % 12 == 0 or step in (1, len(order)):
                stats = {
                    "phase": phase,
                    "step": step,
                    "steps": len(order),
                    "avg_loss": round(accumulated / step, 6),
                    "norm": round(norm.item(), 3),
                    "seconds": round(time.monotonic() - elapsed, 1),
                    "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                }
                print(stats, flush=True)
                results["log"].append(stats)
            if step == len(order) // 2:
                checkpoint(phase + "-mid", step)
        optimizer.zero_grad(set_to_none=True)
        checkpoint(phase, len(order))
    results["selected"] = min(results["checkpoints"], key=lambda c: c["dev"]["cost"])
    results["seconds"] = round(time.monotonic() - start, 2)
    write(root / "selection.json", results)
    print("SELECTED", results["selected"], flush=True)


if __name__ == "__main__":
    train()
