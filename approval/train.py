"""Fit a proposal filter using demonstrations and exact two-step returns."""

import hashlib
import json
import math
import random
import time
from pathlib import Path

from approval import model
from followup.intent import RELEASE

SEED = 42
TOKENS = 2880
KL = 0.10
REWARDS = ((1.0, -2.0, -2.0), (-0.5, 1.0, -2.0), (-0.5, -0.5, 1.0))
MODEL = "Qwen/Qwen3-VL-8B-Instruct"
REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
HEAD = "fdf70bd51f3ce7c6d241058fa19c6ad56037777ed5498fac5653017ad92d12a3"


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load():
    import torch

    from learner import Agent

    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    cfg = {
        "model_id": MODEL,
        "model_revision": REVISION,
        "pixels": 262144,
        "rank": 8,
        "batch": 4,
        "size": "8b",
        "coordinates": True,
        "full_state": True,
        "action_state": True,
        "keypad_progress": True,
        "numeric_context": True,
        "gpu": "A40",
    }
    release = Path("release.zip").read_bytes()
    if sha(release) != RELEASE:
        raise ValueError("Unexpected selector")
    return Agent(cfg, release)


def endpoints(logits):
    import torch

    if logits.ndim != 3 or logits.shape[1:] != (2, 2):
        raise ValueError("Expected two actions at each of two steps")
    p = logits.softmax(-1)
    return torch.stack(
        (p[:, 0, 0], p[:, 0, 1] * p[:, 1, 0], p[:, 0, 1] * p[:, 1, 1]), dim=1
    )


def objective(logits, depth, reference):
    # Exact policy gradient over all three possible stopping points.
    current = endpoints(logits)
    ref = endpoints(reference.detach())
    reward = current.new_tensor(REWARDS)[depth]
    value = (current * reward).sum(-1)
    kl = (current * (current.clamp_min(1e-15).log() - ref.clamp_min(1e-15).log())).sum(
        -1
    )
    return (KL * kl - value).mean()


def depth_of(pair):
    first, second = pair
    return 0 if first >= 0.5 else 1 if second >= 0.5 else 2


def validation(single, routes, probabilities):
    if len(probabilities) != len(single) + 2 * len(routes):
        raise ValueError("Wrong number of decisions")
    if any(not 0 <= p <= 1 for p in probabilities):
        raise ValueError("Invalid probability")
    pairs = probabilities[len(single) :]
    predicted = [int(p < 0.5) for p in probabilities[: len(single)]]
    target = [int(not r["wait"]) for r in single]
    predicted += [depth_of(pairs[i : i + 2]) for i in range(0, len(pairs), 2)]
    target += [r["depth"] for r in routes]
    crossed = sum(a > b for a, b in zip(predicted, target, strict=True))
    early = sum(a < b for a, b in zip(predicted, target, strict=True))
    return {
        "correct": len(target) - crossed - early,
        "n": len(target),
        "crossed": crossed,
        "early": early,
        "cost": 4 * crossed + early,
    }


def batches(lengths, limit, seed):
    if not lengths or not 0 < min(lengths) <= max(lengths) <= limit:
        raise ValueError("Check batch limits")
    rng = random.Random(seed)
    ids = list(range(len(lengths)))
    rng.shuffle(ids)
    ids.sort(key=lengths.__getitem__)
    out = []
    block = []
    for k in ids:
        if (len(block) + 1) * lengths[k] > limit:
            out.append(block)
            block = []
        block.append(k)
    out.append(block)
    rng.shuffle(out)
    return out


def inference(agent, tokens):
    import torch

    agent.model.eval()
    output = torch.empty((len(tokens), 2), dtype=torch.float32)
    with torch.no_grad():
        for ids in batches(list(map(len, tokens)), 2 * TOKENS, SEED):
            output[ids] = model.scores(agent, [tokens[i] for i in ids]).cpu()
    if not torch.isfinite(output).all():
        raise ValueError("Nonfinite evaluation")
    return output


def optimize(agent, params, tag, tokens, targets, order, lr, checkpoint, ref=None):
    import torch

    optim = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, fused=True)
    start = time.monotonic()
    total = 0
    running = 0
    losses = []
    for step, ids in enumerate(order, 1):
        agent.model.train()
        selected = ids if ref is None else [j for i in ids for j in (2 * i, 2 * i + 1)]
        block = [tokens[k] for k in selected]
        total += sum(map(len, block))
        mult = min(1.0, step / max(1, round(len(order) * 0.04)))
        optim.param_groups[0]["lr"] = (
            lr * mult * (0.65 + 0.35 * math.cos(math.pi * step / len(order)))
        )
        optim.zero_grad(set_to_none=True)
        logits = model.scores(agent, block)
        if ref is None:
            loss = torch.nn.functional.cross_entropy(logits, targets[ids])
        else:
            loss = objective(logits.view(-1, 2, 2), targets[ids], ref[ids])
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite objective")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optim.step()
        running += loss.detach().item()
        if step % 12 == 0 or step == 1 or step == len(order):
            seconds = time.monotonic() - start
            rec = {
                "phase": tag,
                "step": step,
                "steps": len(order),
                "avg_loss": round(running / step, 6),
                "norm": round(norm.item(), 3),
                "seconds": round(seconds, 1),
                "tokens_s": round(total / seconds),
                "peak_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            }
            print(json.dumps(rec), flush=True)
            losses.append(rec)
        if ref is None and step == len(order) // 2:
            checkpoint("sft-mid", step)
    optim.zero_grad(set_to_none=True)
    checkpoint(tag, len(order))
    return losses


def train():
    import torch

    started = time.monotonic()
    root = Path("weights")
    root.mkdir(exist_ok=False)
    if Path("test.json").exists():
        raise ValueError("Do not stage test inputs until selection is complete")
    train = read("train.json")
    dev = read("dev.json")
    print("Loading 8B", torch.__version__, torch.cuda.get_device_name(), flush=True)
    agent = load()
    tunable = [(n, p) for n, p in agent.model.named_parameters() if p.requires_grad]
    if not tunable or any("lora_" not in n for n, _ in tunable):
        raise RuntimeError("Expected attention LoRA only")
    params = [p for _, p in tunable]
    data = {
        "gpu": torch.cuda.get_device_name(),
        "trainable": sum(p.numel() for p in params),
        "torch": torch.__version__,
        "seed": SEED,
        "kl": KL,
        "rewards": REWARDS,
        "checkpoints": [],
        "progress": [],
    }
    devtokens = model.encode(
        agent, dev["single"] + [s for r in dev["routes"] for s in r["states"]]
    )

    def checkpoint(name, step):
        probs = inference(agent, devtokens).softmax(-1)[:, 0].tolist()
        metrics = validation(dev["single"], dev["routes"], probs)
        blob = agent.save()
        (root / (name + ".zip")).write_bytes(blob)
        line = {
            "name": name,
            "step": step,
            "sha256": sha(blob),
            "dev": metrics,
            "elapsed": round(time.monotonic() - started, 2),
        }
        data["checkpoints"].append(line)
        write(root / "dev.json", data)
        print(json.dumps(line), flush=True)

    single = train["single"]
    tokens = model.encode(agent, single)
    targets = torch.tensor([int(not r["wait"]) for r in single], device="cuda")
    order = batches(list(map(len, tokens)), TOKENS, SEED)
    print(
        "SFT",
        len(tokens),
        "states",
        sum(map(len, tokens)),
        "tokens",
        len(order),
        "steps",
        flush=True,
    )
    data["progress"].extend(
        optimize(agent, params, "sft", tokens, targets, order, 1.5e-5, checkpoint)
    )
    routes = train["routes"]
    pairs = model.encode(agent, [s for r in routes for s in r["states"]])
    depths = torch.tensor([r["depth"] for r in routes], device="cuda")
    lengths = [
        max(len(a), len(b)) * 2 for a, b in zip(pairs[::2], pairs[1::2], strict=True)
    ]
    ref = inference(agent, pairs).view(-1, 2, 2).cuda()
    print(
        "RL", len(routes), "routes", sum(map(len, pairs)), "tokens per pass", flush=True
    )
    for i, rate in enumerate((3e-6, 1.5e-6), 1):
        order = batches(lengths, TOKENS, SEED + i)
        data["progress"].extend(
            optimize(
                agent, params, f"rl-{i}", pairs, depths, order, rate, checkpoint, ref
            )
        )
    winner = min(data["checkpoints"], key=lambda row: row["dev"]["cost"])
    data["selected"] = winner
    data["seconds"] = round(time.monotonic() - started, 2)
    write(root / "selection.json", data)
    print("SELECTED", json.dumps(winner), flush=True)


if __name__ == "__main__":
    train()
