"""Train the language encoder and controller jointly on candidate choices."""

import argparse
import json
import math
import random
import time

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from compact import condition, data, model, text
from compact.state import observe
from compact.train import ROOT, Corpus, batches, digest, evaluate, objective, rates


def blocks(encoder, tokens, labels):
    # Fixed shapes keep Metal from compiling a graph for every screen.
    left = 0
    for width, rows in ((8, 128), (24, 40), (48, 20), (96, 10)):
        while left < len(labels) and len(tokens[labels[left]]) <= width:
            chunk = []
            for label in labels[left : left + rows]:
                seq = tokens[label]
                if len(seq) > width:
                    break
                chunk.append(seq + [0] * (width - len(seq)))
            n = len(chunk)
            chunk.extend([chunk[-1]] * (rows - n))
            yield torch.tensor(chunk, device=encoder.device), n
            left += n
    if left != len(labels):
        raise ValueError("Text exceeds token budget")


def encode(encoder, ids, n):
    mask = ids.ne(0)
    hidden = encoder.net(ids, attention_mask=mask).last_hidden_state
    return F.normalize((hidden * mask.unsqueeze(-1)).sum(1), dim=1)[:n]


def backward(net, encoder, tokens, states, targets):
    # Replay each encoder block with its gradient to bound activation memory.
    if encoder.net.training:
        raise ValueError("Disable encoder dropout before replaying gradients")
    labels = sorted(
        {s for obs in states for s in obs.labels}, key=lambda s: (len(tokens[s]), s)
    )
    chunks = list(blocks(encoder, tokens, labels))
    with torch.no_grad():
        vectors = torch.cat([encode(encoder, ids, n) for ids, n in chunks])
    vectors.requires_grad_()
    inputs = model.batch(
        states, {s: i for i, s in enumerate(labels)}, vectors, encoder.device
    )
    loss = F.cross_entropy(net(*inputs), torch.tensor(targets, device=encoder.device))
    loss.backward()
    start = 0
    for ids, n in chunks:
        encode(encoder, ids, n).backward(vectors.grad[start : start + n])
        start += n
    return loss.detach()


def save(module, path):
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in module.state_dict().items()}, path
    )
    return digest(path)


def run(args):
    start = time.monotonic()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    parent = ROOT / args.parent
    cfg = json.loads((parent / "config.json").read_text())
    dest = ROOT / args.name
    dest.mkdir(mode=0o700)
    if cfg.get("finetuned"):
        raise ValueError("Start from a controller with the frozen text encoder")
    device = args.device
    torch.set_num_threads(2)
    if device == "mps":
        torch.mps.set_per_process_memory_fraction(0.35)
    training = data.training()
    if args.augment:
        training = data.augment(training)
    dev = data.evaluation()
    params = cfg["architecture"]
    net = model.build(params)
    if (
        digest(parent / "best.safetensors")
        != json.loads((parent / "best.json").read_text())["sha256"]
    ):
        raise ValueError("Changed starting policy")
    net.load_state_dict(load_file(str(parent / "best.safetensors")))
    net.to(device)
    encoder = text.Encoder(device)
    encoder.net.pooler.requires_grad_(False)
    record = {
        "args": vars(args),
        "parent_sha256": digest(parent / "best.safetensors"),
        "architecture": params,
        "encoder": text.REVISION,
        "finetuned": True,
        "conditioned": args.conditioned,
        "train": data.summary(training),
        "dev": data.summary(dev),
    }
    (dest / "config.json").write_text(json.dumps(record, indent=2))
    samples = []
    for rows in training.values():
        for r in rows:
            obs = observe(r)
            samples.append((obs, obs.ids.index(r["target"])))
    dev_labels = text.vocabulary(dev)
    labels = sorted({s for obs, _ in samples for s in obs.labels})
    tokens = dict(
        zip(
            labels,
            encoder.tokenizer(labels, truncation=True, max_length=96).input_ids,
            strict=True,
        )
    )
    validation = Corpus(
        dev, device, encoder if args.conditioned else None, conditioned=args.conditioned
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": net.parameters(), "lr": args.lr},
            {"params": encoder.net.parameters(), "lr": args.encoder_lr},
        ],
        weight_decay=0.01,
        foreach=False,
    )
    total = math.ceil(len(samples) / args.batch) * args.epochs
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        [args.lr, args.encoder_lr],
        total_steps=total,
        pct_start=0.1,
        cycle_momentum=False,
    )
    trainable = sum(
        p.numel()
        for g in optimizer.param_groups
        for p in g["params"]
        if p.requires_grad
    )
    print(
        "Training",
        trainable,
        "parameters",
        len(samples),
        "examples",
        total,
        "updates",
        flush=True,
    )
    best = -math.inf
    for epoch in range(1, args.epochs + 1):
        net.train()
        encoder.net.eval()
        losses = []
        since = time.monotonic()
        for step, block in enumerate(batches(samples, args.batch, rng)):
            states, targets = zip(*block)
            optimizer.zero_grad(set_to_none=True)
            if args.conditioned:
                inputs = condition.inputs(encoder, tokens, states)
                loss = F.cross_entropy(
                    net(*inputs), torch.tensor(targets, device=device)
                )
                loss.backward()
                loss = loss.detach()
            else:
                loss = backward(net, encoder, tokens, states, targets)
            for group in optimizer.param_groups:
                torch.nn.utils.clip_grad_norm_(group["params"], 1.0)
            optimizer.step()
            schedule.step()
            losses.append(loss)
            if device == "mps":
                torch.mps.synchronize()
            if step in (0, 10, 25) or (step + 1) % 50 == 0:
                recent = float(torch.stack(losses[-50:]).mean())
                if not math.isfinite(recent):
                    raise ValueError("Diverged")
                print(
                    "epoch",
                    epoch,
                    "step",
                    step + 1,
                    "mean loss",
                    round(recent, 4),
                    "seconds",
                    round(time.monotonic() - since, 2),
                    "GPU MB",
                    torch.mps.driver_allocated_memory() // 1000000
                    if device == "mps"
                    else 0,
                    flush=True,
                )
        encoder.net.eval()
        if args.conditioned:
            results = evaluate(net, validation, batch_size=args.batch)
        else:
            validation.vectors = text.embeddings(
                dev_labels, device, encoder=encoder
            ).to(device)
            results = evaluate(net, validation)
        score = objective(results)
        metrics = {
            "epoch": epoch,
            "seconds": round(time.monotonic() - since, 2),
            "loss": float(torch.stack(losses).mean()),
            "accuracy": rates(results),
            "objective": score,
        }
        with (dest / "train.jsonl").open("a") as f:
            print(json.dumps(metrics), file=f)
        print(metrics, flush=True)
        if score > best:
            best = score
            checkpoint = {
                **metrics,
                "sha256": save(net, dest / "best.safetensors"),
                "encoder_sha256": save(encoder.net, dest / "encoder.safetensors"),
                "results": results,
            }
            (dest / "best.json").write_text(json.dumps(checkpoint))
    print("Finished in", round(time.monotonic() - start, 2), "seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--parent", default="relation")
    parser.add_argument("--seed", type=int, default=48)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.00008)
    parser.add_argument("--encoder-lr", type=float, default=0.000012)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--conditioned", action="store_true")
    parser.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    run(parser.parse_args())
