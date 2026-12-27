"""Supervised learning on local Android controls and synthetic routes."""

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from compact import data, forms, model, order, tabs, text
from compact.state import observe
from compact.text import digest
from policy import report

ROOT = Path("runs/compact")


class Corpus:
    def __init__(self, groups, device, encoder=None, *, conditioned=False):
        self.groups = groups
        self.device = device
        self.sets = {
            name: [observe(row) for row in rows] for name, rows in groups.items()
        }
        self.conditioned = conditioned
        words = text.vocabulary(groups)
        if conditioned:
            if encoder is None:
                raise ValueError("Missing contextual encoder")
            self.encoder = encoder
            self.tokens = dict(
                zip(
                    words,
                    encoder.tokenizer(words, truncation=True, max_length=96).input_ids,
                    strict=True,
                )
            )
            return
        self.lookup = {word: i for i, word in enumerate(words)}
        self.vectors = text.embeddings(
            words, device, ROOT if encoder is None else None, encoder=encoder
        ).to(device)

    def inputs(self, states):
        if self.conditioned:
            from compact import condition

            return condition.inputs(self.encoder, self.tokens, states)
        return model.batch(states, self.lookup, self.vectors, self.device)

    def examples(self):
        for name, rows in self.groups.items():
            for r, s in zip(rows, self.sets[name], strict=True):
                yield s, s.ids.index(r["target"])


def scores(net, args):
    if net is not None:
        return net(*args)
    vectors, _, counts, _ = args
    goal = vectors.gather(1, counts[:, None, None].expand(-1, 1, vectors.shape[-1]))
    sims = (vectors * goal).sum(-1) * 10
    return sims.masked_fill(
        torch.arange(sims.size(1), device=sims.device)[None] >= counts[:, None], -1e4
    )


@torch.no_grad()
def evaluate(net, corpus, batch_size=96):
    if net is not None:
        net.eval()
    output = {}
    for name, rows in corpus.groups.items():
        preds = []
        states = corpus.sets[name]
        for offset in range(0, len(rows), batch_size):
            items = states[offset : offset + batch_size]
            probs = scores(net, corpus.inputs(items)).softmax(-1).cpu()
            if not torch.isfinite(probs).all():
                raise ValueError("Invalid probabilities")
            for i, (obs, p) in enumerate(zip(items, probs, strict=True)):
                r = rows[offset + i]
                j = int(p.argmax())
                preds.append(
                    {
                        "id": r["id"],
                        "prediction": obs.ids[j],
                        "target": r["target"],
                        "confidence": float(p[j]),
                        "p_stop": float(p[0]),
                    }
                )
        output[name] = {"stats": report(preds), "predictions": preds}
    return output


def rates(results):
    return {
        k: round(100 * v["stats"]["correct"] / v["stats"]["n"], 2)
        for k, v in results.items()
    }


def objective(results):
    # Favor public transfer and charge separately for unsafe proposals.
    r = rates(results)
    names = ("lab", "search", "dialog", "arrival", "consent", "menus")
    utility = sum(r[k] for k in names) / len(names)
    n = sum(results[k]["stats"]["stop_cases"] for k in names)
    false_actions = sum(results[k]["stats"]["false_tap"] for k in names)
    return round(
        0.4 * r["navigation"]
        + 0.3 * r["goal"]
        + 0.3 * utility
        - 10 * false_actions / n,
        4,
    )


def batches(examples, size, rng):
    rng.shuffle(examples)
    examples.sort(key=lambda pair: (len(pair[0].labels) - 1) // 8)
    blocks = [examples[i : i + size] for i in range(0, len(examples), size)]
    rng.shuffle(blocks)
    return blocks


def run(args):
    start = time.monotonic()
    dest = ROOT / args.name
    dest.mkdir(mode=0o700, parents=True)
    device = args.device
    torch.set_num_threads(2)
    if device == "mps":
        torch.mps.set_per_process_memory_fraction(0.35)
    if args.replay_only and not args.rollouts:
        raise ValueError("The replay control requires training rollouts")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    if args.keypad or args.forms or args.tabs:
        if (
            sum((args.keypad, args.forms, bool(args.tabs))) > 1
            or args.parent
            or args.rollouts
            or args.augment
            or args.practice
            or args.ask_first
            or args.order
            or args.sparse
        ):
            raise ValueError("Specialists require separate training data")
        if args.tabs:
            train = {"tabs": list(tabs.examples("train", copies=args.tabs == "mixed"))}
            dev = {"tabs": list(tabs.examples("dev"))}
        else:
            train, dev = data.keypads() if args.keypad else forms.groups()
    else:
        train, dev = data.training(), data.evaluation()
    if args.augment or args.practice:
        train = data.augment(train)
    if args.practice:
        train = data.practice(train)
    requested_order = list(order.examples(train["search"])) if args.order else []
    sparse = data.controls_only(train) if args.sparse else []
    if args.rollouts:
        train = data.adaptation(train, ROOT / args.rollouts, args.replay_only)
    if sparse:
        train["controls"] = sparse
    if requested_order:
        train["order"] = requested_order
    if args.ask_first:
        train = data.ask_first(train)
    config = {
        "width": args.width,
        "layers": args.layers,
        "dropout": args.dropout,
        "relational": args.relational
        or args.context
        or args.keypad
        or args.forms
        or bool(args.tabs),
        "mask_text": args.mask_text,
        "context": args.context or args.keypad or args.forms or bool(args.tabs),
        "keypad": args.keypad,
        "forms": args.forms,
    }
    record = {
        "args": vars(args),
        "architecture": config,
        "encoder": text.REVISION,
        "train": data.summary(train),
        "dev": data.summary(dev),
    }
    encoder = None
    metadata = {}
    if args.parent:
        parent = ROOT / args.parent
        source = json.loads((parent / "config.json").read_text())
        best = json.loads((parent / "best.json").read_text())
        if (
            digest(parent / "best.safetensors") != best["sha256"]
            or source["encoder"] != text.REVISION
        ):
            raise ValueError("Changed starting checkpoint")
        if source.get("conditioned"):
            raise ValueError("A conditioned encoder requires joint training")
        config = source["architecture"]
        record.update(architecture=config, parent_sha256=best["sha256"])
        if source.get("finetuned"):
            weights = parent / "encoder.safetensors"
            if digest(weights) != best["encoder_sha256"]:
                raise ValueError("Changed starting encoder")
            encoder = text.Encoder(device)
            encoder.net.load_state_dict(load_file(str(weights)))
            shutil.copyfile(weights, dest / "encoder.safetensors")
            metadata["encoder_sha256"] = best["encoder_sha256"]
            record["finetuned"] = True
    (dest / "config.json").write_text(json.dumps(record, indent=2))
    training = Corpus(train, device, encoder)
    validation = Corpus(dev, device, encoder)
    samples = list(training.examples())
    net = model.build(config).to(device)
    print(
        "Device",
        device,
        "trainable",
        sum(p.numel() for p in net.parameters()),
        "decisions",
        len(samples),
    )
    print("Train", record["train"])
    if args.parent:
        net.load_state_dict(load_file(str(ROOT / args.parent / "best.safetensors")))
    if config.get("members"):
        for head, cfg in zip(net.heads, config["members"], strict=True):
            if cfg.get("keypad") or cfg.get("forms"):
                head.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=args.lr, weight_decay=0.02, foreach=False
    )
    total = math.ceil(len(samples) / args.batch) * args.epochs
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, total_steps=total, pct_start=0.12, cycle_momentum=False
    )
    baseline = evaluate(net if args.parent else None, validation)
    print("Initial", rates(baseline), "seconds", round(time.monotonic() - start, 1))
    (dest / "initial.json").write_text(json.dumps(baseline))
    best = -math.inf
    for epoch in range(1, args.epochs + 1):
        since = time.monotonic()
        net.train()
        losses = []
        for i, block in enumerate(batches(samples, args.batch, rng)):
            states, targets = zip(*block)
            y = torch.tensor(targets, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = net(*training.inputs(states))
            loss = F.cross_entropy(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            losses.append(loss.detach())
            if i % 100 == 0:
                print(
                    "step",
                    epoch,
                    i,
                    "loss",
                    round(float(loss.detach()), 4),
                    "elapsed",
                    round(time.monotonic() - since, 1),
                )
        summary = evaluate(net, validation)
        score = (
            round(sum(rates(summary).values()) / 3, 4)
            if args.keypad
            else forms.objective(summary)
            if args.forms or args.tabs
            else objective(summary)
        )
        stats = {
            "epoch": epoch,
            "loss": float(torch.stack(losses).mean()),
            "seconds": round(time.monotonic() - since, 2),
            "objective": score,
            "accuracy": rates(summary),
        }
        print(json.dumps(stats))
        with (dest / "train.jsonl").open("a") as f:
            print(json.dumps(stats), file=f)
        if score > best:
            best = score
            weights = dest / "best.safetensors"
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
                weights,
            )
            (dest / "best.json").write_text(
                json.dumps(
                    {**stats, **metadata, "sha256": digest(weights), "results": summary}
                )
            )
    print("Finished in", round(time.monotonic() - start, 1), "seconds. Best", best)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.12)
    parser.add_argument("--lr", type=float, default=0.0006)
    parser.add_argument("--parent")
    parser.add_argument("--rollouts")
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--relational", action="store_true")
    parser.add_argument("--mask-text", type=float, default=0.0)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--context", action="store_true")
    parser.add_argument("--practice", action="store_true")
    parser.add_argument("--keypad", action="store_true")
    parser.add_argument("--forms", action="store_true")
    parser.add_argument("--tabs", choices=("flat", "mixed"))
    parser.add_argument("--ask-first", action="store_true")
    parser.add_argument("--order", action="store_true")
    parser.add_argument("--sparse", action="store_true")
    parser.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
