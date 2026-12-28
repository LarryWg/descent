"""Keep unqualified instructions and work boundaries in the correction mix."""

import argparse
import json
import random
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from . import adapt, clock_transfer, corrections, dialogue, expanded, intent, mining
from .runtime import digest
from .tasks import make_task


def short(rng, i, split):
    dev = split == "dev"
    if i % 4 == 0:
        return make_task(split, 18_000_000 + i, active=True).request
    if i % 4 == 1:
        return dialogue.command(rng, split, 17_000_000 + i)
    a, b, c = rng.randrange(2, 20), rng.randrange(60), rng.randrange(2, 60)
    unit = rng.choice(
        (
            f"{a:02}:{b:02}:{c:02} (hh:mm:ss)",
            f"{a:02}:{b:02}:{c:02} (hours:minutes:seconds)",
            f"{a}h {b}min {c}sec",
            f"{a} hours {b} minutes {c} seconds",
            f"{a} hrs, {b} mins, {c} secs",
        )
    )
    if dev:
        return rng.choice(
            (
                f"Prep the timer to show {unit}. Leave the countdown for me.",
                f"Input {unit} as a countdown and keep it waiting.",
                f"Make a timer for {unit}. Only set the time.",
                f"Use {unit} for the timer. I'll start counting when I'm ready.",
            )
        )
    noun = rng.choice(("timer", "countdown", "clock timer", "kitchen timer"))
    verb = rng.choice(
        (
            "Put",
            "Enter",
            "Punch in",
            "Load",
            "Type",
            "Dial",
            "Input",
            "Key in",
            "Display",
        )
    )
    pre = rng.choice(
        (
            "",
            "Please ",
            "I'd like you to ",
            "Would you ",
            "Can you ",
            "For me, ",
            "Just ",
            "In the app, ",
        )
    )
    head = rng.choice(
        (
            f"{verb} {unit} on a {noun}",
            f"{verb} a duration of {unit} for the {noun}",
            f"Make a {noun} for {unit}",
            f"Set up my {noun} with {unit}",
            f"Prepare the {noun} at {unit}",
            f"Get {unit} ready in the {noun}",
            f"Have {unit} on the {noun}",
            f"Set the {noun} for {unit}",
            f"Change the {noun} value to {unit}",
            f"Show {unit} in the {noun}",
        )
    )
    ending = rng.choice(
        (
            ". It should remain idle.",
            ". Keep it stopped.",
            ". Leave it set but unstarted.",
            ". Don't begin the countdown.",
            ". Only enter the time.",
            ". Keep the numbers showing.",
            ". I'll take care of pressing play.",
            ". Leave it ready, do not start.",
            ". I want to start it by hand.",
            ". Don't activate the clock.",
            ". The start button is my job.",
            ". I will start it when I'm ready.",
            " without starting anything.",
            " but keep it paused.",
            " and stop after entering the digits.",
            " and leave it for me to start.",
            " but do not launch the countdown.",
            " and end there.",
        )
    )
    return pre + (head if not pre else head[0].lower() + head[1:]) + ending


def examples(split):
    dev = split == "dev"
    rng = random.Random(1363 if dev else 1364)
    for i in range(512 if dev else 4096):
        task = short(rng, i, split)
        if dev:
            pair = rng.choice(corrections.VALIDATE)
        else:
            pair = (corrections.qualifiers if i % 2 else dialogue.instructions)(rng)
        ok, no = corrections.qualify(
            task, pair, rng.choice((True, False)), rng.random() < 0.15
        )
        yield task, 0
        yield ok, 0
        yield no, 1


def plan():
    return {
        "source": digest(Path(__file__)),
        "transfer": digest(Path(clock_transfer.__file__)),
        "previous": mining.settings(),
        "seed": 2056,
        "epochs": 2,
        "batch": 64,
        "base_replay": 4096,
        "pairs": 2048,
        "triples": 4096,
        "criterion": "Give old validation and the combination of development pairs and short triples equal weight with the same four-to-one cost. Prefer fewer misses and earlier epochs.",
    }


def split():
    cfg = plan()
    previous, dev = adapt.split()
    rng = random.Random(cfg["seed"])
    data = rng.sample(previous, cfg["base_replay"])
    for cue in corrections.pool(cfg["pairs"]):
        data.extend((text, label) for label, text in enumerate(cue))
    data.extend(examples("train"))
    extra = mining.rows("dev") + list(examples("dev"))
    reserved = {
        t.request.casefold() for _, _, a, b in clock_transfer.tasks() for t in (a, b)
    }
    reserved.update(text.casefold() for text, _ in mining.rows("test"))
    known = {t.casefold() for t, _ in data + previous}
    # Do not admit duplicates across splits or contradictory labels.
    if len(dict(data)) != len(set(data)) or known & reserved:
        raise ValueError("Contaminated training set")
    extra = [(s, y) for s, y in extra if s.casefold() not in known]
    if reserved & {s.casefold() for s, _ in dev + extra}:
        raise ValueError("Contaminated development set")
    return data, dev, extra


def fit(parent, folder, device):
    torch.set_num_threads(2)
    cfg = plan()
    folder.mkdir(mode=0o700, parents=True)
    lock = folder / "plan.json"
    lock.write_text(json.dumps(cfg, indent=2))
    train, dev, extra = split()
    rng = random.Random(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    net, _ = expanded.load(parent)
    net.to(device)
    tok = intent.tokenizer()
    valid = [intent.dataset(tok, rows, device) for rows in (dev, extra)]
    ids, mask, y = intent.dataset(tok, train, device)
    opt = torch.optim.AdamW(
        [
            {"params": net.encoder.parameters(), "lr": cfg["previous"]["rate"]},
            {"params": net.head.parameters(), "lr": cfg["previous"]["head_rate"]},
        ]
    )
    results = []
    path = folder / "best.safetensors"
    for epoch in range(cfg["epochs"] + 1):
        if epoch:
            net.train()
            batches = list(range(len(train)))
            rng.shuffle(batches)
            for i in range(0, len(batches), cfg["batch"]):
                idx = torch.tensor(batches[i : i + cfg["batch"]], device=device)
                opt.zero_grad(set_to_none=True)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    net(ids[idx], mask[idx]), y[idx]
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
        report = {"method": "balanced", "epoch": epoch, **mining.evaluate(net, valid)}
        results.append(report)
        print(report, flush=True)
        if min(results, key=mining.priority) == report:
            save_file(
                {k: v.cpu().contiguous() for k, v in net.state_dict().items()},
                str(path),
            )
    out = {
        "plan": digest(lock),
        "parent": digest(parent / "best.safetensors"),
        "train": len(train),
        "dev": len(dev),
        "extra": len(extra),
        "ranking": results,
        "winner": min(results, key=mining.priority),
        "weights": digest(path),
    }
    (folder / "selection.json").write_text(json.dumps(out, indent=2))


def load(folder):
    record = json.loads((folder / "selection.json").read_text())
    lock = folder / "plan.json"
    path = folder / "best.safetensors"
    if (
        json.loads(lock.read_text()) != plan()
        or record["plan"] != digest(lock)
        or record["winner"] != min(record["ranking"], key=mining.priority)
        or record["weights"] != digest(path)
    ):
        raise ValueError("Balancing experiment changed")
    net = intent.Hold()
    net.load_state_dict(load_file(str(path)))
    return net.eval(), record["winner"]["threshold"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parent", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = p.parse_args()
    fit(args.parent, args.folder, args.device)
