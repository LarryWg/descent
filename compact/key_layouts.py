"""Compare matched keypad demonstrations with different visible display formats."""

import argparse
import json
import random
from hashlib import sha256
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

import grouped_entry as grouped
from compact import data, forms, model, text
from compact.train import ROOT, Corpus, batches, evaluate, rates

SPLITS = {
    "train": (48124, 5120),
    "dev": (21187, 768),
    "test": (80951, 1024),
}
UNSEEN = (
    grouped.Form("Weaving", "pattern", (("Rows", 2), ("Stitches", 3))),
    grouped.Form("Depot", "shipment", (("Pallets", 2), ("Boxes", 2), ("Units", 2))),
    grouped.Form("Art shop", "order", (("Canvas", 1), ("Easels", 2), ("Tubes", 2))),
)
PLAN = ROOT / "key-layouts.json"


def change_display(row):
    # Reuse the same visual changes when the goal changes on a single screen.
    rng = random.Random(json.dumps(row["rows"]))
    fields = []
    buttons = []
    for j, (uid, label, role, flags, box) in enumerate(row["rows"]):
        if role == "TextView" and label.isdigit():
            fields.append((label, row["rows"][j - 1][1].lower()))
        if role != "Button":
            continue
        if label.isdigit():
            flags = "tap"
        if label in grouped.ERASE:
            label = rng.choice(("⌫", "Backspace", "Erase", "Remove digit"))
        buttons.append([uid, label, role, flags, box])
    initials = [label[0] for _, label in fields]
    shorten = len(set(initials)) == len(initials) and rng.randrange(3) != 0
    line = " ".join(
        value + (unit[0] if shorten else " " + unit) for value, unit in fields
    )
    title = row["rows"][1][1]
    distractors = rng.sample(
        ("Home", "New", "Review", "Library", "Overview", "More", "Recent", "Saved"), 4
    )
    rows = [
        [701, title, "TextView", "", [30, 30, 800, 98]],
        [702, line, "TextView", "", [70, 137, 943, 265]],
        *buttons,
        [
            703,
            rng.choice(("Continue", "Apply", "Begin", "Run", "Finish")),
            "Button",
            "tap",
            [387, 278, 613, 373],
        ],
    ]
    for j, name in enumerate(distractors):
        rows.append(
            [
                705 + j,
                name,
                "FrameLayout",
                "tap" if j else "selected",
                [250 * j, 960, 250 * j + 250, 998],
            ]
        )
    return {
        **row,
        "rows": rows,
        "history": ["Open " + row["app"], title, *row["history"]],
    }


def examples(split, varied=True):
    seed, n = SPLITS[split]
    rng = random.Random(seed)
    forms_for_split = {
        "train": grouped.FORMS["train"],
        "dev": grouped.FORMS["val"],
        "test": UNSEEN,
    }[split]
    layout = {"train": "train", "dev": "val", "test": "test"}[split]
    i = 0
    while i < n:
        form = rng.choice(forms_for_split)
        length = rng.randint(1, form.width)
        correction = rng.randrange(3) == 0
        for r in grouped._trace(rng, layout, form, length, correction, False):
            sample = dict(r, id=f"displays-{split}-{i}")
            yield change_display(sample) if varied else sample
            i += 1
            if i == n:
                return


def summary(rows):
    return {
        "count": len(rows),
        "stops": sum(r["target"] is None for r in rows),
        "sha256": sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
    }


def plan():
    plain = list(examples("train", False))
    varied = list(examples("train"))
    if any(
        (x["id"], x["goal"], x["target"]) != (y["id"], y["goal"], y["target"])
        for x, y in zip(plain, varied, strict=True)
    ):
        raise ValueError("Unmatched layouts")
    dev, test = list(examples("dev")), list(examples("test"))
    if len({r["goal"] for r in varied + dev + test}) != sum(
        len({r["goal"] for r in group}) for group in [varied, dev, test]
    ):
        raise ValueError("Overlapping prompts")
    return {
        "plain": summary(plain),
        "varied": summary(varied),
        "dev": summary(dev),
        "test": summary(test),
        "source": text.digest(Path(__file__)),
        "selection": "Use the highest development score. Charge four errors for an incorrect proposal and one for an early stop. Half the weight is on new layouts, half on existing keypad suites. Keep the original on ties.",
        "source_data": text.digest(Path("grouped_entry.py")),
    }


def objective(results):
    def cost(rows):
        r = forms.breakdown(rows["predictions"])
        return (4 * r["mistaken_proposal"] + r["early_stop"]) / r["n"]

    existing = sum(cost(results[k]) for k in ("calculator", "sequences", "grouped")) / 3
    return round(100 - 50 * (cost(results["layouts"]) + existing), 5)


def fit(kind, device):
    lock = json.loads(PLAN.read_text())
    if plan() != lock:
        raise ValueError("Changed layouts")
    parent = ROOT / "digits"
    config = json.loads((parent / "config.json").read_text())
    weights = parent / "best.safetensors"
    if text.digest(weights) != json.loads((parent / "best.json").read_text())["sha256"]:
        raise ValueError("Keypad head changed")
    dest = ROOT / ("layouts-" + kind)
    dest.mkdir(mode=0o700)
    torch.manual_seed(318)
    rng = random.Random(318)
    train, dev = data.keypads()
    train["layouts"] = list(examples("train", kind == "varied"))
    dev["layouts"] = list(examples("dev"))
    config.update(
        args={
            "epochs": 6,
            "lr": 0.00024,
            "batch": 128,
            "seed": 318,
            "device": device,
            "kind": kind,
        },
        parent=text.digest(weights),
        plan=text.digest(PLAN),
        train={k: summary(v) for k, v in train.items()},
        dev={k: summary(v) for k, v in dev.items()},
    )
    (dest / "config.json").write_text(json.dumps(config, indent=2))
    net = model.build(config["architecture"]).to(device)
    net.load_state_dict(load_file(weights))
    train_corpus = Corpus(train, device)
    validation = Corpus(dev, device)
    samples = list(train_corpus.examples())
    print(
        "Training",
        len(samples),
        "examples on",
        device,
        "parameters",
        sum(p.numel() for p in net.parameters()),
        flush=True,
    )
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.00024, weight_decay=0.02, foreach=False
    )
    best = float("-inf")
    for epoch in range(7):
        if epoch:
            net.train()
            for block in batches(samples, 128, rng):
                states, labels = zip(*block)
                opt.zero_grad(set_to_none=True)
                logits = net(*train_corpus.inputs(states))
                loss = torch.nn.functional.cross_entropy(
                    logits, torch.tensor(labels, device=device)
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
                opt.step()
        results = evaluate(net, validation)
        score = objective(results)
        print(
            kind,
            epoch,
            score,
            rates(results),
            forms.breakdown(results["layouts"]["predictions"]),
            flush=True,
        )
        if score > best:
            best = score
            path = dest / "best.safetensors"
            save_file({k: v.cpu() for k, v in net.state_dict().items()}, path)
            meta = {
                "epoch": epoch,
                "objective": score,
                "accuracy": rates(results),
                "results": results,
                "sha256": text.digest(path),
            }
            (dest / "best.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("lock", "plain", "varied"))
    parser.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mode == "lock":
        manifest = plan()
        with PLAN.open("x") as f:
            json.dump(manifest, f, indent=2)
    else:
        if args.device == "mps":
            torch.mps.set_per_process_memory_fraction(0.35)
        fit(args.mode, args.device)
