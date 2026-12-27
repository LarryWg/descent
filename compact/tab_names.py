"""Change whether a visible tab shares its name with the app, keeping controls fixed."""

import argparse
import json
import random
from hashlib import sha256

import torch
from safetensors.torch import load_file, save_file

from compact import forms, model, tabs, text
from compact.train import ROOT, Corpus, batches, evaluate, rates

TEST_WORDS = [
    "Passes",
    "Trails",
    "Guides",
    "Lands",
    "Peaks",
    "Valleys",
    "Streams",
    "Camps",
    "Lakes",
    "Locks",
    "Awards",
    "Leagues",
    "Teams",
    "Scores",
    "Standings",
    "Matches",
    "Players",
    "Clubs",
    "Puzzles",
    "Lessons",
    "Questions",
    "Practice",
    "Examples",
    "Chapters",
    "Solutions",
    "Progress",
]
PHRASES = {
    "train": (
        "Show {label} in {app}.",
        "Go to the {label} tab in {app}.",
        "In {app}, switch to {label}.",
        "Open {label} in {app}",
        "Open {app} and show {label}.",
        "From {app}, select {label}.",
        "Take me to {label} on {app}.",
        "I want to see the {label} section in {app}.",
    ),
    "dev": ("In {app}, please view {label}", "Find {label} in {app} for me."),
    "test": (
        "Bring up {label} within {app}.",
        "While in {app}, go over to {label}.",
        "Please switch to {label} on the {app} app.",
    ),
}
WAIT = {
    "train": (
        "Ask before selecting {label} in {app}.",
        "In {app}, do not open {label}.",
        "Wait for confirmation to visit {label} in {app}.",
        "Where is {label} in {app}? Don't touch anything.",
    ),
    "dev": ("In {app}, wait before going to {label}.",),
    "test": ("Tell me if {label} is in {app} without navigating.",),
}


def examples(split, collisions=True):
    rng = random.Random({"train": 6810, "dev": 1378, "test": 9213}[split])
    words = (
        TEST_WORDS
        if split == "test"
        else [w for names in tabs.CATALOGS[split].values() for w in names.split("|")]
    )
    for index in range({"train": 640, "dev": 36, "test": 60}[split]):
        # Use the same geometry and control identities for each pair of app names.
        scene = list(tabs._scene(rng, "train", index, True))
        primary, alternate = scene[0]["target"], scene[1]["target"]
        active = scene[3]["target"]
        labels = {r[0]: r[1] for r in scene[0]["rows"]}
        old = [r[1] for r in scene[0]["rows"] if r[2] not in ("TextView", "ImageView")]
        values = rng.sample(words, len(old) + 3)
        names = dict(zip(old, values[: len(old)], strict=True))
        missing, neutral, other = values[-3:]
        shared = names[labels[rng.choice([active, active, primary, alternate])]]
        worlds = (neutral, shared if collisions else other)
        phrase = rng.choice(PHRASES[split])
        pause = rng.choice(WAIT[split])
        for r, ref in zip(
            scene,
            (
                primary,
                alternate,
                alternate,
                active,
                primary,
                None,
                None,
                primary,
                primary,
                primary,
            ),
            strict=True,
        ):
            variant = r["id"].split("-")[-1]
            rows = []
            for uid, label, role, state, box in r["rows"]:
                value = names.get(label.title(), label)
                if role == "TextView" and label.isupper():
                    value = value.upper()
                rows.append([uid, value, role, state, box])
            if variant == "current":
                label = next(row[1] for row in rows if "selected" in row[3].split())
            elif ref is None:
                label = missing
            else:
                label = names[labels[ref]]
            for world, app in enumerate(worlds):
                goal = (pause if variant == "pause" else phrase).format(
                    label=label, app=app
                )
                yield {
                    "id": f"names-{split}-{index}-{world}-{variant}",
                    "goal": goal,
                    "app": "dev.example." + app.lower(),
                    "history": [names[h] for h in r["history"]],
                    "rows": rows,
                    "target": r["target"],
                }


def fingerprint(rows):
    return sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def fit(collisions, device):
    source = ROOT / "tabs-mixed"
    parent = json.loads((source / "best.json").read_text())
    if text.digest(source / "best.safetensors") != parent["sha256"]:
        raise ValueError("Changed starting point")
    folder = ROOT / ("shared-names" if collisions else "different-names")
    folder.mkdir(mode=0o700)
    rng = random.Random(651)
    torch.manual_seed(651)
    config = json.loads((source / "config.json").read_text())
    train = list(examples("train", collisions))
    dev = list(examples("dev"))
    config.update(
        args={
            "device": device,
            "seed": 651,
            "epochs": 6,
            "batch": 128,
            "lr": 0.00035,
            "collisions": collisions,
        },
        parent=parent["sha256"],
        train=fingerprint(train),
        dev=fingerprint(dev),
    )
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    samples = Corpus({"names": train}, device)
    validation = Corpus({"names": dev}, device)
    items = list(samples.examples())
    net = model.build(config["architecture"]).to(device)
    net.load_state_dict(load_file(str(source / "best.safetensors")))
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.00035, weight_decay=0.02, foreach=False
    )
    best = -float("inf")
    for epoch in range(1, 7):
        net.train()
        for batch in batches(items, 128, rng):
            states, targets = zip(*batch)
            optimizer.zero_grad(set_to_none=True)
            scores = net(*samples.inputs(states))
            loss = torch.nn.functional.cross_entropy(
                scores, torch.tensor(targets, device=device)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        results = evaluate(net, validation)
        score = forms.objective(results)
        print(
            folder.name,
            epoch,
            score,
            rates(results),
            forms.breakdown(results["names"]["predictions"]),
            flush=True,
        )
        if score > best:
            best = score
            path = folder / "best.safetensors"
            save_file(
                {key: tensor.cpu() for key, tensor in net.state_dict().items()}, path
            )
            chosen = {
                "epoch": epoch,
                "objective": score,
                "accuracy": rates(results),
                "results": results,
                "sha256": text.digest(path),
            }
            (folder / "best.json").write_text(json.dumps(chosen))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("shared", "different"))
    parser.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.device == "mps":
        torch.mps.set_per_process_memory_fraction(0.35)
    fit(args.mode == "shared", args.device)
