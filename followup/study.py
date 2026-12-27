"""One prospective before-and-after study on newly recorded approval prompts."""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import modal

import consent
import dialog_data as dialogs
from experiment import fit, load_rows, navigation
from followup.approval import ROOT, fresh_forms, requests
from platform_modal import MODELS, app, read_adapter
from policy import describe

SEED = 16403
PARENT = Path("runs/final8/release.zip")
AFTER_TRAIN = (
    "Once it's created, ask me about the next item.",
    "After saving it, pause for my next request.",
    "Check with me before adding any more items after this one.",
    "Let me review the result afterwards.",
)
AFTER_HELD = (
    "When that's done, let me know it worked.",
    "Once this one is finished, wait for me to confirm the next task.",
    "Ask what I want to do next after creating it.",
    "After completing this, leave the result on screen.",
)


def paired(form, rows, *, training):
    records = list(requests(form, rows, training=training))
    for r in records:
        r["goal"] = re.sub(r"\ba (?=[aeiou])", "an ", r["goal"])
    yield from records
    endings = AFTER_TRAIN if training else AFTER_HELD
    for j in (0, 2):
        record = records[j]
        i = int(form["id"].split("-")[-1])
        yield dict(
            record,
            id=record["id"] + "-after",
            goal=record["goal"] + " " + endings[(i + j + i // 4) % len(endings)],
            kind="after-" + record["kind"],
        )


def screens(training):
    folder = dialogs.ROOT if training else ROOT
    split = "train" if training else "fresh"
    source = (folder / f"{split}.jsonl").read_text().splitlines()
    originals = {r["id"]: r for r in map(json.loads, source)}
    expected = 640 if training else 288
    if len(originals) != expected or len(source) != expected:
        raise ValueError("Missing or repeated form request")
    forms = list(dialogs.forms("train"))[:96] if training else list(fresh_forms())
    for form in forms:
        prefix = "" if training else "scope-"
        first = originals[prefix + form["id"] + "-default"]
        rows = first["rows"]
        source_rows = (
            dialogs.examples(form, rows)
            if training
            else requests(form, rows, training=False)
        )
        if any(r != originals[r["id"]] for r in source_rows):
            raise ValueError("Dialog metadata changed")
        image = (folder / (form["id"] + ".jpg")).read_bytes()
        if not image.startswith(b"\xff\xd8"):
            raise ValueError("Expected JPEG")
        for row in paired(form, rows, training=training):
            yield dict(row, pixels=image)


def prepare():
    train = list(screens(True))
    fresh = list(screens(False))
    if {r["app"] for r in train} & {r["app"] for r in fresh}:
        raise ValueError("Overlapping approval catalogs")
    train.extend(load_rows("local_data", "train20", limit=124, seed=SEED))
    train.extend(navigation("train20", 144, SEED, True, prior_labels=True))
    train.extend(navigation("contrast", 80, SEED, True, dialogs.ROOT))
    train.extend(navigation("train", 60, SEED, True, Path("local_device/search")))
    train.extend(load_rows("local_device", "reports_train", limit=96, seed=SEED))
    train.extend(consent.examples("train", seed=SEED, samples=96))
    views = {
        "fresh": fresh,
        "dialogs": navigation("dev", 1000, 0, True, dialogs.ROOT),
        "goal": load_rows("local_data", "dev", limit=1000),
        "navigation": navigation("dev", 1000, 0, True, prior_labels=True),
        "search": navigation("dev", 1000, 0, True, Path("local_device/search")),
        "consent": list(consent.examples("val")),
    }
    images = {r["pixels"] for r in train if r.get("pixels")}
    if images.intersection(r["pixels"] for r in fresh):
        raise ValueError("A training image occurs in the new evaluation")
    ids = {r["id"] for r in train}
    if len(ids) != len(train) or any(
        ids.intersection(r["id"] for r in batch) for batch in views.values()
    ):
        raise ValueError("A training ID was repeated or used for evaluation")
    for row in train + fresh:
        if row["target"] not in describe(row)[1]:
            raise ValueError("Unknown choice")
    rng = random.Random(SEED)
    for row in train:
        if row.get("pixels") and rng.random() < 0.1:
            row.pop("pixels")
    return train, views


def main(name):
    train, views = prepare()
    print(
        "Training",
        len(train),
        "evaluation",
        {k: len(v) for k, v in views.items()},
        flush=True,
    )
    if not name:
        return
    if not name.isidentifier():
        raise ValueError("Use a simple run name")
    adapter = read_adapter(PARENT, "8b")
    digest = hashlib.sha256(adapter).hexdigest()
    if digest != "1abb4f03ad433c6df632f6c8b9b853a954d882c06c69381bb652a9429a8d87b5":
        raise ValueError("Expected the frozen release")
    repo, revision, image = MODELS["8b"]
    config = {
        "name": name,
        "adapter": str(PARENT),
        "size": "8b",
        "pixels": 262144,
        "gpu": "H100",
        "rank": 8,
        "coordinates": True,
        "full_state": True,
        "action_state": True,
        "numeric_context": True,
        "keypad_progress": True,
        "seed": SEED,
        "baseline": True,
        "batch": 6,
        "objective": "sft",
        "vision": True,
        "drop_images": 0.1,
        "epochs": 1,
        "lr": 3e-6,
        "timeout": 270,
        "final": False,
    }
    root = Path("runs", name)
    root.mkdir(exist_ok=False)
    provenance = {
        "model": repo,
        "revision": revision,
        "config": config,
        "adapter_sha256": digest,
        "train_ids": [r["id"] for r in train],
        "evaluation_ids": {k: [r["id"] for r in v] for k, v in views.items()},
        "files": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                *Path(".").glob("*.py"),
                *Path("followup").glob("*.py"),
                ROOT / "fresh.jsonl",
            ]
        },
    }
    (root / "config.json").write_text(json.dumps(provenance, indent=2))
    runtime = image.add_local_python_source(
        "policy", "learner", "curriculum", "platform_modal", "experiment"
    )
    job = app.function(
        image=runtime,
        gpu=config["gpu"],
        timeout=config["timeout"],
        retries=0,
        max_containers=1,
        cpu=2,
    )(fit)
    with modal.enable_output(), app.run():
        (root / "app.txt").write_text(app.app_id)
        cfg = dict(config, model_id=repo, model_revision=revision)
        metrics, archives, timing = job.remote(cfg, train, views, adapter)
        for key, blob in archives.items():
            (root / f"{key}.zip").write_bytes(blob)
        (root / "metrics.json").write_text(json.dumps(metrics, indent=2))
        (root / "timing.json").write_text(json.dumps(timing, indent=2))
        print(timing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="Launch the paid GPU call under a fresh run name")
    main(parser.parse_args().run)
