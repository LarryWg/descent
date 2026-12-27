"""Score two fixed adapters on the same unused public screens without dispatch."""

import argparse
import hashlib
import json
from pathlib import Path

import modal

from experiment import fit
from followup.study import PARENT
from followup.transfer import ROOT, variants
from platform_modal import MODELS, app, read_adapter
from policy import clean, describe


def prepare():
    raw = (ROOT / "validation.jsonl").read_bytes()
    meta = json.loads((ROOT / "manifest.json").read_text())
    if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
        raise ValueError("Validation split changed")
    if (
        hashlib.sha256(Path("followup/transfer.py").read_bytes()).hexdigest()
        != meta["source"]
    ):
        raise ValueError("Transfer prompts changed")
    items = list(map(json.loads, raw.splitlines()))
    if len({r["episode_id"] for r in items}) != len(items) or not items:
        raise ValueError("Expected one case per episode")
    for row in items:
        image = (ROOT / row["image"]).resolve()
        if not image.is_relative_to((ROOT / "images").resolve()):
            raise ValueError("Unexpected validation image path")
        row["pixels"] = image.read_bytes()
    views = {name: [] for name in ("plain", "before", "after")}
    for row in variants(items):
        if len(clean(row["goal"])) > 600 or row["target"] not in describe(row)[1]:
            raise ValueError("Prompt truncated or target unavailable")
        views[row["kind"]].append(row)
    return views


def compare(name, candidate):
    views = prepare()
    print("Matched examples", {k: len(v) for k, v in views.items()}, flush=True)
    if not name:
        return
    if not name.isidentifier():
        raise ValueError("Use a simple run name")
    adapters = {
        "release": read_adapter(PARENT, "8b"),
        "study": read_adapter(candidate, "8b"),
    }
    digests = {k: hashlib.sha256(v).hexdigest() for k, v in adapters.items()}
    run = json.loads(candidate.with_name("config.json").read_text())
    if run["adapter_sha256"] != digests["release"]:
        raise ValueError("Study used a different starting adapter")
    repo, revision, image = MODELS["8b"]
    cfg = {
        "size": "8b",
        "model_id": repo,
        "model_revision": revision,
        "seed": 42,
        "rank": 8,
        "pixels": 262144,
        "batch": 6,
        "coordinates": True,
        "full_state": True,
        "action_state": True,
        "keypad_progress": True,
        "numeric_context": True,
        "gpu": "L40S",
        "timeout": 70,
        "vision": True,
        "baseline": True,
    }
    root = Path("runs", name)
    root.mkdir(exist_ok=False)
    report = {
        "config": cfg,
        "adapters": digests,
        "train_ids": [],
        "manifest": json.loads((ROOT / "manifest.json").read_text()),
        "images": {
            r["id"]: hashlib.sha256(r["pixels"]).hexdigest() for r in views["plain"]
        },
        "source": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__).relative_to(Path.cwd()),
                Path("policy.py"),
                Path("learner.py"),
                Path("experiment.py"),
            ]
        },
    }
    (root / "config.json").write_text(json.dumps(report, indent=2))
    runtime = image.add_local_python_source(
        "policy", "learner", "curriculum", "platform_modal", "experiment"
    )
    job = app.function(
        image=runtime,
        gpu=cfg["gpu"],
        timeout=cfg["timeout"],
        retries=0,
        max_containers=1,
        cpu=2,
    )(fit)
    scores = {}
    timings = {}
    with modal.enable_output(), app.run():
        (root / "app.txt").write_text(app.app_id)
        for key, blob in adapters.items():
            metrics, saved, timings[key] = job.remote(cfg, [], views, blob)
            if saved:
                raise RuntimeError("Unexpected checkpoint")
            scores[key] = metrics["start"]
            (root / "metrics.json").write_text(json.dumps(scores, indent=2))
            (root / "timing.json").write_text(json.dumps(timings, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="Launch a paid evaluation with a fresh run name")
    parser.add_argument(
        "--candidate", type=Path, default=Path("runs/approval8/sft-1.zip")
    )
    args = parser.parse_args()
    compare(args.run, args.candidate)
