"""Compare two fixed training mixtures on independently authored goals."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from followup import intent

PRIOR = Path("runs/intent8/head.json")
PRIOR_SHA = "a40155e1c582736b9810c4c45f4ccad09dc89cfbc63d87955b8575a8603cd2a5"


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def prepare():
    from followup.intent_mix import blind, public_goals, training

    train = training()
    _, previous, _ = intent.examples()
    checks = list(blind()) + previous
    checks += [("dev", f"dev-{i}", t, False) for i, t in enumerate(public_goals("dev"))]
    if (
        len(train) != 1252
        or len(checks) != 967
        or len({r[1] for r in checks}) != len(checks)
    ):
        raise ValueError("Unexpected training or evaluation set")
    texts = [x for x, _ in train] + [x for _, _, x, _ in checks]
    for t in texts:
        intent.prompt(t)
    normalized = {" ".join(t.casefold().split()) for t in texts}
    if len(normalized) != len(texts):
        raise ValueError("Repeated instruction")
    return train, checks, texts


def fit_remote(adapter, prior, texts, labels):
    start = time.monotonic()
    import torch

    from learner import Agent

    if digest(adapter) != intent.RELEASE or digest(prior) != PRIOR_SHA:
        raise ValueError("Unexpected adapter or baseline head")
    torch.set_num_threads(2)
    agent = Agent({"pixels": 262144}, adapter)
    n = len(labels)
    print("Training on", n, "requests", flush=True)
    train_x, _ = intent.encode(agent, texts[:n])
    fitted = intent.fit(train_x, labels)
    print("Scoring", len(texts) - n, "requests", flush=True)
    evaluation, _ = intent.encode(agent, texts[n:])
    first = intent.margins(evaluation, json.loads(prior))
    second = intent.margins(evaluation, fitted)
    sample = intent.waits(agent, texts[n : n + 8], json.loads(json.dumps(fitted)))
    return {
        "first": first,
        "second": second,
        "head": fitted,
        "replay": sample,
        "gpu": torch.cuda.get_device_name(),
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "seconds": time.monotonic() - start,
    }


def main(name):
    import modal

    from followup.study import PARENT
    from platform_modal import MODELS, app, read_adapter

    train, checks, texts = prepare()
    weights = read_adapter(PARENT, "8b")
    prior = PRIOR.read_bytes()
    if digest(weights) != intent.RELEASE or digest(prior) != PRIOR_SHA:
        raise ValueError("Frozen release or classifier changed")
    paths = [
        "followup/" + p + ".py"
        for p in (
            "intent",
            "intent_data",
            "intent_mix",
            "mixed_head",
            "blind_language",
            "blind_paired",
            "train_language",
        )
    ]
    config = {
        "sources": {
            p: digest(Path(p).read_bytes()) for p in paths + ["learner.py", "policy.py"]
        },
        "adapter": intent.RELEASE,
        "first": PRIOR_SHA,
        "train": len(train),
        "wait_labels": sum(w for _, w in train),
        "checks": len(checks),
        "penalty": intent.PENALTY,
        "gpu": "L40S",
        "timeout": 128,
        "train_sha256": digest(json.dumps(train).encode()),
        "checks_sha256": digest(json.dumps(checks).encode()),
    }
    print(json.dumps(config, indent=2), flush=True)
    if name is None:
        return
    if not name.isidentifier():
        raise ValueError("Use a new run name")
    root = Path("runs", name)
    root.mkdir(exist_ok=False)
    (root / "config.json").write_text(json.dumps(config, indent=2))
    image = MODELS["8b"][2].add_local_python_source("policy", "learner")
    for f in ("__init__", "intent", "mixed_head"):
        path = "followup/" + f + ".py"
        image = image.add_local_file(path, "/root/" + path)
    job = app.function(
        image=image,
        gpu=config["gpu"],
        cpu=2,
        max_containers=1,
        timeout=config["timeout"],
        retries=0,
    )(fit_remote)
    with modal.enable_output(), app.run():
        (root / "app.txt").write_text(app.app_id)
        result = job.remote(weights, prior, texts, [w for _, w in train])
    (root / "head.json").write_text(json.dumps(result.pop("head"), allow_nan=False))
    scores = []
    for (group, key, _, wait), a, b in zip(
        checks, result.pop("first"), result.pop("second"), strict=True
    ):
        scores.append(
            {"group": group, "id": key, "wait": wait, "first": a, "second": b}
        )
    print(result)
    result["outcomes"] = scores
    (root / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="Launch a single L40S job under a fresh name")
    main(parser.parse_args().run)
