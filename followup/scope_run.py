"""Fit one additional readout that separates the current step from later steps."""

import argparse
import json
from pathlib import Path

from followup import intent, mixed_head
from followup.mixed_head import PRIOR, PRIOR_SHA, digest
from followup.scope_data import extra, reserve


def inputs():
    train, previous, _ = mixed_head.prepare()
    train.extend(extra())
    checks = list(reserve()) + previous
    if len(train) != 2180 or sum(w for _, w in train) != 1082 or len(checks) != 1087:
        raise ValueError("Unexpected sample counts")
    texts = [t for t, _ in train] + [t for _, _, t, _ in checks]
    for goal in texts:
        intent.prompt(goal)
    if len({" ".join(s.casefold().split()) for s in texts}) != len(texts):
        raise ValueError("Duplicate instruction")
    return train, checks, texts


def run(name):
    import modal

    from followup.study import PARENT
    from platform_modal import MODELS, app, read_adapter

    train, checks, texts = inputs()
    prior = PRIOR.read_bytes()
    weights = read_adapter(PARENT, "8b")
    previous = Path("runs/mixed8/config.json").read_bytes()
    paths = list(json.loads(previous)["sources"]) + [
        "followup/" + p + ".py"
        for p in (
            "scope_data",
            "scope_run",
            "next_training",
            "reserve_pairs",
            "reserve_single",
        )
    ]
    if digest(prior) != PRIOR_SHA or digest(weights) != intent.RELEASE:
        raise ValueError("Unexpected reference weights")
    config = {
        "gpu": "L40S",
        "timeout": 122,
        "train": len(train),
        "checks": len(checks),
        "penalty": intent.PENALTY,
        "adapter": intent.RELEASE,
        "baseline": PRIOR_SHA,
        "sources": {f: digest(Path(f).read_bytes()) for f in paths},
        "training": digest(json.dumps(train).encode()),
        "evaluation": digest(json.dumps(checks).encode()),
    }
    print(json.dumps(config, indent=2), flush=True)
    if name is None:
        return
    if not name.isidentifier():
        raise ValueError("Expected new run name")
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
    )(mixed_head.fit_remote)
    with modal.enable_output(), app.run():
        (root / "app.txt").write_text(app.app_id)
        result = job.remote(weights, prior, texts, [w for _, w in train])
    (root / "head.json").write_text(json.dumps(result.pop("head"), allow_nan=False))
    print({k: v for k, v in result.items() if k not in ("first", "second")})
    result["outcomes"] = [
        {"group": group, "id": key, "wait": wait, "first": a, "second": b}
        for (group, key, _, wait), a, b in zip(
            checks, result.pop("first"), result.pop("second"), strict=True
        )
    ]
    (root / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="Use one L40S for a new run")
    run(parser.parse_args().run)
