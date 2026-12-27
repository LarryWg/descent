"""Read the two classifier heads on one instruction at a time."""

import argparse
import json
import time
from pathlib import Path

from followup import intent
from followup.mixed_head import PRIOR, PRIOR_SHA, digest

LATEST = "fdf70bd51f3ce7c6d241058fa19c6ad56037777ed5498fac5653017ad92d12a3"
LIMIT = 104


def evaluate(adapter, first, last, goals):
    start = time.monotonic()
    import torch

    from learner import Agent

    if (digest(adapter), digest(first), digest(last)) != (
        intent.RELEASE,
        PRIOR_SHA,
        LATEST,
    ):
        raise ValueError("Unexpected weights")
    torch.set_num_threads(2)
    agent = Agent({"pixels": 262144}, adapter)
    heads = [json.loads(blob) for blob in (first, last)]
    batch, _ = intent.encode(agent, goals)
    grouped = [intent.margins(batch, h) for h in heads]
    print("Batch complete, starting individual requests", flush=True)
    values = []
    for i, text in enumerate(goals):
        if time.monotonic() - start >= LIMIT - 6:
            break
        features, _ = intent.encode(agent, [text])
        values.append(
            [intent.margins(features, h)[0] for h in heads] + [m[i] for m in grouped]
        )
        if (i + 1) % 150 == 0:
            print("Evaluated", i + 1, "requests", flush=True)
    return {
        "values": values,
        "seconds": time.monotonic() - start,
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "gpu": torch.cuda.get_device_name(),
    }


def prepare():
    from followup.scope_run import inputs

    _, checks, _ = inputs()
    config = json.loads(Path("runs/scope8/config.json").read_text())
    if digest(json.dumps(checks).encode()) != config["evaluation"]:
        raise ValueError("Input changed")
    order = ("short", "two_step", "public-", "form-")
    rows = [r for prefix in order for r in checks if r[0].startswith(prefix)]
    if len(set(rows)) != 702 or len(rows) != 702:
        raise ValueError("Unmatched requests")
    return rows


def previous_rows(folder, config, rows):
    if folder is None:
        return []
    earlier = json.loads((folder / "config.json").read_text())
    keys = (
        "requests",
        "inputs",
        "first",
        "second",
        "adapter",
        "gpu",
        "batch",
        "comparison_batch",
    )
    if any(config[k] != earlier[k] for k in keys):
        raise ValueError("Cannot combine different inputs or weights")
    saved = (folder / "metrics.json").read_bytes()
    outcomes = json.loads(saved)["outcomes"]
    if not 0 < len(outcomes) < len(rows):
        raise ValueError("Expected a partially completed pass")
    if [(r["group"], r["id"], r["wait"]) for r in outcomes] != [
        (g, k, w) for g, k, _, w in rows[: len(outcomes)]
    ]:
        raise ValueError("The earlier decisions do not match this request order")
    config["previous_sha256"] = digest(saved)
    config["completed"] = len(outcomes)
    return outcomes


def main(name, resume=None):
    import modal

    from followup.study import PARENT
    from platform_modal import MODELS, app, read_adapter

    rows = prepare()
    files = ["followup/individual.py", "followup/intent.py", "learner.py", "policy.py"]
    config = {
        "sources": {f: digest(Path(f).read_bytes()) for f in files},
        "requests": len(rows),
        "inputs": digest(json.dumps(rows).encode()),
        "first": PRIOR_SHA,
        "second": LATEST,
        "adapter": intent.RELEASE,
        "gpu": "L4",
        "batch": 1,
        "comparison_batch": 32,
        "timeout": LIMIT,
    }
    prior = previous_rows(resume, config, rows)
    rows = rows[len(prior) :]
    print(json.dumps(config, indent=2), flush=True)
    if name is None:
        return
    if not name.isidentifier():
        raise ValueError("Choose a new name")
    weights = read_adapter(PARENT, "8b")
    a, b = PRIOR.read_bytes(), Path("runs/scope8/head.json").read_bytes()
    if (digest(weights), digest(a), digest(b)) != (intent.RELEASE, PRIOR_SHA, LATEST):
        raise ValueError("Weights changed")
    root = Path("runs", name)
    root.mkdir(exist_ok=False)
    (root / "config.json").write_text(json.dumps(config, indent=2))
    image = MODELS["8b"][2].add_local_python_source("followup", "policy", "learner")
    job = app.function(
        image=image,
        gpu=config["gpu"],
        timeout=LIMIT,
        retries=0,
        cpu=2,
        max_containers=1,
    )(evaluate)
    with modal.enable_output(), app.run():
        (root / "app.txt").write_text(app.app_id)
        result = job.remote(weights, a, b, [r[2] for r in rows])
    scores = result.pop("values")
    print("Finished", len(scores), result)
    result["outcomes"] = prior + [
        {
            "group": group,
            "id": key,
            "wait": wait,
            "first": a,
            "second": b,
            "first_grouped": ga,
            "second_grouped": gb,
        }
        for (group, key, _, wait), (a, b, ga, gb) in zip(
            rows[: len(scores)], scores, strict=True
        )
    ]
    (root / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="Use one L4 for a new evaluation")
    parser.add_argument(
        "--resume", type=Path, help="Reuse an earlier prefix of the same checks"
    )
    args = parser.parse_args()
    main(args.run, args.resume)
