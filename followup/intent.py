"""Train a small wait head on frozen Pip features, with no screen input."""

import hashlib
import json
import time
from pathlib import Path

from policy import clean

SYSTEM = (
    "Classify this Android request. A means wait: the user only wants guidance, "
    "a preview, or prior confirmation. B means propose the next action now, "
    "including if asked to check in afterward. Reply with A or B."
)
RELEASE = "1abb4f03ad433c6df632f6c8b9b853a954d882c06c69381bb652a9429a8d87b5"
PENALTY = 0.1
TIMEOUT = 75


def prompt(text):
    if not isinstance(text, str) or not (goal := clean(text)) or len(goal) > 600:
        raise ValueError("Expected one complete, non-empty user goal")
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": [{"type": "text", "text": goal}]},
    ]


def encode(agent, goals):
    import torch

    if not goals or isinstance(goals, str):
        raise ValueError("Expected a non-empty list of goals")
    processor = agent.processor
    agent.model.eval()
    base = agent.model.get_base_model()
    texts = [
        processor.apply_chat_template(
            prompt(goal), tokenize=False, add_generation_prompt=True
        )
        for goal in goals
    ]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    states = []
    with torch.no_grad():
        for start in range(0, len(order), 32):
            batch = [texts[i] for i in order[start : start + 32]]
            inputs = processor.tokenizer(
                batch, padding=True, return_tensors="pt", add_special_tokens=False
            ).to(agent.letters.device)
            out = base.model(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                use_cache=False,
                return_dict=True,
            )
            states.append(out.last_hidden_state[:, -1].contiguous())
        features = torch.cat(states)[torch.tensor(order).argsort()].float()
        ab = base.lm_head.weight.index_select(0, agent.letters[:2]).float()
        margin = features @ (ab[0] - ab[1])
    return features.cpu(), margin.cpu()


def fit(features, waits):
    import torch

    if features.ndim != 2 or len(waits) != len(features) or set(waits) != {True, False}:
        raise ValueError("Require a training label for each vector and both classes")
    x = torch.nn.functional.normalize(features.double())
    y = torch.tensor(waits, dtype=torch.float64) * 2 - 1
    centered = x - x.mean(dim=0)
    kernel = centered @ centered.T + torch.eye(len(x), dtype=x.dtype) * PENALTY
    w = centered.T @ torch.linalg.solve(kernel, y - y.mean())
    bias = y.mean() - x.mean(dim=0) @ w
    if not torch.isfinite(w).all() or not torch.isfinite(bias):
        raise ValueError("Nonfinite readout")
    return {
        "adapter": RELEASE,
        "prompt": SYSTEM,
        "penalty": PENALTY,
        "weights": w.tolist(),
        "bias": bias.item(),
    }


def margins(features, head):
    import torch

    if head["adapter"] != RELEASE or head["prompt"] != SYSTEM:
        raise ValueError("Expected the original adapter and instruction")
    x = torch.nn.functional.normalize(features.double())
    scores = x @ x.new_tensor(head["weights"]) + head["bias"]
    if not torch.isfinite(scores).all():
        raise ValueError("Invalid scores")
    return scores.tolist()


def waits(agent, goals, head):
    """True means withhold a proposed action. False confers no permission."""
    features, _ = encode(agent, goals)
    return [s >= 0 for s in margins(features, head)]


def train_remote(adapter, goals, labels):
    start = time.monotonic()
    import torch

    from learner import Agent

    if hashlib.sha256(adapter).hexdigest() != RELEASE:
        raise ValueError("Wrong model for this experiment")
    torch.set_num_threads(2)
    agent = Agent({"pixels": 262144}, adapter)
    n = len(labels)
    print("Encoding", len(goals), "requests", flush=True)
    features, _ = encode(agent, goals[:n])
    head = fit(features, labels)
    print("Head fitted, scoring", len(goals) - n, "requests", flush=True)
    held, baseline = encode(agent, goals[n:])
    scores = margins(held, head)
    replay = waits(agent, goals[n : n + 4], json.loads(json.dumps(head)))
    return {
        "head": head,
        "prompt_scores": baseline.tolist(),
        "scores": scores,
        "replay": replay,
        "gpu": torch.cuda.get_device_name(),
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "seconds": time.monotonic() - start,
    }


def examples():
    from followup.evaluate import prepare
    from followup.intent_data import contrast
    from followup.study import screens

    train = list(contrast(True))
    checks = [("new", *r) for r in contrast(False)]
    for group, items in prepare().items():
        for r in items:
            checks.append(("public-" + group, r["id"], r["goal"], group == "before"))
    for r in screens(False):
        checks.append(
            ("form-" + r["kind"], r["id"], r["goal"], r["kind"].startswith("ask-"))
        )
    goals = [r[1] for r in train] + [r[2] for r in checks]
    if len({clean(s).casefold() for s in goals}) != len(goals):
        raise ValueError("Repeated user instruction")
    if len({r[1] for r in checks}) != len(checks):
        raise ValueError("Repeated query ID")
    for goal in goals:
        prompt(goal)
    return train, checks, goals


def main(name=None):
    import modal

    from followup.study import PARENT
    from platform_modal import MODELS, app, read_adapter

    train, checks, goals = examples()
    weights = read_adapter(PARENT, "8b")
    if hashlib.sha256(weights).hexdigest() != RELEASE:
        raise ValueError("Frozen release changed")
    data = {
        "train": len(train),
        "checks": len(checks),
        "penalty": PENALTY,
        "adapter": RELEASE,
        "timeout": TIMEOUT,
        "gpu": "L40S",
        "goals_sha256": hashlib.sha256(json.dumps(goals).encode()).hexdigest(),
        "sources": {
            f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
            for f in (
                "followup/intent_data.py",
                "followup/intent.py",
                "learner.py",
                "policy.py",
            )
        },
    }
    print(json.dumps(data, indent=2), flush=True)
    if name is None:
        return
    if not name.isidentifier():
        raise ValueError("Use a new run name")
    root = Path("runs", name)
    root.mkdir(exist_ok=False)
    (root / "config.json").write_text(json.dumps(data, indent=2))
    image = MODELS["8b"][2].add_local_python_source("followup", "learner", "policy")
    job = app.function(
        image=image,
        gpu=data["gpu"],
        cpu=2,
        max_containers=1,
        timeout=TIMEOUT,
        retries=0,
    )(train_remote)
    with modal.enable_output(), app.run():
        (root / "app.txt").write_text(app.app_id)
        result = job.remote(weights, goals, [r[2] for r in train])
    head = result.pop("head")
    (root / "head.json").write_text(json.dumps(head, allow_nan=False))
    outcome = []
    for (group, key, _, wait), raw, learned in zip(
        checks, result.pop("prompt_scores"), result.pop("scores"), strict=True
    ):
        outcome.append(
            {"group": group, "id": key, "wait": wait, "prompt": raw, "trained": learned}
        )
    result["outcomes"] = outcome
    (root / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print({k: v for k, v in result.items() if k != "outcomes"})


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="Launch one paid L40S job with a new run name")
    main(ap.parse_args().run)
