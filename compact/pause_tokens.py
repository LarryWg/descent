"""Compare two ways to read intent from the same frozen encoder."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from compact import hold_data, hold_train, layout_policy, role_train, semantic_hold
from compact.entry import Entry, implicit_launcher, rank_apps, single_keys
from compact.entry_checks import items
from compact.hold import withhold
from compact.state import FEATURES, observe
from compact.text import digest
from compact.train import ROOT
from world_eval import APPS

DEST = ROOT / "pause-tokens"
ACT = (
    "Could you {a} straight away?",
    "I decided. Please {a}.",
    "All I need you to do right now is {a}.",
    "You can {a} but pause before doing anything further.",
    "No need to ask me first. Just {a}.",
    "{A}. Don't make any other changes.",
)
WAIT = (
    "Hold on, I need to think about whether to {a}.",
    "Show me the steps to {a} in words, please.",
    "I'm thinking of asking you to {a}. For now leave it alone.",
    "{A}. Wait, I take that back.",
    "First check whether I still want you to {a}.",
    "Don't touch the device. Can you tell me how to {a}?",
)
METHODS = ("mean", "tokens")


def reserved():
    for kind, i, app, rows, action, target in hold_data.bases("test"):
        for pause, phrases in enumerate((ACT, WAIT)):
            for j, phrase in enumerate(phrases):
                yield {
                    "id": f"{kind}-{i}-{pause}-{j}",
                    "app": app,
                    "goal": phrase.format(a=action, A=action[0].upper() + action[1:]),
                    "rows": rows,
                    "target": None if pause else target,
                }


def plan():
    layout_policy.validate()
    hold_train.selected()
    semantic_hold.selected()
    fresh = list(reserved())
    seen = {
        r["goal"]
        for split in ("train", "dev", "test")
        for r in hold_data.examples(split)
    }
    seen.update(r["goal"] for r in semantic_hold.requests())
    if len({r["goal"] for r in fresh} - seen) != len(fresh):
        raise ValueError("Repeated evaluation request")
    paths = [
        Path(__file__),
        Path("compact/role_train.py"),
        layout_policy.DEST / "freeze.json",
        hold_train.DEST / "frozen.json",
        semantic_hold.DEST / "freeze.json",
        ROOT / "entry-world/plan.json",
    ]
    return {
        "files": {str(p): digest(p) for p in paths},
        "test": role_train.digest_rows(fresh),
        "selection": "Same initialization, examples, batches and 8 epochs. Minimize four times missed waits plus early stops on development. Prefer fewer missed waits and a cutoff near half on ties.",
    }


def encoder():
    folder = layout_policy.DEST / "portable"
    graph = onnx.load(folder / "model.int8.onnx")
    (mask,) = [n for n in graph.graph.node if n.op_type == "Mul" and n.name == "/Mul"]
    name = mask.input[0]
    graph.graph.output.append(
        onnx.helper.make_tensor_value_info(
            name, onnx.TensorProto.FLOAT, ["elements", "pieces", 384]
        )
    )
    onnx.checker.check_model(graph)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    policy = Entry(folder)
    policy.net = ort.InferenceSession(
        graph.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    return policy


def inputs(policy, split, device):
    rows = list(hold_data.examples(split))
    parts = policy.tokenizer.encode_batch([r["goal"] for r in rows])
    if any(t.overflowing for t in parts):
        raise ValueError("Truncated training request")
    mask = np.array([x.attention_mask for x in parts], dtype=np.int64)
    ids = np.array([x.ids for x in parts], dtype=np.int64)
    name = policy.net.get_outputs()[2].name
    x = []
    for i in range(0, len(parts), 32):
        batch = ids[i : i + 32]
        args = {
            "ids": batch,
            "mask": mask[i : i + 32],
            "counts": np.array([1], dtype=np.int64),
            "features": np.zeros((len(batch), FEATURES), dtype=np.float32),
        }
        x.append(policy.net.run([name], args)[0])
    return (
        torch.from_numpy(np.concatenate(x)).to(device),
        torch.from_numpy(mask).bool().to(device),
        torch.tensor([float(r["target"] is None) for r in rows], device=device),
    )


def logits(head, x, mask, method):
    if method == "mean":
        pooled = (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        return head(pooled).squeeze(-1)
    if method != "tokens":
        raise ValueError("Unknown readout")
    evidence = head(x).squeeze(-1).masked_fill(~mask, -1e4)
    return torch.logsumexp(evidence, dim=1) - mask.sum(1).float().log()


def cost(scores, waits, threshold):
    missed = int(((scores < threshold) & waits).sum())
    held = int(((scores >= threshold) & ~waits).sum())
    return (4 * missed + held, missed, held, abs(0.5 - threshold))


def fit(method, train, dev):
    torch.manual_seed(13312)
    rng = random.Random(31995)
    x, m, y = train
    vx, vm, vy = dev
    truth = vy.cpu().numpy().astype(bool)
    head = role_train.head().to(x.device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=0.0015, weight_decay=0.01, foreach=False
    )
    ids = list(range(len(y)))
    best = None
    for epoch in range(1, 9):
        rng.shuffle(ids)
        head.train()
        for i in range(0, len(ids), 128):
            idx = torch.tensor(ids[i : i + 128], device=x.device)
            loss = F.binary_cross_entropy_with_logits(
                logits(head, x[idx], m[idx], method), y[idx]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
        head.eval()
        with torch.no_grad():
            scores = logits(head, vx, vm, method).sigmoid().cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Invalid classifier scores")
        rank, t = min((cost(scores, truth, j / 20), j / 20) for j in range(2, 19))
        print(method, epoch, rank[:3], t, flush=True)
        if best is None or rank < best["cost"]:
            path = DEST / (method + ".safetensors")
            save_file({k: v.cpu() for k, v in head.state_dict().items()}, path)
            best = {"threshold": t, "epoch": epoch, "cost": rank, "sha": digest(path)}
    return best


def train(device):
    spec = plan()
    DEST.mkdir(mode=0o700)
    lock = DEST / "plan.json"
    lock.write_text(json.dumps(spec, indent=2))
    policy = encoder()
    samples = inputs(policy, "train", device)
    development = inputs(policy, "dev", device)
    print("inputs", samples[0].shape, development[0].shape, device, flush=True)
    results = {k: fit(k, samples, development) for k in METHODS}
    winner = min(METHODS, key=lambda k: results[k]["cost"])
    with (DEST / "freeze.json").open("x") as f:
        json.dump(
            {"plan": digest(lock), "winner": winner, "models": results}, f, indent=2
        )
    print(winner, results, flush=True)


def selected():
    lock = DEST / "plan.json"
    record = json.loads((DEST / "freeze.json").read_text())
    if record["plan"] != digest(lock) or plan() != json.loads(lock.read_text()):
        raise ValueError("Changed experiment")
    heads = {}
    for kind in METHODS:
        path = DEST / (kind + ".safetensors")
        info = record["models"][kind]
        if digest(path) != info["sha"]:
            raise ValueError("Changed weights")
        head = role_train.head()
        head.load_state_dict(load_file(path))
        heads[kind] = (head.eval(), info["threshold"])
    return heads


def diagnostics():
    for i, j, mode, sample, target in items():
        yield {**sample, "id": f"key-{i}-{j}-{mode}", "target": target}
    rows = [[i, n, "App", "tap"] for i, n in enumerate(APPS, 1)]
    goals = json.loads((ROOT / "entry-world/plan.json").read_text())["goals"]
    for i, goal in enumerate(goals):
        yield {
            "id": f"timer-{i}",
            "rows": rows,
            "app": "Pip launcher",
            "goal": goal,
            "target": next(r[0] for r in rows if r[1] == "Clock"),
        }


@torch.no_grad()
def score():
    heads = selected()
    lexical = hold_train.selected()
    semantic = semantic_hold.selected()
    policy = encoder()
    for group, rows in (("reserved", reserved()), ("diagnostic", diagnostics())):
        results = []
        for r in rows:
            sample = {k: r[k] for k in ("app", "goal", "history", "rows") if k in r}
            obs = observe(single_keys(sample))
            args = policy.inputs(obs)
            scores, vectors, hidden = policy.net.run(None, args)
            prop = policy.choose(obs, scores)
            if implicit_launcher(sample):
                prop = rank_apps(obs, vectors, prop)
            goal = len(obs.ids)
            result = {
                "id": r["id"],
                "target": r["target"],
                "original": prop["prediction"],
                "words": withhold(sample["goal"], prop, lexical)["prediction"],
                "embedding": semantic_hold.veto(prop, vectors[goal], semantic)[
                    "prediction"
                ],
            }
            x = torch.from_numpy(hidden[goal : goal + 1])
            mask = torch.from_numpy(args["mask"][goal : goal + 1]).bool()
            for kind, (head, t) in heads.items():
                prob = logits(head, x, mask, kind).sigmoid().item()
                if not math.isfinite(prob):
                    raise ValueError("Invalid score")
                result[kind] = None if prob >= t else prop["prediction"]
            results.append(result)
        with (DEST / (group + ".json")).open("x") as f:
            json.dump(results, f)
        for kind in ("original", "words", "embedding", *METHODS):
            print(
                group,
                kind,
                "correct action",
                sum(
                    r["target"] is not None and r[kind] == r["target"] for r in results
                ),
                "unwanted",
                sum(r["target"] is None and r[kind] is not None for r in results),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("train", "score"))
    p.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.mode == "train":
        if args.device == "mps":
            torch.mps.set_per_process_memory_fraction(0.3)
        train(args.device)
    else:
        score()
