"""Fit a low-overhead language baseline with the same synthetic data as Balanced."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from . import order_check
from .runtime import Policy, Session, digest

LIMIT = 32_768
EPOCHS = 8


def phrases(text, width):
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)*|\d+", text.casefold().replace("’", "'"))
    tokens = ["#" if word.isdigit() else word for word in tokens]
    return {
        " ".join(tokens[i : i + n])
        for n in range(1, width + 1)
        for i in range(len(tokens) - n + 1)
    }


def vocabulary(rows, width):
    counts = Counter()
    for text, _ in rows:
        counts.update(phrases(text, width))
    kept = sorted((k for k in counts if counts[k] >= 4), key=lambda k: (-counts[k], k))
    return {key: i for i, key in enumerate(kept[:LIMIT], 1)}


def indices(text, vocab, width):
    # Index zero is the bias.
    return [0, *sorted(vocab[k] for k in phrases(text, width) if k in vocab)]


def dataset(rows, vocab, width):
    import torch

    entries = [indices(s, vocab, width) for s, _ in rows]
    x = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(row) for row in entries],
        batch_first=True,
        padding_value=len(vocab) + 1,
    )
    return x, torch.tensor([y for _, y in rows], dtype=torch.float32)


def calibrate(net, groups):
    from .intent import report

    samples = []
    for x, y in groups:
        scores = net(x).flatten().sigmoid().detach().numpy()
        samples.append((scores, y.numpy()))
    results = []
    for i in range(1, 100):
        old, new = (report(s, y, i / 100) for s, y in samples)
        cost = old["cost"] * len(groups[1][1]) + new["cost"] * len(groups[0][1])
        results.append(
            {
                "threshold": i / 100,
                "score": [cost, old["missed"] + new["missed"]],
                "dev": old,
                "pairs": new,
            }
        )
    return min(results, key=lambda r: r["score"])


def fit(folder, width, train, dev, extra):
    import torch

    torch.manual_seed(397)
    vocab = vocabulary(train, width)
    data, labels = dataset(train, vocab, width)
    valid = [dataset(rows, vocab, width) for rows in (dev, extra)]
    net = torch.nn.EmbeddingBag(
        len(vocab) + 2, 1, mode="sum", padding_idx=len(vocab) + 1
    )
    torch.nn.init.zeros_(net.weight)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.035)
    records = []
    result = folder / f"words-{width}.json"
    for epoch in range(1, EPOCHS + 1):
        for batch in torch.randperm(len(labels)).split(512):
            scores = net(data[batch]).flatten()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                scores, labels[batch]
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        record = {"epoch": epoch, **calibrate(net, valid)}
        records.append(record)
        print(width, epoch, record["score"], record["threshold"], flush=True)
        if min(records, key=lambda r: r["score"]) == record:
            weights = net.weight.detach().flatten()[:-1].tolist()
            model = {
                "width": width,
                "threshold": record["threshold"],
                "vocab": vocab,
                "weights": weights,
            }
            result.write_text(json.dumps(model, allow_nan=False))
    return {
        "parameters": len(vocab) + 1,
        "bytes": result.stat().st_size,
        "sha256": digest(result),
        "epochs": records,
        "selected": min(records, key=lambda r: r["score"]),
    }


def train(folder):
    import torch

    from . import adapt, balance

    torch.set_num_threads(2)
    folder.mkdir(mode=0o700)
    original, dev = adapt.split()
    recent, same, extra = balance.split()
    if same != dev:
        raise ValueError("Development rows changed")
    train = original + recent
    known = {" ".join(s.casefold().split()) for s, _ in train + dev + extra}
    fresh = {
        " ".join(t.request.casefold().split())
        for _, _, a, b in order_check.cases()
        for t in (a, b)
    }
    if len(fresh) != 768 or fresh & known:
        raise ValueError("Overlapping tests")
    spec = {
        "source": digest(Path(__file__)),
        "test": digest(Path(order_check.__file__)),
        "parent_data": balance.plan(),
        "examples": [len(original), len(recent), len(dev), len(extra)],
        "widths": [1, 3],
    }
    lock = folder / "plan.json"
    lock.write_text(json.dumps(spec, indent=2))
    results = {str(k): fit(folder, k, train, dev, extra) for k in spec["widths"]}
    (folder / "selection.json").write_text(
        json.dumps({"plan": digest(lock), "results": results}, indent=2)
    )


class Words:
    """Use the same bound request session and INT8 action graph without MiniLM."""

    validate = staticmethod(Policy.validate)

    def __init__(self, folder, width, actor):
        import onnxruntime as ort

        lock = folder / "plan.json"
        spec = json.loads(lock.read_text())
        report = json.loads((folder / "selection.json").read_text())
        selection = report["results"][str(width)]
        model = folder / f"words-{width}.json"
        if (
            report["plan"] != digest(lock)
            or spec["source"] != digest(Path(__file__))
            or spec["test"] != digest(Path(order_check.__file__))
            or selection["sha256"] != digest(model)
        ):
            raise ValueError("Changed model or test")
        params = json.loads(model.read_text())
        self.width = params["width"]
        self.vocab = params["vocab"]
        self.weights = params["weights"]
        self.threshold = params["threshold"]
        if (
            self.width != width
            or not 0 < self.threshold < 1
            or self.threshold != selection["selected"]["threshold"]
            or len(self.weights) != len(self.vocab) + 1
            or not all(map(math.isfinite, self.weights))
        ):
            raise ValueError("Invalid filter")
        name = "actions.int8.onnx"
        manifest = json.loads((actor / "manifest.json").read_text())
        branch = actor / name
        self.branch = digest(branch)
        if manifest["files"][name] != self.branch:
            raise ValueError("Changed actions")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.actions = ort.InferenceSession(
            str(branch), options, providers=["CPUExecutionProvider"]
        )
        self.sha = selection["sha256"]

    def hold_score(self, text):
        if not isinstance(text, str) or not text.strip() or len(text) > 1000:
            return 1.0
        ids = indices(text, self.vocab, self.width)
        if len(ids) == 1:
            return 1.0
        score = math.fsum(self.weights[k] for k in ids)
        return 1 / (1 + math.exp(-max(score, -700)))

    def start(self, goal):
        return Session(self, goal)


def latency(model, requests):
    import time

    for text in requests[:16]:
        model.hold_score(text)
    totals = []
    for _ in range(3):
        start = time.perf_counter_ns()
        for text in requests:
            model.hold_score(text)
        totals.append((time.perf_counter_ns() - start) / len(requests) / 1e6)
    return {"samples_ms": totals, "median_ms": float(np.median(totals))}


def check(folder, recovery, balanced):
    from . import challenge, clock_transfer, paired, replay
    from .tasks import make_task

    texts = [make_task("dev", i).request for i in range(256)]
    results = {}
    models = {
        "words": Words(folder, 1, recovery),
        "phrases": Words(folder, 3, recovery),
        "recovery": Policy(recovery),
        "balanced": Policy(balanced),
    }
    if models["words"].branch != digest(balanced / "actions.int8.onnx"):
        raise ValueError("Models have different action branches")
    for name, model in models.items():
        record = {
            "model": model.sha,
            "hold_time": latency(model, texts),
            "fresh": order_check.evaluate(model),
        }
        print(name, record["fresh"]["groups"], flush=True)
        if isinstance(model, Words):
            record.update(
                branch=model.branch,
                branch_bytes=(recovery / "actions.int8.onnx").stat().st_size,
                pair_32=paired.compare(model)["pairs"],
                pair_24=challenge.paired(model)["pairs"],
                clock=clock_transfer.evaluate(model)["total"],
                replay=replay.replay(model, "test", 4096)["outcomes"],
            )
        results[name] = record
    with (folder / "test.json").open("x") as out:
        json.dump(results, out, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("train").add_argument("folder", type=Path)
    score = sub.add_parser("score")
    for field in ("folder", "recovery", "balanced"):
        score.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.mode == "train":
        train(args.folder)
    else:
        check(args.folder, args.recovery, args.balanced)
