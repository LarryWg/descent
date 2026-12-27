"""Time the same screens and in-memory training batches on CPU or Apple GPU."""

import argparse
import json
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from compact import data
from compact.infer import Policy
from compact.train import ROOT, Corpus, batches


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


def stats(values):
    p50, p95 = np.percentile(values, [50, 95]).round(2).tolist()
    return {"median_ms": p50, "p95_ms": p95}


def training_rates(policy):
    device = policy.device
    groups = {
        "lab": data.read("local_device/lab_train.jsonl"),
        "search": data.read("local_device/search/train.jsonl"),
    }
    corpus = Corpus(groups, device)
    net = policy.net.train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0001, foreach=False)
    inputs = []
    for states in batches(list(corpus.examples()), 96, random.Random(42)):
        if len(states) == 96:
            obs, targets = zip(*states)
            inputs.append((corpus.inputs(obs), torch.tensor(targets, device=device)))
    sync(device)
    rates = []
    # Warm up once. All updates are discarded.
    for _ in range(4):
        start = time.perf_counter()
        for batch, y in inputs:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(*batch), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        sync(device)
        rates.append(round(len(inputs) * 96 / (time.perf_counter() - start)))
    return rates[1:]


def run(name, device):
    torch.set_num_threads(2)
    torch.manual_seed(77)
    if device == "mps":
        torch.mps.set_per_process_memory_fraction(0.35)
    policy = Policy(ROOT / name, device)
    rows = data.evaluation()
    items = random.Random(77).sample(rows["goal"] + rows["navigation"], 128)
    policy.predict(items[0])
    sync(device)
    times, cached, decisions = [], [], []
    for r in items:
        policy.cache.clear()
        for array in (times, cached):
            start = time.perf_counter()
            reply = policy.predict(r)
            sync(device)
            array.append((time.perf_counter() - start) * 1000)
        decisions.append(reply["prediction"])
    print(device, "uncached", stats(times), "repeat", stats(cached), flush=True)
    record = {
        "controller": policy.sha,
        "device": device,
        "n": len(items),
        "uncached": stats(times),
        "repeat": stats(cached),
        "choices": decisions,
    }
    if (
        not policy.config.get("finetuned")
        and "members" not in policy.config["architecture"]
    ):
        rates = training_rates(policy)
        record["cached_training_examples_per_second"] = rates
        print(device, "controller training with cached labels", rates)
    (ROOT / name / f"timing-{device}.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("device", choices=("cpu", "mps"))
    args = parser.parse_args()
    run(args.model, args.device)
