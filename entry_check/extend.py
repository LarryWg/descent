"""Continue the development winner on matched default and alternative requests."""

import time
from pathlib import Path

from approval.extend import restore
from approval.model import scores
from approval.train import TOKENS, batches, inference, read, sha, write
from confirmation.fit_bound import bandit
from confirmation.train import agent_for_training
from entry_check.train import DATA, START, selection, split, validation

BALANCED = "37c3df7adee03308c9ffa6c00295152955c72d36907ef5bb46ec789ce90f09f8"


def original_choice(metadata):
    chosen = selection(metadata["checkpoints"])
    if (
        chosen != metadata["selected"]
        or metadata["data"] != DATA
        or metadata["parent"] != START
    ):
        raise ValueError("Changed selection")
    return chosen


def extended_choice(root):
    previous = original_choice(read(root / "weights/selection.json"))
    folder = root / "balanced"
    meta = read(folder / "selection.json")
    item = selection(meta["checkpoints"])
    if (
        item != meta["selected"]
        or meta["data"] != BALANCED
        or meta["parent"] != previous
        or meta["checkpoints"][0]["sha256"] != previous["sha256"]
    ):
        raise ValueError("Inconsistent extended result")
    path = folder / (item["name"] + ".zip")
    blob = path.read_bytes()
    if sha(blob) != item["sha256"]:
        raise ValueError("Unexpected balanced weights")
    return item, blob


def train():
    import torch

    path = Path("balanced.json")
    if sha(path.read_bytes()) != BALANCED or any(
        Path(k).exists() for k in ("blind.json", "answers.json", "native.json")
    ):
        raise RuntimeError("Unexpected data")
    out = Path("balanced")
    out.mkdir(exist_ok=False)
    choice = original_choice(read("weights/selection.json"))
    parent = Path("weights", choice["name"] + ".zip").read_bytes()
    if sha(parent) != choice["sha256"]:
        raise ValueError("Wrong original winner")
    agent = agent_for_training()
    restore(agent, parent)
    params = [t for t in agent.model.parameters() if t.requires_grad]
    data = read(path)
    if data["dev"] != read("study.json")["dev"]:
        raise ValueError("Changed development set")
    dev = split(agent, data["dev"])
    targets = [r["target"] for r in data["dev"]]
    log = {"parent": choice, "data": BALANCED, "checkpoints": [], "steps": []}
    start = time.monotonic()

    def checkpoint(name, step):
        metrics, prob = validation(agent, dev, targets)
        best = min(metrics, key=lambda m: m["dev"]["cost"])
        if name == "initial" and (
            best["dev"] != choice["dev"] or best["threshold"] != choice["threshold"]
        ):
            raise ValueError("Selection did not reproduce")
        blob = parent if name == "initial" else agent.save()
        (out / (name + ".zip")).write_bytes(blob)
        write(out / (name + "-development.json"), prob)
        log["checkpoints"].append(
            {"name": name, "step": step, "sha256": sha(blob), "sweep": metrics}
        )
        write(out / "progress.json", log)
        print("DEV", name, best, flush=True)

    checkpoint("initial", 0)
    for name, key, lr in (("supervised", "sft", 8e-6), ("reward", "reward", 2e-6)):
        tokens, _, labels, _ = split(agent, data[key])
        if len(tokens) != len(data[key]):
            raise ValueError("Unmatched training record")
        y = torch.tensor(labels, device="cuda")
        ref = inference(agent, tokens).cuda() if name == "reward" else None
        groups = batches(list(map(len, tokens)), TOKENS, 934 if ref is None else 935)
        opt = torch.optim.AdamW(params, fused=True, lr=lr)
        running = 0
        for n, ids in enumerate(groups, 1):
            agent.model.train()
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"] = (
                lr * min(n / 4, 1) * (1 - 0.75 * n / len(groups))
            )
            logits = scores(agent, [tokens[i] for i in ids])
            loss = (
                torch.nn.functional.cross_entropy(logits, y[ids])
                if ref is None
                else bandit(logits, y[ids], ref[ids])
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            opt.step()
            running += loss.item()
            if n == 1 or n % 12 == 0 or n == len(groups):
                entry = {
                    "phase": name,
                    "n": n,
                    "of": len(groups),
                    "loss": round(running / n, 6),
                    "seconds": round(time.monotonic() - start, 2),
                }
                log["steps"].append(entry)
                print(entry, flush=True)
            if n == len(groups) // 2:
                checkpoint(name + "-mid", n)
        checkpoint(name, len(groups))
    log["selected"] = selection(log["checkpoints"])
    write(out / "selection.json", log)
    print("LOCKED", log["selected"], flush=True)


if __name__ == "__main__":
    train()
