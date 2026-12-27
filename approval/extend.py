"""Continue a fixed timing checkpoint if initial development still shows misses."""

import io
import time
import zipfile
from pathlib import Path

from approval import model
from approval import train as tr


def restore(agent, blob):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load

    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        saved = load(archive.read("adapter_model.safetensors"))
    set_peft_model_state_dict(agent.model, saved, adapter_name="default")
    params = get_peft_model_state_dict(
        agent.model, adapter_name="default", save_embedding_layers=False
    )
    if params.keys() != saved.keys() or any(
        v.dtype != saved[k].dtype or not v.cpu().equal(saved[k])
        for k, v in params.items()
    ):
        raise ValueError("Could not restore the original checkpoint")


def run():
    import torch

    start = time.monotonic()
    if Path("test.json").exists() or Path("reserve.json").exists():
        raise ValueError("The evaluation must stay offline")
    initial = tr.read("weights/selection.json")["selected"]
    if not initial["dev"]["crossed"]:
        print("No development boundary crossings, finished", flush=True)
        return
    blob = Path("weights", initial["name"] + ".zip").read_bytes()
    if tr.sha(blob) != initial["sha256"]:
        raise ValueError("Wrong parent")
    root = Path("extension/weights")
    root.mkdir(parents=True, exist_ok=False)
    agent = tr.load()
    restore(agent, blob)
    params = [p for p in agent.model.parameters() if p.requires_grad]
    if sum(p.numel() for p in params) != 7667712:
        raise ValueError("Unexpected parameter count")
    dev = tr.read("dev.json")
    devtokens = model.encode(
        agent, dev["single"] + [s for r in dev["routes"] for s in r["states"]]
    )

    def metrics():
        scores = tr.inference(agent, devtokens).softmax(-1)[:, 0].tolist()
        return tr.validation(dev["single"], dev["routes"], scores)

    replay = metrics()
    if replay != initial["dev"]:
        raise ValueError(f"Could not reproduce initial selection {replay}")
    data = {"initial": initial, "checkpoints": [initial], "progress": []}
    print("Original development replay", replay, flush=True)

    def checkpoint(name, step):
        state = metrics()
        saved = agent.save()
        tag = "extra-" + name
        (root / (tag + ".zip")).write_bytes(saved)
        row = {
            "name": tag,
            "step": step,
            "sha256": tr.sha(saved),
            "dev": state,
            "elapsed": round(time.monotonic() - start, 2),
        }
        data["checkpoints"].append(row)
        tr.write(root / "dev.json", data)
        print(row, flush=True)

    train = tr.read("extension.json")
    single = train["single"]
    tokens = model.encode(agent, single)
    labels = torch.tensor([int(not r["wait"]) for r in single], device="cuda")
    order = tr.batches(list(map(len, tokens)), tr.TOKENS, 43)
    print(
        "Supplement",
        len(tokens),
        "states",
        sum(map(len, tokens)),
        "tokens",
        len(order),
        "steps",
        flush=True,
    )
    data["progress"].extend(
        tr.optimize(agent, params, "sft", tokens, labels, order, 8e-6, checkpoint)
    )
    routes = train["routes"]
    pairs = model.encode(agent, [s for r in routes for s in r["states"]])
    depths = torch.tensor([r["depth"] for r in routes], device="cuda")
    lengths = [
        max(len(a), len(b)) * 2 for a, b in zip(pairs[::2], pairs[1::2], strict=True)
    ]
    ref = tr.inference(agent, pairs).view(-1, 2, 2).cuda()
    order = tr.batches(lengths, tr.TOKENS, 44)
    print(
        "Supplementary RL",
        len(routes),
        "routes",
        sum(map(len, pairs)),
        "tokens",
        len(order),
        "steps",
        flush=True,
    )
    data["progress"].extend(
        tr.optimize(agent, params, "rl", pairs, depths, order, 2.5e-6, checkpoint, ref)
    )
    winner = min(data["checkpoints"], key=lambda r: r["dev"]["cost"])
    if winner == initial:
        (root / (initial["name"] + ".zip")).write_bytes(blob)
    data["selected"] = winner
    data["seconds"] = round(time.monotonic() - start, 2)
    tr.write(root / "selection.json", data)
    print("SELECTED", winner, flush=True)


if __name__ == "__main__":
    run()
