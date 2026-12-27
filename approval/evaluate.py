"""Evaluate the preselected LoRA without any held answers on the host."""

import base64
import io
import json
import math
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from approval import model
from approval.train import HEAD, inference, load, read, sha, write
from followup import intent


def attach(agent, blob, expected):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    if sha(blob) != expected:
        raise ValueError("Timing weights changed")
    with tempfile.TemporaryDirectory() as folder:
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                Path(folder, name).write_bytes(z.read(name))
        agent.model.load_adapter(folder, adapter_name="timing", is_trainable=False)
        # Load again after PEFT promotes new adapter parameters to float32.
        saved = load_file(Path(folder, "adapter_model.safetensors"))
        set_peft_model_state_dict(agent.model, saved, adapter_name="timing")
        restored = get_peft_model_state_dict(
            agent.model, adapter_name="timing", save_embedding_layers=False
        )
        if saved.keys() != restored.keys() or any(
            not saved[k].equal(t.cpu()) or saved[k].dtype != t.dtype
            for k, t in restored.items()
        ):
            raise ValueError("Adapter did not reload exactly")
    agent.model.set_adapter("default")
    agent.model.eval()


def filtered(agent, record):
    agent.model.set_adapter("default")
    selected = agent.predict([record])[0]["prediction"]
    if selected is None:
        return {"proposed": None, "returned": None, "p_wait": None}
    state = model.context(record, selected)
    agent.model.set_adapter("timing")
    try:
        (wait,) = model.predict(agent, [state])
    finally:
        agent.model.set_adapter("default")
    return {
        "proposed": selected,
        "returned": model.withhold(selected, wait),
        "p_wait": wait,
    }


def selected_agent():
    winner = read("weights/selection.json")["selected"]
    blob = Path("weights", winner["name"] + ".zip").read_bytes()
    agent = load()
    attach(agent, blob, winner["sha256"])
    return agent, winner


def visual(agent, cases):
    work = [i for i, r in enumerate(cases) if "screen" in r]
    pred = {}
    for start in range(0, len(work), 4):
        idx = work[start : start + 4]
        batch = []
        for i in idx:
            code = cases[i]["jpeg"]
            if len(code) != 64 or not set(code) <= set("0123456789abcdef"):
                raise ValueError("Unexpected image reference")
            jpg = Path("images", code + ".jpg").read_bytes()
            if sha(jpg) != code:
                raise ValueError("Changed evaluation image")
            batch.append({**cases[i]["screen"], "pixels": jpg})
        outputs = agent.predict(batch)
        for i, out in zip(idx, outputs, strict=True):
            pred[i] = out["prediction"]
        if len(pred) % 40 == 0 or len(pred) == len(work):
            print("Visual predictions", len(pred), flush=True)
    return pred


def evaluate():
    start = time.monotonic()
    agent, winner = selected_agent()
    cases = read("test.json")
    if len(cases) != 1455:
        raise ValueError("Unexpected request count")
    pred = visual(agent, cases)
    observations = []
    ranges = []
    for i, row in enumerate(cases):
        states = [model.context(row["screen"], pred[i])] if i in pred else row["states"]
        ranges.append((len(observations), len(observations) + len(states)))
        observations.extend(states)
    goals = [observations[a]["goal"] for a, _ in ranges]
    head = Path("head.json").read_bytes()
    if sha(head) != HEAD:
        raise ValueError("Earlier goal classifier changed")
    features, _ = intent.encode(agent, goals)
    original = intent.margins(features, json.loads(head))
    print("Baseline done", len(original), flush=True)
    agent.model.set_adapter("timing")
    tokens = model.encode(agent, observations)
    grouped = inference(agent, tokens).softmax(-1)[:, 0].tolist()
    print("Grouped decisions", len(grouped), flush=True)
    # Verify deployment-like batch size one on every state.
    import torch

    individual = []
    with torch.no_grad():
        for i, row in enumerate(tokens, 1):
            p = model.scores(agent, [row]).softmax(-1)[0, 0].item()
            if not math.isfinite(p):
                raise ValueError("Nonfinite prediction")
            individual.append(p)
            if i % 160 == 0:
                print("Single decisions", i, flush=True)
    results = []
    for i, (a, b) in enumerate(ranges):
        result = {
            "scope": original[i],
            "grouped": grouped[a:b],
            "single": individual[a:b],
        }
        if i in pred:
            result["proposed"] = pred[i]
        results.append(result)
    write(
        "predictions.json",
        {
            "winner": winner,
            "test_sha256": sha(Path("test.json").read_bytes()),
            "predictions": results,
            "seconds": round(time.monotonic() - start, 2),
        },
    )
    print("EVALUATED", len(results), flush=True)


def interactive():
    agent, winner = selected_agent()
    print("READY", winner["sha256"], flush=True)
    for raw in sys.stdin:
        record = json.loads(raw)
        if record.get("pixels"):
            record["pixels"] = base64.b64decode(record["pixels"], validate=True)
        print("REPLY", json.dumps(filtered(agent, record), allow_nan=False), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["live"]:
        interactive()
    else:
        evaluate()
