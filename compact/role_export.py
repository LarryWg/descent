"""Export the destination pointer and compare it on reserved requests."""

import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import nn

from compact import forms, role_data, role_train, text
from compact.evaluate import verify
from compact.pointer import WIDTH, Pointer
from compact.portable import predict
from compact.runtime import Runtime, session
from compact.state import FEATURES, observe
from compact.train import ROOT

SOURCE = (
    "android_data.py",
    "policy.py",
    "navigation_data.py",
    "compact/__init__.py",
    "compact/state.py",
    "compact/runtime.py",
    "compact/pointer.py",
    "compact/requirements-ort.txt",
)
FILES = ("graphs.json", "tokenizer.json", "model.int8.onnx")


def assign(probs, features, counts):
    """Give unmatched or disputed token probability to Stop."""
    cover = features[:, : probs.shape[0]]
    idx = torch.arange(features.shape[0], device=features.device)
    valid = (idx < counts[0]) & (idx > 0)
    cover = cover * valid.to(cover.dtype).unsqueeze(1)
    cover = cover * (cover.sum(0, keepdim=True) == 1).to(cover.dtype)
    stop = 1 - cover.sum(0, keepdim=True)
    weights = torch.cat([stop, cover[1:]], dim=0)
    return (weights * probs.unsqueeze(0)).sum(1)


class Destination(nn.Module):
    def __init__(self, folder):
        super().__init__()
        self.bert = text.Encoder("cpu").net
        self.head = role_train.head()
        self.head.load_state_dict(load_file(folder / "head.safetensors"))

    def forward(self, ids, mask, features, counts):
        hidden = self.bert(ids[:1], attention_mask=mask[:1]).last_hidden_state
        logits = self.head(hidden)[0, :, 0]
        probs = logits.masked_fill(mask[0] == 0, -1e4).softmax(0)
        scores = assign(probs, features, counts)
        return torch.log(scores.clamp(min=1e-10))


def examples():
    rows = [[5, "Blue", "Button", "tap"], [3, "Red", "Button", "tap"]]
    for goal, extras in (
        ("Show me the Red tab", []),
        ("Go to Blue", []),
        ("Ask before selecting Red", []),
        ("Visit Red", [[6, "Red", "Button", "tap"]]),
        ("Please use the Pale Blue section", [[8, "Pale Blue", "Tab", "tap"]]),
        ("Select Green", [[1, "Green", "Tab", "selected tap"]]),
        ("Blue " * (WIDTH + 1), []),
    ):
        yield {"app": "Swatches", "goal": goal, "rows": rows + extras}
    yield {"app": "Swatches", "goal": "Blue", "rows": []}


def check_sources(folder):
    config = json.loads((folder / "config.json").read_text())
    for name, expected in config["source"].items():
        if text.digest(Path("compact", name)) != expected:
            raise ValueError("Training source differs")
    best = json.loads((folder / "best.json").read_text())
    if text.digest(folder / "head.safetensors") != best["sha256"]:
        raise ValueError("Changed destination head")
    return best["sha256"]


@torch.no_grad()
def export(folder):
    head_sha = check_sources(folder)
    net = Destination(folder).eval()
    dest = folder / "portable"
    dest.mkdir(mode=0o700)
    floating = dest / "model.onnx"
    quantized = dest / "model.int8.onnx"
    tokenizer = Tokenizer.from_file(str(text.MODEL / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=WIDTH)
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
    builder = SimpleNamespace(tokenizer=tokenizer)
    samples = []
    for row in examples():
        packed = Pointer.inputs(builder, observe(row))
        samples.append({k: torch.from_numpy(v) for k, v in packed.items()})
    torch.onnx.export(
        net,
        tuple(samples[0].values()),
        str(floating),
        input_names=list(samples[0]),
        output_names=["scores"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={
            "ids": {0: "elements", 1: "pieces"},
            "mask": {0: "elements", 1: "pieces"},
            "features": {0: "elements"},
            "scores": {0: "elements"},
        },
    )
    original = session(floating)
    for sample in samples:
        torch.testing.assert_close(
            predict(original, sample), net(*sample.values()), atol=0.0001, rtol=0.0003
        )
    del original, net
    quantize_dynamic(
        floating,
        quantized,
        per_channel=True,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gather"],
    )
    shutil.copyfile(text.MODEL / "tokenizer.json", dest / "tokenizer.json")
    meta = {
        "tokenizer_sha256": text.digest(dest / "tokenizer.json"),
        "controller": head_sha,
        "features": FEATURES,
        "architecture": "compact.pointer.Pointer",
        "graphs": {
            p.name: {"sha256": text.digest(p), "bytes": p.stat().st_size}
            for p in (floating, quantized)
        },
    }
    (dest / "graphs.json").write_text(json.dumps(meta, indent=2))
    for quant in (False, True):
        policy = Pointer(dest, quantized=quant)
        print("INT8" if quant else "FP32", [policy(r) for r in examples()])


def check_references():
    verify(ROOT / "mirror")
    seal = ROOT / "name-selection.json"
    selection = json.loads(seal.read_text())
    if selection["winner"] != "shared-names":
        raise ValueError("Unexpected comparison model")
    for name, sha in selection["files"]["shared-names"].items():
        path = (
            Path(name) if name.startswith("compact/") else ROOT / "shared-names" / name
        )
        if text.digest(path) != sha:
            raise ValueError("Changed reference")
    return text.digest(seal)


def manifest(folder):
    return {
        "model": check_sources(folder),
        "reference": check_references(),
        "code": {n: text.digest(Path(n)) for n in (*SOURCE, __file__)},
        "files": {
            n: text.digest(folder / n)
            for n in (
                "config.json",
                "best.json",
                "descent-tab-pointer-int8.zip",
                *("portable/" + f for f in FILES),
            )
        },
    }


def freeze(folder):
    dest = folder / "portable"
    meta = json.loads((dest / "graphs.json").read_text())
    if meta["controller"] != check_sources(folder):
        raise ValueError("Different head")
    check_references()
    Pointer(dest)
    with ZipFile(folder / "descent-tab-pointer-int8.zip", "x") as archive:
        for name in SOURCE:
            archive.write(name, name)
        for item in FILES:
            archive.write(dest / item, item)
        archive.write(text.MODEL / "LICENSE.txt", "LICENSE.txt")
        archive.writestr(
            "README.md",
            "# Descent tab pointer\n\n"
            "Experimental proposals for a single, explicitly named, visible tab only. "
            "The caller must check app identity, intent, authority and the resulting screen. "
            "This model cannot grant permission or verify completion.\n\n"
            "Use Python 3.11 with compact/requirements-ort.txt. Run "
            "`python -m compact.pointer .` and send one JSON record per line.\n\n"
            '`{"goal":"Go to Blue","app":"Swatches","rows":[[3,"Blue","Tab","tap"]]}`\n\n'
            "The result is a row ID, an index when supplied an actions list or null for Stop. "
            "Only one eligible label can claim each token. Selected labels, duplicate tap "
            "targets and unmatched tokens contribute to Stop. Scores are uncalibrated. "
            "Do not use compact.runtime as the entry point for this model.\n\n"
            f"The frozen encoder comes from https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/{text.REVISION} "
            "under the Apache License 2.0 in LICENSE.txt.\n",
        )
    with (folder / "freeze.json").open("x") as f:
        json.dump(manifest(folder), f, indent=2)


def validate(folder):
    if manifest(folder) != json.loads((folder / "freeze.json").read_text()):
        raise ValueError("Frozen model or comparison changed")


def score(folder):
    validate(folder)
    rows = list(role_data.test_screens())
    config = json.loads((folder / "config.json").read_text())
    if role_train.digest_rows(rows) != config["test_hash"]:
        raise ValueError("Changed test examples")
    out = ROOT / "role-comparison"
    out.mkdir(mode=0o700)
    for name in ("mirror", "shared-names", folder.name):
        policy = (Pointer if name == folder.name else Runtime)(ROOT / name / "portable")
        predictions = []
        for row in rows:
            public = {k: v for k, v in row.items() if k not in {"id", "target"}}
            predictions.append(
                dict(id=row["id"], target=row["target"], **policy.predict(public))
            )
        (out / (name + ".json")).write_text(json.dumps(predictions))
        print(
            name,
            forms.breakdown(predictions),
            "correct",
            sum(p["prediction"] == p["target"] for p in predictions),
            "false",
            sum(
                p["prediction"] is not None and p["target"] is None for p in predictions
            ),
            flush=True,
        )


def pip(folder):
    import device_eval
    from compact import live
    from compact.android import on_device

    validate(folder)
    device_eval.check_device()
    args = SimpleNamespace(
        model=folder.name,
        output="pip",
        suites=["pip"],
        split="test",
        int8=True,
        android=True,
    )
    out = folder / "pip"
    out.mkdir(mode=0o700)
    policy = Pointer(folder / "portable")
    (out / "settings.json").write_text(json.dumps({**vars(args), "sha256": policy.sha}))
    with on_device(policy, live.SERIAL, out) as android:
        live.evaluate(args, android, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = {
        "export": export,
        "freeze": freeze,
        "score": score,
        "pip": pip,
        "verify": validate,
    }
    parser.add_argument("action", choices=actions)
    torch.set_num_threads(2)
    actions[parser.parse_args().action](ROOT / "pointer")
