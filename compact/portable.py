"""Export a single-screen policy for ONNX Runtime and check its decisions."""

import argparse
import json
import math
import random
import shutil
import struct

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn
from torch.nn import functional as F

from compact import data, forms, model, text
from compact.infer import Policy
from compact.runtime import Runtime, session
from compact.state import observe
from compact.train import ROOT


class Attention(nn.Module):
    """Export pre-norm attention with a dynamic number of screen elements."""

    def __init__(self, block):
        super().__init__()
        self.block = block
        self.heads = block.self_attn.num_heads
        self.size = block.self_attn.head_dim

    def forward(self, x, src_key_padding_mask):
        block = self.block
        attn = block.self_attn
        batch, length, width = x.shape
        projections = F.linear(block.norm1(x), attn.in_proj_weight, attn.in_proj_bias)
        q, k, v = (
            projections.reshape(batch, length, 3, self.heads, self.size)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        weights = (q @ k.transpose(-1, -2)) / math.sqrt(self.size)
        weights = weights.masked_fill(src_key_padding_mask[:, None, None, :], -1e4)
        attended = (
            (weights.softmax(-1) @ v).transpose(1, 2).reshape(batch, length, width)
        )
        x = x + attn.out_proj(attended)
        return x + block.linear2(F.gelu(block.linear1(block.norm2(x))))


class Screen(nn.Module):
    def __init__(self, policy):
        super().__init__()
        if policy.config.get("conditioned"):
            raise ValueError("This graph requires individually encoded labels")
        self.bert = policy.encoder.net
        self.controller = policy.net
        for head in getattr(self.controller, "heads", [self.controller]):
            head.blocks = nn.ModuleList(Attention(block) for block in head.blocks)

    def forward(self, ids, mask, features, counts):
        hidden = self.bert(ids, attention_mask=mask).last_hidden_state
        vectors = F.normalize((hidden * mask.unsqueeze(-1)).sum(1), dim=1)
        lengths = torch.ones_like(counts) * ids.shape[0]
        return self.controller(
            vectors.unsqueeze(0), features.unsqueeze(0), counts, lengths
        )[0]


def inputs(tokenizer, state):
    strings = tokenizer(
        state.labels, padding=True, truncation=True, max_length=96, return_tensors="pt"
    )
    return {
        "ids": strings.input_ids,
        "mask": strings.attention_mask,
        "features": torch.from_numpy(state.features),
        "counts": torch.tensor([len(state.ids)]),
    }


def predict(net, arguments):
    logits = net.run(None, {k: v.numpy() for k, v in arguments.items()})[0]
    if not np.isfinite(logits).all():
        raise ValueError("Invalid ONNX output")
    return torch.from_numpy(logits)


@torch.no_grad()
def export(folder):
    policy = Policy(folder)
    tokenizer = policy.encoder.tokenizer
    dest = folder / "portable"
    dest.mkdir(mode=0o700)
    floating = dest / "model.onnx"
    quantized = dest / "model.int8.onnx"
    examples = data.evaluation()
    states = [
        observe(examples[key][index])
        for key, index in (
            ("goal", 0),
            ("lab", 0),
            ("navigation", 10),
            ("dialog", 1),
            ("device", 2),
            ("consent", 5),
        )
    ]
    arguments = [inputs(tokenizer, state) for state in states]
    head = Screen(policy).eval()
    torch.onnx.export(
        head,
        tuple(arguments[0].values()),
        str(floating),
        input_names=list(arguments[0]),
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
    for sample in arguments:
        expected = head(*sample.values())
        torch.testing.assert_close(
            predict(original, sample), expected, atol=0.0001, rtol=0.0003
        )
    del original
    print(
        "Float graph matches",
        len(arguments),
        "variable-length observations",
        flush=True,
    )
    quantize_dynamic(
        floating,
        quantized,
        per_channel=True,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gather"],
    )
    quant = session(quantized)
    for sample in arguments:
        predict(quant, sample)
    shutil.copyfile(text.MODEL / "tokenizer.json", dest / "tokenizer.json")
    record = {
        "tokenizer_sha256": text.digest(dest / "tokenizer.json"),
        "controller": policy.sha,
        "features": model.FEATURES,
        "graphs": {
            p.name: {"sha256": text.digest(p), "bytes": p.stat().st_size}
            for p in (floating, quantized)
        },
    }
    print(record, flush=True)
    (dest / "graphs.json").write_text(json.dumps(record, indent=2))


def validate(folder):
    expected = json.loads((folder / "best.json").read_text())["results"]
    if "tabs" in expected:
        from compact import tabs

        groups = {"tabs": list(tabs.examples("dev"))}
    elif "names" in expected:
        from compact import tab_names

        groups = {"names": list(tab_names.examples("dev"))}
    else:
        groups = data.evaluation()
    if "forms" in expected:
        groups["forms"] = forms.development()
    reports = {}
    for mode in ("float", "int8"):
        policy = Runtime(folder / "portable", quantized=mode == "int8")
        report = {}
        for name, rows in groups.items():
            actual = [policy(r) for r in rows]
            reference = expected[name]["predictions"]
            if [r["id"] for r in rows] != [p["id"] for p in reference]:
                raise ValueError("Different development observations")
            summary = {
                "n": len(rows),
                "changed": sum(
                    p["prediction"] != a for p, a in zip(reference, actual, strict=True)
                ),
                "correct": sum(
                    p["target"] == a for p, a in zip(reference, actual, strict=True)
                ),
                "false_actions": sum(
                    p["target"] is None and a is not None
                    for p, a in zip(reference, actual, strict=True)
                ),
            }
            print(mode, name, summary, flush=True)
            report[name] = summary
        reports[mode] = report
        del policy
    (folder / "portable/dev.json").write_text(json.dumps(reports, indent=2))


def fixture(folder):
    """Prepare only synthetic development features for Android runtime parity."""
    import grouped_entry
    import sequences

    groups = data.evaluation()
    groups["sequences"] = list(sequences.examples("val", vision=False))
    groups["grouped"] = list(grouped_entry.examples("val", vision=False))
    rng = random.Random(417)
    cases = [
        r
        for key in (
            "lab",
            "search",
            "dialog",
            "arrival",
            "consent",
            "menus",
            "sequences",
            "grouped",
        )
        for r in rng.sample(groups[key], 9)
    ]
    rng.shuffle(cases)
    policy = Runtime(folder / "portable")
    with (folder / "portable/probe.bin").open("wb") as f:
        f.write(struct.pack(">i", len(cases)))
        for row in cases:
            state = observe(row)
            sample = policy.inputs(state)
            choice = int(policy.net.run(None, sample)[0][: len(state.ids)].argmax())
            f.write(
                struct.pack(
                    ">5i",
                    *sample["ids"].shape,
                    sample["features"].shape[-1],
                    len(state.ids),
                    choice,
                )
            )
            for key, fmt in (("ids", ">i8"), ("mask", ">i8"), ("features", ">f4")):
                f.write(sample[key].astype(fmt).tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.fixture:
        fixture(ROOT / args.model)
    elif args.validate:
        validate(ROOT / args.model)
    else:
        export(ROOT / args.model)
