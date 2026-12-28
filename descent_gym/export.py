"""Combine one action scorer with a single language veto. No value critic at runtime."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

from . import intent, study
from .controller import Actor
from .features import FEATURES
from .runtime import Policy, digest
from .tasks import make_task
from .world import Phone


class Screen(nn.Module):
    def __init__(self, scorer, language, threshold):
        super().__init__()
        self.scores = scorer
        self.language = language
        self.threshold = threshold

    def forward(self, ids, mask, features, counts):
        hold = self.language(ids[:1], mask[:1]).sigmoid()
        raw = self.scores(features).squeeze(1)
        positions = torch.arange(features.shape[0], device=features.device)
        # A hold can only remove an action. It cannot authorize one.
        disabled = (positions >= counts[0]) | (
            (positions > 0) & (hold >= self.threshold)
        )
        return raw.masked_fill(disabled, -1e4), hold, raw


def export(
    control,
    language,
    dest,
    *,
    repaired=False,
    shared=False,
    dialogue=False,
    last_layer=False,
    operating_point=None,
    expanded=False,
    mined=False,
    balanced=False,
    ordered=False,
):
    torch.set_num_threads(2)
    if repaired:
        from . import recovery

        record = recovery.selected(control)
    else:
        record = study.selected(control)
    actor = Actor.load(control / record["winner"])
    if expanded or mined or balanced or ordered:
        if ordered:
            from . import ordering as tuned
        elif balanced:
            from . import balance as tuned
        elif mined:
            from . import mining as tuned
        else:
            from . import expanded as tuned

        veto, threshold = tuned.load(language)
        checkpoint = "best.safetensors"
    elif shared or dialogue or last_layer:
        if last_layer:
            from . import last_layer as readout
        elif dialogue:
            from . import adapt as readout
        else:
            from . import readout

        veto, threshold = readout.load(language)
        checkpoint = json.loads((language / "selection.json").read_text())["winner"][
            "file"
        ]
    else:
        veto, threshold = intent.load(language)
        checkpoint = "best.safetensors"
    if operating_point is not None:
        if not 0 < operating_point < 1:
            raise ValueError("Invalid decision threshold")
        threshold = operating_point
    net = Screen(actor.scores, veto, threshold).eval()
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    tokenizer = intent.tokenizer()
    tokenizer.backend_tokenizer.save(str(dest / "tokenizer.json"))
    shutil.copyfile(intent.BASE / "LICENSE.txt", dest / "LICENSE-MiniLM.txt")
    example = tokenizer("Please open the calculator.", return_tensors="pt")
    n = 5
    args = (
        example.input_ids.repeat(n, 1),
        example.attention_mask.repeat(n, 1),
        torch.zeros(n, FEATURES),
        torch.tensor([n]),
    )
    floating, quantized = dest / "model.onnx", dest / "model.int8.onnx"
    with torch.no_grad():
        torch.onnx.export(
            net,
            args,
            str(floating),
            input_names=["ids", "mask", "features", "counts"],
            output_names=["scores", "hold", "raw"],
            opset_version=17,
            dynamo=False,
            dynamic_axes={
                "ids": {0: "choices", 1: "tokens"},
                "mask": {0: "choices", 1: "tokens"},
                "features": {0: "choices"},
                "scores": {0: "choices"},
                "raw": {0: "choices"},
            },
        )
    quantize_dynamic(
        str(floating),
        str(quantized),
        weight_type=QuantType.QInt8,
        per_channel=repaired,
        op_types_to_quantize=["MatMul", "Gather", "Gemm"],
        extra_options={"MatMulConstBOnly": True},
    )
    # A bound request can reuse its decision and run just the action branch.
    onnx.utils.extract_model(
        str(quantized), str(dest / "actions.int8.onnx"), ["features"], ["raw"]
    )
    spec = {
        "format": 1,
        "features": FEATURES,
        "threshold": threshold,
        "parameters": sum(w.numel() for w in net.parameters()),
        "language": language.name,
        "language_sha256": digest(language / checkpoint),
        "control": record["winner"],
        "control_sha256": digest(control / record["winner"]),
        "backbone": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": intent.REVISION,
        "files": {p.name: digest(p) for p in sorted(dest.iterdir())},
    }
    if spec["parameters"] > 30_000_000 or not math.isfinite(threshold):
        raise ValueError("Outside study bounds")
    (dest / "manifest.json").write_text(json.dumps(spec, indent=2))
    policy = Policy(dest)
    float_policy = Policy(dest, floating=True)
    # Verify dynamic shapes before evaluating any complete requests.
    for i in range(20):
        frame = Phone(make_task("dev", i)).observe()
        inputs = policy.inputs(frame)
        torch_args = tuple(torch.from_numpy(x) for x in inputs.values())
        with torch.no_grad():
            expected = net(*torch_args)
        actual = float_policy.net.run(None, inputs)
        for a, b in zip(expected, actual, strict=True):
            torch.testing.assert_close(a, torch.from_numpy(b), atol=2e-4, rtol=2e-4)
        policy.evaluate(frame)
    print(
        "Exported",
        spec["parameters"],
        quantized.stat().st_size,
        spec["files"][quantized.name],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("control", "language", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--repaired", action="store_true")
    family = parser.add_mutually_exclusive_group()
    family.add_argument("--shared", action="store_true")
    family.add_argument("--dialogue", action="store_true")
    family.add_argument("--last-layer", action="store_true")
    family.add_argument("--expanded", action="store_true")
    family.add_argument("--mined", action="store_true")
    family.add_argument("--balanced", action="store_true")
    family.add_argument("--ordered", action="store_true")
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    export(
        args.control,
        args.language,
        args.dest,
        repaired=args.repaired,
        shared=args.shared,
        dialogue=args.dialogue,
        last_layer=args.last_layer,
        operating_point=args.threshold,
        expanded=args.expanded,
        mined=args.mined,
        balanced=args.balanced,
        ordered=args.ordered,
    )
