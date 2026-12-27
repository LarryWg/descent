"""Share one encoder and select the keypad head by visible field alignment."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn
from torch.nn import functional as F

from compact import entry_export, key_layouts, portable
from compact.entry import Entry
from compact.infer import Policy
from compact.state import FORM_PRESENT, KEYS, observe
from compact.text import digest
from compact.train import ROOT

DEST = ROOT / "layouts"
ALIGNED = FORM_PRESENT - KEYS


class Keypads(nn.Module):
    def __init__(self, original, grouped):
        super().__init__()
        self.original = original
        self.grouped = grouped

    def forward(self, vectors, features, counts, lengths):
        aligned = features[:, 0, ALIGNED].unsqueeze(-1) > 0
        args = (vectors, features, counts, lengths)
        return torch.where(aligned, self.grouped(*args), self.original(*args))


class Screen(portable.Screen):
    def __init__(self, policy, revised):
        super().__init__(policy)
        head = portable.Screen(revised).controller.heads[-2]
        self.controller.heads[-2] = Keypads(self.controller.heads[-2], head)

    def forward(self, ids, mask, features, counts):
        hidden = self.bert(ids, attention_mask=mask).last_hidden_state
        vectors = F.normalize((hidden * mask.unsqueeze(-1)).sum(1), dim=1)
        lengths = torch.ones_like(counts) * ids.shape[0]
        scores = self.controller(
            vectors.unsqueeze(0), features.unsqueeze(0), counts, lengths
        )
        return scores[0], vectors


def manifest():
    entry_export.validate()
    paths = [
        Path("compact/layout_policy.py"),
        Path("compact/portable.py"),
        Path("compact/entry_checks.py"),
        Path("compact/entry_device.py"),
        Path("compact/entry_export.py"),
        entry_export.DEST / "freeze.json",
        DEST / "descent-entry-int8.zip",
        *(DEST / "portable" / item for item in entry_export.FILES),
    ]
    return {str(p): digest(p) for p in paths}


def validate():
    if manifest() != json.loads((DEST / "freeze.json").read_text()):
        raise ValueError("Changed layout experiment")


@torch.no_grad()
def export():
    entry_export.validate()
    old = Policy(ROOT / "mirror")
    new = Policy(ROOT / "key-combined", encoder=old.encoder)
    if old.config["architecture"] != new.config["architecture"]:
        raise ValueError("Different network structures")
    members = old.config["architecture"]["members"]
    if not members[-2].get("keypad") or not members[-1].get("forms"):
        raise ValueError("Expected the keypad head before the form head")
    screen = Screen(old, new).eval()
    args = portable.inputs(
        old.encoder.tokenizer, observe(next(key_layouts.examples("dev")))
    )
    path = DEST / "portable"
    path.mkdir(mode=0o700, parents=True)
    floating = path / "model.onnx"
    quant = path / "model.int8.onnx"
    torch.onnx.export(
        screen,
        tuple(args.values()),
        str(floating),
        input_names=list(args),
        output_names=["scores", "vectors"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={
            "ids": {0: "elements", 1: "pieces"},
            "mask": {0: "elements", 1: "pieces"},
            "features": {0: "elements"},
            "scores": {0: "elements"},
            "vectors": {0: "elements"},
        },
    )
    scores, vectors = screen(*args.values())
    actual = portable.session(floating).run(
        None, {k: v.numpy() for k, v in args.items()}
    )
    for want, got in zip((scores, vectors), actual, strict=True):
        torch.testing.assert_close(
            want, torch.from_numpy(got), atol=0.0001, rtol=0.0003
        )
    quantize_dynamic(
        floating,
        quant,
        per_channel=True,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gather"],
    )
    tokenizer = path / "tokenizer.json"
    shutil.copyfile(entry_export.DEST / "portable/tokenizer.json", tokenizer)
    info = {
        "controller": [old.sha, new.sha],
        "architecture": "compact.entry.Entry",
        "parameters": sum(p.numel() for p in screen.parameters()),
        "features": args["features"].shape[1],
        "tokenizer_sha256": digest(tokenizer),
        "graphs": {
            quant.name: {"sha256": digest(quant), "bytes": quant.stat().st_size}
        },
    }
    (path / "graphs.json").write_text(json.dumps(info, indent=2))
    bundle = entry_export.archive(DEST)
    with (DEST / "freeze.json").open("x") as f:
        json.dump(manifest(), f, indent=2)
    print(info["parameters"], bundle.stat().st_size, digest(bundle))


def score():
    from compact import data
    from compact.entry import single_keys
    from compact.entry_checks import items, regression
    from compact.forms import breakdown

    validate()
    policies = {
        name: Entry(ROOT / name / "portable")
        for name in ("entry", "entry-adapted", DEST.name)
    }
    groups = {
        "layouts": list(key_layouts.examples("test")),
        "calculator-dev": data.keypads()[1]["calculator"],
        "intent": [
            {**sample, "id": f"{i}-{j}-{mode}", "target": target}
            for i, j, mode, sample, target in items()
        ],
    }
    for group, cases in groups.items():
        report = []
        for r in cases:
            sample = {key: r[key] for key in ("app", "goal", "history", "rows")}
            ref = (
                "entry-adapted"
                if observe(single_keys(sample)).features[0, ALIGNED]
                else "entry"
            )
            want = policies[ref](sample)
            got = policies[DEST.name](sample)
            report.append(
                {
                    "id": r["id"],
                    "target": r["target"],
                    "prediction": got,
                    "reference": ref,
                    "expected": want,
                }
            )
        with (DEST / f"{group}.json").open("x") as f:
            json.dump(report, f)
        print(
            group,
            breakdown(report),
            "changed from selected head",
            sum(r["prediction"] != r["expected"] for r in report),
            flush=True,
        )

    regression(DEST)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("export", "verify", "score"))
    torch.set_num_threads(2)
    {"export": export, "verify": validate, "score": score}[p.parse_args().mode]()
