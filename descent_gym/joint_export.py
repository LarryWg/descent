"""Join the older general action model to Gym's two heads for a local comparison."""

import argparse
import json
import shutil
from pathlib import Path

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

from compact import entry_checks, layout_policy, portable, text
from compact.infer import Policy
from compact.train import ROOT

from . import intent, readout, recovery
from .controller import Actor
from .features import FEATURES
from .joint import Joint, observe, single_keys
from .runtime import digest


class Network(nn.Module):
    def __init__(self, general, head, skills, *, last_layer=False):
        super().__init__()
        self.general = general
        self.head = head
        self.skills = skills
        self.last_layer = last_layer

    def forward(self, ids, mask, features, counts, goal, choices):
        scores, vectors = self.general(ids, mask, features, counts)
        # Do not let the screen affect even the dynamic quantization of the request.
        valid = torch.ones_like(goal)
        encoded = self.general.bert(
            goal, attention_mask=valid, output_hidden_states=self.last_layer
        )
        hidden = (
            encoded.hidden_states[-2] if self.last_layer else encoded.last_hidden_state
        )
        hold = self.head(hidden, valid).sigmoid()
        return scores, vectors, hold, self.skills(choices).squeeze(-1)


def share_weights(path):
    # PyTorch emits aliases for the second use of the encoder. ORT otherwise
    # retains those matrices in float alongside the quantized copies.
    graph = onnx.load(path)
    initializers = {w.name for w in graph.graph.initializer}
    outputs = {o.name for o in graph.graph.output}
    aliases = {}
    kept = []
    for node in graph.graph.node:
        for i, name in enumerate(node.input):
            node.input[i] = aliases.get(name, name)
        if (
            node.op_type == "Identity"
            and node.input[0] in initializers
            and node.output[0] not in outputs
        ):
            aliases[node.output[0]] = node.input[0]
        else:
            kept.append(node)
    del graph.graph.node[:]
    graph.graph.node.extend(kept)
    onnx.checker.check_model(graph)
    onnx.save(graph, path)


@torch.no_grad()
def export(
    control, language, dest, *, dialogue=False, last_layer=False, operating_point=None
):
    torch.set_num_threads(2)
    if text.WEIGHTS != intent.WEIGHTS or text.REVISION != intent.REVISION:
        raise ValueError("Backbones differ")
    old = Policy(ROOT / "mirror")
    new = Policy(ROOT / "key-combined", encoder=old.encoder)
    if old.config["architecture"] != new.config["architecture"]:
        raise ValueError("Unexpected general action heads")
    screen = layout_policy.Screen(old, new)
    if last_layer:
        from . import last_layer as last

        veto, threshold = last.load(language)
    elif dialogue:
        from . import adapt

        veto, threshold = adapt.load(language)
    else:
        veto, threshold = readout.load(language)
    weights = screen.bert.state_dict()
    if any(
        not torch.equal(weights[k], v) for k, v in veto.encoder.state_dict().items()
    ):
        raise ValueError("Encoder weights differ")
    if operating_point is not None:
        if not 0 < operating_point < 1:
            raise ValueError("Invalid decision threshold")
        threshold = operating_point
    actor_file = control / recovery.selected(control)["winner"]
    net = Network(
        screen, veto.head, Actor.load(actor_file).scores, last_layer=last_layer
    ).eval()
    parameters = sum(p.numel() for p in net.parameters())
    if parameters > 30_000_000:
        raise ValueError("Too large")
    tokenizer = old.encoder.tokenizer
    _, _, _, example, _ = next(entry_checks.items())
    args = portable.inputs(tokenizer, observe(single_keys(example)))
    args["goal"] = tokenizer(example["goal"], return_tensors="pt").input_ids
    args["choices"] = torch.zeros(4, FEATURES)
    dest.mkdir(mode=0o700, parents=True)
    floating, quant = dest / "model.onnx", dest / "model.int8.onnx"
    torch.onnx.export(
        net,
        tuple(args.values()),
        str(floating),
        input_names=list(args),
        output_names=["scores", "vectors", "hold", "skill"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={
            "ids": {0: "elements", 1: "pieces"},
            "mask": {0: "elements", 1: "pieces"},
            "features": {0: "elements"},
            "scores": {0: "elements"},
            "vectors": {0: "elements"},
            "goal": {1: "words"},
            "choices": {0: "candidates"},
            "skill": {0: "candidates"},
        },
    )
    share_weights(floating)
    observed = portable.session(floating).run(
        None, {k: v.numpy() for k, v in args.items()}
    )
    for expected, actual in zip(net(*args.values()), observed, strict=True):
        torch.testing.assert_close(
            expected, torch.from_numpy(actual), atol=2e-4, rtol=3e-4
        )
    quantize_dynamic(
        floating,
        quant,
        per_channel=True,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gather"],
    )
    if quant.stat().st_size > 32_000_000:
        raise ValueError("Encoder duplicated during quantization")
    shutil.copyfile(ROOT / "layouts/portable/tokenizer.json", dest / "tokenizer.json")
    spec = {
        "private": True,
        "parameters": parameters,
        "threshold": threshold,
        "general": [old.sha, new.sha],
        "skills": digest(actor_file),
        "language": digest(language / "selection.json"),
        "files": {p.name: digest(p) for p in sorted(dest.iterdir())},
    }
    (dest / "joint.json").write_text(json.dumps(spec, indent=2))
    model = Joint(dest)
    print(parameters, quant.stat().st_size, model.predict(example))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("control", "language", "dest"):
        p.add_argument(name, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dialogue", action="store_true")
    mode.add_argument("--last-layer", action="store_true")
    p.add_argument("--threshold", type=float)
    config = p.parse_args()
    export(
        config.control,
        config.language,
        config.dest,
        dialogue=config.dialogue,
        last_layer=config.last_layer,
        operating_point=config.threshold,
    )
