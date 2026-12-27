"""Average compact heads without evaluating the shared text encoder twice."""

import argparse
import json

import torch
from safetensors.torch import load_file, save_file

from compact import data, forms, model, text
from compact.train import ROOT, Corpus, evaluate, objective, rates


def combine(name, parents, keypad=None, form=None, pause=None):
    parents = [*parents, *[p for p in (keypad, form) if p]]
    if len(set(parents)) < 2 or len(set(parents)) != len(parents):
        raise ValueError("Choose distinct heads")
    torch.set_num_threads(2)
    configs = []
    sources = {}
    for parent in parents:
        folder = ROOT / parent
        cfg = json.loads((folder / "config.json").read_text())
        metadata = json.loads((folder / "best.json").read_text())
        if (
            cfg.get("finetuned")
            or cfg["encoder"] != text.REVISION
            or "members" in cfg["architecture"]
        ):
            raise ValueError("Heads must share the original MiniLM checkpoint")
        if text.digest(folder / "best.safetensors") != metadata["sha256"]:
            raise ValueError("Changed checkpoint")
        configs.append(cfg["architecture"])
        sources[parent] = {"sha256": metadata["sha256"], "epoch": metadata["epoch"]}
    if keypad and not configs[parents.index(keypad)].get("keypad"):
        raise ValueError("Expected a keypad specialist")
    if form and not configs[-1].get("forms"):
        raise ValueError("Expected a forms specialist")
    architecture = {
        "members": configs,
        "keypad": bool(keypad),
        "forms": bool(form),
        "pause": bool(pause),
    }
    net = model.Combined(**architecture)
    if pause:
        folder = ROOT / pause
        cfg = json.loads((folder / "config.json").read_text())
        meta = json.loads((folder / "best.json").read_text())
        if (
            cfg.get("finetuned")
            or cfg["encoder"] != text.REVISION
            or not cfg["architecture"].get("pause")
            or text.digest(folder / "best.safetensors") != meta["sha256"]
        ):
            raise ValueError("Expected an unchanged pause classifier")
        weights = load_file(str(folder / "best.safetensors"))
        net.pause.load_state_dict(
            {
                k.removeprefix("pause."): v
                for k, v in weights.items()
                if k.startswith("pause.")
            }
        )
        sources[pause] = {
            "sha256": meta["sha256"],
            "epoch": meta["epoch"],
            "component": "pause",
        }
    for head, parent in zip(net.heads, parents, strict=True):
        head.load_state_dict(load_file(str(ROOT / parent / "best.safetensors")))
    dest = ROOT / name
    dest.mkdir(mode=0o700)
    record = {
        "architecture": architecture,
        "parents": sources,
        "encoder": text.REVISION,
    }
    (dest / "config.json").write_text(json.dumps(record, indent=2))
    weights = dest / "best.safetensors"
    save_file(net.state_dict(), weights)
    results = evaluate(net, Corpus(data.evaluation(), "cpu"))
    if form:
        results.update(evaluate(net, Corpus({"forms": forms.development()}, "cpu")))
        print(forms.breakdown(results["forms"]["predictions"]))
    stats = {
        "epoch": None,
        "accuracy": rates(results),
        "objective": objective(results),
        "sha256": text.digest(weights),
        "head_parameters": sum(p.numel() for p in net.parameters()),
    }
    print(stats)
    (dest / "best.json").write_text(json.dumps({**stats, "results": results}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("parents", nargs="+")
    parser.add_argument("--keypad")
    parser.add_argument("--forms")
    parser.add_argument("--pause")
    args = parser.parse_args()
    combine(args.name, args.parents, args.keypad, args.forms, args.pause)
