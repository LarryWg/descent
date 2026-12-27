"""Expose the encoder vectors as a second output and freeze the entry experiment."""

import argparse
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import onnx
import torch
from safetensors.torch import load_file

from compact import forms, key_layouts, model, text
from compact.entry import Entry
from compact.evaluate import verify
from compact.text import digest
from compact.train import ROOT, Corpus, evaluate

SOURCE = (
    "android_data.py",
    "navigation_data.py",
    "policy.py",
    "compact/__init__.py",
    "compact/state.py",
    "compact/runtime.py",
    "compact/entry.py",
    "compact/requirements-ort.txt",
)
FILES = ("tokenizer.json", "model.int8.onnx", "graphs.json")
HEADS = ("digits", "layouts-plain", "layouts-varied")
DEST = ROOT / "entry-adapted"


def export(source, folder):
    verify(source)
    graph = onnx.load(source / "portable/model.int8.onnx")
    (node,) = [n for n in graph.graph.node if n.name == "/Div" and n.op_type == "Div"]
    (norm,) = [n for n in graph.graph.node if n.name == "/ReduceL2"]
    if node.input[0] != norm.input[0]:
        raise ValueError("Unexpected encoder projection")
    graph.graph.output.append(
        onnx.helper.make_tensor_value_info(
            node.output[0], onnx.TensorProto.FLOAT, ["elements", 384]
        )
    )
    onnx.checker.check_model(graph)
    dest = folder / "portable"
    dest.mkdir(mode=0o700, parents=True)
    path = dest / "model.int8.onnx"
    onnx.save(graph, path)
    shutil.copyfile(source / "portable/tokenizer.json", dest / "tokenizer.json")
    meta = json.loads((source / "portable/graphs.json").read_text())
    meta["parent"] = meta["graphs"][path.name]["sha256"]
    meta["architecture"] = "compact.entry.Entry"
    meta["graphs"] = {path.name: {"sha256": digest(path), "bytes": path.stat().st_size}}
    (dest / "graphs.json").write_text(json.dumps(meta, indent=2))


def pick():
    manifest = json.loads(key_layouts.PLAN.read_text())
    if manifest != key_layouts.plan():
        raise ValueError("Training or reserved examples changed")
    results = {}
    for name in HEADS[1:]:
        cfg = json.loads((ROOT / name / "config.json").read_text())
        best = json.loads((ROOT / name / "best.json").read_text())
        if (
            cfg["plan"] != digest(key_layouts.PLAN)
            or cfg["parent"] != digest(ROOT / "digits/best.safetensors")
            or cfg["train"]["layouts"] != manifest[name.split("-")[1]]
            or digest(ROOT / name / "best.safetensors") != best["sha256"]
            or key_layouts.objective(best["results"]) != best["objective"]
        ):
            raise ValueError("Changed experimental head")
        results[name] = best
    winner = max(results, key=lambda k: results[k]["objective"])
    return "digits" if results[winner]["epoch"] == 0 else winner


def archive(folder):
    Entry(folder / "portable")
    path = folder / "descent-entry-int8.zip"
    with ZipFile(path, "x") as output:
        for name in SOURCE:
            output.write(name, name)
        for name in FILES:
            output.write(folder / "portable" / name, name)
        output.write(text.MODEL / "LICENSE.txt", "LICENSE.txt")
        output.writestr(
            "README.md",
            "# Descent entry experiment\n\n"
            "Local Android proposals for restricted menus. This model does not grant "
            "authority, dispatch actions or verify completion. The caller must check the "
            "current screen, intent, approval and resulting state.\n\n"
            "Use Python 3.11 and compact/requirements-ort.txt. Run "
            "`python -m compact.entry .` in this directory. Send one JSON object per line.\n\n"
            '`{"goal":"Open Trails","app":"Guide","history":[],"rows":[[8,"Trails","Button","tap"]]}`\n\n'
            "The prediction is a tap row ID, an index for an explicit actions list or "
            "null for Stop. Scores are uncalibrated. On implicit app menus the score "
            "distributes the original non-stop mass over a softmax of cosine similarities. "
            "On aligned keypads with single keys, extra multi-digit shortcuts may be omitted. "
            "Use compact.entry for the full policy.\n\n"
            f"The encoder is https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/{text.REVISION} "
            "under the Apache License 2.0 in LICENSE.txt.\n",
        )
    return path


def selection():
    verify(ROOT / "mirror")
    verify(ROOT / "key-combined")
    winner = pick()
    parents = json.loads((ROOT / "key-combined/config.json").read_text())["parents"]
    old = json.loads((ROOT / "mirror/config.json").read_text())["parents"]
    expected = {k: v for k, v in old.items() if k != "digits"}
    if {k: v for k, v in parents.items() if k != winner} != expected or parents[winner][
        "sha256"
    ] != digest(ROOT / winner / "best.safetensors"):
        raise ValueError("Unmatched controllers")
    files = [Path(n) for n in SOURCE] + [
        Path("compact/entry_export.py"),
        key_layouts.PLAN,
    ]
    for n in ("entry", "entry-adapted"):
        folder = ROOT / n
        files += [folder / "portable" / f for f in FILES]
        source = ROOT / ("mirror" if n == "entry" else "key-combined")
        meta = json.loads((folder / "portable/graphs.json").read_text())
        if meta["parent"] != digest(source / "portable/model.int8.onnx"):
            raise ValueError("Unexpected source model")
    files.append(DEST / "descent-entry-int8.zip")
    return {"winner": winner, "files": {str(p): digest(p) for p in files}}


def freeze():
    export(ROOT / "key-combined", DEST)
    archive(DEST)
    record = selection()
    with (DEST / "freeze.json").open("x") as f:
        json.dump(record, f, indent=2)
    print(record["winner"], record["files"][str(DEST / "descent-entry-int8.zip")])


def validate():
    if selection() != json.loads((DEST / "freeze.json").read_text()):
        raise ValueError("Changed keypad experiment")


def score():
    validate()
    rows = list(key_layouts.examples("test"))
    if key_layouts.summary(rows) != json.loads(key_layouts.PLAN.read_text())["test"]:
        raise ValueError("Changed test entries")
    out = DEST / "reserved"
    out.mkdir(mode=0o700)
    corpus = Corpus({"layouts": rows}, "cpu")
    for name in HEADS:
        config = json.loads((ROOT / name / "config.json").read_text())
        net = model.build(config["architecture"])
        net.load_state_dict(load_file(ROOT / name / "best.safetensors"))
        preds = evaluate(net, corpus)["layouts"]["predictions"]
        (out / (name + ".json")).write_text(json.dumps(preds))
        print(name, forms.breakdown(preds), flush=True)
    for name in ("entry", "entry-adapted"):
        policy = Entry(ROOT / name / "portable")
        preds = []
        for r in rows:
            public = {k: r[k] for k in ("app", "goal", "history", "rows")}
            preds.append(
                {"id": r["id"], "target": r["target"], **policy.predict(public)}
            )
        (out / (name + ".json")).write_text(json.dumps(preds))
        print(name, forms.breakdown(preds), flush=True)


if __name__ == "__main__":
    actions = {
        "base": lambda: export(ROOT / "mirror", ROOT / "entry"),
        "pick": lambda: print(pick()),
        "freeze": freeze,
        "verify": validate,
        "score": score,
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=actions)
    torch.set_num_threads(2)
    actions[parser.parse_args().action]()
