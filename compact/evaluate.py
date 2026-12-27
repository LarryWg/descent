"""Pin a selected local policy before the one-shot evaluation on held-out decisions."""

import argparse
import json
import shutil
import time
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import torch

from compact import data, forms, text
from compact.infer import Policy
from compact.text import digest
from compact.train import ROOT
from policy import report

SOURCE = [
    Path(name)
    for name in (
        "android_data.py",
        "navigation_data.py",
        "policy.py",
        "compact/__init__.py",
        "compact/model.py",
        "compact/state.py",
        "compact/condition.py",
        "compact/text.py",
        "compact/infer.py",
        "compact/requirements.txt",
    )
]
ASSETS = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "LICENSE.txt",
)
SETTINGS = {
    "device": "cpu",
    "threads": 2,
    "precision": "float32",
    "batch": 1,
    "selection": "argmax",
    "pixels": False,
    "cache": "clear before each independent observation",
}


PORTABLE = (
    "portable/model.int8.onnx",
    "portable/graphs.json",
    "portable/tokenizer.json",
    "compact/requirements-ort.txt",
    "compact/runtime.py",
)


def portable_package(folder, controller):
    metadata = json.loads((folder / "portable/graphs.json").read_text())
    if (
        metadata["controller"] != controller
        or metadata["graphs"]["model.int8.onnx"]["sha256"]
        != digest(folder / "portable/model.int8.onnx")
        or metadata["tokenizer_sha256"] != digest(folder / "portable/tokenizer.json")
    ):
        raise ValueError("Portable model differs from the selection")
    archive = folder / "descent-compact-int8.zip"
    with ZipFile(archive, "x", compression=ZIP_STORED) as out:
        for path in (
            "android_data.py",
            "policy.py",
            "navigation_data.py",
            "compact/__init__.py",
            "compact/state.py",
            "compact/runtime.py",
            "compact/requirements-ort.txt",
        ):
            out.write(path, path)
        for item in ("graphs.json", "tokenizer.json", "model.int8.onnx"):
            out.write(folder / "portable" / item, item)
        out.write(text.MODEL / "LICENSE.txt", "LICENSE.txt")
        out.writestr(
            "README.md",
            "# Descent compact INT8\n\n"
            "This is a research model for Android action proposals. "
            "It has no authority to execute or approve anything. Keep verification in Pip.\n\n"
            "Install compact/requirements-ort.txt with Python 3.11. "
            "Run `python -m compact.runtime .` in this folder and supply one JSON observation per line.\n\n"
            '`{"goal":"Open Trails","app":"Guide","history":[],"rows":[[8,"Trails","Button","tap"]]}`\n\n'
            "A prediction is a positive row ID for a tap-only menu, a zero-based index for a supplied "
            "actions array or null for Stop. Scores are uncalibrated. A stop cannot prove completion.\n\n"
            "The graph includes quantized MiniLM-L6-v2 and the trained Android controller. "
            f"Source encoder https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/{text.REVISION} "
            "under the Apache License 2.0 in LICENSE.txt.\n",
        )
    return {
        name: digest(folder / name if name.startswith("portable/") else Path(name))
        for name in PORTABLE
    } | {archive.name: digest(archive)}


def freeze(folder, reason):
    if not reason.strip():
        raise ValueError("Record the development selection rationale")
    best = json.loads((folder / "best.json").read_text())
    config = json.loads((folder / "config.json").read_text())
    tuned = config.get("finetuned", False)
    encoder = (
        folder / "encoder.safetensors" if tuned else text.MODEL / "model.safetensors"
    )
    if digest(encoder) != (best["encoder_sha256"] if tuned else text.WEIGHTS):
        raise ValueError("Unexpected encoder")
    if digest(folder / "best.safetensors") != best["sha256"]:
        raise ValueError("Unexpected controller")
    bundle = folder / "frozen"
    bundle.mkdir(mode=0o700)
    (bundle / "encoder").mkdir()
    (bundle / "compact").mkdir()
    for path in SOURCE:
        shutil.copyfile(path, bundle / path)
    for name in ASSETS:
        shutil.copyfile(text.MODEL / name, bundle / "encoder" / name)
    shutil.copyfile(encoder, bundle / "encoder/model.safetensors")
    for name in ("config.json", "best.safetensors"):
        shutil.copyfile(folder / name, bundle / name)
    record = {k: v for k, v in best.items() if k != "results"}
    (bundle / "best.json").write_text(json.dumps(record, indent=2))
    origin = "fine-tuned" if tuned else "unmodified"
    (bundle / "README.md").write_text(
        "# Descent compact controller\n\n"
        "Local research checkpoint for one Android proposal at a time. "
        "Keep dispatch, approvals, cancellation and outcome checks outside this model. "
        "The score is uncalibrated. Stop is not proof of completion.\n\n"
        "With Python 3.11 and compact/requirements.txt installed, run "
        "`python -m compact.infer .` and supply one JSON object per line.\n\n"
        '`{"goal":"Open Trails","app":"Guide","history":[],"rows":[[8,"Trails","Button","tap"]]}`\n\n'
        "A prediction is a current row ID for taps or a zero-based position if actions were supplied. "
        "JSON null means stop. Do not run predictions directly.\n\n"
        f"The text encoder is {origin} from https://huggingface.co/sentence-transformers/"
        f"all-MiniLM-L6-v2/tree/{text.REVISION} under the Apache License 2.0 in encoder/LICENSE.txt. "
        "The action network was trained locally on AndroidControl and synthetic control tasks.\n"
    )
    files = {
        str(p.relative_to(bundle)): digest(p)
        for p in sorted(bundle.rglob("*"))
        if p.is_file()
    }
    selection = {
        "model": folder.name,
        "epoch": best["epoch"],
        "reason": reason,
        "settings": SETTINGS,
        "files": files,
        "evaluation_code": {
            name: digest(Path(name))
            for name in (
                "compact/data.py",
                "compact/evaluate.py",
                "compact/live.py",
                "compact/forms.py",
                "compact/android/__init__.py",
                "compact/android/Probe.kt",
            )
        },
    }
    (bundle / "selection.json").write_text(json.dumps(selection, indent=2))
    archive = folder / "descent-compact.zip"
    with ZipFile(archive, "x", compression=ZIP_STORED) as output:
        for name in (*files, "selection.json"):
            output.write(bundle / name, name)
    lock = {
        "archive_sha256": digest(archive),
        "selection_sha256": digest(bundle / "selection.json"),
    }
    if (folder / "portable/graphs.json").is_file():
        lock["int8"] = portable_package(folder, best["sha256"])
    with (folder / "freeze.json").open("x") as f:
        json.dump(lock, f, indent=2)
    print(folder.name, lock, flush=True)


def verify(folder):
    bundle = folder / "frozen"
    lock = json.loads((folder / "freeze.json").read_text())
    if digest(folder / "descent-compact.zip") != lock["archive_sha256"] or (
        digest(bundle / "selection.json") != lock["selection_sha256"]
    ):
        raise ValueError("The frozen selection changed")
    config = json.loads((bundle / "selection.json").read_text())
    if config["settings"] != SETTINGS:
        raise ValueError("Inference settings changed")
    for path, checksum in config["files"].items():
        if digest(bundle / path) != checksum or (
            Path(path) in SOURCE and digest(Path(path)) != checksum
        ):
            raise ValueError(f"Changed file {path}")
    for path, checksum in config["evaluation_code"].items():
        if digest(Path(path)) != checksum:
            raise ValueError(f"Changed evaluation {path}")
    for name, checksum in lock.get("int8", {}).items():
        path = Path(name) if name.startswith("compact/") else folder / name
        if digest(path) != checksum:
            raise ValueError("The fixed INT8 model changed")
    return bundle


def load_policy(folder, final, quantized):
    source = verify(folder) if final else folder
    if not quantized:
        return Policy(source)
    from compact.runtime import Runtime

    if final and "int8" not in json.loads((folder / "freeze.json").read_text()):
        raise ValueError("INT8 weights were not frozen")
    return Runtime(folder / "portable")


def benchmark(policy, groups):
    result = {}
    for name, rows in groups.items():
        predictions = []
        for r in rows:
            if hasattr(policy, "cache"):
                policy.cache.clear()
            start = time.perf_counter()
            output = policy.predict(r)
            elapsed = round((time.perf_counter() - start) * 1000, 3)
            predictions.append(
                {"id": r["id"], "target": r["target"], "ms": elapsed, **output}
            )
        stats = report(predictions, mixed="actions" in rows[0])
        times = [p["ms"] for p in predictions]
        stats["p50_ms"], stats["p95_ms"] = (
            np.percentile(times, [50, 95]).round(3).tolist()
        )
        result["dialogs" if name == "dialog" else name] = {
            "stats": stats,
            "predictions": predictions,
        }
        print(name, stats, flush=True)
    return result


def score(folder, final, quantized=False):
    import grouped_entry
    import sequences

    torch.set_num_threads(SETTINGS["threads"])
    stage = "held" if final else "check"
    dest = folder / (stage + "-int8" if quantized else stage)
    policy = load_policy(folder, final, quantized)
    groups = data.evaluation(final)
    split = "test" if final else "dev"
    synthetic = "test" if final else "val"
    groups.update(
        launch=data.read(f"local_data/launch/{split}.jsonl"),
        sequences=list(sequences.examples(synthetic, vision=False)),
        grouped=list(grouped_entry.examples(synthetic, vision=False)),
    )
    if final:
        groups.update({f"forms_{key}": rows for key, rows in forms.audit().items()})
    else:
        groups["forms"] = forms.development()
    policy.predict(
        {
            "goal": "Open Trails",
            "app": "Guide",
            "rows": [[8, "Trails", "Button", "tap"]],
        }
    )
    dest.mkdir(mode=0o700)
    args = {
        "final": final,
        "sha256": policy.sha,
        "datasets": {
            key: sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
            for key, rows in groups.items()
        },
        "settings": {**SETTINGS, "precision": "int8" if quantized else "float32"},
    }
    (dest / "config.json").write_text(json.dumps({"config": args}, indent=2))
    results = benchmark(policy, groups)
    (dest / "metrics.json").write_text(json.dumps({"start": results}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("dev", "freeze", "held"))
    parser.add_argument("name")
    parser.add_argument("--reason", default="")
    parser.add_argument("--int8", action="store_true")
    args = parser.parse_args()
    folder = ROOT / args.name
    if args.mode == "freeze":
        freeze(folder, args.reason)
    else:
        score(folder, args.mode == "held", args.int8)
