"""Pack only the synthetic specialist, local inference code and offline exercises."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .runtime import digest

HERE = Path(__file__).parent
MODULES = (
    "__init__",
    "activity",
    "bridge",
    "clock_transfer",
    "efficiency",
    "features",
    "paired",
    "replay",
    "requests",
    "runtime",
    "tasks",
    "world",
)
FILES = ("LICENSE-MiniLM.txt", "model.int8.onnx", "actions.int8.onnx", "tokenizer.json")


def package(model, activity, output):
    spec = json.loads((model / "manifest.json").read_text())
    # Joint models and other checkpoints are outside this release.
    if (
        spec["backbone"] != "sentence-transformers/all-MiniLM-L6-v2"
        or spec["revision"] != "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
        or spec["parameters"] != 22_766_498
        or spec["control"] != "student-79.npz"
        or spec["language"] not in ("order-tune-411", "balance")
    ):
        raise ValueError("Not a release candidate")
    hashes = {name: digest(model / name) for name in FILES}
    if any(spec["files"][name] != value for name, value in hashes.items()):
        raise ValueError("Incomplete model")
    spec["files"] = hashes
    branch = json.loads((activity / "activity.json").read_text())
    if (
        branch["parameters"] != 961
        or digest(activity / "activity.int8.onnx") != branch["graph"]
    ):
        raise ValueError("Unexpected activity model")
    files = {
        **{f"descent_gym/{m}.py": HERE / f"{m}.py" for m in MODULES},
        **{name: model / name for name in FILES},
        "activity.int8.onnx": activity / "activity.int8.onnx",
        "activity.json": activity / "activity.json",
        "README.md": HERE / "MODEL_CARD.md",
        "NOTICE.txt": HERE / "NOTICE.txt",
        "requirements.txt": HERE.parent / "compact/requirements-ort.txt",
    }
    with ZipFile(output, "x") as archive:
        for name in sorted([*files, "manifest.json"]):
            content = (
                (json.dumps(spec, indent=2) + "\n").encode()
                if name == "manifest.json"
                else files[name].read_bytes()
            )
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(
                entry, content, compress_type=ZIP_DEFLATED, compresslevel=6
            )
    print(output.name, output.stat().st_size, digest(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("activity", type=Path)
    p.add_argument("output", type=Path)
    options = p.parse_args()
    package(options.model, options.activity, options.output)
