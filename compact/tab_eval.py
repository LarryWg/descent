"""Test fresh synthetic tab screens separately from the earlier Pip regression."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch

from compact import forms, live, tabs
from compact.evaluate import portable_package, verify
from compact.rows import compact_rows
from compact.runtime import Runtime
from compact.text import digest
from compact.train import ROOT

LOCK = ROOT / "tab-splits.json"
CHOICE = ROOT / "tab-selection.json"
PLAN = (
    "Same seed and 10 epochs each. Compare raw mirror, mirror with nested captions "
    "collapsed, and flat versus mixed tab specialists. Select by dev cost (4 for a "
    "wrong action and 1 for a missed action), prefer mixed on a tie. The Pip replay "
    "is a regression check only."
)


def manifest():
    info = {}
    goals = set()
    for split in ("train", "dev", "test"):
        rows = list(tabs.examples(split))
        current = {r["goal"] for r in rows}
        if not goals.isdisjoint(current):
            raise ValueError("Repeated request between splits")
        goals.update(current)
        info[split] = {
            "count": len(rows),
            "sha256": sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        }
    for name in ("tabs.py", "rows.py", "train.py"):
        info[name] = digest(Path("compact", name))
    info["selection"] = PLAN
    return info


def freeze():
    if manifest() != json.loads(LOCK.read_text()):
        raise ValueError("Tab experiment changed")
    verify(ROOT / "mirror")
    scores, packages = {}, {}
    for name in ("tabs-mixed", "tabs-flat"):
        folder = ROOT / name
        best = json.loads((folder / "best.json").read_text())
        if digest(folder / "best.safetensors") != best["sha256"]:
            raise ValueError("Unexpected tab controller")
        packages[name] = portable_package(folder, best["sha256"])
        scores[name] = best["objective"]
    selection = {
        "winner": max(scores, key=scores.get),
        "dev": scores,
        "packages": packages,
        "split": digest(LOCK),
        "evaluation": digest(Path(__file__)),
    }
    with CHOICE.open("x") as f:
        json.dump(selection, f, indent=2)
    print(selection["winner"], scores)


def selected():
    record = json.loads(CHOICE.read_text())
    if (
        digest(LOCK) != record["split"]
        or manifest() != json.loads(LOCK.read_text())
        or digest(Path(__file__)) != record["evaluation"]
    ):
        raise ValueError("Tab experiment changed")
    verify(ROOT / "mirror")
    for name, files in record["packages"].items():
        for path, expected in files.items():
            file = Path(path) if path.startswith("compact/") else ROOT / name / path
            if digest(file) != expected:
                raise ValueError("Changed graph or runtime")
    return record["winner"]


def score():
    selected()
    rows = list(tabs.examples("test"))
    folder = ROOT / "tab-comparison"
    folder.mkdir(mode=0o700)
    for name in ("mirror", "mirror-rows", "tabs-flat", "tabs-mixed"):
        source = "mirror" if name == "mirror-rows" else name
        policy = Runtime(ROOT / source / "portable")
        predictions = []
        for r in rows:
            obs = compact_rows(r) if name == "mirror-rows" else r
            predictions.append(
                {"id": r["id"], "target": r["target"], **policy.predict(obs)}
            )
        summary = {"sha256": policy.sha, "predictions": predictions}
        for label, group in (
            ("all", predictions),
            ("nested", [r for r in predictions if int(r["id"].split("-")[2]) % 2 == 0]),
            ("flat", [r for r in predictions if int(r["id"].split("-")[2]) % 2]),
        ):
            stats = forms.breakdown(group)
            stats["correct"] = sum(t["target"] == t["prediction"] for t in group)
            summary[label] = stats
            print(name, label, stats, flush=True)
        (folder / f"{name}.json").write_text(json.dumps(summary))


def pip_rows(collapse):
    import device_eval
    from compact.android import on_device

    device_eval.check_device()
    if collapse:
        verify(ROOT / "mirror")
    args = SimpleNamespace(
        model="mirror" if collapse else selected(),
        output="pip-rows" if collapse else "pip",
        suites=["pip"],
        split="test",
        android=True,
        int8=True,
    )
    root = ROOT / args.model
    policy = Runtime(root / "portable")
    out = root / args.output
    out.mkdir(mode=0o700)
    (out / "settings.json").write_text(
        json.dumps(
            {
                **vars(args),
                "sha256": policy.sha,
                "extra": digest(Path("compact/rows.py")),
            }
        )
    )
    with on_device(policy, live.SERIAL, out) as android:
        if collapse:
            live.evaluate(args, lambda obs: android(compact_rows(obs)), out)
        else:
            live.evaluate(args, android, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("lock", "freeze", "score", "pip-rows", "pip"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mode == "lock":
        ROOT.mkdir(exist_ok=True, parents=True)
        with LOCK.open("x") as f:
            json.dump(manifest(), f, indent=2)
    elif args.mode == "freeze":
        freeze()
    elif args.mode == "score":
        score()
    else:
        pip_rows(args.mode == "pip-rows")
