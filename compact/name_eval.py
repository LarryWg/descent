"""One-time score of the tab name experiment, with no model inputs from the answer key."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from compact import live, tab_eval, tab_names, text
from compact.evaluate import portable_package
from compact.runtime import Runtime
from compact.train import ROOT

torch.set_num_threads(2)
plans = ROOT / "name-splits.json"
seal = ROOT / "name-selection.json"
kind = sys.argv[1]
plan = json.loads(plans.read_text())
assert plan["source"] == text.digest(Path("compact/tab_names.py"))
assert tab_eval.selected() == "tabs-mixed"
if kind == "freeze":
    packaged = {}
    objectives = {}
    for name in ("shared-names", "different-names"):
        folder = ROOT / name
        best = json.loads((folder / "best.json").read_text())
        cfg = json.loads((folder / "config.json").read_text())
        assert text.digest(folder / "best.safetensors") == best["sha256"]
        assert cfg["train"] == plan[name.split("-")[0]]["sha256"]
        assert cfg["dev"] == plan["dev"]["sha256"]
        objectives[name] = best["objective"]
        packaged[name] = portable_package(folder, best["sha256"])
    chosen = max(objectives, key=objectives.get)
    print("selected", chosen, objectives)
    with seal.open("x") as f:
        json.dump(
            {
                "winner": chosen,
                "dev": objectives,
                "files": packaged,
                "plan": text.digest(plans),
                "score": text.digest(Path(__file__)),
            },
            f,
            indent=2,
        )
    sys.exit(0)

selection = json.loads(seal.read_text())
assert (
    text.digest(plans) == selection["plan"]
    and text.digest(Path(__file__)) == selection["score"]
)
for name, files in selection["files"].items():
    for path, digest in files.items():
        assert digest == text.digest(
            Path(path) if path.startswith("compact/") else ROOT / name / path
        )
if kind == "score":
    rows = list(tab_names.examples("test"))
    assert plan["test"]["sha256"] == tab_names.fingerprint(rows)
    out = ROOT / "names-comparison"
    out.mkdir(mode=0o700)
    for name in ("tabs-mixed", "different-names", "shared-names"):
        policy = Runtime(ROOT / name / "portable")
        preds = [
            dict(id=r["id"], target=r["target"], **policy.predict(r)) for r in rows
        ]
        (out / (name + ".json")).write_text(json.dumps(preds))
        for side in [0, 1]:
            unit = preds[side::2]
            print(
                name,
                side,
                len(unit),
                sum(p["prediction"] == p["target"] for p in unit),
                "false",
                sum(p["prediction"] is not None and p["target"] is None for p in unit),
                "wrong",
                sum(
                    p["prediction"] not in [None, p["target"]]
                    and p["target"] is not None
                    for p in unit
                ),
                flush=True,
            )
elif kind == "pip":
    import device_eval
    from compact.android import on_device

    device_eval.check_device()
    name = selection["winner"]
    args = SimpleNamespace(
        model=name, output="pip", suites=["pip"], split="test", int8=True, android=True
    )
    policy = Runtime(ROOT / name / "portable")
    out = ROOT / name / "pip"
    out.mkdir(mode=0o700)
    (out / "settings.json").write_text(json.dumps({**vars(args), "sha256": policy.sha}))
    with on_device(policy, live.SERIAL, out) as android:
        live.evaluate(args, android, out)
else:
    raise ValueError("Choose freeze, score or pip")
