"""Choose the language intervention on development data and freeze the experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import intent, study
from .runtime import digest


def experiments():
    return ["base-frozen", "base-tokens", "base-tune"] + [
        f"order-{method}-{seed}"
        for method in ("tokens", "tune")
        for seed in (2563, 977, 411)
    ]


def select(root):
    control = study.selected(root / "control")
    names = experiments()
    scores = {}
    for name in names:
        path = root / "language" / name
        conf = json.loads((path / "plan.json").read_text())
        report = json.loads((path / "selection.json").read_text())
        family, mode, *extra = name.split("-")
        if (
            conf["mode"] != mode
            or conf["extra"] != (7200 if family == "order" else 0)
            or conf["seed"] != (int(extra[0]) if extra else 2563)
            or any(
                conf[k] != v
                for k, v in intent.plan(conf["extra"], conf["seed"]).items()
            )
            or digest(path / "best.safetensors") != report["weights"]
            or digest(path / "plan.json") != report["plan"]
            or report["best"] != min(report["epochs"], key=intent.priority)
        ):
            raise ValueError("Invalid experiment " + name)
        scores[name] = {**report["best"], "weights": report["weights"]}
    language = min(
        names, key=lambda k: (*intent.priority(scores[k]), scores[k]["epoch"], k)
    )
    return {
        "control": control["winner"],
        "study": digest(root / "control/selection.json"),
        "language": language,
        "scores": scores,
        "protocol": digest(Path(__file__).with_name("PROTOCOL.md")),
    }


def frozen(root):
    result = json.loads((root / "choice.json").read_text())
    if select(root) != result:
        raise ValueError("Selection changed")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = select(args.root)
    with (args.root / "choice.json").open("x") as f:
        json.dump(result, f, indent=2)
    print(result["control"], result["language"], result["scores"][result["language"]])
