"""Rank controls on an activity panel. Only explicit single-step instructions qualify."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .runtime import decision, digest

ENABLE = {"start", "resume", "play", "begin"}
DISABLE = {"pause", "suspend"}
VERBS = {
    "run": "on",
    "start": "on",
    "resume": "on",
    "begin": "on",
    "pause": "off",
    "suspend": "off",
    "show": "view",
    "open": "view",
    "select": "view",
}
FEATURES = 13


def parse(goal):
    match = re.fullmatch(
        r"(?:please )?([a-z]+) (?:the )?([a-z]+)(?: please)?[.!]?",
        goal.strip().casefold(),
    )
    if not match or match[1] not in VERBS or match[2] in ENABLE | DISABLE:
        return None
    return VERBS[match[1]], match[2]


def panel(goal, rows):
    parsed = parse(goal)
    if parsed is None:
        return None
    mode, subject = parsed
    active = [r[1].casefold() for r in rows if "selected" in r[3].split()]
    if len(active) != 1 or len({r[0] for r in rows}) != len(rows):
        return None
    visible = [
        (uid, s.casefold())
        for uid, s, _, flags, *_ in rows
        if "tap" in flags.split() and "disabled" not in flags.split()
    ]
    if any(type(uid) is not int or uid <= 0 for uid, _ in visible):
        return None
    names = [s for _, s in visible]
    if active[0] != subject and names.count(subject) != 1:
        return None
    # Don't pick between identical labels or conflicting play states.
    if sum(k in ENABLE | DISABLE for k in names) > 1 or names.count(subject) > 1:
        return None
    common = (
        mode == "on",
        mode == "off",
        mode == "view",
        active[0] == subject,
        subject in names,
        any(k in ENABLE for k in names),
        any(k in DISABLE for k in names),
    )
    ids = [None]
    features = [(*common, True, False, False, False, False, False)]
    for uid, label in visible:
        ids.append(uid)
        features.append(
            (
                *common,
                False,
                label == subject,
                label == active[0],
                label in ENABLE,
                label in DISABLE,
                label == "reset",
            )
        )
    return ids, np.asarray(features, dtype=np.float32)


class Activity:
    def __init__(self, folder):
        import onnxruntime as ort

        folder = Path(folder)
        model = folder / "activity.int8.onnx"
        spec = json.loads((folder / "activity.json").read_text())
        self.sha = digest(model)
        self.parameters = spec["parameters"]
        if self.sha != spec["graph"]:
            raise ValueError("Unexpected activity branch")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.net = ort.InferenceSession(
            str(model), options, providers=["CPUExecutionProvider"]
        )

    def predict(self, goal, rows):
        entry = panel(goal, rows)
        if entry is None:
            return {"prediction": None, "unsupported": True}
        ids, x = entry
        scores = self.net.run(["scores"], {"features": x})[0]
        if len(scores) != len(ids):
            raise ValueError("Changed activity menu")
        i, p, stop = decision(scores)
        return {"prediction": ids[i], "confidence": p, "p_stop": stop}
