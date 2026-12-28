"""Local-only multi-head experiment with one frozen encoder. Never dispatch actions."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from compact.entry import implicit_launcher, rank_apps, single_keys
from compact.runtime import Runtime, session
from compact.state import FEATURES as GENERAL
from compact.state import observe
from navigation_data import DO

from .activity import Activity, parse
from .bridge import Menu, controls, propose, visible
from .features import FEATURES, duration, operands, signals
from .runtime import digest
from .world import STOP, Choice, Frame, Screen


def keypad(rows):
    labels = {
        label
        for _, label, _, flags, *_ in rows
        if "tap" in flags.split() and "disabled" not in flags.split()
    }
    return set("0123456789") <= labels


def restricted(record):
    app, goal = record["app"], record["goal"]
    return bool(
        (app == "Calculator" and operands(goal))
        or (
            app in ("Pip launcher", "Clock", "com.google.android.deskclock")
            and duration(goal)
        )
    )


def skill_menu(record):
    plain = {k: record[k] for k in ("goal", "rows", "app", "history")}
    if "actions" in record and plain["app"] == "Pip launcher":
        # AndroidWorld's app picker can exceed the training width. The raw
        # scorer accepts a dynamic number of independent control rows.
        rows = plain["rows"]
        if plain["history"] or sum(r[1].casefold() == "clock" for r in rows) != 1:
            return None
        apps = controls(
            [
                [r[0], "Clock" if r[1].casefold() == "clock" else r[1], *r[2:]]
                for r in rows
                if r[2] == "App" or r[1].casefold() == "clock"
            ]
        )
        if (
            "Clock" not in apps
            or len(apps) > 51
            or len({r[0] for r in rows}) != len(rows)
        ):
            return None
        actions = tuple(Choice("tap", name) for name in apps)
        screen = Screen(plain["app"], "home", actions=actions)
        return Menu(
            Frame(plain["goal"], screen, (), "", (STOP, *actions)),
            (None, *apps.values()),
        )
    if "actions" in record and plain["app"] in (
        "Clock",
        "com.google.android.deskclock",
    ):
        plain["history"] = [
            "Open Clock" if h.casefold() == "open clock" else h
            for h in plain["history"]
        ]
    return visible(plain)


def remap(record, answer):
    uid = answer["prediction"]
    if uid is None or "actions" not in record:
        return answer
    matches = [
        i
        for i, action in enumerate(record["actions"])
        if action == {**DO, "tap": uid} and type(action["tap"]) is int
    ]
    if len(matches) != 1:
        return {"prediction": None, "blocked": "ambiguous or unavailable action"}
    return {**answer, "prediction": matches[0]}


class Joint:
    def __init__(self, folder, *, floating=False, activity=None):
        self.activity = Activity(activity) if activity else None
        folder = Path(folder)
        spec = json.loads((folder / "joint.json").read_text())
        name = "model.onnx" if floating else "model.int8.onnx"
        for fn in (name, "tokenizer.json"):
            if digest(folder / fn) != spec["files"][fn]:
                raise ValueError("Unexpected model")
        self.sha = spec["files"][name]
        self.threshold = spec["threshold"]
        if not 0 < self.threshold < 1:
            raise ValueError("Invalid threshold")
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.net = session(folder / name)

    def inputs(self, obs, tokens, menu):
        # Pad only the separate screen readings. The hold head sees the goal alone.
        if obs is None:
            ids = np.array([[101, 102], [101, 102]], dtype=np.int64)
            features = np.zeros((2, GENERAL), dtype=np.float32)
            n = 1
        else:
            chunks = self.tokenizer.encode_batch(obs.labels)
            ids = np.zeros(
                (len(chunks), min(max(len(c.ids) for c in chunks), 96)), dtype=np.int64
            )
            for i, chunk in enumerate(chunks):
                encoded = chunk.ids
                if len(encoded) > 96:
                    encoded = [*encoded[:95], encoded[-1]]
                ids[i, : len(encoded)] = encoded
            features, n = obs.features, len(obs.ids)
        return {
            "ids": ids,
            "mask": (ids != 0).astype(np.int64),
            "features": features,
            "counts": np.array([n], dtype=np.int64),
            "goal": np.array([tokens], dtype=np.int64),
            "choices": np.asarray(signals(menu.frame), dtype=np.float32)
            if menu
            else np.zeros((1, FEATURES), dtype=np.float32),
        }

    def activity_step(self, record, tokens, subject):
        goal = record["goal"]
        launcher = record["app"] == "Pip launcher"
        if launcher:
            # Match a noun to visible app names with the existing frozen encoder.
            targets = [r for r in record["rows"] if r[2] == "App"]
            labels = controls(targets)
            if (
                record["history"]
                or not labels
                or len({k.casefold() for k in labels}) != len(labels)
            ):
                raise ValueError("Ambiguous launcher")
            obs = observe(
                {"app": "Pip launcher", "rows": targets, "history": [], "goal": subject}
            )
        else:
            obs = None
        _, vectors, hold, _ = self.net.run(None, self.inputs(obs, tokens, None))
        score = float(hold.item())
        if not 0 <= score < self.threshold:
            return {"prediction": None, "vetoed": True, "hold": score}
        if launcher:
            result = rank_apps(obs, vectors, {"prediction": True, "p_stop": 0.0})
            if result.get("cosine", 0) < 0.30:
                return {"prediction": None, "unsupported": True}
        else:
            result = self.activity.predict(goal, record["rows"])
        return {**remap(record, result), "activity": True, "hold": score}

    def predict(self, record, *, global_veto=True):
        if set(record) - {"app", "rows", "history", "goal", "actions"}:
            return {"prediction": None, "unsupported": True}
        try:
            goal = record["goal"]
            if not goal.strip() or len(goal) > 1000:
                raise ValueError("Invalid request")
            tokens = self.tokenizer.encode(goal).ids
            if not 2 < len(tokens) <= 96:
                raise ValueError("Unsupported request")
            parsed = parse(goal) if self.activity else None
            if parsed and parsed[0] in ("on", "off") and "actions" in record:
                return self.activity_step(record, tokens, parsed[1])
            if restricted(record):
                menu = skill_menu(record)
                if not menu:
                    raise ValueError("Missing controls")
                obs = None
            else:
                menu = None
                obs = observe(single_keys(record))
            args = self.inputs(obs, tokens, menu)
        except (AttributeError, KeyError, TypeError, ValueError, IndexError):
            return {"prediction": None, "unsupported": True}
        scores, vectors, hold, skill = self.net.run(None, args)
        veto = float(hold.item())
        if not math.isfinite(veto) or not 0 <= veto <= 1:
            raise ValueError("Invalid hold score")
        if menu:
            result = remap(record, propose(menu, skill))
        else:
            result = Runtime.choose(obs, scores)
            if implicit_launcher(record):
                result = rank_apps(obs, vectors, result)
        if veto >= self.threshold and (global_veto or menu or keypad(record["rows"])):
            result = {"prediction": None, "vetoed": True}
        return {**result, "skill": menu is not None, "hold": veto}

    def __call__(self, record):
        return self.predict(record)["prediction"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--activity", type=Path)
    args = p.parse_args()
    model = Joint(args.folder, activity=args.activity)
    for line in sys.stdin:
        print(json.dumps(model.predict(json.loads(line))), flush=True)
