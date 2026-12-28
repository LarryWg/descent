"""Offline inference. No actions, application access, or device permissions."""

from __future__ import annotations

import json
import math
from hashlib import file_digest
from pathlib import Path

import numpy as np

from .features import FEATURES, WIDTH, signals
from .world import STOP, Frame


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def decision(scores):
    values = np.asarray(scores, dtype=np.float32)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Invalid action scores")
    choice = int(values.argmax())
    probabilities = np.exp(values - values[choice])
    probabilities /= probabilities.sum()
    return choice, float(probabilities[choice]), float(probabilities[0])


class Policy:
    """Keep goal tokens separate from screen content, including on Android."""

    def __init__(self, folder, *, floating=False):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = Path(folder)
        spec = json.loads((folder / "manifest.json").read_text())
        name = "model.onnx" if floating else "model.int8.onnx"
        for fn in (name, "tokenizer.json"):
            if digest(folder / fn) != spec["files"][fn]:
                raise ValueError("Unexpected artifact")
        if spec["features"] != FEATURES or spec["format"] != 1:
            raise ValueError("Incompatible inputs")
        self.sha = spec["files"][name]
        self.threshold = float(spec["threshold"])
        if not 0 < self.threshold < 1:
            raise ValueError("Invalid threshold")
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.net = ort.InferenceSession(
            str(folder / name), options, providers=["CPUExecutionProvider"]
        )
        self.actions = None
        branch = "actions.int8.onnx"
        if not floating and branch in spec["files"]:
            if digest(folder / branch) != spec["files"][branch]:
                raise ValueError("Unexpected action graph")
            self.actions = ort.InferenceSession(
                str(folder / branch), options, providers=["CPUExecutionProvider"]
            )
        if self.net.get_inputs()[2].shape[-1] != FEATURES:
            raise ValueError("Invalid feature width")

    def tokens(self, goal):
        if not isinstance(goal, str) or not goal.strip() or len(goal) > 1000:
            return None
        ids = self.tokenizer.encode(goal).ids
        if not 2 < len(ids) <= 96:
            return None
        return ids

    @staticmethod
    def validate(frame):
        if (
            not frame.choices
            or frame.choices[0] != STOP
            or len(set(frame.choices)) != len(frame.choices)
        ):
            raise ValueError("Invalid menu")
        if len(frame.choices) > WIDTH:
            raise ValueError("Too many controls")

    def inputs(self, frame: Frame):
        self.validate(frame)
        n = len(frame.choices)
        ids = self.tokens(frame.goal)
        if not ids:
            raise ValueError("Out of scope")
        # The existing Android probe expects one token row per control.
        # The graph encodes only row zero, which contains the user's request.
        matrix = np.zeros((n, len(ids)), dtype=np.int64)
        matrix[0] = ids
        return {
            "ids": matrix,
            "mask": (matrix != 0).astype(np.int64),
            "features": np.asarray(signals(frame), dtype=np.float32),
            "counts": np.asarray([n], dtype=np.int64),
        }

    def hold_score(self, goal):
        ids = self.tokens(goal)
        if not ids:
            return 1.0
        request = np.array([ids], dtype=np.int64)
        score = self.net.run(
            ["hold"],
            {
                "ids": request,
                "mask": np.ones_like(request),
                "features": np.zeros((1, FEATURES), dtype=np.float32),
                "counts": np.ones(1, dtype=np.int64),
            },
        )[0].item()
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid hold score")
        return score

    def evaluate(self, frame):
        if frame.changed or not self.tokens(frame.goal):
            return 0, 1.0, 1.0
        return decision(self.net.run(["scores"], self.inputs(frame))[0])

    def predict(self, frames):
        return [self.evaluate(frame)[0] for frame in frames]

    def start(self, goal):
        """Create a single-use session. Starting a request never gives approval."""
        if self.actions is None:
            raise ValueError("Missing action graph")
        return Session(self, goal)


class Session:
    """A change, invalid screen, or Stop ends this request permanently."""

    def __init__(self, policy, goal):
        self.policy = policy
        self.goal = goal
        self.closed = policy.hold_score(goal) >= policy.threshold

    def close(self):
        self.closed = True
        self.goal = None

    def evaluate(self, frame):
        if self.closed or frame.changed or frame.goal != self.goal:
            self.close()
            return 0, 1.0, 1.0
        # Close on a failed read as well as an explicit Stop.
        self.closed = True
        self.policy.validate(frame)
        features = np.asarray(signals(frame), dtype=np.float32)
        scores = self.policy.actions.run(["raw"], {"features": features})[0]
        if len(scores) != len(frame.choices):
            raise ValueError("Mismatched menu")
        result = decision(scores)
        if result[0]:
            self.closed = False
        else:
            self.close()
        return result
