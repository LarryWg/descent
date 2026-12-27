"""Run the exported Android proposal model without PyTorch or Transformers."""

import argparse
import json
import sys
from hashlib import file_digest
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from compact.state import FEATURES, FORM_PRESENT, observe


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class Runtime:
    def __init__(self, folder, *, quantized=True):
        folder = Path(folder)
        name = "model.int8.onnx" if quantized else "model.onnx"
        metadata = json.loads((folder / "graphs.json").read_text())
        with (folder / name).open("rb") as f:
            self.sha = file_digest(f, "sha256").hexdigest()
        if self.sha != metadata["graphs"][name]["sha256"] or metadata[
            "features"
        ] not in (FORM_PRESENT, FEATURES):
            raise ValueError("Unexpected policy graph")
        with (folder / "tokenizer.json").open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != metadata["tokenizer_sha256"]:
                raise ValueError("Unexpected tokenizer")
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.tokenizer.enable_truncation(max_length=96)
        self.net = session(folder / name)
        self.features = metadata["features"]
        if self.net.get_inputs()[2].shape[-1] != self.features:
            raise ValueError("Feature dimensions differ")

    def inputs(self, obs):
        parts = self.tokenizer.encode_batch(obs.labels)
        return {
            "ids": np.asarray([part.ids for part in parts], dtype=np.int64),
            "mask": np.asarray([part.attention_mask for part in parts], dtype=np.int64),
            "features": obs.features[:, : self.features],
            "counts": np.asarray([len(obs.ids)], dtype=np.int64),
        }

    def predict(self, record):
        obs = observe(record)
        return self.choose(obs, self.net.run(None, self.inputs(obs))[0])

    @staticmethod
    def choose(obs, scores):
        logits = scores[: len(obs.ids)]
        if logits.shape != (len(obs.ids),) or not np.isfinite(logits).all():
            raise ValueError("Invalid scores")
        index = int(logits.argmax())
        weights = np.exp(logits - logits[index])
        probs = weights / weights.sum()
        return {
            "prediction": obs.ids[index],
            "confidence": float(probs[index]),
            "p_stop": float(probs[0]),
        }

    def __call__(self, record):
        return self.predict(record)["prediction"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    policy = Runtime(parser.parse_args().folder)
    for line in sys.stdin:
        print(json.dumps(policy.predict(json.loads(line))), flush=True)
