"""Local inference. The returned choice is a proposal, never a dispatch."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from compact import condition, model, text
from compact.state import observe
from compact.text import digest


class Policy:
    def __init__(self, folder, device="cpu", encoder=None):
        folder = Path(folder)
        self.device = device
        self.config = json.loads((folder / "config.json").read_text())
        weights = folder / "best.safetensors"
        self.sha = digest(weights)
        metadata = json.loads((folder / "best.json").read_text())
        if self.sha != metadata["sha256"]:
            raise ValueError("Checkpoint changed")
        if self.config["encoder"] != text.REVISION:
            raise ValueError("Different text encoder")
        self.net = model.build(self.config["architecture"])
        self.net.load_state_dict(load_file(str(weights)))
        self.net.eval().to(device)
        tuned = self.config.get("finetuned", False)
        if tuned and encoder is not None:
            raise ValueError("A tuned encoder cannot share weights with another policy")
        if (folder / "encoder").is_dir():
            expected = metadata["encoder_sha256"] if tuned else text.WEIGHTS
            self.encoder = text.Encoder(device, folder / "encoder", expected)
        else:
            self.encoder = encoder or text.Encoder(device)
            if tuned:
                weights = folder / "encoder.safetensors"
                if digest(weights) != metadata["encoder_sha256"]:
                    raise ValueError("Encoder checkpoint changed")
                self.encoder.net.load_state_dict(load_file(str(weights)))
        self.cache = {}

    @torch.inference_mode()
    def predict(self, record, *, sample=False):
        observation = observe(record)
        words = list(dict.fromkeys(observation.labels))
        if len(self.cache) + len(words) > 512:
            self.cache.clear()
        missing = [w for w in words if w not in self.cache]
        if self.config.get("conditioned"):
            if missing:
                tokens = self.encoder.tokenizer(
                    missing, truncation=True, max_length=96
                ).input_ids
                self.cache.update(zip(missing, tokens, strict=True))
            args = condition.inputs(self.encoder, self.cache, [observation])
        else:
            if missing:
                vectors = self.encoder.encode(missing)
                self.cache.update(zip(missing, vectors, strict=True))
            vectors = torch.stack([self.cache[w] for w in words]).to(self.device)
            lookup = {w: i for i, w in enumerate(words)}
            args = model.batch([observation], lookup, vectors, self.device)
        logits = self.net(*args)[0, : len(observation.ids)]
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite policy score")
        probs = logits.softmax(0)
        chosen = (
            int(torch.multinomial(probs, 1).item()) if sample else int(probs.argmax())
        )
        return {
            "prediction": observation.ids[chosen],
            "confidence": float(probs[chosen]),
            "p_stop": float(probs[0]),
        }

    def __call__(self, record):
        return self.predict(record)["prediction"]


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Read one Android observation per line"
    )
    parser.add_argument("folder", type=Path)
    options = parser.parse_args()
    torch.set_num_threads(2)
    policy = Policy(options.folder)
    for line in sys.stdin:
        record = json.loads(line)
        if not record.get("history"):
            policy.cache.clear()
        print(json.dumps(policy.predict(record)), flush=True)
