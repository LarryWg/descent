"""One shared action scorer. The critic is used only for policy updates."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .features import FEATURES, encode


class Actor(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.scores = nn.Sequential(
            nn.Linear(FEATURES, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )
        self.value = nn.Sequential(nn.Linear(FEATURES, 48), nn.Tanh(), nn.Linear(48, 1))

    def forward(self, x):
        # The Stop token always occupies the first position. Exclude padding.
        logits = self.scores(x).squeeze(-1)
        return logits.masked_fill(x.sum(-1) == 0, -1e4), self.value(x[:, 0]).squeeze(-1)

    @torch.inference_mode()
    def predict(self, frames):
        scores, _ = self(
            torch.from_numpy(encode(frames)).to(next(self.parameters()).device)
        )
        return scores.argmax(1).tolist()

    def save(self, path):
        np.savez(
            path, **{k: v.detach().cpu().numpy() for k, v in self.state_dict().items()}
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            net = cls(data["scores.0.weight"].shape[0])
            net.load_state_dict({k: torch.from_numpy(v) for k, v in data.items()})
        return net
