"""A shared score for every offered Android action, including abstention."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from compact.state import CONTEXT, FEATURES, FORM_PRESENT, KEYPAD_PRESENT, KEYS


class Controller(nn.Module):
    """No positions from the menu order or control IDs enter the network."""

    def __init__(
        self,
        width=192,
        layers=3,
        dropout=0.12,
        relational=False,
        mask_text=0.0,
        context=False,
        keypad=False,
        forms=False,
    ):
        super().__init__()
        self.relational = relational
        self.mask_text = mask_text
        if context and not relational:
            raise ValueError("Context features require relational features")
        self.feature_count = FORM_PRESENT - KEYS - CONTEXT
        if context:
            self.feature_count += CONTEXT
        if keypad:
            self.feature_count = FORM_PRESENT
        if forms:
            self.feature_count = FEATURES
        self.project = nn.Linear(
            384 * 3 + (self.feature_count + 4 if relational else 61), width
        )
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width,
                6,
                3 * width,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(layers)
        )
        self.score = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, vectors, features, counts, lengths):
        positions = torch.arange(vectors.shape[1], device=vectors.device)
        padding = positions[None, :] >= lengths[:, None]
        goal = vectors.gather(1, counts[:, None, None].expand(-1, 1, vectors.shape[-1]))
        similarity = (vectors * goal).sum(-1, keepdim=True)
        if self.relational:
            features = features[:, :, : self.feature_count]
            choices = positions[None, :] < counts[:, None]
            top = similarity.masked_fill(~choices.unsqueeze(-1), -1e4).amax(
                1, keepdim=True
            )
            near = similarity - top
            prior = (features[:, :, 2] * features[:, :, 36]).unsqueeze(-1)
            last = (vectors * prior).sum(1, keepdim=True)
            previous = (vectors * last).sum(-1, keepdim=True)
            features = torch.cat((features, near, (near >= 0).float(), previous), -1)
        else:
            features = features[:, :, :60]
        text = torch.cat((vectors, goal.expand_as(vectors), vectors * goal * 16), -1)
        if self.training and self.mask_text:
            keep = (
                torch.rand((len(text), 1, 1), device=vectors.device) >= self.mask_text
            )
            text = text * keep
        combined = torch.cat((text, features, similarity), -1)
        x = self.project(combined)
        for block in self.blocks:
            x = block(x, src_key_padding_mask=padding)
        logits = self.score(x).squeeze(-1)
        return logits.masked_fill(positions[None, :] >= counts[:, None], -1e4)


def structure(states, device):
    lengths = np.array([len(s.labels) for s in states], dtype=np.int64)
    counts = np.array([len(s.ids) for s in states], dtype=np.int64)
    size = ((max(lengths) + 7) // 8) * 8
    features = np.zeros((len(states), size, FEATURES), dtype=np.float32)
    for i, state in enumerate(states):
        features[i, : lengths[i]] = state.features
    return tuple(torch.from_numpy(a).to(device) for a in (features, counts, lengths))


def batch(states, lookup, vectors, device):
    features, counts, lengths = structure(states, device)
    x = np.zeros(features.shape[:2], dtype=np.int64)
    for i, state in enumerate(states):
        x[i, : len(state.labels)] = [lookup[name] for name in state.labels]
    ids = torch.from_numpy(x).to(device)
    return F.embedding(ids, vectors), features, counts, lengths


class Combined(nn.Module):
    def __init__(self, members, keypad=False, pause=False, forms=False):
        super().__init__()
        self.heads = nn.ModuleList(Controller(**cfg) for cfg in members)
        self.keypad = keypad
        self.forms = forms
        self.pause = (
            nn.Sequential(nn.Linear(384, 96), nn.GELU(), nn.Linear(96, 1))
            if pause
            else None
        )

    def forward(self, vectors, features, counts, lengths):
        outputs = [head(vectors, features, counts, lengths) for head in self.heads]
        if self.forms:
            form = outputs.pop()
        if self.keypad:
            board = features[:, 0, KEYPAD_PRESENT].unsqueeze(-1) > 0
            logits = torch.where(board, outputs[-1], torch.stack(outputs[:-1]).mean(0))
        else:
            logits = torch.stack(outputs).mean(0)
        if self.forms:
            edited = features[:, 0, FORM_PRESENT].unsqueeze(-1) > 0
            logits = torch.where(edited, form, logits)
        if self.pause is None:
            return logits
        # Only the user goal can increase the independent pause probability.
        goal = vectors.gather(
            1, counts[:, None, None].expand(-1, 1, vectors.shape[-1])
        ).squeeze(1)
        pause = self.pause(goal * 12)
        total = torch.logsumexp(logits, dim=1, keepdim=True)
        stop = torch.logsumexp(
            torch.cat((logits[:, :1], total + pause), dim=1), dim=1, keepdim=True
        )
        return torch.cat((stop, logits[:, 1:]), dim=1)


def build(config):
    return Combined(**config) if "members" in config else Controller(**config)
