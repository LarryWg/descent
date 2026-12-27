"""Encode each label with the same goal in one masked MiniLM call."""

import numpy as np
import torch
from torch.nn import functional as F

from compact import model


def pack(obs, tokens):
    # Every label attends to the goal and itself, never another label's words.
    goal = len(obs.ids)
    query = tokens[obs.labels[goal]]
    size = (384 - len(query)) // (len(obs.labels) - 1)
    if size < 2:
        raise ValueError("Screen exceeds the text budget")
    ids = list(query)
    segments = [goal] * len(ids)
    positions = list(range(len(ids)))
    for idx, label in enumerate(obs.labels):
        if idx == goal:
            continue
        pieces = tokens[label]
        seq = pieces[1:-1][: min(20, size - 1)] + [pieces[-1]]
        ids.extend(seq)
        segments.extend([idx] * len(seq))
        positions.extend(range(len(query), len(query) + len(seq)))
    return ids, segments, positions


def inputs(encoder, tokens, states):
    features, counts, lengths = model.structure(states, encoder.device)
    packed = [pack(s, tokens) for s in states]
    longest = max(len(seq) for seq, _, _ in packed)
    width = next(n for n in (64, 128, 192, 256, 384) if n >= longest)
    shape = (len(states), width)
    ids = np.zeros(shape, dtype=np.int64)
    segments = np.full(shape, -1, dtype=np.int64)
    positions = np.zeros(shape, dtype=np.int64)
    for i, (seq, groups, locations) in enumerate(packed):
        ids[i, : len(seq)] = seq
        segments[i, : len(seq)] = groups
        positions[i, : len(seq)] = locations
    ids, segments, positions = [
        torch.from_numpy(a).to(encoder.device) for a in (ids, segments, positions)
    ]
    query = segments == counts[:, None]
    same = segments[:, :, None] == segments[:, None, :]
    allowed = query[:, None, :] | (same & (segments[:, None, :] >= 0))
    out = encoder.net(
        ids,
        attention_mask=allowed,
        position_ids=positions,
        token_type_ids=(~query).long(),
    ).last_hidden_state
    indexes = torch.arange(features.shape[1], device=encoder.device)
    mapping = segments[:, None, :] == indexes[None, :, None]
    vectors = F.normalize(torch.bmm(mapping.to(out.dtype), out), dim=-1)
    return vectors, features, counts, lengths
