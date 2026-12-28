"""Supervised and clipped reward updates on the same phone observations."""

import random

import numpy as np
import torch
from torch.nn import functional as F

from .features import FEATURES
from .rollout import flatten


def tensors(rows, device):
    n = max(len(row.state) for row in rows)
    features = np.zeros((len(rows), n, FEATURES), dtype=np.uint8)
    for i, r in enumerate(rows):
        features[i, : len(r.state)] = r.state
    return torch.from_numpy(features).to(device), torch.tensor(
        [r.target for r in rows], device=device
    )


def advantages(paths, gamma=0.97, lam=0.95):
    for p in paths:
        advantage = 0.0
        next_value = 0.0
        for row in reversed(p.examples):
            delta = row.reward + gamma * next_value - row.value
            advantage = delta + gamma * lam * advantage
            row.advantage = advantage
            next_value = row.value


def update(net, rows, epochs, seed, *, reinforce=False, batch_size=256):
    rng = random.Random(seed)
    device = next(net.parameters()).device
    x, targets = tensors(rows, device)
    if reinforce:
        info = torch.tensor(
            [(r.choice, r.logp, r.advantage, r.advantage + r.value) for r in rows],
            dtype=torch.float32,
            device=device,
        )
        a = info[:, 2]
        info[:, 2] = (a - a.mean()) / a.std(unbiased=False).clamp_min(1e-6)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.00045 if reinforce else 0.003, weight_decay=0.001
    )
    order = list(range(len(rows)))
    steps = 0
    for _ in range(epochs):
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            indices = torch.as_tensor(order[start : start + batch_size], device=device)
            logits, values = net(x[indices].float())
            if reinforce:
                actions, prior, adv, returns = info[indices].unbind(1)
                dist = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(dist.log_prob(actions.long()) - prior)
                surrogate = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
                loss = (
                    -surrogate.mean()
                    + 0.5 * F.mse_loss(values, returns)
                    - 0.005 * dist.entropy().mean()
                )
            else:
                loss = F.cross_entropy(logits, targets[indices])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            steps += 1
    return steps


def update_ppo(net, paths, epochs, seed):
    advantages(paths)
    return update(net, flatten(paths), epochs, seed, reinforce=True)
