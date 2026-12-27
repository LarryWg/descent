"""A proposer for two fixed-width digit strings. It has no device interface."""

import numpy as np

MAX_WIDTH = 8
ERASE = 10
STOP = 11


def digits(value):
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= MAX_WIDTH
        or not value.isascii()
        or not value.isdigit()
    ):
        raise ValueError("Expected one to eight ASCII digits")
    return value.lstrip("0")


def encode(states):
    # Right-pad each significant number with a separate blank symbol.
    symbols = np.full((len(states), 2, MAX_WIDTH + 1), 10, dtype=np.int64)
    for i, (current, goal) in enumerate(states):
        a, b = digits(current), digits(goal)
        if len(current) != len(goal):
            raise ValueError("Widths differ")
        for j, s in enumerate((a, b)):
            symbols[i, j, : len(s)] = [int(k) for k in s]
    bits = np.eye(11, dtype=np.float32)[symbols]
    same = (symbols[:, 0] == symbols[:, 1])[:, :, None]
    return np.concatenate((bits[:, 0], bits[:, 1], same), axis=2).transpose(0, 2, 1)


class DigitPolicy:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as weights:
            self.layers = [
                (weights[k + ".weight"], weights[k + ".bias"])
                for k in ("first", "second", "out")
            ]

    def predict(self, pairs):
        x = encode(pairs)
        for weights, bias in self.layers[:2]:
            padded = np.pad(x, ((0, 0), (0, 0), (1, 1)))
            windows = np.lib.stride_tricks.sliding_window_view(padded, 3, axis=-1)
            x = np.maximum(
                0, np.einsum("bcik,ock->boi", windows, weights) + bias[None, :, None]
            )
        weights, bias = self.layers[2]
        scores = np.concatenate((x.max(-1), x.mean(-1)), axis=1) @ weights.T + bias
        if not np.isfinite(scores).all():
            raise ValueError("Invalid scores")
        return scores.argmax(1).tolist()

    def __call__(self, current, goal):
        return self.predict([(current, goal)])[0]
