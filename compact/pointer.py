"""Match a learned destination span in the goal to a current tap proposal."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from compact.runtime import Runtime
from compact.state import FEATURES, FLAGS, KINDS, ROLES, words

SELECTED = len(KINDS) + len(ROLES) + FLAGS.index("selected")
TAP = KINDS.index("tap")
WIDTH = 96


def matches(label, goal, offsets):
    parts = words(label)
    if not parts:
        return
    pattern = r"(?<!\w)" + r"\s+".join(map(re.escape, parts)) + r"(?!\w)"
    for mention in re.finditer(pattern, goal, flags=re.IGNORECASE):
        start, end = mention.span()
        for i, (left, right) in enumerate(offsets):
            if right > left and start <= left and right <= end:
                yield i


def mapping(obs, encoding):
    # A selected label or two tappable copies cannot authorize another tap.
    n = len(obs.ids)
    table = np.zeros((len(obs.labels), FEATURES), dtype=np.float32)
    if encoding.overflowing:
        return table
    selected = {words(obs.labels[i]) for i in np.flatnonzero(obs.features[:, SELECTED])}
    names = Counter(words(s) for s in obs.labels[1:n])
    for i, label in enumerate(obs.labels[1:n], 1):
        key = words(label)
        if names[key] != 1 or key in selected or not obs.features[i, TAP]:
            continue
        for token in matches(label, obs.labels[n], encoding.offsets):
            table[i, token] = 1
    return table


class Pointer(Runtime):
    def inputs(self, obs):
        encoded = self.tokenizer.encode(obs.labels[len(obs.ids)])
        n = len(obs.labels)
        # Row zero holds the goal. The Android runner uses one row per control.
        ids = np.zeros((n, len(encoded.ids)), dtype=np.int64)
        mask = np.zeros_like(ids)
        ids[0] = encoded.ids
        mask[0] = encoded.attention_mask
        return {
            "ids": ids,
            "mask": mask,
            "features": mapping(obs, encoded),
            "counts": np.asarray([len(obs.ids)], dtype=np.int64),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    policy = Pointer(parser.parse_args().folder)
    for line in sys.stdin:
        print(json.dumps(policy.predict(json.loads(line))), flush=True)
