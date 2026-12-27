"""Fit and score small goal-only vetoes without updating the underlying policy."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from compact import hold_data
from compact.entry import Entry
from compact.hold import features, probability, withhold

ROOT = Path("runs/compact")
BASE = ROOT / "entry-adapted"
DEST = ROOT / "hold"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def protocol():
    splits = {name: list(hold_data.examples(name)) for name in ("train", "dev", "test")}
    all_goals = [r["goal"] for rows in splits.values() for r in rows]
    if len(all_goals) != len(set(all_goals)):
        raise ValueError("Repeated request")
    return {
        "data": {
            key: {
                "count": len(rows),
                "sha256": sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
            }
            for key, rows in splits.items()
        },
        "source": {
            f: digest(Path("compact", f))
            for f in ("hold.py", "hold_data.py", "hold_train.py", "entry.py")
        },
        "base": digest(BASE / "freeze.json"),
        "method": "Choose word features or up to three-word phrases and a threshold on dev only. Four times the cost for missing a wait compared with suppressing an action. Prefer fewer missed waits and the simpler model in ties.",
    }


def fit(rows, order):
    # Each row contains only the presence of words or short phrases in the request.
    words = [features(r["goal"], order) for r in rows]
    freq = Counter(w for row in words for w in row)
    vocab = {s: i for i, s in enumerate(sorted(w for w, n in freq.items() if n >= 5))}
    row_ids, cols = zip(
        *((i, vocab[w]) for i, row in enumerate(words) for w in row if w in vocab)
    )
    row_ids = np.array(row_ids)
    cols = np.array(cols)
    y = np.array([float(r["target"] is None) for r in rows])
    weights = np.zeros(len(vocab))
    bias = 0.0
    for _ in range(120):
        scores = np.bincount(row_ids, weights[cols], minlength=len(rows)) + bias
        error = (1 / (1 + np.exp(-scores)) - y) / len(rows)
        gradient = np.bincount(cols, error[row_ids], minlength=len(vocab))
        weights -= 0.9 * (gradient + 0.001 * weights)
        bias -= 0.9 * error.sum()
    return {
        "order": order,
        "bias": float(bias),
        "weights": dict(zip(vocab, weights.tolist(), strict=True)),
    }


def train():
    plan = protocol()
    DEST.mkdir(mode=0o700)
    (DEST / "plan.json").write_text(json.dumps(plan, indent=2))
    active = list(hold_data.examples("train"))
    dev = list(hold_data.examples("dev"))
    records = {}
    for order in (1, 3):
        model = fit(active, order)
        scores = np.array([probability(r["goal"], model) for r in dev])
        waits = np.array([r["target"] is None for r in dev])

        def cost(t, scores=scores, waits=waits):
            missed = int(((scores < t) & waits).sum())
            refused = int(((scores >= t) & ~waits).sum())
            return (4 * missed + refused, missed, refused)

        threshold = min(
            [i / 20 for i in range(2, 19)], key=lambda t: (cost(t), abs(t - 0.5))
        )
        model["threshold"] = threshold
        path = DEST / f"order-{order}.json"
        path.write_text(json.dumps(model, sort_keys=True))
        records[path.name] = {
            "order": order,
            "cost": cost(threshold),
            "threshold": threshold,
            "sha256": digest(path),
        }
        print(
            "Development", order, len(model["weights"]), records[path.name], flush=True
        )
    winner = min(records, key=lambda k: (records[k]["cost"], records[k]["order"]))
    (DEST / "frozen.json").write_text(
        json.dumps(
            {"models": records, "winner": winner, "plan": digest(DEST / "plan.json")},
            indent=2,
        )
    )
    print("Selected", winner, flush=True)


def selected():
    frozen = json.loads((DEST / "frozen.json").read_text())
    if digest(DEST / "plan.json") != frozen["plan"] or protocol() != json.loads(
        (DEST / "plan.json").read_text()
    ):
        raise ValueError("Changed experiment")
    for name, record in frozen["models"].items():
        if digest(DEST / name) != record["sha256"]:
            raise ValueError("Changed classifier")
    for name, sha in json.loads((BASE / "freeze.json").read_text())["files"].items():
        if digest(name) != sha:
            raise ValueError("Changed entry policy")
    return json.loads((DEST / frozen["winner"]).read_text())


def score():
    model = selected()
    policy = Entry(BASE / "portable")
    records = []
    path = DEST / "held.json"
    if path.exists():
        raise FileExistsError(path)
    for row in hold_data.examples("test"):
        public = {k: row[k] for k in ("goal", "app", "rows")}
        base = policy.predict(public)
        after = withhold(row["goal"], base, model)
        records.append(
            {
                "id": row["id"],
                "target": row["target"],
                "base": base["prediction"],
                "after": after["prediction"],
                "p": probability(row["goal"], model),
            }
        )
    with path.open("x") as f:
        json.dump(records, f)
    for kind in ("app", "tab", "keypad", "all"):
        subset = [r for r in records if kind == "all" or r["id"].startswith(kind + "-")]
        for mode in ("base", "after"):
            print(
                kind,
                mode,
                len(subset),
                "correct actions",
                sum(r["target"] is not None and r["target"] == r[mode] for r in subset),
                "unwanted",
                sum(r["target"] is None and r[mode] is not None for r in subset),
                "wrong control",
                sum(
                    r["target"] is not None and r[mode] not in (None, r["target"])
                    for r in subset
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("train", "score"))
    if parser.parse_args().mode == "train":
        train()
    else:
        score()
