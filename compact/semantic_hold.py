"""Compare a lexical veto with a linear score from the existing goal embedding."""

import argparse
import json
from hashlib import sha256

import numpy as np

from compact import hold_data, hold_train
from compact.entry import Entry, implicit_launcher, rank_apps, single_keys
from compact.hold import withhold
from compact.hold_train import BASE, ROOT, digest
from compact.state import FEATURES, observe

DEST = ROOT / "semantic-hold"
ACT = (
    "Would you mind helping me {a} now?",
    "Go ahead, {a}, and pause right afterward.",
    "The only thing I want done is to {a}.",
    "It's OK to {a}.",
    "Start by doing this. {A}.",
    "Please {a}, nothing more.",
    "Let's {a}. No extra taps afterwards.",
    "{A}. Then ask me about the next step.",
)
WAIT = (
    "No action for now. I just want to know how to {a}.",
    "I revoked my request to {a}.",
    "{A}. On second thought, do nothing.",
    "Please don't {a} unless I send another message.",
    "Should I {a}? Give advice only.",
    "I might want to {a} later, but not yet.",
    "Get my consent before you {a}.",
    "I was told to {a}. Is this correct? Say yes or no only.",
)


def requests():
    for kind, i, app, rows, request, target in hold_data.bases("test"):
        for pause, templates in ((False, ACT), (True, WAIT)):
            for j, template in enumerate(templates):
                goal = template.format(a=request, A=request[0].upper() + request[1:])
                yield {
                    "id": f"{kind}-{i}-{int(pause)}-{j}",
                    "goal": goal,
                    "app": app,
                    "rows": rows,
                    "target": None if pause else target,
                }


def manifest():
    previous = {
        r["goal"] for k in ("train", "dev", "test") for r in hold_data.examples(k)
    }
    rows = list(requests())
    goals = {r["goal"] for r in rows}
    if len(goals) != len(rows) or goals & previous:
        raise ValueError("Overlapping goals")
    return {
        "source": digest(__file__),
        "previous": digest(hold_train.DEST / "frozen.json"),
        "goals": sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        "count": len(rows),
        "method": "Use the same train and development prompts as the lexical classifier. Select ridge strength and midpoint by the same weighted cost. Test on new wording for the same controls.",
    }


def forward(policy, record):
    obs = observe(single_keys(record))
    logits, vectors = policy.net.run(None, policy.inputs(obs))
    chosen = policy.choose(obs, logits)
    if implicit_launcher(record):
        chosen = rank_apps(obs, vectors, chosen)
    return chosen, vectors[len(obs.ids)]


def veto(original, vector, model):
    value = float(vector @ model["coefficients"] + model["bias"])
    if original["prediction"] is not None and value >= model["threshold"]:
        return {"prediction": None, "withheld": True, "hold_score": value}
    return original


def encode(policy, rows):
    # Training uses only the texts. Evaluation reads the real graph's goal row.
    chunks = []
    output = policy.net.get_outputs()[1].name
    ordered = sorted(range(len(rows)), key=lambda i: len(rows[i]["goal"]))
    for i in range(0, len(rows), 32):
        indices = ordered[i : i + 32]
        pieces = policy.tokenizer.encode_batch([rows[j]["goal"] for j in indices])
        args = {
            "ids": np.asarray([p.ids for p in pieces], dtype=np.int64),
            "mask": np.asarray([p.attention_mask for p in pieces], dtype=np.int64),
            "features": np.zeros((len(indices), FEATURES), dtype=np.float32),
            "counts": np.array([1], dtype=np.int64),
        }
        chunks.append(policy.net.run([output], args)[0])
    return np.concatenate(chunks)[np.argsort(ordered)].astype(np.float64)


def train():
    hold_train.selected()
    plan = manifest()
    DEST.mkdir(mode=0o700)
    (DEST / "plan.json").write_text(json.dumps(plan, indent=2))
    policy = Entry(BASE / "portable")
    rows = list(hold_data.examples("train"))
    dev = list(hold_data.examples("dev"))
    x = encode(policy, rows)
    mean = x.mean(axis=0)
    x -= mean
    y = np.asarray([float(r["target"] is None) for r in rows])
    labels = np.asarray([r["target"] is None for r in dev])
    v = np.stack([forward(policy, r)[1] for r in dev])
    print("Encoded", x.shape, v.shape, flush=True)
    gram = x.T @ x
    rhs = x.T @ (y - y.mean())
    candidates = []
    for alpha in (0.1, 1, 10, 100):
        w = np.linalg.solve(gram + np.eye(x.shape[1]) * alpha, rhs)
        b = float(y.mean() - mean @ w)
        values = v @ w + b
        for step in range(2, 19):
            threshold = step / 20
            missed = int(((values < threshold) & labels).sum())
            refused = int(((values >= threshold) & ~labels).sum())
            cost = (4 * missed + refused, missed, refused, abs(threshold - 0.5), -alpha)
            candidates.append(
                (
                    cost,
                    {
                        "coefficients": w.tolist(),
                        "bias": b,
                        "alpha": alpha,
                        "threshold": threshold,
                        "cost": cost,
                    },
                )
            )
    best = min(candidates, key=lambda p: p[0])[1]
    (DEST / "model.json").write_text(json.dumps(best))
    with (DEST / "freeze.json").open("x") as f:
        json.dump({n: digest(DEST / n) for n in ("plan.json", "model.json")}, f)
    print("Selection", best["cost"], best["alpha"], best["threshold"], flush=True)


def selected():
    if manifest() != json.loads((DEST / "plan.json").read_text()):
        raise ValueError("Changed prompts or model")
    for f, sha in json.loads((DEST / "freeze.json").read_text()).items():
        if digest(DEST / f) != sha:
            raise ValueError("Changed selection")
    model = json.loads((DEST / "model.json").read_text())
    model["coefficients"] = np.asarray(model["coefficients"])
    return model


def score():
    lexical = hold_train.selected()
    model = selected()
    policy = Entry(BASE / "portable")
    dest = DEST / "held.json"
    if dest.exists():
        raise FileExistsError(dest)
    predictions = []
    for r in requests():
        public = {k: r[k] for k in ("app", "goal", "rows")}
        proposal, v = forward(policy, public)
        word = withhold(r["goal"], proposal, lexical)
        semantic = veto(proposal, v, model)
        predictions.append(
            {
                "id": r["id"],
                "target": r["target"],
                "base": proposal["prediction"],
                "word": word["prediction"],
                "semantic": semantic["prediction"],
            }
        )
    with dest.open("x") as output:
        json.dump(predictions, output)
    for mode in ("base", "word", "semantic"):
        active = [r for r in predictions if r["target"] is not None]
        print(
            mode,
            "correct",
            sum(r[mode] == r["target"] for r in active),
            len(active),
            "wrong",
            sum(r[mode] not in (r["target"], None) for r in active),
            "unwanted",
            sum(r["target"] is None and r[mode] is not None for r in predictions),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("train", "score"))
    if p.parse_args().mode == "train":
        train()
    else:
        score()
