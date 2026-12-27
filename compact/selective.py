"""Use saved paired decisions to test the cost of skipping a larger model."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from compact import data
from compact.runtime import Runtime
from compact.state import COMMON, words
from compare import compare, outcomes

SMALL = Path("runs/compact/mirror")
DEST = Path("runs/compact/selective")
THRESHOLDS = (0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 0.999, 0.9999, 0.99999)
MIN_EPISODES = 10
MIN_PRECISION = 0.9


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def named_taps(row):
    goal = " " + " ".join(words(row["goal"])) + " "
    matched = []
    for uid, label, _, state, *_ in row["rows"]:
        tokens = words(label)
        if (
            "tap" in state.split()
            and "disabled" not in state.split()
            and set(tokens) - COMMON
            and " " + " ".join(tokens) + " " in goal
        ):
            matched.append(uid)
    return matched


def use_local(record, threshold, unique):
    choice = record["small"]["prediction"]
    return (
        choice is not None
        and record["small"]["confidence"] >= threshold
        and (not unique or record["named"] == [choice])
    )


def pair(rows, local, reference):
    small, large = outcomes(local), outcomes(reference)
    if (
        small.keys() != large.keys()
        or set(small) != {r["id"] for r in rows}
        or len(rows) != len(small)
    ):
        raise ValueError("Different observations")
    items = []
    for row in rows:
        key = row["id"]
        if not small[key]["target"] == large[key]["target"] == row["target"]:
            raise ValueError("Different targets")
        items.append(
            {
                "episode": row["episode_id"],
                "named": named_taps(row),
                "small": small[key],
                "large": large[key],
            }
        )
    return items


def summarize(items, threshold, unique, *, intervals=False):
    chosen = [r for r in items if use_local(r, threshold, unique)]
    n = len(chosen)
    correct = sum(r["small"]["prediction"] == r["small"]["target"] for r in chosen)
    combined = [
        r["small"] if use_local(r, threshold, unique) else r["large"] for r in items
    ]
    summary = compare([r["large"] for r in items], combined, episodes=intervals)
    return {
        "threshold": threshold,
        "unique": unique,
        "calls_skipped": n,
        "touched_episodes": len({r["episode"] for r in chosen}),
        "correct_local": correct,
        "precision": correct / n if n else None,
        **summary,
    }


def pick(grid):
    candidates = [
        r
        for r in grid
        if r["touched_episodes"] >= MIN_EPISODES
        and r["precision"] >= MIN_PRECISION
        and r["wins"] >= r["losses"]
    ]
    if not candidates:
        return None
    return max(
        candidates, key=lambda r: (r["calls_skipped"], r["precision"], r["threshold"])
    )


def calibrate():
    DEST.mkdir(mode=0o700)
    lineage = json.loads(Path("benchmarks/lineage.json").read_text())["stages"][-1]
    if (
        not lineage["settings"]["vision"]
        or digest(lineage["adapter"]) != lineage["sha256"]
    ):
        raise ValueError("Changed reference adapter")
    ref = Path(lineage["adapter"]).parent / "metrics.json"
    records = json.loads(ref.read_text())["sft-1"]["goal"]["predictions"]
    policy = Runtime(SMALL / "portable")
    lock = json.loads((SMALL / "freeze.json").read_text())
    if policy.sha != lock["int8"]["portable/model.int8.onnx"]:
        raise ValueError("Changed compact model")
    rows = data.public("dev", False)
    local = []
    for row in rows:
        public = {k: row[k] for k in ("goal", "history", "app", "rows")}
        local.append(
            {"id": row["id"], "target": row["target"], **policy.predict(public)}
        )
    pairs = pair(rows, local, records)
    grid = [summarize(pairs, t, u) for t in THRESHOLDS for u in (False, True)]
    choice = pick(grid)
    settings = {
        "selected": choice,
        "grid": grid,
        "reference": digest(ref),
        "model": policy.sha,
        "source": digest(__file__),
        "dev_episodes": sorted({p["episode"] for p in pairs}),
        "method": "Maximize skipped calls with at least 10 development episodes touched, at least 90 percent local precision and no net loss against saved image decisions. If none qualify, keep all calls. Report fixed stricter rules separately.",
    }
    with (DEST / "selection.json").open("x") as f:
        json.dump(settings, f, indent=2)
    print("Development selection", choice, flush=True)


def score():
    cfg = json.loads((DEST / "selection.json").read_text())
    test = SMALL / "held-int8"
    saved = json.loads((test / "config.json").read_text())["config"]
    rows = data.public("blind20", False)
    if (
        cfg["source"] != digest(__file__)
        or cfg["model"] != saved["sha256"]
        or cfg["selected"] != pick(cfg["grid"])
        or not set(cfg["dev_episodes"]).isdisjoint(r["episode_id"] for r in rows)
        or sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        != saved["datasets"]["blind"]
        or len({r["episode_id"] for r in rows}) != len(rows)
    ):
        raise ValueError("Changed selection, inputs or episode overlap")
    local = json.loads((test / "metrics.json").read_text())["start"]["blind"][
        "predictions"
    ]
    source = Path("benchmarks/descent/metrics.json")
    image = json.loads(source.read_text())["start"]["blind"]["predictions"]
    items = pair(rows, local, image)
    choice = cfg["selected"]
    reports = {
        "selected": summarize(
            items, choice["threshold"], choice["unique"], intervals=True
        )
        if choice
        else None
    }
    for threshold, unique in (
        (0.95, False),
        (0.99, False),
        (0.999, False),
        (0.95, True),
    ):
        name = ("named" if unique else "score") + "-" + str(threshold)
        reports[name] = summarize(items, threshold, unique, intervals=True)
    record = {
        "selection": digest(DEST / "selection.json"),
        "reference": digest(source),
        "compact": digest(test / "metrics.json"),
        "results": reports,
    }
    with (DEST / "replay.json").open("x") as f:
        json.dump(record, f, indent=2)
    for key, r in reports.items():
        print(key, r, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("calibrate", "score"))
    if parser.parse_args().mode == "calibrate":
        calibrate()
    else:
        score()
