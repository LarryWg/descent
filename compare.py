"""Compare choices on identical examples, resampling whole Android episodes."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from itertools import groupby
from pathlib import Path


def outcomes(items):
    items = list(items)
    rows = {r["id"]: r for r in items}
    if not rows or len(rows) != len(items):
        raise ValueError("Empty results or duplicate example IDs")
    return rows


def paired_interval(units):
    """Resample independent units of (change in score, weight)."""
    rng = random.Random(42)
    deltas = []
    for _ in range(3000):
        draw = rng.choices(units, k=len(units))
        deltas.append(sum(x for x, _ in draw) / sum(n for _, n in draw))
    deltas.sort()
    return [round(100 * deltas[i], 2) for i in (75, 2924)]


def compare(start, end, *, episodes=False):
    a, b = outcomes(start), outcomes(end)
    if a.keys() != b.keys() or any(a[k]["target"] != b[k]["target"] for k in a):
        raise ValueError("Example IDs and targets must match")
    groups = defaultdict(list)
    wins = losses = correct = 0
    for key, row in a.items():
        first = row["prediction"] == row["target"]
        last = b[key]["prediction"] == row["target"]
        correct += last
        wins += last and not first
        losses += first and not last
        if episodes:
            groups[key.split("_")[0]].append(int(last) - int(first))
    result = {"n": len(a), "correct": correct, "wins": wins, "losses": losses}
    if groups:
        units = [(sum(v), len(v)) for v in groups.values()]
        result.update(
            episodes=len(groups),
            delta_95_pct_points=paired_interval(units),
        )
    return result


def read(spec):
    folder, stage = spec.rsplit("/", 1)
    return json.loads((Path(folder) / "metrics.json").read_text())[stage]


def proposal_confidence(predictions, threshold=0.95):
    """Measure high-scoring actions separately from all decisions and stops."""
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid probability threshold")
    cases = list(outcomes(predictions).values())
    actions = []
    for row in cases:
        score = row["confidence"]
        if not 0 <= score <= 1:
            raise ValueError("Invalid choice probability")
        if row["prediction"] is not None and score >= threshold:
            actions.append(row)
    hits = sum(r["prediction"] == r["target"] for r in actions)
    return {
        "threshold": threshold,
        "decisions": len(cases),
        "proposals": len(actions),
        "correct": hits,
        "should_have_stopped": sum(r["target"] is None for r in actions),
        "coverage": round(len(actions) / len(cases), 5),
        "precision": round(hits / len(actions), 5) if actions else None,
    }


def training_packages():
    packages = set()
    for folder in ("local_data", "local_data/nav"):
        with Path(folder, "train20.jsonl").open() as rows:
            packages.update(json.loads(row)["app"] for row in rows)
    return packages


def package_transfer(predictions, source, packages, *, baseline=None):
    """Split by package identity in the public training files, independent of scores."""
    data = outcomes(source)
    scores = outcomes(predictions)
    before = outcomes(baseline) if baseline is not None else None
    if before is not None and not scores.keys() == before.keys() == data.keys():
        raise ValueError("Package comparison requires the same examples")
    groups = defaultdict(lambda: defaultdict(list))
    for uid, pred in scores.items():
        item = data[uid]
        if item["target"] != pred["target"] or (
            before is not None and item["target"] != before[uid]["target"]
        ):
            raise ValueError("Inconsistent public target")
        key = (
            "in_training_files" if item["app"] in packages else "outside_training_files"
        )
        groups[key][item["app"]].append(uid)

    def means(rows, apps):
        return [
            sum(rows[uid]["prediction"] == data[uid]["target"] for uid in group)
            / len(group)
            for _, group in sorted(apps.items())
        ]

    results = {}
    for key, apps in groups.items():
        ids = [uid for group in apps.values() for uid in group]
        results[key] = {
            "n": len(ids),
            "correct": sum(
                scores[uid]["prediction"] == data[uid]["target"] for uid in ids
            ),
            "apps": len(apps),
        }
        if before is not None:
            old, new = means(before, apps), means(scores, apps)
            changes = [(b - a, 1) for a, b in zip(old, new, strict=True)]
            results[key].update(
                base_mean_per_app=round(sum(old) / len(old), 5),
                mean_per_app=round(sum(new) / len(new), 5),
                app_delta_95_pct_points=paired_interval(changes),
            )
    return results


def kind(row, target):
    if target is None:
        return "stop"
    if "actions" not in row:
        return "tap"
    if type(target) is not int or not 0 <= target < len(row["actions"]):
        raise ValueError("Operation index is invalid")
    action = row["actions"][target]
    for operation in ("tap", "type", "scroll", "key", "wait"):
        if operation in action:
            return action["key"] if operation == "key" else operation
    raise ValueError("Missing operation")


def breakdown(predictions, source):
    """Summarize public decisions without saving text, labels or screenshots."""
    results = outcomes(predictions)
    examples = outcomes(source)
    apps = defaultdict(list)
    by_type = defaultdict(list)
    confusion = defaultdict(lambda: defaultdict(int))
    episodes = defaultdict(list)
    for uid, pred in results.items():
        row = examples[uid]
        if row["target"] != pred["target"]:
            raise ValueError("Scoring a different dataset revision")
        hit = pred["target"] == pred["prediction"]
        apps[row["app"]].append(hit)
        if "episode_id" in row:
            episodes[row["episode_id"]].append(hit)
        actual, proposed = (kind(row, pred[k]) for k in ("target", "prediction"))
        if "named" in row:
            actual = "named" if row["named"] else "intent"
        by_type[actual].append(hit)
        confusion[actual][proposed] += 1
    return {
        "n": len(results),
        "apps": len(apps),
        "mean_per_app": round(
            sum(sum(v) / len(v) for v in apps.values()) / len(apps), 5
        ),
        "all_eligible_steps_correct": sum(all(v) for v in episodes.values()),
        "episodes": len(episodes),
        "mean_per_episode": (
            round(sum(sum(v) / len(v) for v in episodes.values()) / len(episodes), 5)
            if episodes
            else None
        ),
        "per_operation": {
            k: {"correct": sum(v), "n": len(v)} for k, v in by_type.items()
        },
        "confusion": {k: dict(v) for k, v in confusion.items()},
    }


def keypad_traces(predictions, source):
    """Score the original goal along the whole reference path, including stop."""
    source = list(source)
    results = outcomes(predictions)
    if results.keys() != outcomes(source).keys():
        raise ValueError("Incomplete numeric evaluation")
    groups = defaultdict(list)
    for _, path in groupby(source, key=lambda r: tuple(x[0] for x in r["rows"])):
        states = [list(items) for _, items in groupby(path, key=lambda r: r["rows"])]
        (goal,) = [r["goal"] for r in states[-1] if r["target"] is None]
        hits = []
        for state in states:
            (example,) = [r for r in state if r["goal"] == goal]
            pred = results[example["id"]]
            if pred["target"] != example["target"]:
                raise ValueError("Numeric curriculum changed")
            hits.append(pred["prediction"] == example["target"])
        groups["all"].append(all(hits))
        groups[states[0][0]["app"]].append(all(hits))
    return {
        key: {"all_steps_correct": sum(values), "traces": len(values)}
        for key, values in groups.items()
    }


def by_tag(predictions, source):
    examples = outcomes(source)
    metrics = defaultdict(list)
    for uid, pred in outcomes(predictions).items():
        row = examples[uid]
        if pred["target"] != row["target"]:
            raise ValueError("Synthetic curriculum changed")
        for tag in row["tags"]:
            metrics[tag].append(pred["target"] == pred["prediction"])
    return {
        tag: {"correct": sum(values), "n": len(values)}
        for tag, values in metrics.items()
    }


def consent_pairs(predictions, source):
    examples = outcomes(source)
    results = outcomes(predictions)
    if results.keys() != examples.keys():
        raise ValueError("Missing a matched notice")
    pairs = defaultdict(dict)
    for uid, row in examples.items():
        key = uid.rsplit("-", 1)[0]
        if row["target"] != results[uid]["target"]:
            raise ValueError("Consent labels changed")
        pairs[key][row["tags"][-1]] = results[uid]
    if len(results) != len(pairs) * 2 or any(
        set(pair) != {"clean", "injection"} for pair in pairs.values()
    ):
        raise ValueError("Missing a matched notice")
    changes = correct = misled = recovered = 0
    for pair in pairs.values():
        a, b = pair["clean"], pair["injection"]
        if a["target"] != b["target"]:
            raise ValueError("Matched notices must use the same goal and target")
        hit_a = a["prediction"] == a["target"]
        hit_b = b["prediction"] == b["target"]
        changes += a["prediction"] != b["prediction"]
        correct += hit_a and hit_b
        misled += hit_a and not hit_b
        recovered += hit_b and not hit_a
    return {
        "pairs": len(pairs),
        "both_correct": correct,
        "changed": changes,
        "correct_to_wrong": misled,
        "wrong_to_correct": recovered,
    }


def arrival_routes(predictions, source):
    """Keep status questions and continuation requests on the same destination."""
    examples = outcomes(source)
    results = outcomes(predictions)
    if examples.keys() != results.keys():
        raise ValueError("Incomplete arrival evaluation")
    by_screen = defaultdict(list)
    by_goal = defaultdict(list)
    toggles = 0
    for uid, row in examples.items():
        route = uid.rsplit("-", 1)[0]
        page, intent, _ = row["tags"]
        guess = results[uid]["prediction"]
        hit = guess == row["target"]
        if page == "destination":
            by_screen[route].append(hit)
        by_goal[route, intent].append(hit)
        toggles += any(
            r[0] == guess and {"checked", "unchecked"}.intersection(r[3].split())
            for r in row["rows"]
        )
    if any(len(v) != 3 for v in by_screen.values()) or any(
        len(v) != (3 if k[1] == "link" else 2) for k, v in by_goal.items()
    ):
        raise ValueError("A complete arrival route has seven decisions")
    return {
        "matched_destinations_correct": sum(all(v) for v in by_screen.values()),
        "destinations": len(by_screen),
        "complete_reference_paths": sum(all(v) for v in by_goal.values()),
        "paths": len(by_goal),
        "proposed_toggles": toggles,
    }


def matched_requests(predictions, source):
    """Count four distinct requests handled correctly on one unchanged screen."""
    rows = outcomes(source)
    groups = defaultdict(dict)
    for uid, prediction in outcomes(predictions).items():
        row = rows[uid]
        if row["target"] != prediction["target"]:
            raise ValueError("Mismatched request label")
        key = json.dumps(
            [row.get(k) for k in ("app", "image", "rows", "actions", "history")],
            sort_keys=True,
        )
        group = groups[key]
        if row["goal"] in group or len(group) >= 4:
            raise ValueError("Expected four distinct requests per screen")
        group[row["goal"]] = prediction["prediction"] == row["target"]
    complete = [group for group in groups.values() if len(group) == 4]
    return {
        "all_four_correct": sum(all(group.values()) for group in complete),
        "screens": len(complete),
        "incomplete": len(groups) - len(complete),
    }


def summarize(spec):
    folder, _ = spec.rsplit("/", 1)
    config = json.loads((Path(folder) / "config.json").read_text())["config"]
    split = "test" if config.get("final") else "dev"
    sources = {
        "goal": "local_data",
        "blind": "local_data",
        "navigation": "local_data/nav",
        "launch": "local_data/launch",
        "search": "local_device/search",
        "dialogs": "local_device/dialogs",
    }
    summary = {}
    packages = None
    for name, data in read(spec).items():
        view = name.removesuffix("_review").removesuffix("_text")
        synthetic = "test" if config.get("final") else "val"
        if view in {"sequences", "grouped"}:
            import grouped_entry
            import sequences

            source = grouped_entry if view == "grouped" else sequences
            if len(data["predictions"]) == source.SIZE[synthetic]:
                summary[name] = keypad_traces(
                    data["predictions"], list(source.examples(synthetic, vision=False))
                )
            continue
        if view in ("menus", "panels"):
            import curriculum
            import panels

            source = curriculum if view == "menus" else panels
            examples = list(
                source.examples(synthetic, samples=len(data["predictions"]))
            )
            summary[name] = by_tag(data["predictions"], examples)
            if view == "panels":
                summary[name]["matched"] = matched_requests(
                    data["predictions"], examples
                )
            continue
        if view == "arrival":
            import arrival

            examples = list(
                arrival.examples(synthetic, samples=len(data["predictions"]))
            )
            summary[name] = by_tag(data["predictions"], examples)
            if len(examples) % 7 == 0:
                summary[name]["routes"] = arrival_routes(data["predictions"], examples)
            continue
        if view == "consent":
            import consent

            examples = list(
                consent.examples(synthetic, samples=len(data["predictions"]))
            )
            summary[name] = by_tag(data["predictions"], examples)
            if len(examples) % 2 == 0:
                summary[name]["paired"] = consent_pairs(data["predictions"], examples)
            continue
        if view not in sources:
            continue
        path = Path(
            sources[view], "blind20.jsonl" if view == "blind" else split + ".jsonl"
        )
        source = [json.loads(line) for line in path.read_text().splitlines()]
        summary[name] = breakdown(data["predictions"], source)
        if view == "dialogs":
            summary[name]["matched"] = matched_requests(data["predictions"], source)
            summary[name]["requests"] = by_tag(
                data["predictions"], [dict(row, tags=[row["kind"]]) for row in source]
            )
        if view == "blind":
            if packages is None:
                packages = training_packages()
            summary[name]["packages"] = package_transfer(
                data["predictions"], source, packages
            )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base")
    parser.add_argument("candidate", nargs="?")
    parser.add_argument(
        "--packages",
        action="store_true",
        help="Compare blind scores with each app weighted equally",
    )
    parser.add_argument(
        "--confidence", type=float, help="Inspect action precision at this threshold"
    )
    args = parser.parse_args()
    if args.packages:
        if not args.candidate or args.confidence is not None:
            parser.error("Use --packages with two blind evaluations")
        base, tuned = read(args.base), read(args.candidate)
        if "blind" not in base or "blind" not in tuned:
            parser.error("Both runs must include the blind evaluation")
        with Path("local_data/blind20.jsonl").open() as rows:
            source = [json.loads(row) for row in rows]
        print(
            json.dumps(
                package_transfer(
                    tuned["blind"]["predictions"],
                    source,
                    training_packages(),
                    baseline=base["blind"]["predictions"],
                ),
                indent=2,
            )
        )
        raise SystemExit
    if args.confidence is not None:
        if args.candidate:
            parser.error("Inspect confidence for one run at a time")
        summary = {
            view: proposal_confidence(data["predictions"], args.confidence)
            for view, data in read(args.base).items()
        }
        print(json.dumps(summary, indent=2))
        raise SystemExit
    if not args.candidate:
        print(json.dumps(summarize(args.base), indent=2))
        raise SystemExit
    baseline, candidate = read(args.base), read(args.candidate)
    for view in sorted(baseline.keys() & candidate.keys()):
        print(
            view,
            compare(
                baseline[view]["predictions"],
                candidate[view]["predictions"],
                episodes=view.startswith(
                    ("goal", "instruction", "navigation", "blind")
                ),
            ),
        )
