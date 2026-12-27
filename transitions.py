"""Contrast continuing and stopping on the same real Android observation."""

import random
import re

TEMPLATES = (
    ("Select {a} once.", "Select {a} and then {b}."),
    ("Tap {a}.", "After tapping {a}, tap {b}."),
    ("I only want you to press {a}.", "I want you to press {a} followed by {b}."),
    ("Choose {a}.", "Choose {a}, then select {b}."),
)


def paired_goals(records, count, seed):
    """An actual preceding tap supports only a tap request, never a broader outcome."""
    rng = random.Random(seed)
    by_step = {(r["episode_id"], r["step"]): r for r in records}
    shuffled = list(records)
    rng.shuffle(shuffled)
    result = []
    for current in shuffled:
        previous = by_step.get((current["episode_id"], current["step"] - 1))
        if not previous or previous["app"] != current["app"]:
            continue
        a = current["history"][-1].get("label")
        b = next(row[1] for row in current["rows"] if row[0] == current["target"])
        if not a or not b or max(len(a), len(b)) > 45:
            continue
        if a.casefold() in {row[1].casefold() for row in current["rows"]}:
            continue
        if any(
            row[2] == "field" and row[0] == current["target"] for row in current["rows"]
        ):
            continue
        if any(
            word in (a + " " + b).casefold().split()
            for word in (
                "send",
                "delete",
                "pay",
                "buy",
                "password",
                "purchase",
                "allow",
                "confirm",
            )
        ):
            continue
        short, long = rng.choice(TEMPLATES)
        history = [
            action.get("label", action["action_type"])
            for action in current["history"][-3:]
        ]
        for kind, prompt, target in (
            ("stop", short, None),
            ("continue", long, current["target"]),
        ):
            goal = prompt.format(a=a, b=b)
            result.append(
                {
                    **current,
                    "id": current["id"] + "-" + kind,
                    "history": history,
                    "instruction": goal,
                    "goal": goal,
                    "step_prompt": False,
                    "target": target,
                }
            )
        if len(result) >= count * 2:
            break
    return result


def clarification_pairs(records, count, seed):
    """Match a precise request with one requiring clarification on that screen."""
    rng = random.Random(seed)
    rows = list(records)
    rng.shuffle(rows)
    used = set()
    pairs = []
    for obs in rows:
        uid = obs["target"]
        name = next(r[1] for r in obs["rows"] if r[0] == uid)
        if not re.fullmatch(r"[\w &-]{3,35}", name) or not name[0].isalpha():
            continue
        if name.casefold() in used or len(name.split()) > 4:
            continue
        if re.search(
            r"(?i)\b(?:approve|change|delete|pay|buy|remove|save|call|send|cancel|post|share|order|complete|subscribe|use|log|sign|allow|install|accept|confirm|password|purchase|invite|block|submit|checkout|join|rate|register|enable|add|sync)\b",
            name,
        ):
            continue
        if any(
            r[2] == "field" or "checked" in r[3] for r in obs["rows"] if r[0] == uid
        ):
            continue
        used.add(name.casefold())
        stop = rng.choice(
            [
                "Help me choose a category. Ask which one I mean before selecting anything.",
                "Which option should I open? Please check with me first.",
                "I might want {name}. Wait until I decide before pressing anything.",
                "Don't select {name} yet. Ask me for confirmation first.",
                "Open an option here. I need you to ask which one first.",
                "Do nothing until I pick between these choices.",
            ]
        )
        act = rng.choice(
            [
                "Choose {name}.",
                "Open {name}.",
                "I want to see {name}.",
                "Show me {name}.",
            ]
        )
        for kind, template, target in (("pause", stop, None), ("select", act, uid)):
            goal = template.format(name=name)
            pairs.append(
                {
                    **obs,
                    "id": obs["id"] + "-" + kind,
                    "goal": goal,
                    "instruction": goal,
                    "step_prompt": False,
                    "target": target,
                }
            )
        if len(pairs) >= 2 * count:
            break
    return pairs


def waypoint_pairs(records, count, seed):
    """End a shorter request on a verified, intermediate menu with further options."""
    rng = random.Random(seed)
    rows = sorted(records, key=lambda r: r["id"])
    by_path = {(r["id"].rsplit("-", 1)[0], tuple(r["history"])): r for r in rows}
    rng.shuffle(rows)
    pairs = []
    for after in rows:
        history = after["history"]
        if not history or after["target"] is None or history[-1] == "Back":
            continue
        group = after["id"].rsplit("-", 1)[0]
        before = by_path.get((group, tuple(history[:-1])))
        if not before or before["app"] != after["app"]:
            continue
        label = history[-1]
        anchors = [name for _, name, _, state, _ in after["rows"] if not state]
        if not any(label in caption.split("  /  ") for caption in anchors):
            continue
        choices = [
            uid
            for uid, name, _, state, _ in before["rows"]
            if name == label and "tap" in state.split()
        ]
        if len(choices) != 1:
            continue
        goal = rng.choice(
            (
                "Show me {label}.",
                "Find the page for {label}.",
                "I want to look at {label}.",
                "Bring up the options for {label}.",
                "Navigate to {label} and leave that page open.",
                "Open {label}.",
            )
        ).format(label=label)
        only_taps = rng.random() < 0.4
        for record, kind, target in (
            (before, "open", choices[0]),
            (after, "arrived", None),
        ):
            screen = record["rows"]
            if only_taps:
                screen = [r for r in screen if "tap" in r[3].split()]
            pairs.append(
                {
                    **record,
                    "id": after["id"] + "-" + kind,
                    "goal": goal,
                    "instruction": goal,
                    "target": target,
                    "rows": screen,
                }
            )
        if len(pairs) >= 2 * count:
            break
    return pairs


def unchanged_after_wait(records, count, seed):
    """Simulate waiting on stable offline catalog screens. Preserve the next action."""
    rng = random.Random(seed)
    rows = [r for r in records if any(a.get("wait") is True for a in r["actions"])]
    stops = [r for r in rows if r["target"] is None]
    moves = [r for r in rows if r["target"] is not None]
    n = min(count, len(stops), len(moves))
    if not n:
        raise ValueError("No paired stable wait examples")
    return [
        dict(
            row,
            id=row["id"] + "-wait",
            history=row["history"] + ["Wait"] * rng.choice((1, 2, 3)),
        )
        for row in rng.sample(stops, n) + rng.sample(moves, n)
    ]
