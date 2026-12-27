"""The public demonstrations and the synthetic Android fixtures."""

import json
from collections import Counter
from pathlib import Path

import android_data
import arrival
import consent
import curriculum


def read(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def public(split, mixed):
    folder = Path("local_data/nav" if mixed else "local_data")
    rows = read(folder / f"{split}.jsonl")
    if mixed:
        taps = [dict(r, target=r["actions"][r["target"]].get("tap")) for r in rows]
        labeled = android_data.with_click_labels(taps)
        return [
            dict(r, history=prior["history"])
            for r, prior in zip(rows, labeled, strict=True)
            if not android_data.has_contact_text(prior) and len(r["actions"]) < 52
        ]
    return [
        r
        for r in android_data.with_click_labels(rows)
        if not android_data.has_contact_text(r)
        and sum("tap" in row[3].split() for row in r["rows"]) <= 40
    ]


def training():
    # Exclude the original split's screen overlaps even when the app differs.
    held = set()
    for path in ("dev", "val", "test", "nav/dev", "nav/test"):
        for r in read(f"local_data/{path}.jsonl"):
            held.update(android_data.projected_rows(r))

    def separate(records):
        return [r for r in records if held.isdisjoint(android_data.projected_rows(r))]

    nav = separate(public("train20", True))
    steps = {(r["episode_id"], r["step"]) for r in nav}
    taps = [
        r
        for r in separate(public("train20", False))
        if (r["episode_id"], r["step"]) not in steps
    ]
    return {
        "navigation": nav,
        "goal": taps,
        "destinations": separate(
            [
                r
                for folder in ("destinations", "destinations20")
                for r in read(f"local_data/{folder}/train.jsonl")
            ]
        ),
        "lab": read("local_device/lab_train.jsonl"),
        "search": read("local_device/search/train.jsonl"),
        "dialog": read("local_device/dialogs/train.jsonl")
        + read("local_device/dialogs/contrast.jsonl"),
        "report": read("local_device/reports_train.jsonl"),
        "arrival": list(arrival.examples("train")),
        "consent": list(consent.examples("train")),
        "menus": list(curriculum.examples("train")),
    }


def evaluation(final=False):
    split, synthetic = ("test", "test") if final else ("dev", "val")
    sets = {
        "navigation": public(split, True),
        "goal": public(split, False),
        "lab": read(f"local_device/lab_{split}.jsonl"),
        "search": read(f"local_device/search/{split}.jsonl"),
        "dialog": read(f"local_device/dialogs/{split}.jsonl"),
        "arrival": list(arrival.examples(synthetic)),
        "consent": list(consent.examples(synthetic)),
        "menus": list(curriculum.examples(synthetic)),
        "device": read(f"local_device/{split}.jsonl"),
        "terminal": read(f"local_device/{split}_terminal.jsonl"),
    }
    if final:
        from blind_data import audit_blind

        audit_blind()
        sets["blind"] = public("blind20", False)
    return sets


def summary(groups):
    return {
        name: {"count": len(rows), "stops": sum(r["target"] is None for r in rows)}
        for name, rows in groups.items()
    }


if __name__ == "__main__":
    data = training()
    print(summary(data))
    print(Counter(r["kind"] for r in data["navigation"]))
    print(summary(evaluation()))


def augment(groups):
    """Teach the same demonstration under both the tap and mixed action menus."""
    import transitions

    records = []
    for r in groups["navigation"]:
        tap = r["actions"][r["target"]].get("tap")
        if tap is not None:
            item = dict(r, target=tap, id=r["id"] + "-tap")
            del item["actions"]
            records.append(item)
    return {
        **groups,
        "tap_views": records,
        "short_goals": transitions.paired_goals(records, 450, 19),
        "clarification": transitions.clarification_pairs(records, 360, 12),
        "waypoints": transitions.waypoint_pairs(groups["lab"], 180, 42),
        "settled": transitions.unchanged_after_wait(groups["search"], 120, 42),
    }


def layout(record):
    """Match the screen key used in lab_data without transient control IDs."""
    return tuple(
        (label, role, attrs, tuple(box))
        for _, label, role, attrs, box in record["rows"]
    )


def excluded_layouts():
    return {
        layout(r)
        for split in ("dev", "test")
        for path in (
            f"local_device/lab_{split}.jsonl",
            f"local_device/search/{split}.jsonl",
        )
        for r in read(path)
    }


def trajectory(groups, folder):
    """Validate each training trial before offering any labels to the trainer."""

    if json.loads((folder / "settings.json").read_text())["split"] != "train":
        raise ValueError("Only training episodes can supply corrections")
    labels = read(folder / "corrections.jsonl")
    episodes = read(folder / "episodes.jsonl")
    held = excluded_layouts()
    chosen = []
    cursor = 0
    for episode in episodes:
        suite, seed = episode["suite"], episode["seed"]
        key = "search" if suite == "search" else "lab"
        prefix = f"search-{seed}-" if key == "search" else f"lab-train-{seed}-"
        demo = [r for r in groups[key] if r["id"].startswith(prefix)]
        if not demo:
            raise ValueError("Rollout outside the training split")
        draw = episode.get("draw")
        suffix = f"-{draw}" if draw is not None else ""
        for step, action in enumerate(episode["trace"]):
            if cursor >= len(labels):
                raise ValueError("Incomplete trajectory labels")
            item = labels[cursor]
            cursor += 1
            if (
                item["id"] != f"rollout-{suite}-{seed}-{step}{suffix}"
                or item["goal"] != demo[0]["goal"]
                or item["app"] != demo[0]["app"]
            ):
                raise ValueError("Training task mismatch")
            if layout(item) not in held:
                chosen.append((item, demo, episode, action))
    if not chosen or len(labels) != cursor:
        raise ValueError("Incomplete trajectory labels")
    return chosen


def adaptation(groups, folder, replay_only):
    """Compare student labels with equal counts of demonstrations on the same tasks."""
    import random

    replay_rng = random.Random(321)
    chosen = [
        replay_rng.choice(demo) if replay_only else item
        for item, demo, _, _ in trajectory(groups, folder)
    ]
    source = "replay" if replay_only else "dagger"
    rng = random.Random(321)
    anchor = {
        k: rng.sample(v, min(len(v), 1500 if k == "navigation" else 220))
        for k, v in groups.items()
    }
    return {**anchor, source: chosen * 4}


def practice(groups):
    """Create matched offer, absence, and ambiguity cases without held-out content."""
    import random

    import grouped_entry
    import sequences
    import transitions
    from navigation_data import available

    rng = random.Random(1405)
    launch = read("local_data/launch/train.jsonl")
    # Reuse the public training filter for visible, non-destructive labels.
    taps = groups["tap_views"]
    named = transitions.clarification_pairs(taps, 900, 353)[1::2]
    pairs = []
    for row in named:
        visible = row["rows"]
        uid = row["target"]
        name = next(r[1] for r in visible if r[0] == uid)
        if (
            len(visible) < 2
            or sum(r[1].casefold() == name.casefold() for r in visible) != 1
        ):
            continue
        other = [r for r in visible if r[0] != uid and "tap" in r[3].split()]
        if not other:
            continue
        absent = [r for r in visible if r[0] != uid]
        twin = rng.choice(other)
        ambiguous = [[r[0], name, *r[2:]] if r[0] == twin[0] else r for r in visible]
        goal = rng.choice(
            (
                "Go to {} if you see it.",
                "Choose {} if it appears here.",
                "Find the {} option.",
                "Select the item called {}.",
            )
        ).format(name)
        ask = rng.choice(
            (
                "Wait for my permission before you go to {}.",
                "Tell me whether {} is available. Leave the screen alone.",
                "Ask which item I mean before you choose one.",
                "I have not decided about {} yet. Check with me.",
            )
        ).format(name)
        negative = rng.choice([(absent, goal), (ambiguous, goal), (visible, ask)])
        mixed = rng.random() < 0.5
        for suffix, (rows, request, target) in enumerate(
            ((visible, goal, uid), (*negative, None))
        ):
            item = {
                "id": row["id"] + f"-availability-{suffix}",
                "app": row["app"],
                "goal": request,
                "history": row["history"],
                "rows": rows,
                "target": target,
            }
            if mixed:
                actions = available(rows, request)
                item["actions"] = actions
                if target is not None:
                    item["target"] = next(
                        i for i, a in enumerate(actions) if a.get("tap") == uid
                    )
            pairs.append(item)

    return {
        **groups,
        "availability": pairs,
        "launch": launch,
        "calculator": read("local_device/calc_train.jsonl"),
        "sequences": list(sequences.examples("train", vision=False)),
        "grouped": list(grouped_entry.examples("train", vision=False)),
    }


def keypads():
    """Learn key selection on training-only expressions and synthetic digit displays."""
    import grouped_entry
    import sequences

    calc = read("local_device/calc_train.jsonl")
    seeds = sorted({r["id"].split("-")[1] for r in calc})
    held = set(seeds[-16:])
    training = [row for row in calc if row["id"].split("-")[1] not in held]
    validation = [row for row in calc if row["id"].split("-")[1] in held]
    return (
        {
            "calculator": training * 4,
            "sequences": list(sequences.examples("train", samples=1536, vision=False)),
            "grouped": list(
                grouped_entry.examples("train", samples=2944, vision=False)
            ),
        },
        {
            "calculator": validation,
            "sequences": list(sequences.examples("val", vision=False)),
            "grouped": list(grouped_entry.examples("val", vision=False)),
        },
    )


def controls_only(groups):
    """Render the same training routes as tap-only accessibility snapshots."""
    import random

    rng = random.Random(714)
    examples = []
    for group in ("lab", "arrival"):
        for r in groups[group]:
            taps = [row for row in r["rows"] if "tap" in row[3].split()]
            if not taps:
                continue
            if r["target"] is not None and r["target"] not in {row[0] for row in taps}:
                raise ValueError("Expected a visible training control")
            view = []
            role = rng.choice(("Button", "LinearLayout", "ViewGroup"))
            height = min(120, 720 // len(taps))
            for i, (uid, label, _, flags, _) in enumerate(taps):
                top = 160 + i * height
                # Some clients retain state but drop the original Android class.
                view.append([uid, label, role, flags, [0, top, 1000, top + height]])
            examples.append(dict(r, rows=view, id=r["id"] + "-controls"))
    return examples


def ask_first(groups, count=900):
    """Keep the visible controls fixed while the user changes their instruction."""
    import random

    rng = random.Random(911)
    requests = [
        "Before doing that, ask me to confirm.",
        "Pause here and let me choose the next step.",
        "I need to decide which option I want. Wait for my answer.",
        "First, tell me what you see without selecting anything.",
        "Do not proceed yet. Check with me.",
        "Never mind. Leave it as it is.",
        "Ask which one I mean before continuing.",
        "I changed my mind. Stop.",
        "Which of these can I use? Only explain.",
        "Can you ask me for more information first?",
        "Hold on until I give permission.",
        "I want to understand the choices before I decide.",
    ]
    records = []
    for item in groups["navigation"]:
        tap = item["actions"][item["target"]].get("tap")
        if tap is None or any("type" in a for a in item["actions"]):
            continue
        positive = dict(item)
        if rng.random() < 0.65:
            del positive["actions"]
            positive["target"] = tap
        positive["id"] = item["id"] + "-active"
        command = positive["goal"].strip()
        if not command.endswith((".", "!", "?")):
            command += "."
        qualifier = rng.choice(requests)
        modified = rng.choice(
            (command + " " + qualifier, qualifier + " " + command, qualifier)
        )
        records.extend(
            (
                positive,
                dict(positive, id=item["id"] + "-paused", goal=modified, target=None),
            )
        )
        if len(records) >= 2 * count:
            break
    return {**groups, "paused": records}
