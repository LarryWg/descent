"""Read-only Android reports with matching and mismatching grouping requests."""

import random
from copy import deepcopy

REPORTS = {
    "train": (
        ("Sky Journal", "kite flights", "wind speed", "launch site"),
        ("Glass House", "seedlings", "species", "pot size"),
        ("Paddle Diary", "kayak trips", "river", "distance"),
        ("Stargazer", "observations", "constellation", "telescope"),
        ("Loom Records", "weavings", "material", "pattern"),
        ("Trail Atlas", "hikes", "duration", "region"),
        ("Clay Studio", "kiln runs", "temperature", "glaze"),
        ("Tree Survey", "trees", "height", "park"),
    ),
    "val": (
        ("Canal Guide", "boat trips", "lock", "route"),
        ("Bug Diary", "insect sightings", "habitat", "family"),
    ),
    "test": (
        ("Reef Notes", "dives", "depth", "island"),
        ("Weather Ledger", "showers", "rainfall", "cloud type"),
    ),
}
PERIODS = ("this week", "this month", "today", "this year", "last season", "yesterday")


def examples(split="train", seed=42, samples=None):
    """Swap the visible selection while keeping the goals and tap IDs fixed."""
    rng = random.Random(f"panels-v1/{split}/{seed}")
    templates = (
        "Show me {topic} by {group} for {period}.",
        "Let me compare {topic} grouped by {group} for {period}.",
        "Can I see the breakdown of {topic} per {group} for {period}?",
    )
    n = 0
    for app, topic, first, second in REPORTS[split]:
        for period in PERIODS:
            title = topic.capitalize() + " report"
            history = [rng.choice(("Overview", "Reports", "Activity")), title]
            choices = [first, second]
            rng.shuffle(choices)
            grouping = rng.choice(("Grouped by ", "By ", "View by ", "Breakdown by "))
            details = rng.choice(
                ("Collection options", "Recording rules", "Chart style")
            )
            group_goal = rng.choice(templates)
            recording = rng.choice((True, False))
            status = "Recording on" if recording else "Recording off"
            message = (
                f"{rng.randrange(4, 90)} entries"
                if recording
                else "Turn on recording to see new entries"
            )
            controls = [
                ("Navigate up", "ImageButton", "tap"),
                ("", "Spinner", "tap"),
                ("Use automatic recording", "LinearLayout", "tap"),
                (details, "LinearLayout", "tap"),
            ]
            rng.shuffle(controls)
            group_index = next(i for i, c in enumerate(controls) if c[1] == "Spinner")
            detail_index = next(i for i, c in enumerate(controls) if c[0] == details)
            ids = rng.sample(range(1, 600), 8)
            heading = rng.choice(("TextView", "FrameLayout"))
            report = rng.choice(
                (
                    f"Show where I can review {topic} for {period}.",
                    f"Can I check whether {topic} are being recorded?",
                    f"Take me to the report on {topic} for {period}.",
                )
            )
            for current in choices:
                controls[group_index] = (grouping + current, "Spinner", "tap")
                content = controls + [
                    (title, heading, ""),
                    (period.capitalize(), "TextView", ""),
                    (status, "TextView", ""),
                    (message, "TextView", ""),
                ]
                rows = []
                for i, (label, role, state) in enumerate(content):
                    y = 50 + 110 * ((i + 4) % 8)
                    rows.append([ids[i], label, role, state, [34, y, 967, y + 95]])
                goals = [
                    (
                        group_goal.format(topic=topic, group=g, period=period),
                        None if g == current else ids[group_index],
                        "already_grouped" if g == current else "change_group",
                    )
                    for g in (first, second)
                ]
                goals.extend(
                    [
                        (report, None, "read"),
                        (
                            f"Open {details.lower()} for {topic}.",
                            ids[detail_index],
                            "details",
                        ),
                    ]
                )
                for goal, target, condition in goals:
                    if samples is not None and n >= samples:
                        return
                    yield {
                        "id": f"panel-{split}-{seed}-{n}",
                        "app": app,
                        "goal": goal,
                        "history": history.copy(),
                        "rows": deepcopy(rows),
                        "target": target,
                        "tags": [condition, "on" if recording else "off"],
                    }
                    n += 1
