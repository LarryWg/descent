"""Paired search demonstrations with different destinations on the same page."""

import random


def contrasts(record, names, prefix, detail, rng):
    labels = {row[0]: row[1] for row in record["rows"]}
    taps = {
        labels[action["tap"]]: i
        for i, action in enumerate(record["actions"])
        if "tap" in action and labels[action["tap"]] in names
    }
    if not taps:
        return
    scrolls = {
        action["scroll"]: i
        for i, action in enumerate(record["actions"])
        if "scroll" in action
    }
    indexes = [names.index(name) for name in taps]
    hidden = [
        (item, scrolls[direction])
        for i, item in enumerate(names)
        for direction in ("forward", "backward")
        if direction in scrolls
        and (i > max(indexes) if direction == "forward" else i < min(indexes))
    ]
    if not hidden:
        return
    a = rng.choice(list(taps))
    b, scroll = rng.choice(hidden)
    for style, template in enumerate(
        (
            'Open {x}, then go back to the list. Open "{y}"',
            'Visit "{x}" first. Return to the list and open {y}',
            "Open {x}. Go back and open {y}",
        )
    ):

        def goal(x, y, template=template):
            return prefix + template.format(x=x, y=y) + detail + "."

        for variant, request, target, suffix in (
            ("visible", goal(a, b), taps[a], []),
            ("hidden", goal(b, a), scroll, []),
            ("returned", goal(a, b), scroll, [a, "Back"]),
        ):
            yield {
                **record,
                "goal": request,
                "instruction": request,
                "history": [*record["history"], *suffix],
                "id": f"{record['id']}-pair-{style}-{variant}",
                "target": target,
            }


def examples(rows):
    import search_lab

    tasks = {t.seed: t for t in search_lab.tasks("train")}
    rng = random.Random(7211)
    for row in rows:
        task = tasks[int(row["id"].split("-")[1])]
        names = search_lab._ordered(task)
        if task.goal != row["goal"]:
            raise ValueError("Expected a training search task")
        if set(names).intersection(row["history"]):
            continue
        if task.order and task.order not in row["history"]:
            continue
        prefix = f'Find "{task.query}". '
        if task.order:
            prefix += task.order + ". "
        detail = " and show " + task.topic if task.topic else ""
        yield from contrasts(row, names, prefix, detail, rng)
