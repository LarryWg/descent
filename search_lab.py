"""Native search, scroll and return exercises for Descent Lab."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import navigation_data as nav
import training_app as lab

SERIAL = "emulator-5674"
ROOT = Path("local_device/search")
CATALOG = json.loads((lab.ROOT / "src/main/assets/search_catalog.json").read_text())
FAMILIES = {
    "train": ("flora", "walks", "craft", "fabrics"),
    "dev": ("parks",),
    "test": ("wood",),
}


@dataclass(frozen=True)
class Task:
    seed: int
    family: str
    goal: str
    query: str
    order: str
    first: str
    item: str
    topic: str


@dataclass(frozen=True)
class View:
    generation: int
    page: str
    query: str
    order: str
    returned: str
    returned_order: str
    item: str
    topic: str
    rows: list
    boxes: dict


def _ordered(t):
    names = [f"{t.query} {noun}" for noun in CATALOG[t.family]["items"]]
    if t.order:
        return sorted(names, reverse=t.order == "Sort Z to A")
    offset = t.seed % len(names)
    return names[offset:] + names[:offset]


def tasks(split):
    """Hold out catalogs, with six workflows per search group."""
    result = []
    for family in FAMILIES[split]:
        catalog = CATALOG[family]
        for j in range(24 if split == "train" else 12):
            seed = 31000 + 100 * list(CATALOG).index(family) + j
            kind = j % 6
            q = catalog["groups"][j // 6]
            sort = (
                ("Sort A to Z", "Sort Z to A")[(j // 6 + kind) % 2]
                if kind in (2, 3, 5)
                else ""
            )
            choices = _ordered(Task(seed, family, "", q, sort, "", "", ""))
            rng = random.Random(f"route/{seed}")
            near, far = rng.randrange(4), rng.randrange(9, 12)
            first = choices[near] if kind == 4 else choices[far] if kind == 5 else ""
            item = choices[near if kind in (0, 2, 5) else far]
            topic = (
                list(catalog["topics"])[(j // 6 + kind) % 3]
                if kind in (1, 3, 5)
                else ""
            )
            lead = rng.choice(("Search for", "Look up", "Find"))
            goal = f'{lead} "{q}". '
            if sort:
                goal += f"{sort}. "
            if first:
                goal += f"Open {first}, then go back to the list. "
            if kind == 0:
                goal = f'Open "{item}" after searching for "{q}".'
            else:
                destination = f'"{item}"' if kind in (1, 3, 5) else item
                goal += f"Open {destination}" + (
                    f" and show {topic}." if topic else "."
                )
            result.append(Task(seed, family, goal, q, sort, first, item, topic))
    random.Random(f"catalog-v1/{split}").shuffle(result)
    return result


def _decode(state, t):
    if (state["seed"], state["family"]) != (t.seed, t.family):
        raise RuntimeError("Search episode changed")
    rows, boxes = [], {}
    for uid, (label, role, attrs, bounds) in enumerate(state["rows"], 1):
        if (
            state["page"] == "search"
            and label == "Search"
            and role == "Button"
            and "tap" in attrs.split()
            and not state["query"]
        ):
            raise RuntimeError("Search enabled without a query")
        x1, y1, x2, y2 = bounds
        if not (0 <= x1 < x2 <= 1080 and 0 <= y1 < y2 <= 2400):
            raise RuntimeError("Unexpected screen bounds")
        boxes[uid] = tuple(bounds)
        rows.append(
            [
                uid,
                label,
                role,
                attrs,
                [x * 1000 // d for x, d in zip(bounds, (1080, 2400) * 2)],
            ]
        )
    return View(
        state["generation"],
        state["page"],
        state["query"],
        state["order"],
        state["returned"],
        state["returnedOrder"],
        state["item"],
        state["topic"],
        rows,
        boxes,
    )


def observe(serial, t, after=None):
    if serial != SERIAL:
        raise ValueError("Dedicated emulator required")
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        raw = lab._adb(
            serial, "exec-out", "run-as", lab.PACKAGE, "cat", "files/search.json"
        )
        if raw.startswith("{"):
            view = _decode(json.loads(raw), t)
            if after is None or view.generation > after:
                return view
        time.sleep(0.03)
    raise TimeoutError("No fresh search receipt")


def reset(serial, t):
    if (
        serial != SERIAL
        or t.family not in CATALOG
        or type(t.seed) is not int
        or not 0 <= t.seed < 2**31
    ):
        raise ValueError("Invalid training reset")
    if lab._adb(serial, "shell", "getprop", "ro.boot.qemu.avd_name") != "DescentEval35":
        raise RuntimeError("Use the disposable DescentEval35")
    reply = lab._adb(
        serial,
        "shell",
        "am",
        "start",
        "-S",
        "-W",
        "-n",
        f"{lab.PACKAGE}/.SearchActivity",
        "--es",
        "family",
        t.family,
        "--ei",
        "seed",
        t.seed,
    )
    if "Status: ok" not in reply:
        raise RuntimeError(reply)
    view = observe(serial, t)
    if (
        view.page != "search"
        or view.query
        or view.item
        or not any("type" in row[3].split() for row in view.rows)
    ):
        raise RuntimeError("Search field not ready")
    return view


def _fresh(serial, t, view):
    if serial != SERIAL:
        raise ValueError("Dedicated emulator required")
    current = lab._adb(serial, "shell", "dumpsys window | grep mCurrentFocus=")
    if (
        current.count("mCurrentFocus=") != 1
        or f"{lab.PACKAGE}/{lab.PACKAGE}.SearchActivity" not in current
    ):
        raise RuntimeError("Search activity lost focus")
    if observe(serial, t) != view:
        raise RuntimeError("Stale search controls")


def actions(t, view):
    return nav.available(view.rows, t.goal)


def observation(serial, t, view, history, vision=False):
    record = {
        "goal": t.goal,
        "app": CATALOG[t.family]["name"],
        "rows": view.rows,
        "history": list(history),
        "actions": actions(t, view),
    }
    if vision:
        time.sleep(0.40 if not history else 0.055)
        _fresh(serial, t, view)
        frame = subprocess.run(
            ["adb", "-s", serial, "exec-out", "screencap", "-p"],
            stdout=subprocess.PIPE,
            check=True,
            timeout=10,
        ).stdout
        _fresh(serial, t, view)
        record["pixels"] = nav.jpeg(frame, 1080, 2400)
    return record


def execute(serial, t, view, choice):
    """Rebuild proposals from visible controls before dispatching a single action."""
    available = actions(t, view)
    if type(choice) is not int or not 0 <= choice < len(available):
        raise ValueError("Invalid action index")
    action = available[choice]
    _fresh(serial, t, view)
    if action == nav.WAIT:
        time.sleep(0.25)
        return observe(serial, t), "Wait"
    if action == nav.BACK:
        command, label = ["keyevent", "BACK"], "Back"
    elif "type" in action:
        text = action["type"]
        if text not in nav.literals(t.goal) or view.query:
            raise ValueError("Expected a literal search term and empty field")
        command, label = ["text", text.replace(" ", "%s")], f"Type {text}"
    else:
        uid = action.get("tap", action.get("ref"))
        left, top, right, bottom = view.boxes[uid]
        x = (left + right) // 2
        if "tap" in action:
            command, label = ["tap", x, (top + bottom) // 2], view.rows[uid - 1][1]
        else:
            direction = action["scroll"]
            start, end = bottom - (bottom - top) // 5, top + (bottom - top) // 5
            if direction == "backward":
                start, end = end, start
            command, label = ["swipe", x, start, x, end, 260], f"Scroll {direction}"
    lab._adb(serial, "shell", "input", *command)
    time.sleep(0.07)
    following = observe(serial, t, after=view.generation)
    if "type" in action and following.query != action["type"]:
        raise RuntimeError("Search text did not match the requested literal")
    return following, label


def _visited_first(t, view):
    return view.returned == t.first and (not t.order or view.returned_order == t.order)


def _reached(t, view):
    return (
        view.page == ("detail" if t.topic else "item")
        and view.item == t.item
        and view.topic == t.topic
        and view.query == t.query
        and (not t.order or view.order == t.order)
        and (not t.first or _visited_first(t, view))
    )


def reached(serial, t):
    """Check the foreground receipt independently of a policy stop."""
    view = observe(serial, t)
    _fresh(serial, t, view)
    return _reached(t, view)


def success(serial, t, stopped):
    return reached(serial, t) and stopped is True


def _expert(t, view):
    if _reached(t, view):
        return None
    choices = actions(t, view)
    taps = {view.rows[a["tap"] - 1][1]: i for i, a in enumerate(choices) if "tap" in a}
    if view.page == "search":
        if view.query:
            return taps["Search"]
        return next(i for i, a in enumerate(choices) if a.get("type") == t.query)
    if view.page == "item":
        if view.item == t.first:
            return choices.index(nav.BACK)
        return taps[t.topic]
    if view.page != "results":
        raise RuntimeError("Unexpected reference page")
    if t.order and view.order != t.order:
        return taps[t.order]
    wanted = t.first if t.first and not _visited_first(t, view) else t.item
    if wanted in taps:
        return taps[wanted]
    ordered = _ordered(t)
    visible = [ordered.index(name) for name in taps if name in ordered]
    direction = "backward" if ordered.index(wanted) < min(visible) else "forward"
    return next(i for i, a in enumerate(choices) if a.get("scroll") == direction)


def reference(serial, t, vision=False):
    view = reset(serial, t)
    records, history = [], []
    for step in range(16):
        choice = _expert(t, view)
        obs = observation(serial, t, view, history, vision)
        records.append(
            {
                **obs,
                "id": f"search-{t.seed}-{step}",
                "instruction": t.goal,
                "target": choice,
            }
        )
        if choice is None:
            if not success(serial, t, True):
                raise RuntimeError("Reference stopped before success")
            return records
        view, label = execute(serial, t, view, choice)
        history.append(label)
    raise RuntimeError("Reference exceeded 16 steps")


def capture(split):
    folder = ROOT / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    output = ROOT / f"{split}.jsonl"
    partial = output.with_suffix(".tmp")
    all_tasks = tasks(split)
    with partial.open("w") as out:
        for index, t in enumerate(all_tasks, 1):
            records = reference(SERIAL, t, vision=True)
            for record in records:
                jpeg = record.pop("pixels")
                frame = folder / (hashlib.sha256(jpeg).hexdigest() + ".jpg")
                if not frame.exists():
                    frame.write_bytes(jpeg)
                record["image"] = str(frame.relative_to(ROOT))
                print(json.dumps(record), file=out)
            out.flush()
            print(
                split,
                f"{index}/{len(all_tasks)}",
                t.seed,
                len(records),
                "decisions",
                flush=True,
            )
    partial.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=FAMILIES)
    args = parser.parse_args()
    for split in [args.split] if args.split else ("dev", "test", "train"):
        capture(split)
