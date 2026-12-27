"""Ground page-opening and stopping pairs in actual AndroidControl transitions."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

import android_data as taps
import launch_data as launch
import navigation_data as nav

TITLE = re.compile(r"[A-Za-z][A-Za-z '&’()-]{2,44}")
UNSAFE = re.compile(
    r"\b(?:favorite[s]?|inbox|notifications?|history|wishlist|orders?|logout|"
    r"subscri\w+|cart|checkout|tickets?|permissions?|cards?|calls?|passwords?|"
    r"billing|chat|privacy|security|identity|addresses|invite|log out|sign out|"
    r"decline|allow|refuse|accept|continue|refresh|dismiss|sync|skip|exit|"
    r"open|navigate|go to|tap|click|ignore|select|close|send)\b",
    re.IGNORECASE,
)
GENERIC = {
    "ok",
    "all",
    "back",
    "up",
    "more",
    "menu",
    "next",
    "done",
    "yes",
    "no",
    "try again",
    "search",
    "filters",
    "filter",
    "sort",
    "none",
    "new",
    "reset",
    "clear",
    "cancel",
    "home",
    "options",
}
BLOCKED = re.compile(
    r"\b(?:loading|failed|try again|permission required|access denied|"
    r"please wait|unauthorized|not found|no results|something went wrong|"
    r"verification code|enter password|sign in to continue|payment details)\b",
    re.IGNORECASE,
)
BAR = re.compile(r"toolbar|action.?bar|app.?bar", re.IGNORECASE)
HEADING = re.compile(
    r"(?:(?:page|screen|app|action_bar|toolbar|header)_)?(?:title|heading|header)(?:_text|_label)?",
    re.IGNORECASE,
)
GOALS = ("Open {}.", "Go to {}.", "Take me to {}.", "Show me the {} page.")


@dataclass
class Screen:
    app: str
    controls: list
    text: list
    headings: set

    @property
    def rows(self):
        return self.controls + self.text


def key(text):
    return " ".join(text.casefold().split())


def safe_target(record):
    rows, uid = record["rows"], record["target"]
    if (
        taps.RESERVED.search(record["app"])
        or not 2 <= len(rows) <= 40
        or not uid
        or not 1 <= uid <= len(rows)
    ):
        return None
    _, name, role, state, _ = rows[uid - 1]
    if (
        role in {"choice", "field", "pane", "EditText", "ToggleButton", "Switch"}
        or state != "tap"
    ):
        return None
    if not TITLE.fullmatch(name) or len(name.split()) > 5 or key(name) in GENERIC:
        return None
    if any(
        p.search(name)
        for p in (
            UNSAFE,
            nav.SENSITIVE,
            nav.MUTATION,
            launch.PRIVATE,
            launch.RISK,
            launch.RESTRICTED,
        )
    ):
        return None
    normal = launch.normalize(name)
    if sum(launch.normalize(r[1]) == normal for r in rows) != 1:
        return None
    app_terms = set(launch.normalize(record["app"]).split())
    for action in record["history"]:
        if "app_name" in action:
            app_terms.update(launch.normalize(action["app_name"]).split())
    if not set(normal.split()) - app_terms:
        return None
    return name


def center(box):
    return (box[0] + box[2]) // 2, (box[1] + box[3]) // 2


def heading(node, ancestors, bounds, controls):
    x, y = center(bounds)
    role = node.class_name.rsplit(".", 1)[-1]
    if y > 200 or x < 40 or not (role.endswith("TextView") or role == "View"):
        return False
    if any(n.is_scrollable for n in ancestors):
        return False
    if HEADING.fullmatch(node.view_id_resource_name.split("/")[-1]):
        return True
    if any(
        BAR.search(n.class_name + " " + n.view_id_resource_name.split("/")[-1])
        for n in ancestors
    ):
        return True
    for row in controls:
        bx, by = center(row[4])
        if (
            key(row[1]) in {"navigate up", "back", "go back", "up"}
            and bx < min(190, x)
            and abs(by - y) <= 24
        ):
            return True
    return False


def observe(forest, width, height):
    result = nav.view(forest, width, height, taps_only=True)
    if not result or not 2 <= len(result[1]) <= 40 or launch.sensitive_screen(forest):
        return None
    app, controls = result
    active = next(
        w for w in forest.windows if w.window_type == 1 and w.is_active and w.is_focused
    )
    if any(
        w.window_type == 2 or (w.window_type == 1 and w.layer > active.layer)
        for w in forest.windows
    ):
        return None
    covers = [w.bounds_in_screen for w in forest.windows if w.layer > active.layer]
    nodes = {n.unique_id: n for n in active.tree.nodes}
    parents = {child: n for n in nodes.values() for child in n.child_ids}
    context = []
    for node in nodes.values():
        if not node.is_visible_to_user:
            continue
        if (
            node.class_name.endswith("ProgressBar")
            or BLOCKED.search(node.text)
            or BLOCKED.search(node.content_description)
        ):
            return None
        if node.is_editable and (
            node.is_focused or node.text and node.text != node.hint_text
        ):
            return None
        if (
            not node.text
            or len(node.text) > 100
            or node.is_clickable
            or node.is_editable
            or node.is_checkable
            or node.is_scrollable
        ):
            continue
        ancestors = []
        parent = parents.get(node.unique_id)
        while parent is not None:
            if len(ancestors) >= len(nodes):
                return None
            ancestors.append(parent)
            parent = parents.get(parent.unique_id)
        if any(n.is_clickable or n.is_editable or n.is_checkable for n in ancestors):
            continue
        b = node.bounds_in_screen
        x, y = (b.left + b.right) // 2, (b.top + b.bottom) // 2
        if not (0 <= x < width and 0 <= y < height) or any(
            taps.contains(box, x, y) for box in covers
        ):
            continue
        row = taps.row_for(node, nodes, width, height)
        if row is None:
            continue
        label, role, _, bounds = row
        context.append(
            (
                bounds[1],
                bounds[0],
                label,
                role,
                bounds,
                heading(node, ancestors, bounds, controls),
            )
        )
    text, headings = [], set()
    for _, _, label, role, bounds, is_title in sorted(context)[:12]:
        text.append([len(controls) + len(text) + 1, label, role, "", bounds])
        if is_title:
            headings.add(key(label))
    return Screen(app, controls, text, headings)


def same_place(a, b):
    return key(a[1]) == key(b[1]) and max(abs(x - y) for x, y in zip(a[4], b[4])) <= 24


def evidence(source, before, after):
    name = safe_target(source)
    if (
        not name
        or not before
        or not after
        or before.app != source["app"]
        or after.app != before.app
    ):
        return None
    if source["rows"] != before.controls or before.rows == after.rows:
        return None
    if any(key(r[1]) == key(name) for r in before.text):
        return None
    matching = [r for r in after.rows if key(r[1]) == key(name)]
    if len(matching) != 1 or not any(
        "selected" not in r[3] and key(r[1]) != key(name) for r in after.controls
    ):
        return None
    current = matching[0]
    if key(name) in after.headings and not current[3]:
        return "heading"
    hit = before.controls[source["target"] - 1]
    if current[3] != "tap selected" or not same_place(hit, current):
        return None
    x, y = center(hit[4])
    if 250 < y < 750:
        return None
    for previous in before.controls:
        px, py = center(previous[4])
        if previous[3] != "tap selected" or abs(py - y) > 30 or abs(px - x) < 65:
            continue
        if any(r[3] == "tap" and same_place(previous, r) for r in after.controls):
            return "tab"
    return None


def changed_panel(first, last):
    from PIL import Image, ImageChops

    def panel(data):
        with Image.open(BytesIO(data)) as im:
            return im.convert("L").resize((64, 100)).crop((0, 20, 64, 80))

    diff = ImageChops.difference(panel(first), panel(last))
    return sum(diff.histogram()[16:]) >= 0.02 * diff.width * diff.height


def record(source, screen, step, goal, target, role, proof):
    eid = source["episode_id"]
    pair = f"dest-{eid}-{source['step']}"
    return {
        "id": f"{pair}-{role}",
        "pair": pair,
        "evidence": proof,
        "episode_id": eid,
        "step": step,
        "app": screen.app,
        "goal": goal,
        "instruction": goal,
        "history": [],
        "rows": screen.rows,
        "target": target,
        "image": f"images/{eid}_{step}.jpg",
    }


def overlap(row, screen, pixels, blocked):
    hashes = taps.fingerprints(row, None, pixels)
    hashes.update(taps.fingerprints({**row, "rows": screen.controls}, None, pixels))
    hashes.update(taps.projected_rows(row))
    return not blocked.isdisjoint(hashes) or taps.has_contact_text(row)


def verify_tap(source, action, tree, width, height):
    if action["action_type"] != "click":
        raise ValueError("Expected a recorded tap")
    result = taps.ground(
        nav.parse_forest(tree), action["x"], action["y"], width, height
    )
    if result != (source["app"], source["rows"], source["target"]):
        raise ValueError("Source tap no longer grounds to the approved control")


def episode(features, known, root, blocked, goals, stats):
    actions = list(map(json.loads, features["actions"].bytes_list.value))
    trees = features["accessibility_trees"].bytes_list.value
    shots = features["screenshots"].bytes_list.value
    widths = features["screenshot_widths"].int64_list.value
    heights = features["screenshot_heights"].int64_list.value
    if any(len(seq) != len(actions) + 1 for seq in (trees, shots, widths, heights)):
        raise ValueError("Misaligned AndroidControl episode")
    screens = {}
    for i, source in sorted(known.items()):
        if i + 1 >= len(actions):
            stats["terminal_tap"] += 1
            continue
        name = safe_target(source)
        if (
            not name
            or taps.has_contact_text(source)
            or launch.PRIVATE.search(source["goal"])
        ):
            stats["unsafe_or_unclear"] += 1
            continue
        for j in (i, i + 1):
            if j not in screens:
                screens[j] = observe(nav.parse_forest(trees[j]), widths[j], heights[j])
        before, after = screens[i], screens[i + 1]
        proof = evidence(source, before, after)
        if not proof:
            stats["no_screen_evidence"] += 1
            continue
        verify_tap(source, actions[i], trees[i], widths[i], heights[i])
        goal = GOALS[(source["episode_id"] + i) % len(GOALS)].format(name)
        prior = record(source, before, i, goal, source["target"], "before", proof)
        final = record(source, after, i + 1, goal, None, "after", proof)
        a = (root / source["image"]).read_bytes()
        if a != nav.jpeg(shots[i], widths[i], heights[i]):
            raise ValueError("Training image differs from its source screenshot")
        b = nav.jpeg(shots[i + 1], widths[i + 1], heights[i + 1])
        if not changed_panel(a, b):
            stats["unchanged_panel"] += 1
            continue
        if (
            launch.normalize(goal) in goals
            or overlap(prior, before, a, blocked)
            or overlap(final, after, b, blocked)
        ):
            stats["held_or_contact"] += 1
            continue
        extra = None
        following = known.get(i + 1)
        if (
            following
            and following["app"] == after.app
            and following["rows"] == after.controls
            and not taps.has_contact_text(following)
        ):
            target = safe_target(following)
            if (
                target
                and key(target) != key(name)
                and not any(key(r[1]) == key(target) for r in after.text)
            ):
                verify_tap(
                    following,
                    actions[i + 1],
                    trees[i + 1],
                    widths[i + 1],
                    heights[i + 1],
                )
                request = f"Tap {target}."
                if launch.normalize(request) not in goals:
                    extra = record(
                        source,
                        after,
                        i + 1,
                        request,
                        following["target"],
                        "continue",
                        proof,
                    )
        yield prior, final, a, b, extra


def identity(row):
    label = row["rows"][row["target"] - 1][1]
    return row["app"], launch.normalize(label)


def earlier_destinations(root, training):
    folder = root / "destinations"
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["sources"] != taps.source_digests(6):
        raise ValueError("Expected the original six-shard destination pairs")
    episodes = {item["episode_id"] for item in training}
    rows = [
        json.loads(line)
        for line in taps.checked_split(folder, manifest, "train").splitlines()
    ]
    if any(row["episode_id"] not in episodes for row in rows):
        raise ValueError("Earlier destination outside the six-shard training set")
    taken = {identity(row) for row in rows if row["target"] is not None}
    if len(taken) != manifest["pairs"] or len(rows) != 2 * len(taken):
        raise ValueError("Expected unique paired destinations")
    return taken


def prepare(root=taps.BASE, shards=6):
    if shards not in (6, 20):
        raise ValueError("Use six or twenty shards")
    expanded = shards == 20
    if expanded and not (root / "manifest20.json").is_file():
        raise FileNotFoundError(
            "Complete android_data.py --shards 20 before adding destinations"
        )
    sources, groups, official = nav.load_sources(root, shards)
    if expanded:
        training, _, _, _ = nav.load_extension(root, groups, official, sources, shards)
        accepted = earlier_destinations(root, groups["train"])
        previous = taps.source_digests(6)
    else:
        taps.load_six(root, groups)
        nav.baseline_ids(groups, official)
        training = groups["train"]
        accepted = set()
        previous = {}
    apps, blocked, _ = taps.frozen_screens(root, groups, True, projections=expanded)
    goals = {launch.normalize(r["goal"]) for s in nav.HELD for r in groups[s]}
    known = defaultdict(dict)
    for item in training:
        if item["app"] not in apps:
            if item["step"] in known[item["episode_id"]]:
                raise ValueError("Repeated approved training tap")
            known[item["episode_id"]][item["step"]] = item
    folder = root / ("destinations20" if expanded else "destinations")
    (folder / "images").mkdir(parents=True, exist_ok=True)
    stats = Counter()
    rows, extras = [], []
    seen = set()
    for shard in sources:
        if shard == "splits.json" or shard in previous:
            continue
        for eid, features in nav.source_examples(root / shard):
            if eid not in known:
                continue
            if eid in seen:
                raise ValueError("Repeated episode")
            seen.add(eid)
            for prior, final, a, b, extra in episode(
                features, known[eid], root, blocked, goals, stats
            ):
                destination = identity(prior)
                if destination in accepted:
                    stats["duplicate_destination"] += 1
                    continue
                accepted.add(destination)
                for row, data in ((prior, a), (final, b)):
                    nav.save_image(folder / row["image"], data)
                rows.extend((prior, final))
                if extra:
                    extras.append(extra)
                stats[prior["evidence"]] += 1
        print("Scanned", shard, dict(stats), flush=True)
    if seen != known.keys() or sum(stats.values()) != sum(map(len, known.values())):
        raise ValueError("Incomplete training scan")
    manifest = {
        "sources": sources,
        "counts": dict(stats),
        "pairs": len(rows) // 2,
        "splits": {},
    }
    if expanded:
        manifest["prior_train_sha256"] = sha256(
            (root / "destinations" / "train.jsonl").read_bytes()
        ).hexdigest()
        manifest["tap_train_sha256"] = sha256(
            (root / "train20.jsonl").read_bytes()
        ).hexdigest()
    for split, items in (("train", rows), ("continue", extras)):
        dest = folder / f"{split}.jsonl"
        manifest["splits"][split] = taps.save_records(dest.with_suffix(".tmp"), items)
        dest.with_suffix(".tmp").replace(dest)
    dest = folder / "manifest.json"
    dest.with_suffix(".tmp").write_text(json.dumps(manifest, indent=2) + "\n")
    dest.with_suffix(".tmp").replace(dest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=int, default=6, choices=(6, 20))
    prepare(shards=parser.parse_args().shards)
