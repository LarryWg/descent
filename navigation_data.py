"""Offline Pip navigation choices from the verified AndroidControl shards."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from io import BytesIO

import android_data as taps
from android_data import checked_split, fingerprints

# Android's native scroll and page action IDs, following ControlTree.scrollActions.
DIRECTIONS = {
    "up": {0x1020038, 0x1020046},
    "down": {0x102003A, 0x1020047},
    "left": {0x1020039, 0x1020048},
    "right": {0x102003B, 0x1020049},
}
GENERIC = {"forward": {4096}, "backward": {8192}}
SET_TEXT = 2097152
KINDS = {"click", "input_text", "scroll", "navigate_back", "wait"}
HELD = ("dev", "val", "test")
DO = {"tool": "do", "mode": "act"}
BACK = {**DO, "key": "back"}
WAIT = {"tool": "look", "wait": True}
SENSITIVE = re.compile(
    r"\b(?:pass(?:code|word)?|pin|secret|otp|verification|code|token|login|sign in|account|"
    r"contact|address|location|home|email|phone|telephone|name|message|send|"
    r"bank|card|payment|medical|health|insurance|social security|patient|tax|ssn|"
    r"my|personal|private)\b|@|://|\d{4}",
    re.IGNORECASE,
)
SEARCH = re.compile(r"search|query|find", re.IGNORECASE)
QUOTED = re.compile(r"""(?:^|\s)["'“‘]([^"'“”‘’\n]{2,64})["'”’](?=\W|$)""")
QUERY = re.compile(
    r"\b(?:search(?: for)?|look(?: up| for)|find|type|enter)\s+(.{2,64}?)"
    r"(?=\s+(?:on|using|in|and|with|into|from|within)\s+|[.?!,]|$)",
    re.IGNORECASE,
)
NAVIGATE = re.compile(
    r"\b(?:open|show|view|find|go to|navigate to|look up|check|see|search for|browse|visit)\b",
    re.IGNORECASE,
)
MUTATION = re.compile(
    r"\b(?:add|remove|delete|change|edit|save|create|send|follow|block|like|favorite|"
    r"subscribe|apply|publish|submit|post|share|set|book|order|pay|purchase|buy|"
    r"upload|install|download|enable|disable|turn|join|register|sign|log|cancel|"
    r"rate|review|start|play|call|invite|use|write|update|select|choose|schedule)\b",
    re.IGNORECASE,
)
BLOCKED = re.compile(
    r"\b(?:error|loading|try again|failed|permission|sign in|log in|create account|"
    r"buy|confirm|pay|purchase|checkout|order|submit|save|delete|remove|share|"
    r"download|upload|login|send|post|sign up|password|verification|payment|"
    r"access denied|please wait|no results|not found|offline|unable to|something went wrong)\b",
    re.IGNORECASE,
)
GENERIC_WORDS = {
    "about",
    "android",
    "application",
    "apps",
    "back",
    "browse",
    "button",
    "check",
    "click",
    "current",
    "details",
    "display",
    "enter",
    "find",
    "first",
    "from",
    "google",
    "home",
    "icon",
    "information",
    "into",
    "list",
    "look",
    "main",
    "menu",
    "more",
    "navigate",
    "open",
    "page",
    "please",
    "recent",
    "results",
    "screen",
    "search",
    "section",
    "show",
    "start",
    "that",
    "their",
    "then",
    "this",
    "through",
    "using",
    "view",
    "visit",
    "want",
    "what",
    "when",
    "where",
    "with",
    "your",
}


def literals(goal):
    """Offer search strings from the goal before inspecting any demonstration."""
    if SENSITIVE.search(goal):
        return []
    spans = QUOTED.findall(goal) or QUERY.findall(goal)
    return list(
        dict.fromkeys(
            value
            for value in spans
            if value == value.strip()
            and re.fullmatch(r"[A-Za-z][A-Za-z0-9 -]{1,63}", value)
            and len(value.split()) <= 8
        )
    )[:4]


def directions(node):
    if not node.is_scrollable or node.is_editable:
        return []
    ids = {action.id for action in node.actions}
    return [d for d, codes in DIRECTIONS.items() if ids & codes] or [
        d for d, codes in GENERIC.items() if ids & codes
    ]


def search_field(node):
    if not (node.is_editable and node.is_focused and not node.is_password):
        return False
    hints = f"{node.hint_text} {node.content_description} {node.view_id_resource_name}"
    return (
        (not node.text or node.text == node.hint_text)
        and SET_TEXT in {action.id for action in node.actions}
        and SEARCH.search(hints) is not None
        and not SENSITIVE.search(hints)
    )


def available(rows, goal):
    """Pip proposals depend only on visible rows and the full user request."""
    result = []
    for uid, _, _, state, _ in rows:
        if "tap" in state.split():
            result.append({**DO, "tap": uid})
    for uid, _, _, state, _ in rows:
        for word in state.replace("/", " ").split():
            if word in DIRECTIONS or word in GENERIC:
                result.append({**DO, "scroll": word, "ref": uid})
    result += [BACK, WAIT]
    fields = [row for row in rows if row[2] == "field"]
    if len(fields) == 1 and "type" in fields[0][3].split():
        result += [
            {**DO, "ref": fields[0][0], "type": value} for value in literals(goal)
        ]
    return result


def view(forest, width, height, *, taps_only=False):
    active = [
        w for w in forest.windows if w.window_type == 1 and w.is_active and w.is_focused
    ]
    if len(active) != 1 or not active[0].tree.nodes:
        return None
    window = active[0]
    app = window.tree.nodes[0].package_name
    nodes = {n.unique_id: n for n in window.tree.nodes}
    if not app or any(n.is_password for n in nodes.values()):
        return None
    editors = [
        n
        for n in nodes.values()
        if n.is_editable and n.is_visible_to_user and n.is_enabled
    ]
    covers = [w.bounds_in_screen for w in forest.windows if w.layer > window.layer]
    primary, extra = [], []
    for n in nodes.values():
        if not n.is_visible_to_user or not n.is_enabled:
            continue
        b = n.bounds_in_screen
        if any(
            taps.contains(c, (b.left + b.right) // 2, (b.top + b.bottom) // 2)
            for c in covers
        ):
            continue
        moves = directions(n)
        if not (n.is_clickable or moves or n.is_editable):
            continue
        row = taps.row_for(n, nodes, width, height)
        original = n.is_clickable and row is not None
        if taps_only:
            if original:
                primary.append(row)
            continue
        if row is None:
            if not (moves or n.is_editable):
                continue
            box = [
                max(0, min(1000, v * 1000 // limit))
                for v, limit in zip(
                    (b.left, b.top, b.right, b.bottom), (width, height, width, height)
                )
            ]
            if box[0] >= box[2] or box[1] >= box[3]:
                continue
            row = ["", "field" if n.is_editable else "pane", "", box]
        label, role, state, bounds = row
        attrs = [x for x in state.split() if x != "tap"]
        if n.is_editable:
            label = n.hint_text or n.content_description or "Text field"
            if len(editors) == 1 and search_field(n):
                attrs.append("type")
            if n.is_focused:
                attrs.append("focused")
            if n.text and n.text != n.hint_text:
                attrs.append("occupied")
        elif original:
            attrs.insert(0, "tap")
        if moves:
            attrs.append("/".join(moves))
        (primary if original else extra).append(
            [label[:120], role, " ".join(attrs), bounds]
        )
    rows = [[i, *row] for i, row in enumerate(primary + extra, 1)]
    return app, rows


def target_index(actions, action, tap_id=None):
    kind = action["action_type"]
    if kind == "click":
        target = {**DO, "tap": tap_id}
    elif kind == "navigate_back":
        target = BACK
    elif kind == "wait":
        target = WAIT
    elif kind == "input_text":
        hits = [
            i
            for i, a in enumerate(actions)
            if "type" in a and a["type"] == action["text"]
        ]
        return hits[0] if len(hits) == 1 else None
    elif kind == "scroll":
        direction = action["direction"]
        options = {direction, {"down": "forward", "up": "backward"}.get(direction, "")}
        hits = [i for i, a in enumerate(actions) if a.get("scroll") in options]
        return hits[0] if len(hits) == 1 else None
    else:
        return None
    return actions.index(target) if target in actions else None


def baseline_ids(groups, official):
    assignment = {}
    for split, items in groups.items():
        for item in items:
            eid = item["episode_id"]
            if assignment.setdefault(eid, split) != split:
                raise ValueError("Episode crosses original splits")
            if official[eid] != ("train" if split == "dev" else split):
                raise ValueError("Episode violates Google's split")
            if split == "train" and taps.RESERVED.search(item["app"]):
                raise ValueError("Reserved training package")
    return assignment


def load_extension(root, groups, official, sources, shards=6):
    """Require an additive tap expansion and unchanged original navigation files."""
    if shards not in (6, 20):
        raise ValueError("Expected a six or twenty shard expansion")
    manifest = json.loads((root / f"manifest{shards}.json").read_text())
    folder = root / "nav"
    previous = "6" if shards == 20 else ""
    original = json.loads((folder / "manifest.json").read_text())
    if manifest["sources"] != sources or original["sources"] != taps.SOURCES:
        raise ValueError("Unexpected AndroidControl sources")
    frozen = original
    if previous:
        taps.load_six(root, groups)
        frozen = json.loads((folder / "manifest6.json").read_text())
        if frozen["sources"] != taps.source_digests(6):
            raise ValueError("Unexpected six-shard navigation sources")
        expected = {
            split: original["splits"][split]["sha256"] for split in ("dev", "test")
        }
        if manifest.get("navigation_holdout_sha256", expected) != expected:
            raise ValueError("Mismatched navigation holdouts in tap manifest")
        for split in expected:
            checked_split(folder, original, split)
    for split in HELD:
        checked_split(root, manifest, split)
    prefix = (root / f"train{previous}.jsonl").read_bytes()
    extended = checked_split(root, manifest, "train", str(shards))
    if not extended.startswith(prefix):
        raise ValueError("Tap expansion changed the original training prefix")
    additions = [json.loads(line) for line in extended[len(prefix) :].splitlines()]
    old_ids = baseline_ids(groups, official)
    new_ids = baseline_ids({"train": additions}, official)
    if not new_ids or old_ids.keys() & new_ids.keys():
        raise ValueError("Expected new training episodes only")
    accepted = {}
    for split in ("train", "dev", "test"):
        data = checked_split(
            folder, frozen, split, previous if split == "train" else ""
        )
        if (
            split == "train"
            and previous
            and not data.startswith(checked_split(folder, original, split))
        ):
            raise ValueError(
                "Navigation expansion changed the original training prefix"
            )
        accepted[split] = [json.loads(line) for line in data.splitlines()]
        if any(old_ids.get(item["episode_id"]) != split for item in accepted[split]):
            raise ValueError("Navigation split outside original tap episodes")
    held_apps = {
        item["app"]
        for split in HELD
        for item in groups[split] + accepted.get(split, [])
    }
    if any(item["app"] in held_apps for item in additions):
        raise ValueError("Added tap from a held-out app")
    return additions, accepted, Counter(frozen["counts"]), held_apps


class ScreenshotSizeMismatch(ValueError):
    """The observed pixels and recorded accessibility coordinates disagree."""


def jpeg(png, width, height):
    from PIL import Image

    data = BytesIO()
    with Image.open(BytesIO(png)) as image:
        if image.size != (width, height):
            raise ScreenshotSizeMismatch(
                f"Mismatched screenshot dimensions: observed {image.size}, declared {(width, height)}"
            )
        image = image.convert("RGB")
        image.thumbnail((512, 1024), Image.Resampling.LANCZOS)
        image.save(data, "JPEG", quality=90)
    return data.getvalue()


def parse_forest(data):
    from android_env.proto.a11y.android_accessibility_forest_pb2 import (
        AndroidAccessibilityForest,
    )

    return AndroidAccessibilityForest.FromString(data)


def extract(features, episode, known, stats, folder):
    goal = features["goal"].bytes_list.value[0].decode().strip()
    demos = list(map(json.loads, features["actions"].bytes_list.value))
    allowed_apps = {row["app"] for row in known.values()}
    for step, action in enumerate(demos):
        kind = action["action_type"]
        if kind not in KINDS or (kind == "click" and step not in known):
            continue
        stats["considered"] += 1
        instruction = (
            features["step_instructions"].bytes_list.value[step].decode().strip()
        )
        if not goal or not instruction:
            stats["missing_text"] += 1
            continue
        forest = parse_forest(features["accessibility_trees"].bytes_list.value[step])
        width = features["screenshot_widths"].int64_list.value[step]
        height = features["screenshot_heights"].int64_list.value[step]
        result = view(forest, width, height)
        if not result or result[0] not in allowed_apps:
            stats["unavailable_app"] += 1
            continue
        app, rows = result
        if not rows:
            stats["empty_screen"] += 1
            continue
        choices = available(rows, goal)
        if len(choices) > 51:
            stats["too_many_actions"] += 1
            continue
        if kind == "click":
            base = known[step]
            target = base["target"]
            if app != base["app"] or rows[target - 1][4] != base["rows"][target - 1][4]:
                raise ValueError("Click IDs no longer match the frozen baseline")
        else:
            target = None
        index = target_index(choices, action, target)
        if index is None:
            stats["unsupported_" + kind] += 1
            continue
        key = f"nav-{episode}_{step}"
        item = {
            "id": key,
            "episode_id": episode,
            "step": step,
            "app": app,
            "goal": goal,
            "instruction": instruction,
            "history": taps.history(demos[:step]),
            "rows": rows,
            "actions": choices,
            "target": index,
            "kind": kind,
            "image": f"images/{key}.jpg",
        }
        if taps.has_contact_text(item):
            stats["contact"] += 1
            continue
        if kind == "click":
            pixels = (folder.parent / known[step]["image"]).read_bytes()
        else:
            try:
                pixels = jpeg(
                    features["screenshots"].bytes_list.value[step], width, height
                )
            except ScreenshotSizeMismatch as error:
                stats["mismatched_screenshot_dimensions"] += 1
                print(f"Skipped {key} ({kind}): {error}", flush=True)
                continue
        yield item, pixels


def save_image(path, pixels):
    if path.exists():
        if path.read_bytes() != pixels:
            raise ValueError("Navigation image changed since extraction")
        return
    path.with_suffix(".tmp").write_bytes(pixels)
    path.with_suffix(".tmp").replace(path)


def source_examples(path):
    from tfrecord import tfrecord_iterator
    from tfrecord.example_pb2 import Example

    for raw in tfrecord_iterator(str(path), compression_type="gzip"):
        features = Example.FromString(bytes(raw)).features.feature
        yield features["episode_id"].int64_list.value[0], features


def load_sources(root, shards):
    if shards not in (2, 6, 20):
        raise ValueError("Use two, six or twenty shards")
    sources = taps.source_digests(shards)
    taps.verify_sources(root, sources)
    groups, _ = taps.load_baseline(root)
    official = taps.split_ids(json.loads((root / "splits.json").read_text()))
    return sources, groups, official


def split_fingerprints(root, groups, accepted, splits):
    existing = {}
    for split in splits:
        existing[split] = set()
        for item in groups[split]:
            existing[split].update(fingerprints(item, root))
        for item in accepted.get(split, []):
            existing[split].update(fingerprints(item, root / "nav"))
    return existing


def coverage(rows):
    """Report support without changing the frequencies in the demonstrations."""
    kinds = sorted(KINDS)
    return {
        "apps_by_kind": {
            kind: len({r["app"] for r in rows if r["kind"] == kind}) for kind in kinds
        },
        "episodes_by_kind": {
            kind: len({r["episode_id"] for r in rows if r["kind"] == kind})
            for kind in kinds
        },
        "scroll_directions": dict(
            Counter(
                r["actions"][r["target"]]["scroll"]
                for r in rows
                if r["kind"] == "scroll"
            )
        ),
        "with_input_candidate": sum(
            any("type" in action for action in r["actions"]) for r in rows
        ),
    }


def prepare(root=taps.BASE, shards=2):
    if shards == 20 and not (root / "manifest20.json").is_file():
        raise FileNotFoundError(
            "Complete android_data.py --shards 20 before expanding navigation"
        )
    folder = root / "nav"
    (folder / "images").mkdir(parents=True, exist_ok=True)
    sources, groups, official = load_sources(root, shards)
    selected = groups
    accepted = {"train": [], "dev": [], "test": []}
    stats = Counter()
    held_apps = set()
    extended = shards > 2
    previous = "6" if shards == 20 else ""
    prior_sources = taps.source_digests(6) if previous else taps.SOURCES
    if extended:
        additions, accepted, stats, held_apps = load_extension(
            root, groups, official, sources, shards
        )
        selected = {"train": additions}
    assignment = baseline_ids(selected, official)
    known = {}
    for items in selected.values():
        for item in items:
            steps = known.setdefault(item["episode_id"], {})
            if item["step"] in steps:
                raise ValueError("Duplicate tap step")
            steps[item["step"]] = item
    existing = split_fingerprints(root, groups, accepted, HELD if extended else groups)
    exclusions = set()
    if shards == 20:
        for split in HELD:
            for row in groups[split] + accepted.get(split, []):
                exclusions.update(taps.projected_rows(row))
        held = set().union(*existing.values())
        if any(
            not held.isdisjoint(fingerprints(item, folder))
            for item in accepted["train"]
        ):
            raise ValueError("Frozen navigation prefix overlaps a held-out split")
    extracted = {k: [] for k in groups}
    seen = set()
    for source in sources:
        if source == "splits.json" or (extended and source in prior_sources):
            continue
        for eid, f in source_examples(root / source):
            split = assignment.get(eid)
            if split is None or split == "val":
                continue
            if eid in seen:
                raise ValueError("Duplicate source episode")
            seen.add(eid)
            for item, pixels in extract(f, eid, known[eid], stats, folder):
                if split == "train" and (
                    item["app"] in held_apps or taps.RESERVED.search(item["app"])
                ):
                    raise ValueError("Ineligible training screen")
                hashes = fingerprints(item, folder, pixels)
                if any(
                    s != split and not prior.isdisjoint(hashes)
                    for s, prior in existing.items()
                ):
                    stats["original_overlap"] += 1
                    continue
                if exclusions and not exclusions.isdisjoint(taps.projected_rows(item)):
                    stats["projection_overlap"] += 1
                    continue
                save_image(folder / item["image"], pixels)
                extracted[split].append(item)
        print(f"Scanned {source}", flush=True)
    if seen != {eid for eid, split in assignment.items() if split != "val"}:
        raise ValueError("Missing baseline episodes")
    prefix_size = len(accepted["train"])
    if extended:
        accepted["train"].extend(extracted["train"])
    else:
        for split, item in taps.deduplicate(extracted, stats, folder):
            accepted[split].append(item)
    rejected = sum(n for key, n in stats.items() if key != "considered")
    if stats["considered"] != rejected + sum(map(len, accepted.values())):
        raise ValueError("Incomplete navigation accounting")
    suffix = str(shards) if extended else ""
    manifest = {"sources": sources, "counts": dict(stats), "splits": {}}
    if shards == 20:
        manifest["coverage"] = coverage(accepted["train"])
        manifest["added_kinds"] = dict(Counter(r["kind"] for r in extracted["train"]))
        manifest["prefix_projection_matches"] = sum(
            not exclusions.isdisjoint(taps.projected_rows(r))
            for r in accepted["train"][:prefix_size]
        )
        manifest["prefix_sha256"] = sha256(
            (folder / "train6.jsonl").read_bytes()
        ).hexdigest()
        manifest["tap_train_sha256"] = sha256(
            (root / "train20.jsonl").read_bytes()
        ).hexdigest()
    for split, items in accepted.items():
        if not extended or split == "train":
            prefix = folder / f"train{previous}.jsonl" if extended else None
            dest = folder / f"{split}{suffix}.jsonl"
            result = taps.save_records(
                dest.with_suffix(".tmp"), items[prefix_size:], prefix
            )
            if result["examples"] != len(items):
                raise ValueError("Incorrect navigation row count")
            dest.with_suffix(".tmp").replace(dest)
            digest = result["sha256"]
        else:
            digest = sha256((folder / f"{split}.jsonl").read_bytes()).hexdigest()
        manifest["splits"][split] = {
            "examples": len(items),
            "episodes": len({item["episode_id"] for item in items}),
            "kinds": dict(Counter(item["kind"] for item in items)),
            "sha256": digest,
        }
    dest = folder / f"manifest{suffix}.json"
    dest.with_suffix(".tmp").write_text(json.dumps(manifest, indent=2) + "\n")
    dest.with_suffix(".tmp").replace(dest)
    print(json.dumps(manifest, indent=2))


def destination_terms(text):
    return set(re.findall(r"[a-z]{4,}", text.casefold())) - GENERIC_WORDS


def endpoint_view(forest, width, height):
    """Use the same grounded tap representation on both sides of the pair."""
    result = view(forest, width, height, taps_only=True)
    if not result or not 2 <= len(result[1]) <= 40:
        return None
    anchors = set()
    for window in forest.windows:
        if window.window_type == 2:
            return None
        if not (window.window_type == 1 and window.is_active and window.is_focused):
            continue
        covers = [w.bounds_in_screen for w in forest.windows if w.layer > window.layer]
        for node in window.tree.nodes:
            if not node.is_visible_to_user:
                continue
            if node.is_editable and (node.is_focused or node.text):
                return None
            if node.class_name.endswith("ProgressBar"):
                return None
            for label in (node.text, node.content_description):
                if not label:
                    continue
                if BLOCKED.search(label) or taps.CONTACT.search(label):
                    return None
                b = node.bounds_in_screen
                x, y = (b.left + b.right) // 2, (b.top + b.bottom) // 2
                if not (0 <= x < width and 0 <= y < height) or any(
                    taps.contains(c, x, y) for c in covers
                ):
                    continue
                if len(label.split()) > 8 or node.is_editable:
                    continue
                if node.is_selected:
                    role = "selected"
                elif y < height * 0.25 and not node.is_clickable:
                    role = "heading"
                else:
                    continue
                anchors.add((role, " ".join(label.casefold().split())))
    return *result, anchors


def endpoint_evidence(before, after, source):
    if not before or not after or before[0] != source["app"] or after[0] != before[0]:
        return None
    if before[1] != source["rows"] or before[1] == after[1]:
        return None
    tapped = before[1][source["target"] - 1]
    if tapped[2] == "field" or "selected" in tapped[3].split():
        return None
    terms = destination_terms(source["goal"])
    tapped_terms = destination_terms(tapped[1])
    for kind, label in sorted(after[2] - before[2]):
        match = terms & destination_terms(label)
        if match and (match & tapped_terms or len(match) >= 2):
            return kind
    return None


def endpoint_pair(features, known, root, excluded):
    demos = list(map(json.loads, features["actions"].bytes_list.value))
    step = len(demos)
    if not step or demos[-1]["action_type"] != "click" or step - 1 not in known:
        return "no_grounded_last_click"
    source = known[step - 1]
    goal = features["goal"].bytes_list.value[0].decode().strip()
    if source["goal"] != goal or source["history"] != taps.history(demos[:-1]):
        raise ValueError("Final tap disagrees with the source episode")
    if (
        not NAVIGATE.search(goal)
        or MUTATION.search(goal)
        or SENSITIVE.search(goal)
        or taps.has_contact_text(source)
    ):
        return "ineligible_goal"
    shots = features["screenshots"].bytes_list.value
    trees = features["accessibility_trees"].bytes_list.value
    widths = features["screenshot_widths"].int64_list.value
    heights = features["screenshot_heights"].int64_list.value
    if any(len(seq) != step + 1 for seq in (shots, trees, widths, heights)):
        return "unaligned_episode"
    if shots[-1] == shots[-2] or trees[-1] == trees[-2]:
        return "unchanged_screen"
    before, after = (
        endpoint_view(parse_forest(trees[i]), widths[i], heights[i]) for i in (-2, -1)
    )
    evidence = endpoint_evidence(before, after, source)
    if evidence is None:
        return "no_clear_destination"
    eid = source["episode_id"]
    key = f"endpoint-{eid}"
    prior = {**source, "id": key + "-before", "instruction": goal}
    final = {
        **prior,
        "id": key + "-after",
        "step": step,
        "history": taps.history(demos),
        "rows": after[1],
        "target": None,
        "image": f"nav/images/{key}.jpg",
    }
    pixels = jpeg(shots[-1], widths[-1], heights[-1])
    if pixels == (root / source["image"]).read_bytes() or taps.has_contact_text(final):
        return "unchanged_or_contact"
    if not excluded.isdisjoint(
        fingerprints(prior, root) | fingerprints(final, root, pixels)
    ):
        return "overlap"
    return prior, final, pixels, evidence


def prepare_endpoints(root=taps.BASE):
    sources, groups, official = load_sources(root, 6)
    added, frozen, _, held_apps = load_extension(root, groups, official, sources)
    excluded = set().union(*split_fingerprints(root, groups, frozen, HELD).values())
    known = {}
    for item in groups["train"] + added:
        if item["app"] not in held_apps:
            known.setdefault(item["episode_id"], {})[item["step"]] = item
    rows, stats, seen = [], Counter(), set()
    for source in sources:
        if source == "splits.json":
            continue
        for eid, features in source_examples(root / source):
            if eid not in known:
                continue
            if eid in seen:
                raise ValueError("Duplicate source episode")
            seen.add(eid)
            result = endpoint_pair(features, known[eid], root, excluded)
            if isinstance(result, str):
                stats[result] += 1
                continue
            prior, final, pixels, evidence = result
            (root / final["image"]).write_bytes(pixels)
            rows.extend((prior, final))
            stats[evidence] += 1
        print(f"Scanned {source}", flush=True)
    if seen != known.keys() or sum(stats.values()) != len(seen):
        raise ValueError("Incomplete endpoint scan")
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    manifest = {
        "sources": sources,
        "counts": dict(stats),
        "episodes": len(seen),
        "pairs": len(rows) // 2,
        "sha256": sha256(data).hexdigest(),
    }
    dest = root / "endpoints6.jsonl"
    dest.with_suffix(".tmp").write_bytes(data)
    dest.with_suffix(".tmp").replace(dest)
    (root / "nav" / "endpoints6.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=int, default=2, choices=(2, 6, 20))
    parser.add_argument(
        "--endpoints", action="store_true", help="Build only paired training endpoints"
    )
    args = parser.parse_args()
    if args.endpoints:
        if args.shards != 6:
            parser.error("--endpoints requires --shards 6")
        prepare_endpoints()
    else:
        prepare(shards=args.shards)
