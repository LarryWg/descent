"""Prepare grounded Pip tap examples from the official AndroidControl release."""

import argparse
import base64
import json
import re
from collections import Counter
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path

# Google Cloud Storage md5Hash values for the original compressed objects.
SOURCES = {
    "splits.json": "0Xn03OtQxw3DHeE3a90rkg==",
    "android_control-00000-of-00020": "QuhP+X5aiP+iD5amlNM6tA==",
    "android_control-00001-of-00020": "YEgUqLKmkb3Myu+sn8w9Hw==",
}
ADDITIONAL = (
    "mRohMITXMgOv5lW9uKZJzg==",
    "1iHt5nD8mJDebNXfbj+J9A==",
    "ZSFUhsEdL1vVQJFe2LqxHQ==",
    "cYA4TqdZfFsjB7W4EG0mGQ==",
    "7JbtvucLhWuXtqBbzgHMlQ==",
    "2HNcLWRLKhv0UThR5794aA==",
    "yZOE6/Ovq/pmw5LKS1YlLg==",
    "e18whCgrcbQPau+20rST7Q==",
    "bYj0TvfhuOWPEMDn5rebZw==",
    "WTUWA7Mb43BC136dE1dtbQ==",
    "WHKZpHKm7J2TPT1KcGViuA==",
    "XJsXkpP/+XuN+tSu/tbBAQ==",
    "7mIiIt7gp06xBCaBESPb6Q==",
    "fpY5ZABCLM6bNS6m3Yi3uA==",
    "B5GCzf12qeGXgWEf0Adu1w==",
    "4WtwF/Tx1c48pKyH/SGF5Q==",
    "Q8JvIFjosrJjLUKu9fgxgg==",
    "xuJJrmWvdUT1zlKYsKN0pg==",
)
RESERVED = re.compile(
    r"settings|documentsui|clock|calc|filemanager|(?:^|\.)files(?:\.|$)", re.IGNORECASE
)
BASE = Path("local_data")


def split_ids(splits):
    result = {}
    for name, ids in splits.items():
        for episode in ids:
            if episode in result:
                raise ValueError(f"Duplicate split assignment for episode {episode}")
            result[episode] = "val" if name == "validation" else name
    return result


def partition(official, packages):
    if official != "train":
        return official
    if not packages or any(RESERVED.search(app) for app in packages):
        return None
    # Never put different steps from one episode on opposite sides.
    groups = {
        "dev" if int(sha256(app.encode()).hexdigest(), 16) % 10 == 0 else "train"
        for app in packages
    }
    return groups.pop() if len(groups) == 1 else None


def contains(box, x, y):
    return box.left <= x < box.right and box.top <= y < box.bottom


def label(node, nodes):
    """Include captions of a pressable container, stopping at nested buttons."""
    pending = [node]
    seen = set()
    labels = []
    while pending:
        item = pending.pop()
        if item.unique_id in seen or not item.is_visible_to_user:
            continue
        seen.add(item.unique_id)
        if item is not node and item.is_clickable:
            continue
        text = " ".join(
            (item.text or item.content_description or item.hint_text).split()
        )
        if text:
            if text not in labels:
                labels.append(text)
        else:
            pending.extend(nodes[i] for i in reversed(item.child_ids) if i in nodes)
    return " ".join(labels)[:120].strip()


def row_for(node, nodes, width, height):
    b = node.bounds_in_screen
    bounds = [
        max(0, min(1000, v * 1000 // limit))
        for v, limit in zip(
            (b.left, b.top, b.right, b.bottom), (width, height, width, height)
        )
    ]
    if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        return None
    text = label(node, nodes)
    if not text:
        return None
    role = node.class_name.rsplit(".", 1)[-1]
    if not role.isalnum() or len(role) > 32:
        role = "button"
    state = ["tap"]
    if node.is_editable:
        role = "field"
    elif node.is_scrollable:
        role = "pane"
    elif node.is_checkable:
        role = "choice"
    if node.is_selected:
        state.append("selected")
    if node.is_checkable:
        state.append("checked" if node.is_checked else "unchecked")
    return [text, role, " ".join(state), bounds]


def ground(forest, x, y, width, height):
    """Match the original pixel before filtering out unnamed distractors."""
    if not (0 <= x < width and 0 <= y < height):
        return "outside_screen"
    active = [
        w for w in forest.windows if w.window_type == 1 and w.is_active and w.is_focused
    ]
    if len(active) != 1 or not active[0].tree.nodes:
        return "no_focused_app"
    window = active[0]
    occluders = [w.bounds_in_screen for w in forest.windows if w.layer > window.layer]
    if any(contains(b, x, y) for b in occluders):
        return "covered"
    nodes = {n.unique_id: n for n in window.tree.nodes}
    app = window.tree.nodes[0].package_name
    if not app or any(n.is_password for n in nodes.values()):
        return "unusable_screen"
    candidates = [
        n
        for n in nodes.values()
        if n.is_visible_to_user and n.is_enabled and n.is_clickable
    ]
    hits = [n for n in candidates if contains(n.bounds_in_screen, x, y)]
    if len(hits) != 1:
        return "ambiguous_or_missing"
    rows = []
    target = None
    for node in candidates:
        b = node.bounds_in_screen
        if any(
            contains(box, (b.left + b.right) // 2, (b.top + b.bottom) // 2)
            for box in occluders
        ):
            continue
        row = row_for(node, nodes, width, height)
        if row:
            rows.append([len(rows) + 1, *row])
            if node is hits[0]:
                target = len(rows)
    if not target:
        return "no_target_label"
    if len(rows) < 2:
        return "one_candidate"
    if sum(r[1].casefold() == rows[target - 1][1].casefold() for r in rows) > 1:
        return "repeated_label"
    return app, rows, target


def history(actions):
    # Keep navigation context without replaying typed values.
    return [
        {
            k: v
            for k, v in action.items()
            if k in {"action_type", "app_name", "direction", "x", "y"}
        }
        for action in actions
    ]


CONTACT = re.compile(
    r"[\w.+-]+@[\w.-]+\.\w{2,}"
    r"|(?:\b(?:phone|tel|mobile|call|fax|sms|text me)\b[\s:#.-]*|(?<!\w)\+)(?:[ ()-]*\d){9,15}\b"
    r"|\(\d{3}\)\s*\d{3}[- ]\d{4}\b",
    re.IGNORECASE,
)


def has_contact_text(record):
    """Flag obvious contacts in labels and prompts, without scanning pixels."""
    text = [record["goal"], record["instruction"]]
    text.extend(row[1] for row in record["rows"])
    text.extend(action.get("label", "") for action in record["history"])
    return any(CONTACT.search(value) for value in text)


def with_click_labels(records):
    """Add earlier demonstration labels from one split without changing it."""
    records = list(records)
    labels = {}
    for record in records:
        for key, label, role, *_ in record["rows"]:
            if key == record["target"] and role != "field":
                labels[record["episode_id"], record["step"]] = label
    result = []
    for record in records:
        prior = history(record["history"])
        if len(prior) != record["step"]:
            raise ValueError("Expected complete pre-action history")
        for step, action in enumerate(prior):
            label = labels.get((record["episode_id"], step))
            if label and action["action_type"] == "click":
                action["label"] = label
        result.append({**record, "history": prior})
    return result


def extract(features, episode, official, stats, image_dir, frozen_apps=None):
    from android_env.proto.a11y.android_accessibility_forest_pb2 import (
        AndroidAccessibilityForest,
    )
    from PIL import Image

    actions = list(map(json.loads, features["actions"].bytes_list.value))
    goal = features["goal"].bytes_list.value[0].decode().strip()
    result = []
    for step, action in enumerate(actions):
        if action["action_type"] != "click":
            continue
        stats["clicks"] += 1
        instruction = (
            features["step_instructions"].bytes_list.value[step].decode().strip()
        )
        if not goal or not instruction:
            stats["missing_instruction"] += 1
            continue
        forest = AndroidAccessibilityForest.FromString(
            features["accessibility_trees"].bytes_list.value[step]
        )
        width = features["screenshot_widths"].int64_list.value[step]
        height = features["screenshot_heights"].int64_list.value[step]
        match = ground(forest, action["x"], action["y"], width, height)
        if isinstance(match, str):
            stats[match] += 1
            continue
        app, rows, target = match
        key = f"{episode}_{step}"
        item = {
            "id": key,
            "episode_id": episode,
            "step": step,
            "app": app,
            "goal": goal,
            "instruction": instruction,
            "history": history(actions[:step]),
            "rows": rows,
            "target": target,
            "image": f"images/{key}.jpg",
        }
        result.append(item)
    packages = {item["app"] for item in result}
    split = partition(official, packages)
    if official == "train" and any(
        RESERVED.search(action.get("app_name", "").replace(" ", ""))
        for action in actions
        if action["action_type"] == "open_app"
    ):
        split = None
    if not split:
        stats["reserved_or_mixed"] += len(result)
        return
    if frozen_apps is not None and (
        split != "train" or not packages.isdisjoint(frozen_apps)
    ):
        stats["held_out_apps"] += len(result)
        return
    for item in result:
        png = features["screenshots"].bytes_list.value[item["step"]]
        with Image.open(BytesIO(png)) as image:
            if image.size != (
                features["screenshot_widths"].int64_list.value[item["step"]],
                features["screenshot_heights"].int64_list.value[item["step"]],
            ):
                stats["mismatched_dimensions"] += 1
                continue
            image = image.convert("RGB")
            image.thumbnail((512, 1024), Image.Resampling.LANCZOS)
            path = image_dir / Path(item["image"]).name
            if path.exists():
                encoded = BytesIO()
                image.save(encoded, "JPEG", quality=90)
                if path.read_bytes() != encoded.getvalue():
                    raise ValueError(f"Image changed for {item['id']}")
            else:
                image.save(path, "JPEG", quality=90)
        yield split, item


def projected_rows(item):
    """Compare the visible and tappable rows without package names or control IDs."""
    rows = [row[1:] for row in item["rows"]]
    return {
        sha256(json.dumps(visible).encode()).digest()
        for visible in (rows, [row for row in rows if "tap" in row[2].split()])
        if visible
    }


def fingerprints(item, folder, pixels=None):
    if pixels is None:
        pixels = (folder / item["image"]).read_bytes()
    return {
        sha256(json.dumps([item["app"], item["rows"]]).encode()).digest(),
        sha256(" ".join(item["goal"].casefold().split()).encode()).digest(),
        sha256(pixels).digest(),
    }


def deduplicate(groups, stats, root):
    """Earlier held-out partitions take precedence over training."""
    frozen = set()
    for split in ("test", "val", "dev", "train"):
        seen = set()
        for item in groups[split]:
            hashes = fingerprints(item, root)
            if not frozen.isdisjoint(hashes):
                stats["overlap"] += 1
                continue
            seen.update(hashes)
            yield split, item
        frozen.update(seen)


def source_digests(shards):
    if not 2 <= shards <= 20:
        raise ValueError("Choose between 2 and 20 shards")
    return SOURCES | {
        f"android_control-{i:05d}-of-00020": digest
        for i, digest in enumerate(ADDITIONAL[: shards - 2], start=2)
    }


def checked_split(root, manifest, split, suffix=""):
    raw = (root / f"{split}{suffix}.jsonl").read_bytes()
    if sha256(raw).hexdigest() != manifest["splits"][split]["sha256"]:
        raise ValueError(f"{split}{suffix} split changed since extraction")
    return raw


def load_baseline(root):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["sources"] != SOURCES:
        raise ValueError("Expected the original two-shard manifest")
    groups = {}
    for split in ("train", "dev", "val", "test"):
        raw = checked_split(root, manifest, split)
        groups[split] = [json.loads(line) for line in raw.splitlines()]
    return groups, Counter(manifest["counts"])


def load_six(root, groups):
    manifest = json.loads((root / "manifest6.json").read_text())
    if manifest["sources"] != source_digests(6):
        raise ValueError("Expected the six-shard manifest")
    for split in ("dev", "val", "test"):
        checked_split(root, manifest, split)
    raw = checked_split(root, manifest, "train", "6")
    if not raw.startswith((root / "train.jsonl").read_bytes()):
        raise ValueError("Six-shard split changed the original training prefix")
    groups["train"] = [json.loads(line) for line in raw.splitlines()]
    return Counter(manifest["counts"])


def frozen_screens(root, groups, include_navigation, *, projections=False):
    apps = set()
    hashes = set()
    for split in ("dev", "val", "test"):
        for item in groups[split]:
            apps.add(item["app"])
            hashes.update(fingerprints(item, root))
            if projections:
                hashes.update(projected_rows(item))
    navigation = {}
    if include_navigation:
        folder = root / "nav"
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["sources"] != SOURCES:
            raise ValueError("Expected original navigation splits")
        for split in ("dev", "test"):
            raw = checked_split(folder, manifest, split)
            navigation[split] = manifest["splits"][split]["sha256"]
            episodes = {item["episode_id"] for item in groups[split]}
            for line in raw.splitlines():
                item = json.loads(line)
                if item["episode_id"] not in episodes:
                    raise ValueError("Navigation holdout crosses the original split")
                apps.add(item["app"])
                hashes.update(fingerprints(item, folder))
                if projections:
                    hashes.update(projected_rows(item))
    return apps, hashes, navigation


def examples(root, sources, splits, stats, seen, frozen_apps=None):
    from tfrecord import tfrecord_iterator
    from tfrecord.example_pb2 import Example

    images = root / "images"
    images.mkdir(exist_ok=True)
    for name in sources:
        for record in tfrecord_iterator(str(root / name), compression_type="gzip"):
            features = Example.FromString(bytes(record)).features.feature
            episode = features["episode_id"].int64_list.value[0]
            if episode in seen:
                raise ValueError(f"Duplicate episode {episode}")
            seen.add(episode)
            stats["episodes"] += 1
            if frozen_apps is not None and splits[episode] != "train":
                count = sum(
                    json.loads(a)["action_type"] == "click"
                    for a in features["actions"].bytes_list.value
                )
                stats["extra_official_holdout"] += count
                stats["clicks"] += count
                continue
            yield from extract(
                features, episode, splits[episode], stats, images, frozen_apps
            )
        print(f"Processed {name}, {stats['episodes']} episodes total", flush=True)


def encoded_records(prefix, records):
    if prefix is not None:
        with prefix.open("rb") as stream:
            for line in stream:
                yield json.loads(line), line
    for row in records:
        yield row, (json.dumps(row, ensure_ascii=False) + "\n").encode()


def save_records(path, records, prefix=None):
    """Write a verified prefix and stream new examples one at a time."""
    digest = sha256()
    apps = set()
    episodes = set()
    count = 0
    with path.open("wb") as output:
        for row, line in encoded_records(prefix, records):
            output.write(line)
            digest.update(line)
            apps.add(row["app"])
            episodes.add(row["episode_id"])
            count += 1
    return {
        "examples": count,
        "apps": len(apps),
        "episodes": len(episodes),
        "sha256": digest.hexdigest(),
    }


def accepted_additions(root, records, stats, held, *, projections=False):
    for split, item in records:
        if split != "train":
            raise ValueError("Expected a training episode")
        if not held.isdisjoint(fingerprints(item, root)):
            stats["overlap"] += 1
        elif projections and not held.isdisjoint(projected_rows(item)):
            stats["projection_overlap"] += 1
        else:
            yield item


def verify_sources(root, sources):
    for name, digest in sources.items():
        with (root / name).open("rb") as stream:
            if base64.b64encode(file_digest(stream, "md5").digest()).decode() != digest:
                raise ValueError(f"Unexpected content for {name}")


def prepare(root=BASE, shards=2):
    sources = source_digests(shards)
    verify_sources(root, sources)
    splits = split_ids(json.loads((root / "splits.json").read_text()))
    suffix = str(shards) if shards > 2 else ""
    manifest = {"sources": sources, "counts": {}, "splits": {}}
    if shards == 2:
        groups = {k: [] for k in ("train", "dev", "val", "test")}
        stats = Counter()
        names = [name for name in sources if name != "splits.json"]
        for group, item in examples(root, names, splits, stats, set()):
            groups[group].append(item)
        accepted = {k: [] for k in groups}
        for split, item in deduplicate(groups, stats, root):
            accepted[split].append(item)
        for split, items in accepted.items():
            manifest["splits"][split] = save_records(root / f"{split}.tmp", items)
        outputs = tuple(accepted)
    else:
        groups, stats = load_baseline(root)
        base = 6 if shards > 6 else 2
        if base == 6:
            stats = load_six(root, groups)
        frozen_apps, held, navigation = frozen_screens(
            root, groups, base == 6, projections=base == 6
        )
        if navigation:
            manifest["navigation_holdout_sha256"] = navigation
            if any(
                not held.isdisjoint(fingerprints(row, root)) for row in groups["train"]
            ):
                raise ValueError("Frozen training prefix overlaps the evaluation data")
        seen = {item["episode_id"] for rows in groups.values() for item in rows}
        prior_sources = source_digests(base)
        names = [name for name in sources if name not in prior_sources]
        records = examples(root, names, splits, stats, seen, frozen_apps)
        prefix = root / ("train6.jsonl" if base == 6 else "train.jsonl")
        manifest["splits"] = json.loads((root / "manifest.json").read_text())["splits"]
        manifest["splits"]["train"] = save_records(
            root / f"train{suffix}.tmp",
            accepted_additions(root, records, stats, held, projections=base == 6),
            prefix,
        )
        outputs = (f"train{suffix}",)
    manifest["counts"] = dict(stats)
    rejected = sum(
        count for name, count in stats.items() if name not in {"episodes", "clicks"}
    )
    accepted_count = sum(row["examples"] for row in manifest["splits"].values())
    if rejected + accepted_count != stats["clicks"]:
        raise ValueError("Incomplete click accounting")
    for name in outputs:
        (root / f"{name}.tmp").replace(root / f"{name}.jsonl")
    path = root / f"manifest{suffix}.json"
    path.with_suffix(".tmp").write_text(json.dumps(manifest, indent=2) + "\n")
    path.with_suffix(".tmp").replace(path)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=int, default=2, choices=range(2, 21))
    prepare(shards=parser.parse_args().shards)
