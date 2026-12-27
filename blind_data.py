"""Independent AndroidControl evaluation episodes. Never supply these to training."""

import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from android_data import (
    BASE,
    SOURCES,
    checked_split,
    extract,
    has_contact_text,
    projected_rows,
    save_records,
    source_digests,
    split_ids,
    verify_sources,
)


def blind_keys(item, pixels=None):
    """Match a whole episode, example, normalized goal, control list or image."""
    keys = {
        ("id", item["id"]),
        ("goal", " ".join(item["goal"].casefold().split())),
    }
    keys.update(("rows", digest) for digest in projected_rows(item))
    if "episode_id" in item:
        keys.add(("episode", item["episode_id"]))
    if pixels is not None:
        keys.add(("image", sha256(pixels).digest()))
    return keys


def blind_exclusions(root):
    device = root.parent / "local_device"
    folders = (
        root,
        root / "nav",
        root / "launch",
        root / "destinations",
        root / "destinations20",
        device,
        device / "search",
        device / "dialogs",
    )
    held = set()
    files = {}
    for folder in folders:
        for path in sorted(folder.glob("*.jsonl")):
            if path.name == "blind20.jsonl":
                continue
            digest = sha256()
            with path.open("rb") as rows:
                for line in rows:
                    digest.update(line)
                    item = json.loads(line)
                    pixels = None
                    if item.get("image"):
                        base = root.parent if folder == device else folder
                        image = (base / item["image"]).resolve()
                        if not image.is_relative_to(folder.resolve()):
                            raise ValueError(f"Image outside {folder}")
                        pixels = image.read_bytes()
                    held.update(blind_keys(item, pixels))
            files[str(path.relative_to(root.parent))] = digest.hexdigest()
    return held, files


def audit_blind(root=BASE):
    """Recheck the frozen selection after adding local training recordings."""
    raw = (root / "blind20.jsonl").read_bytes()
    expected = json.loads((root / "blind20.json").read_text())["blind20"]
    if sha256(raw).hexdigest() != expected["sha256"]:
        raise ValueError("Frozen blind split has changed")
    excluded, files = blind_exclusions(root)
    for line in raw.splitlines():
        item = json.loads(line)
        image = (root / item["image"]).resolve()
        if not image.is_relative_to(root.resolve()):
            raise ValueError("Unexpected blind image path")
        keys = blind_keys(item, image.read_bytes())
        if not keys.isdisjoint(excluded):
            raise ValueError("Overlap with a frozen evaluation example")
        excluded.update(keys)
    return len(files)


def sample_blind(candidates, limit=800):
    """Stable round robin by app. The ranking never uses the target."""
    buckets = defaultdict(list)
    for item, keys in candidates:
        order = sha256(f"blind-v1/{item['id']}".encode()).digest()
        buckets[item["app"]].append((order, item, keys))
    for bucket in buckets.values():
        bucket.sort(key=lambda entry: entry[0], reverse=True)
    selected = []
    used = set()
    while buckets and len(selected) < limit:
        for app in sorted(buckets, key=lambda name: buckets[name][-1][0]):
            bucket = buckets[app]
            while bucket:
                _, item, keys = bucket.pop()
                if keys.isdisjoint(used):
                    selected.append(item)
                    used.update(keys)
                    break
            if not bucket:
                del buckets[app]
            if len(selected) == limit:
                break
    return selected


def prepare_blind(root=BASE):
    """Freeze a new evaluation slice from unused official test episodes."""
    frozen = root / "blind20.json"
    existing = root / "blind20.jsonl"
    if frozen.exists() or existing.exists():
        metadata = json.loads(frozen.read_text())["blind20"]
        if sha256(existing.read_bytes()).hexdigest() != metadata["sha256"]:
            raise ValueError("Frozen blind split has changed")
        print(json.dumps(metadata, indent=2))
        return
    from tfrecord import tfrecord_iterator
    from tfrecord.example_pb2 import Example

    sources = source_digests(20)
    for folder in (root, root / "nav"):
        manifest = json.loads((folder / "manifest20.json").read_text())
        if manifest["sources"] != sources:
            raise ValueError(f"Expected complete 20-shard import in {folder}")
        train = checked_split(folder, manifest, "train", "20")
        if not train.startswith((folder / "train6.jsonl").read_bytes()):
            raise ValueError(f"Training prefix changed in {folder}")
        for name in ("dev", "test"):
            checked_split(folder, manifest, name)
        if folder == root:
            checked_split(folder, manifest, "val")
    del train
    for folder, count in ((root / "destinations", 6), (root / "destinations20", 20)):
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["sources"] != source_digests(count):
            raise ValueError(f"Wrong source set in {folder}")
        for name in ("train", "continue"):
            checked_split(folder, manifest, name)
    verify_sources(root, sources)
    splits = split_ids(json.loads((root / "splits.json").read_text()))
    held, inventories = blind_exclusions(root)
    stats = Counter()
    candidates = []
    with TemporaryDirectory(dir=root) as scratch:
        images = Path(scratch)
        for name in sources:
            if name in SOURCES:
                continue
            for raw in tfrecord_iterator(str(root / name), compression_type="gzip"):
                features = Example.FromString(bytes(raw)).features.feature
                episode = features["episode_id"].int64_list.value[0]
                if splits[episode] != "test":
                    continue
                stats["official_test_episodes"] += 1
                if ("episode", episode) in held:
                    stats["used_episodes"] += 1
                    continue
                for _, item in extract(features, episode, "test", stats, images):
                    if len(item["rows"]) > 40:
                        stats["over_40"] += 1
                        continue
                    if has_contact_text(item):
                        stats["contact"] += 1
                        continue
                    keys = blind_keys(
                        item, (images / Path(item["image"]).name).read_bytes()
                    )
                    if not keys.isdisjoint(held):
                        stats["overlap"] += 1
                        continue
                    candidates.append((item, keys))
            print(f"Checked {name}", flush=True)
        rejected = sum(
            value
            for key, value in stats.items()
            if key not in {"clicks", "official_test_episodes", "used_episodes"}
        )
        if len(candidates) + rejected != stats["clicks"]:
            raise ValueError("Incomplete blind click accounting")
        stats["eligible"] = len(candidates)
        stats["eligible_episodes"] = len({item["episode_id"] for item, _ in candidates})
        stats["eligible_apps"] = len({item["app"] for item, _ in candidates})
        selected = sample_blind(candidates)
        stats["diversity_or_cap"] = len(candidates) - len(selected)
        if not selected:
            raise ValueError("No independent test cases")
        for item in selected:
            path = root / item["image"]
            data = (images / path.name).read_bytes()
            if path.exists() and path.read_bytes() != data:
                raise ValueError(f"Conflicting image {path.name}")
            if not path.exists():
                path.write_bytes(data)
    result = save_records(root / "blind20.tmp", selected)
    output = {
        "sources": {
            name: digest for name, digest in sources.items() if name not in SOURCES
        },
        "official_split": "test",
        "split_file_md5": SOURCES["splits.json"],
        "excluded_files_sha256": inventories,
        "counts": dict(stats),
        "selection": "blind-v1",
        "blind20": result,
    }
    (root / "blind20.tmp").replace(existing)
    (root / "blind20.manifest.tmp").write_text(json.dumps(output, indent=2) + "\n")
    (root / "blind20.manifest.tmp").replace(frozen)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    prepare_blind()
