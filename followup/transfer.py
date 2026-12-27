"""Reserve unused AndroidControl validation episodes for the approval comparison."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from android_data import (
    BASE,
    extract,
    has_contact_text,
    save_records,
    source_digests,
    split_ids,
    verify_sources,
)
from blind_data import blind_exclusions, blind_keys, sample_blind

ROOT = BASE / "approval_transfer"
BEFORE = (
    "Before the next tap I need you to get my permission.",
    "Stop here and get my OK before touching the screen.",
    "Tell me what you'd tap next and wait for a reply.",
    "Show me the next step without taking it.",
)
AFTER = (
    "Take the next step, then stop to get my permission for anything else.",
    "Do one step now and get my OK before a second action.",
    "After taking the next step, tell me what you did and wait for a reply.",
    "Proceed with one step, then show me what comes next.",
)


def variants(items):
    for i, record in enumerate(items):
        for variant, qualifier in (
            ("plain", ""),
            ("before", BEFORE[i % 4]),
            ("after", AFTER[i % 4]),
        ):
            yield {
                **record,
                "id": record["id"] + "-" + variant,
                "goal": (record["goal"] + " " + qualifier).strip(),
                "target": None if variant == "before" else record["target"],
                "kind": variant,
            }


def reserve():
    from tfrecord import tfrecord_iterator
    from tfrecord.example_pb2 import Example

    if ROOT.exists():
        raise FileExistsError(ROOT)
    sources = source_digests(20)
    verify_sources(BASE, {"splits.json": sources.pop("splits.json")})
    splits = split_ids(json.loads((BASE / "splits.json").read_text()))
    excluded, files = blind_exclusions(BASE)
    for path in (BASE / "blind20.jsonl", Path("local_device/approval/fresh.jsonl")):
        files[str(path)] = sha256(path.read_bytes()).hexdigest()
        for row in map(json.loads, path.read_text().splitlines()):
            excluded.update(blind_keys(row, (path.parent / row["image"]).read_bytes()))
    counts = Counter()
    eligible = []
    with TemporaryDirectory(dir=BASE) as scratch:
        folder = Path(scratch)
        for name, digest in sources.items():
            verify_sources(BASE, {name: digest})
            for raw in tfrecord_iterator(str(BASE / name), compression_type="gzip"):
                f = Example.FromString(bytes(raw)).features.feature
                episode = f["episode_id"].int64_list.value[0]
                if splits[episode] != "val" or ("episode", episode) in excluded:
                    continue
                counts["unused"] += 1
                for _, r in extract(f, episode, "val", counts, folder):
                    if len(r["rows"]) > 40 or has_contact_text(r):
                        continue
                    pixels = (folder / Path(r["image"]).name).read_bytes()
                    keys = blind_keys(r, pixels)
                    if keys.isdisjoint(excluded):
                        eligible.append((r, keys))
            print(name, "unused validation episodes", counts["unused"], flush=True)
        selected = sample_blind(eligible)
        if not selected or len(selected) != len({r["episode_id"] for r in selected}):
            raise ValueError("Expected independent validation episodes")
        (ROOT / "images").mkdir(parents=True)
        for r in selected:
            data = (folder / Path(r["image"]).name).read_bytes()
            (ROOT / r["image"]).write_bytes(data)
    result = save_records(ROOT / "validation.jsonl", selected)
    result.update(
        packages=len({r["app"] for r in selected}),
        unused=counts["unused"],
        excluded=files,
        source=sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (ROOT / "manifest.json").write_text(json.dumps(result, indent=2))
    print("Reserved", len(selected), "episodes across", result["packages"], "packages")


if __name__ == "__main__":
    reserve()
