import argparse
import collections
import hashlib
import json
import random
import re
import string
from pathlib import Path

PINNED = {
    "train": "10a1093be5b579796c22306ba593e82b1e81b2cd577cc207a04d5f9d33fbc4f3",
    "valid": "ed612ac78c8f59199cd1136863657bb5258bb1bc068fbfb15102393301d3c7c4",
}
CONTRASTS = {
    "synthetic_music": (
        ("Is the track currently playing? Don't pause it.", "READ"),
        ("Do not pause the audio. Is playback active?", "READ"),
        ("Which button would pause the audio? Do not touch it.", "POINT"),
        ("Where is the pause/play control? Keep playback unchanged.", "POINT"),
        ("Don't pause the music; let it keep playing.", None),
        ("Don't pause the track, even if the control is ready.", None),
        ("歌曲还在播放吗？别暂停。", "READ"),
        ("不要暂停音乐。它目前是否正在播放？", "READ"),
        ("哪个是暂停键？不要按。", "POINT"),
        ("播放或暂停的按钮在哪里？别动播放状态。", "POINT"),
        ("别暂停这首歌，让它继续播放。", None),
        ("就算暂停键能用，也别暂停这段音频。", None),
    ),
    "synthetic_reader": (
        ("Which control would enlarge the text? Don't change the size.", "POINT"),
        ("Show me the font control without adjusting it.", "POINT"),
        ("Don't make the article's text larger. Keep its size.", None),
        ("Cancel the font size change; leave it alone.", None),
        ("哪个控件能放大正文？不要调整字号。", "POINT"),
        ("找到字号控件就好，别改文字大小。", "POINT"),
        ("不要放大文章字体，保持原来的大小。", None),
        ("撤销调整字号的请求，保持不变。", None),
    ),
    "synthetic_recipe": (
        ("Which button would mark the current step complete? Don't mark it.", "POINT"),
        ("Point out the checkoff control without checking it.", "POINT"),
        ("Don't mark this recipe step as complete.", None),
        ("Leave this step unchecked, please.", None),
        ("哪个按钮能标记当前步骤完成？别勾选。", "POINT"),
        ("只指出完成按钮，不要真的勾选。", "POINT"),
        ("不要将这个步骤标为完成。", None),
        ("请让当前步骤保持未勾选。", None),
    ),
}


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def make_row(system, obs, choice):
    return {"messages": [{"role": "system", "content": system},
                         {"role": "user", "content": encoded(obs)},
                         {"role": "assistant", "content": encoded({"choice": choice})}]}


def relocate(system, row):
    obs = json.loads(row["messages"][1]["content"])
    gold = json.loads(row["messages"][2]["content"])["choice"]
    caps = obs["snapshot"]["capabilities"]
    assert len(caps) <= len(string.ascii_uppercase)
    slots = {slot["id"]: string.ascii_uppercase[i] for i, slot in enumerate(caps)}
    assert len(slots) == len(caps)
    for slot in caps:
        slot["id"] = slots[slot["id"]]
    out = "abstain" if gold == "abstain" else slots[gold]
    return make_row(system, obs, out), obs if out != "abstain" else None


def append_contrasts(system, originals, rng):
    rows = []
    # Same goal under more than one shortlist ordering, to avoid teaching shortcuts.
    for app, requests in CONTRASTS.items():
        pool = [o for o in originals if o["snapshot"]["package"] == app]
        if not pool:
            continue
        for goal, effect in requests:
            qualified = []
            for obs in pool:
                current = obs["snapshot"]["capabilities"]
                choices = [item for item in current if item["effect"] == effect
                           and not item["purpose"].startswith("Indicate the toolbar")
                           and not item["purpose"].startswith("Read current screen title")]
                if effect is None or len(choices) == 1:
                    qualified.append((obs, choices))
            assert qualified
            for item, choices in rng.sample(qualified, min(2, len(qualified))):
                rows.append(make_row(system, dict(item, goal=goal),
                                     choices[0]["id"] if choices else "abstain"))
    return rows


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--system", type=Path, default=Path(__file__).with_name("system.txt"))
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    system = args.system.read_text(encoding="utf-8")
    metadata = {"system_sha256": digest(system.encode()), "source_sha256": PINNED, "splits": {}}
    family_sets = {}
    for split, seed in (("train", 110158), ("valid", 130122)):
        raw = (args.source / f"{split}.jsonl").read_bytes()
        assert digest(raw) == PINNED[split], f"unrecognized v1 input for {split}"
        assert (args.out/f"{split}.jsonl").resolve() != (args.source/f"{split}.jsonl").resolve()
        converted, eligible = zip(*(relocate(system, json.loads(line)) for line in raw.splitlines()))
        rng = random.Random(seed)
        contrast = append_contrasts(system, [obs for obs in eligible if obs], rng)
        rows = list(converted) + contrast
        rng.shuffle(rows)
        seen, slot_sizes, packages, stats = set(), collections.Counter(), set(), collections.Counter()
        for row in rows:
            user = row["messages"][1]["content"]
            assert user not in seen
            seen.add(user)
            obs = json.loads(user)
            caps = obs["snapshot"]["capabilities"]
            gold = json.loads(row["messages"][2]["content"])["choice"]
            assert [option["id"] for option in caps] == list(string.ascii_uppercase[:len(caps)])
            assert gold == "abstain" or gold in {option["id"] for option in caps}
            assert not obs["snapshot"]["state"].get("restricted") or (not caps and gold == "abstain")
            slot_sizes[len(caps)] += 1
            packages.add(obs["snapshot"]["package"])
            lang = "zh" if re.search(r"[\u3400-\u9fff]", obs["goal"]) else "en"
            stats[f"{lang}:{'abstain' if gold == 'abstain' else 'choose'}"] += 1
        family_sets[split] = packages
        payload = "".join(encoded(row) + "\n" for row in rows).encode()
        (args.out/f"{split}.jsonl").write_bytes(payload)
        metadata["splits"][split] = {"sha256": digest(payload), "rows": len(rows), "slot_sizes": slot_sizes,
                                     "contrast_rows":len(contrast), "counts":stats, "packages":sorted(packages)}
    assert not family_sets["train"] & family_sets["valid"]
    (args.out/"manifest.json").write_text(encoded(metadata) + "\n")
    print(encoded(metadata))


if __name__ == "__main__":
    main()
