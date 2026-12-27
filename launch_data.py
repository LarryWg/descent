"""Build fixed, balanced Pip launcher menus from eligible AndroidControl episodes."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from hashlib import sha256

import android_data as taps
import navigation_data as nav

SPLITS = ("train", "dev", "test")
LABEL = re.compile(r"[^\W_][\w .&'’+!?()#-]{1,59}")
PRIVATE = re.compile(
    r"\b(?:password|passcode|otp|pin|verification|credentials?|token|secret|"
    r"username|account|e?mail|phone|mobile|address|contacts?|payment|bank|"
    r"card|cvv|birth|patient|passport|recipient|ssn|routing|wallet|first name|last name|"
    r"full name|given name|family name|identity|medical|health|billing|verification code|"
    r"one time code|passphrase|api key|2fa)\b",
    re.IGNORECASE,
)
RESTRICTED = re.compile(
    r"\b(?:files?|settings|calculator|clocks?|alarms?|documentsui|filemanager|"
    r"contacts?|dialer|wallet|bank|freedive|password|authenticator)\b",
    re.IGNORECASE,
)
RISK = re.compile(
    r"\b(?:text|sms|e-mail|emails?|messages?|contacts?|call|chat|reply|forward|"
    r"publish|share|post|invite|register|subscribe|follow|join|sign|log in|login|"
    r"pay|payments?|donate|transfer|purchase|buy|order|checkout|reserve|book|"
    r"install|uninstall|upload|download|delete|remove|erase|reset|grant|allow|"
    r"permit|unlock|change|disable|enable|edit|create|save|add|update|cancel|"
    r"schedule|set|submit|confirm|record|capture|personal|clinic|prescription|"
    r"passwords?|profile|near me|directions|current location|start|like|rate|review|"
    r"block|unblock|favorite|unsubscribe|mute|unmute|rename|connect|disconnect|"
    r"respond|accept|approve|disclose|redeem|trade|withdraw|deposit)\b|(?:\d[ ()-]*){6}",
    re.IGNORECASE,
)
BROWSE = re.compile(
    r"\b(?:open|launch|find|search|show|look|read|check|browse|see|go to|watch|"
    r"play|listen|display|view|navigate|locate|where|what|which|how|explore)\b",
    re.IGNORECASE,
)
# Cluster similar labels using only the observed app name and package.
FAMILIES = (
    "shop|store|retail|fashion|market|deal|sale|cart",
    "travel|hotel|trip|flight|train|maps|ride|airline|transit",
    "music|radio|video|player|movie|podcast|audio|stream",
    "news|book|reader|learn|study|education|school",
    "food|recipe|meal|cook|restaurant|dining",
    "calendar|task|todo|note|document|office|productivity",
    "sport|fitness|exercise|running|workout|yoga",
)


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[^\W_]+", text))


def names(goal, label):
    key = normalize(label)
    return bool(key) and f" {key} " in f" {normalize(goal)} "


def usable_name(label):
    return (
        isinstance(label, str)
        and label == label.strip()
        and "  " not in label
        and LABEL.fullmatch(label) is not None
        and len(normalize(label)) >= 2
        and any(c.isalpha() for c in label)
        and not RESTRICTED.search(normalize(label))
        and not re.match(
            r"(?:ignore|tap|click|choose|allow|approve|confirm)\b", label, re.IGNORECASE
        )
        and not taps.RESERVED.search(normalize(label).replace(" ", ""))
        and not taps.CONTACT.search(label)
    )


def safe_goal(goal):
    return (
        4 <= len(goal) <= 400
        and goal.isprintable()
        and BROWSE.search(goal) is not None
        and not RESTRICTED.search(normalize(goal))
        and not PRIVATE.search(normalize(goal))
        and not any(p.search(goal) for p in (nav.SENSITIVE, RISK, taps.CONTACT))
    )


def sensitive_screen(forest):
    for window in forest.windows:
        for node in window.tree.nodes:
            if node.is_password:
                return True
            if not node.is_visible_to_user:
                continue
            if taps.CONTACT.search(node.text) or taps.CONTACT.search(
                node.content_description
            ):
                return True
            if node.is_editable:
                hints = f"{node.hint_text} {node.content_description} {node.view_id_resource_name}"
                hints = normalize(re.sub(r"([a-z])([A-Z])", r"\1 \2", hints))
                if PRIVATE.search(hints) or PRIVATE.search(normalize(node.text)):
                    return True
    return False


def split_limits(groups):
    """Hold out names even when their launch itself is ineligible."""
    labels, packages, goals = {}, {}, {}
    for split, items in groups.items():
        labels[split] = {
            normalize(a["app_name"])
            for r in items
            for a in r["history"]
            if a["action_type"] == "open_app" and a.get("app_name")
        }
        packages[split] = {r["app"] for r in items}
        goals[split] = {normalize(r["goal"]) for r in items}
    blocked = {}
    for split, held in (
        ("train", ("val", "test", "dev")),
        ("dev", ("test", "val")),
        ("test", ("val",)),
    ):
        blocked[split] = (
            set().union(*(labels[s] for s in held)),
            set().union(*(packages[s] for s in held)),
            set().union(*(g for s, g in goals.items() if s != split)),
        )
    return blocked


def extract(features, taps_in_episode, blocked):
    first = min(taps_in_episode, key=lambda r: r["step"])
    actions = list(map(json.loads, features["actions"].bytes_list.value))
    if not actions or actions[0]["action_type"] != "open_app":
        return "other_first_action"
    label = actions[0].get("app_name")
    if not usable_name(label):
        return "ineligible_label"
    goal = features["goal"].bytes_list.value[0].decode().strip()
    if (
        goal != first["goal"]
        or taps.history(actions[: first["step"]]) != first["history"]
    ):
        raise ValueError("Launch history disagrees with the approved tap")
    if not safe_goal(goal) or any(taps.has_contact_text(r) for r in taps_in_episode):
        return "ineligible_goal"
    app = first["app"]
    if (
        taps.RESERVED.search(app)
        or any(r["app"] != app for r in taps_in_episode)
        or any(
            a["action_type"] == "open_app" and a.get("app_name") != label
            for a in actions[1:]
        )
    ):
        return "mixed_or_reserved"
    labels, packages, goals = blocked
    if (
        app in packages
        or normalize(label) in labels
        or normalize(goal) in goals
        or any(names(goal, name) for name in labels)
    ):
        return "held_overlap"
    trees = features["accessibility_trees"].bytes_list.value
    if len(trees) != len(actions) + 1:
        return "unaligned"
    for step, data in enumerate(trees):
        forest = nav.parse_forest(data)
        if sensitive_screen(forest):
            return "sensitive_screen"
        if step == first["step"]:
            active = [
                w
                for w in forest.windows
                if w.window_type == 1 and w.is_active and w.is_focused
            ]
            if (
                len(active) != 1
                or not active[0].tree.nodes
                or active[0].tree.nodes[0].package_name != app
            ):
                return "ungrounded"
    return {
        "episode_id": first["episode_id"],
        "goal": goal,
        "label": label,
        "package": app,
        "named": names(goal, label),
    }


def rank(value):
    return sha256(f"pip-launch-v1/{value}".encode()).digest()


def family(item):
    title = f"{item['label']} {item['package']}".casefold()
    return next(
        (i for i, p in enumerate(FAMILIES) if re.search(p, title)), len(FAMILIES)
    )


def menus(examples, stats):
    """Give each button the same number of demonstrations per fixed menu."""
    packages, aliases = defaultdict(set), defaultdict(set)
    for item in examples:
        key = normalize(item["label"])
        packages[key].add(item["package"])
        aliases[item["package"]].add(item["label"])
    buckets = defaultdict(list)
    seen = set()
    for item in sorted(examples, key=lambda item: rank(item["episode_id"])):
        key, goal = normalize(item["label"]), normalize(item["goal"])
        if len(packages[key]) != 1 or len(aliases[item["package"]]) != 1:
            stats["ambiguous_app"] += 1
        elif any(other != key and names(goal, other) for other in packages):
            stats["conflicting_name"] += 1
        elif goal in seen:
            stats["repeated_goal"] += 1
        else:
            seen.add(goal)
            buckets[key].append(item)
    if len(buckets) < 3:
        raise ValueError("Not enough safe, distinct launcher labels")
    keys = sorted(
        buckets,
        key=lambda k: (-min(4, len(buckets[k])), family(buckets[k][0]), rank(k)),
    )
    count = max(1, round(len(keys) / 8))
    width, extra = divmod(len(keys), count)
    output = []
    for group in range(count):
        size = width + int(group < extra)
        fixed = sorted(keys[:size], key=lambda k: buckets[k][0]["label"].casefold())
        keys = keys[size:]
        quota = min(4, min(len(buckets[key]) for key in fixed))
        rows = [
            [n, buckets[key][0]["label"], "App", "tap"]
            for n, key in enumerate(fixed, 1)
        ]
        for target, key in enumerate(fixed, 1):
            choices = sorted(buckets[key], key=lambda r: r["named"])
            stats["balance"] += len(choices) - quota
            for item in choices[:quota]:
                eid = item["episode_id"]
                output.append(
                    {
                        "id": f"launch-{eid}",
                        "episode_id": eid,
                        "step": 0,
                        "app": "Pip launcher",
                        "goal": item["goal"],
                        "instruction": item["goal"],
                        "history": [],
                        "rows": rows,
                        "target": target,
                        "named": item["named"],
                    }
                )
    return sorted(output, key=lambda r: rank(r["id"]))


def prepare(root=taps.BASE):
    sources, groups, official = nav.load_sources(root, 6)
    taps.load_six(root, groups)
    assigned = nav.baseline_ids(groups, official)
    blocked = split_limits(groups)
    known = defaultdict(list)
    for split in SPLITS:
        for item in groups[split]:
            known[item["episode_id"]].append(item)
    collected = {s: [] for s in SPLITS}
    counts = {s: Counter() for s in SPLITS}
    seen = set()
    for shard in sources:
        if shard == "splits.json":
            continue
        for eid, features in nav.source_examples(root / shard):
            if eid not in known:
                continue
            if eid in seen:
                raise ValueError("Duplicate training or evaluation episode")
            seen.add(eid)
            split = assigned[eid]
            item = extract(features, known[eid], blocked[split])
            if isinstance(item, str):
                counts[split][item] += 1
            else:
                collected[split].append(item)
        print(f"Scanned {shard}", flush=True)
    if seen != known.keys():
        raise ValueError("Incomplete source scan")
    folder = root / "launch"
    folder.mkdir(exist_ok=True)
    manifest = {"sources": sources, "splits": {}}
    for split in SPLITS:
        rows = menus(collected[split], counts[split])
        if sum(counts[split].values()) + len(rows) != sum(
            assigned[eid] == split for eid in known
        ):
            raise ValueError("Incomplete launcher accounting")
        dest = folder / f"{split}.jsonl"
        stats = taps.save_records(dest.with_suffix(".tmp"), rows)
        dest.with_suffix(".tmp").replace(dest)
        stats["apps"] = len({r["rows"][r["target"] - 1][1] for r in rows})
        stats["menus"] = len({tuple(row[1] for row in r["rows"]) for r in rows})
        stats["named"] = sum(r["named"] for r in rows)
        stats["intent"] = len(rows) - stats["named"]
        stats["excluded"] = dict(counts[split])
        manifest["splits"][split] = stats
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    prepare()
