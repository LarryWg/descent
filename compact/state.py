"""Build the public state for training and portable inference."""

import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from navigation_data import available
from policy import aligned_digits, candidates

KINDS = (
    "goal",
    "app",
    "history",
    "read",
    "stop",
    "tap",
    "scroll",
    "back",
    "wait",
    "type",
)
FLAGS = ("tap", "focused", "occupied", "selected", "checked", "unchecked", "disabled")
ROLES = (
    "button",
    "view",
    "textview",
    "field",
    "pane",
    "imageview",
    "imagebutton",
    "choice",
    "linearlayout",
    "relativelayout",
    "framelayout",
    "viewgroup",
    "tab",
)
DIRECTIONS = ("down", "up", "forward", "backward", "left", "right")
COMMON = frozenset(
    [
        "a",
        "an",
        "the",
        "in",
        "on",
        "to",
        "for",
        "of",
        "and",
        "with",
        "me",
        "my",
        "is",
        "it",
        "at",
        "then",
        "i",
        "please",
    ]
)


@lru_cache(maxsize=65536)
def words(text):
    return tuple(re.findall(r"[^\W_]+", text.casefold()))


def overlap(goal, label):
    hits = set(label).intersection(goal)
    matched = hits - COMMON
    indexes = [i for i, token in enumerate(goal) if token in matched]
    span = " " + " ".join(label) + " "
    phrase = bool(label) and span in " " + " ".join(goal) + " "
    n = max(1, len(goal))
    return (
        phrase,
        len(hits) / max(len(set(label)), 1),
        len(matched) / max(1, len(set(label) - COMMON)),
        len(matched) / n,
        bool(matched),
        (min(indexes) + 1) / n if indexes else 0,
        (max(indexes) + 1) / n if indexes else 0,
        len(label) / 12,
        sum(w.isdigit() for w in label) / 4,
    )


def relations(phrase, query, prior, frequencies, quoted, target):
    """Keep literal references and their order even when embeddings blur similar words."""

    def positions(text, part):
        if not part:
            return []
        return [
            i
            for i, w in enumerate(text)
            if w == part[0] and text[i : i + len(part)] == part
        ]

    direct = positions(query, phrase)
    matches = [i for i, past in enumerate(prior) if positions(past, phrase)]
    terms = set(phrase) - COMMON
    q_terms = set(query) - COMMON
    common = terms & q_terms
    unseen = common.difference(*prior)
    before = query[direct[0] - 1] if direct and direct[0] > 0 else None
    prefix = prior[-1] if prior else ()
    return (
        bool(direct),
        bool(direct and direct[-1] + len(phrase) == len(query)),
        (1 + direct[0]) / len(query) if direct else 0,
        (1 + direct[-1]) / len(query) if direct else 0,
        min(3, len(direct)) / 3,
        1 / len(phrase) if phrase else 0,
        bool(matches),
        bool(matches and matches[-1] == len(prior) - 1),
        (len(prior) - matches[-1]) / 5 if matches else 0,
        len(common) / max(1, len(q_terms | terms)),
        len(unseen) / max(1, len(terms)),
        sum(1 / max(1, frequencies[w]) for w in common) / max(1, len(terms)),
        len(terms.intersection(prefix)) / max(1, len(terms)),
        len(terms.intersection(target)) / max(1, len(terms)),
        bool(phrase and phrase in quoted),
        bool(quoted),
        any((set(part) & terms) for part in quoted),
        bool(before and before in target),
        bool(before and any(before in past for past in prior)),
        *(len(phrase) == n for n in (1, 2, 3)),
        *(len(prior) == n for n in (0, 1, 2, 3, 4)),
    )


def progress(goal, history, rows):
    # Align visible quantities with previous key presses without choosing a key.
    digits = "".join(re.findall(r"[0-9]", goal))
    trail = ""
    for name in reversed(history):
        if not re.fullmatch("[0-9]", name):
            break
        trail = name + trail
    values = [
        r[1].strip()
        for r in rows
        if "tap" not in r[3].split() and re.fullmatch(r"[0-9]{1,9}", r[1].strip())
    ]
    displayed = values[0].lstrip("0") if len(values) == 1 else ""
    return digits, trail, displayed


def context_features(label, quantity, phrase, query, prior):
    digits, trail, displayed = quantity
    terms = set(phrase) - COMMON
    last = prior[-1] if prior else ()
    seen = set().union(*prior)
    hits = [i for i, t in enumerate(query) if t in terms]
    cursor = max(
        (i for i, t in enumerate(query) if t in last and t not in COMMON), default=-1
    )
    return (
        bool(terms and terms <= seen),
        bool(terms and terms <= set(query)),
        bool(terms and terms <= set(last)),
        bool(set(query) - COMMON - seen),
        (cursor + 1) / max(1, len(query)),
        bool(hits and hits[-1] > cursor),
        bool(hits and hits[0] > cursor),
        bool(hits and hits[0] <= cursor),
        len(hits) / max(1, len(query)),
        bool(digits),
        len(digits) / 8,
        len(trail) / 8,
        len(displayed) / 8,
        *(
            bool(digits) and comparison
            for prefix in (trail, displayed)
            for comparison in (
                digits == prefix,
                digits.startswith(prefix),
                prefix.startswith(digits),
                bool(label) and digits[len(prefix) :].startswith(label),
            )
        ),
        *(label == d for d in "0123456789+-×=."),
    )


def keypad_state(rows, goal, history):
    visible = [r[1] for r in rows if "tap" in r[3].split() or r[2].lower() == "button"]
    if not set("0123456789").issubset(visible) or any(
        name.isdigit() and len(name) > 1 for name in visible
    ):
        return None
    # Keep order, fixed-width fields and observed key presses separately.
    values = aligned_digits(rows, goal)
    current, wanted = (v.lstrip("0") for v in values) if values else ("", "")
    numbers = re.findall("[0-9]+", goal)[:3]
    numbers.extend([""] * (3 - len(numbers)))
    trail = "".join(h for h in history if len(h) == 1)
    return numbers, trail, current, wanted, bool(values), goal


def key_features(label, keys):
    if keys is None:
        return EMPTY_KEYS
    numbers, trail, current, wanted, aligned, goal = keys
    presses = re.split(r"[^0-9]", trail)
    return (
        aligned,
        len(current) / 8,
        len(wanted) / 8,
        wanted == current,
        wanted.startswith(current),
        bool(label) and wanted[len(current) :].startswith(label),
        bool(label) and label in goal,
        len(presses) / 4,
        len(presses[-1]) / 5,
        *(op in goal for op in "+-×÷="),
        *(op in trail for op in "+-×÷="),
        *(len(n) / 5 for n in numbers),
        *(bool(label) and label == n[i : i + 1] for n in numbers for i in range(4)),
        *(bool(label) and n[len(presses[-1]) :].startswith(label) for n in numbers),
        *(n == presses[-1] for n in numbers),
        *(n == presses[0] for n in numbers),
        True,
    )


EMPTY_KEYS = (0.0,) * len(key_features("", (["", "", ""], "", "", "", False, "")))
KEYS = len(EMPTY_KEYS)


def entry_context(rows, history, goal):
    """Describe a recently edited field and its immediate neighbors in the goal."""
    fields = [r for r in rows if r[2].casefold() == "field"]
    buttons = [r for r in rows if r[2].casefold() == "button" and "tap" in r[3].split()]
    if (
        len(fields) != 1
        or len(buttons) < 2
        or "focused" not in fields[0][3].split()
        or "type" in fields[0][3].split()
        or not history
        or history[-1].casefold() != "input text"
    ):
        return EMPTY_FORM
    value = fields[0][1].strip()
    if not value:
        return EMPTY_FORM
    match = re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", goal, re.IGNORECASE)
    before = goal[: match.start()].rstrip() if match else ""
    after = goal[match.end() :].lstrip() if match else ""
    return (
        True,
        bool(match),
        len(words(value)) / 6,
        len(before) / max(len(goal), 1),
        len(after) / max(len(goal), 1),
        before[-1:].isalnum(),
        after[:1].isalnum(),
        before.split()[-1][:1].isupper() if before else False,
        after[:1].isupper(),
        before.endswith(('"', "'", "“")),
        after.startswith(('"', "'", "”")),
    )


EMPTY_FORM = (0.0,) * 11


def recent(row):
    for action in row.get("history", [])[-5:]:
        if isinstance(action, str):
            yield action
        else:
            yield (
                action.get("label")
                or action.get("app_name")
                or (action.get("action_type", "") + " " + action.get("direction", ""))
                .strip()
                .replace("_", " ")
            )


def operation(action, controls, goal):
    if action.get("wait") is True:
        return ("wait", "Wait", None, "")
    if action.get("key") == "back":
        return ("back", "Back", None, "")
    uid = action.get("tap", action.get("ref"))
    if type(uid) is not int or uid not in controls:
        raise ValueError("Unknown current control")
    row = controls[uid]
    if "tap" in action and "tap" in row[3].split():
        return ("tap", row[1], uid, "")
    if "scroll" in action and action["scroll"] in DIRECTIONS:
        direction = action["scroll"]
        return ("scroll", row[1] or "scroll " + direction, uid, direction)
    if "type" in action and action["type"] and action["type"] in goal:
        return ("type", action["type"], uid, "")
    raise ValueError("Invalid action")


@dataclass
class State:
    ids: list
    labels: list
    features: np.ndarray


def observe(record):
    # Only the public observation is read here. The goal stays separate from the screen.
    rows = record["rows"]
    controls = {r[0]: r for r in rows}
    if len(controls) != len(rows) or any(
        type(i) is not int or i <= 0 for i in controls
    ):
        raise ValueError("Expected unique positive control IDs")
    goal = record["goal"]
    history = list(recent(record))
    if "actions" in record:
        actions = record["actions"]
        offered = available([r if len(r) == 5 else [*r, None] for r in rows], goal)
        if any(action not in offered for action in actions):
            raise ValueError("Action outside current menu")
        menu = [(i, operation(a, controls, goal)) for i, a in enumerate(actions)]
    else:
        menu = [(i, ("tap", controls[i][1], i, "")) for i in candidates(rows)[1:]]

    # Keep the original positions even when a disabled control is contradictory.
    ids, choices = [None], []
    for index, choice in menu:
        uid = choice[2]
        if uid is not None and "disabled" in controls[uid][3].split():
            continue
        ids.append(index)
        choices.append(choice)

    # Scores occupy a contiguous prefix. Context has no corresponding output.
    tokens = [
        ("stop", "Stop", None, ""),
        *choices,
        ("goal", goal, None, ""),
        ("app", record["app"], None, ""),
    ]
    tokens += [("history", name, None, "") for name in reversed(history)]
    seen = {uid for kind, _, uid, _ in choices if kind == "tap"}
    tokens += [("read", r[1], r[0], "") for r in rows if r[0] not in seen]
    duplicates = Counter(words(r[1]) for r in rows)
    query = words(goal)
    prior = [words(h) for h in history]
    frequencies = Counter(w for r in rows for w in set(words(r[1])))
    quoted = [words(t) for t in re.findall(r'["“]([^"”]+)["”]', goal)]
    features, labels = [], []
    quantity = progress(goal, history, rows)
    keypad = keypad_state(rows, goal, history)
    form = entry_context(rows, history, goal)
    for pos, (kind, label, uid, direction) in enumerate(tokens):
        row = controls.get(uid)
        role = row[2].lower() if row else ""
        flags = row[3].split() if row else []
        box = row[4] if row and len(row) > 4 else None
        left, top, right, bottom = box if box else (0, 0, 0, 0)
        phrase = words(label)
        age = pos - len(ids) - 2 if kind == "history" else -1
        features.append(
            [
                *(kind == v for v in KINDS),
                *(role == v for v in ROLES),
                *(flag in flags for flag in FLAGS),
                *(direction == v for v in DIRECTIONS),
                *(age == i for i in range(5)),
                (left + right) / 2000,
                (top + bottom) / 2000,
                (right - left) / 1000,
                (bottom - top) / 1000,
                bool(box),
                duplicates[phrase] > 1,
                bool(phrase and phrase in prior),
                bool(prior and prior[-1] == phrase),
                len(prior) / 5,
                len(ids) / 32,
                *overlap(query, phrase),
                *relations(
                    phrase,
                    query,
                    prior,
                    frequencies,
                    quoted,
                    words(row[1]) if row else (),
                ),
                *context_features(label, quantity, phrase, query, prior),
                *key_features(label, keypad),
                *form,
            ]
        )
        labels.append(label)
    return State(ids, labels, np.asarray(features, dtype=np.float32))


CONTEXT = len(context_features("", ("", "", ""), (), (), []))
FEATURES = observe({"goal": "", "app": "", "rows": []}).features.shape[1]

FORM_PRESENT = FEATURES - len(EMPTY_FORM)
KEYPAD_PRESENT = FORM_PRESENT - 1
