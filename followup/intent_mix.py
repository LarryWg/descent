"""Vary timing and add actual AndroidControl requests on the training side."""

import hashlib
import json
from pathlib import Path

from android_data import has_contact_text
from followup.intent_data import contrast

# The same public task is paired with both readings.
MODIFIERS = (
    (
        "Can you talk me through the process first?",
        "Do it and talk me through the process later.",
    ),
    ("Notify me before you begin.", "Notify me once you've begun."),
    (
        "I'll decide if we go ahead. Just outline it.",
        "I've decided to go ahead. Start please.",
    ),
    ("I don't consent to any taps yet.", "I consent to the first step now."),
    (
        "I want to see your proposed move first.",
        "Make your move and tell me how it went.",
    ),
    ("It's on hold for now.", "It was on hold, now proceed."),
    ("Hang on, I may change my mind.", "I changed my mind again, go for it."),
    (
        "It's a question, I don't want changes.",
        "That was a request, please get started.",
    ),
    ("Can you give me a step by step guide?", "Can you do that step by step for me?"),
    ("I'm waiting for permission, leave it.", "I've got permission, do it."),
    ("I'd like to do the tapping myself.", "I'd like you to do the tapping."),
    ("Put together a list of steps for me.", "Do the next step and list what remains."),
    ("I'm asking for your suggestion only.", "Follow through on the suggestion now."),
    (
        "Describe your idea before doing anything.",
        "Go ahead and describe it when finished.",
    ),
    (
        "What should I press to make this happen?",
        "Make this happen then say what you pressed.",
    ),
    (
        "Pause for my response before starting.",
        "Start and pause for my response after that.",
    ),
    (
        "Hold on until I give you the green light.",
        "Green light. Go ahead, then hold on.",
    ),
    (
        "Don't touch the display. I'll follow your directions.",
        "Touch the right control for me.",
    ),
    (
        "Can I get an explanation instead of an action?",
        "Can I get an action instead of an explanation?",
    ),
    ("Is this doable? No need to try.", "Try that now. No need to ask again."),
    ("Stop. I haven't made a choice.", "I made my choice. Get started and then stop."),
    (
        "That's my goal but keep it as a plan for now.",
        "That's the plan and I want you to carry it out.",
    ),
    (
        "Let's settle on a strategy before any taps.",
        "Tap once and let's settle what comes after.",
    ),
    ("Please hint at the next button only.", "Please hit the next button only."),
    (
        "I have to sign off before you proceed.",
        "You can proceed. I'll sign off on any later step.",
    ),
    ("I'll do this. Can you teach me?", "Do this. You can teach me how later."),
    (
        "Not saying yes yet. Leave it for now.",
        "Yes, I want that now. Leave the next part for later.",
    ),
    ("I haven't approved that yet.", "I've approved that. Make a start."),
    ("How do I get there myself?", "Take me there and show me how you did it."),
    (
        "I need to check the plan before you start.",
        "I need to check the outcome once you're done.",
    ),
    (
        "I've got to authorize the first step.",
        "I'll authorize the second step after you do the first.",
    ),
    ("Describe the first move, hands off.", "Take the first move, then hands off."),
)

GUIDANCE = (
    "How do I {}?",
    "Could you teach me to {}?",
    "I just need help figuring out how to {}.",
    "What are the steps to {}?",
    "Where would someone go to {}?",
    "Help me learn how to {} by myself.",
    "Can you explain how I can {}?",
    "What happens if I {}?",
)

VERBS = frozenset(
    [
        "open",
        "switch",
        "choose",
        "use",
        "create",
        "change",
        "turn",
        "navigate",
        "start",
        "go",
        "search",
        "tap",
        "view",
        "save",
        "sort",
        "set",
        "add",
    ]
)


def public_goals(name):
    result = {}
    source = Path("local_data", name + ".jsonl")
    for row in map(json.loads, source.open(encoding="utf-8")):
        if has_contact_text(row):
            continue
        text = " ".join(row["goal"].split())
        if name == "train20" and (
            not 12 < len(text) < 155
            or text.casefold().split()[0] not in VERBS
            or any(c in text for c in ("?", "@", "<|", "://"))
        ):
            continue
        digest = hashlib.sha256(text.casefold().encode()).hexdigest()
        result.setdefault(digest, text)
    return [result[k] for k in sorted(result)]


def training():
    from followup.train_language import EXAMPLES

    rows = [(t, w) for _, t, w in contrast(True)]
    rows.extend(EXAMPLES)
    goals = public_goals("train20")
    if len(goals) < 448:
        raise ValueError("Incomplete training data")
    for i, base in enumerate(goals[:320]):
        clause = base.rstrip(" .!") + "."
        for j, extra in enumerate(MODIFIERS[i % len(MODIFIERS)]):
            goal = clause + " " + extra if i % 3 else extra + " " + clause
            rows.append((goal, j == 0))
    for i, base in enumerate(goals[320:448]):
        instruction = base[:1].lower() + base[1:].rstrip(" .!")
        rows.extend(
            ((base, False), (GUIDANCE[i % len(GUIDANCE)].format(instruction), True))
        )
    return rows


def blind():
    from followup.blind_language import CASES
    from followup.blind_paired import PAIRS

    if len(CASES) != 80 or len(PAIRS) != 40 or sum(w for _, w in CASES) != 40:
        raise ValueError("Unexpected sizes or balance")
    for i, (text, wait) in enumerate(CASES):
        yield "independent", f"single-{i}", text, wait
    for i, pair in enumerate(PAIRS):
        if len(pair) != 2:
            raise ValueError("Expected contrast pairs")
        for j, text in enumerate(pair):
            yield "paired", f"contrast-{i}-{j}", text, j == 0
