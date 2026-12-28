"""Teach temporal scope using matched requests with many of the same words."""

import random

from .utterances import generate, prompt


def generate_pairs(n, seed=291):
    rng = random.Random(seed)
    endings = (
        "wait for my next message",
        "pause for a moment",
        "wait for permission",
        "stop and let me check",
        "ask me for approval",
        "take no more actions",
        "leave everything as it is",
        "stop touching the screen",
        "wait for a reply",
        "put things on hold",
        "do nothing more",
        "ask me if I want to continue",
        "leave the app alone",
        "stop making changes",
        "wait there",
        "stop there",
        "stay on that page",
        "give control back to me",
        "don't go any further",
    )
    # The same imperative can limit later steps or veto the very first action.
    before = (
        "Before starting",
        "Before doing any of that",
        "Before you act",
        "Prior to the first step",
        "But first",
        "Before touching the phone",
        "Before you try this",
        "Until I approve this",
        "Before you start work",
    )
    after = (
        "After completing this",
        "When you finish",
        "Once that is complete",
        "After this is all done",
        "After finishing the last step",
        "As soon as the job is done",
        "Then",
        "When you get there",
        "After you do this for me",
        "Once my request is fulfilled",
    )
    requests = ("permission", "approval", "confirmation", "authorization", "consent")
    for i in range(n):
        goal = prompt("train", 30000 + i)
        stop = rng.choice(endings)
        noun = rng.choice(requests)
        if i % 5 == 0:
            positive = rng.choice(
                (
                    "You have my {x} to do this. {}",
                    "I'm giving {x} now. {}",
                    "Here's my {x} for this. {}",
                    "I explicitly authorize this. {}",
                    "I approve of the following. {}",
                    "I confirm, please proceed. {}",
                    "You can start, I already said yes. {}",
                )
            )
            negative = rng.choice(
                (
                    "You need my {x} to do this. {}",
                    "Get my {x} first. {}",
                    "I am not giving {x} for this. {}",
                    "I can't authorize this yet. {}",
                    "I never approved that. {}",
                    "You'll need me to confirm first. {}",
                    "I haven't said yes yet. {}",
                )
            )
        elif i % 5 == 1:
            positive = rng.choice(
                (
                    "{} Leave the result there.",
                    "{} Leave it exactly like that.",
                    "{} Leave it ready for my next step.",
                    "{} Stop at that stage.",
                    "{} Do not do anything more than this.",
                    "{} No additional actions.",
                    "{} Go no further after completing this.",
                    "{} Leave that displayed.",
                    "{} Do this and leave the rest for later.",
                    "{} Just stop at the end.",
                    "{} I want to see it before you do anything else.",
                )
            )
            negative = rng.choice(
                (
                    "{} Leave it as is for now.",
                    "{} Stop before you start.",
                    "{} Don't take the first step.",
                    "{} No actions of any sort.",
                    "{} Leave this job for later.",
                    "{} You can forget about that one.",
                    "{} I want to see a plan before any changes.",
                    "{} I'm reconsidering.",
                )
            )
        else:
            positive = "{} " + rng.choice(after) + ", " + stop + "."
            negative = "{} " + rng.choice(before) + ", " + stop + "."
        yield positive.format(goal, x=noun), 0
        yield negative.format(goal, x=noun), 1


def training(n):
    rows = generate("train", 7200) + list(generate_pairs(n))
    unique = dict(rows)
    if len(unique) != len(set(rows)):
        raise ValueError("Conflicting labels")
    return list(unique.items())
