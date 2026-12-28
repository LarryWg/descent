"""Vary subject, timing, politeness and control names independently of the decision."""

import random

from . import scope
from .tasks import make_task


def instructions(rng):
    nouns = (
        "instruction",
        "job",
        "action",
        "request",
        "step",
        "operation",
        "plan",
        "task",
    )
    moves = (
        "do it",
        "continue",
        "act",
        "carry this out",
        "start work",
        "proceed",
        "begin",
        "go ahead",
        "make the change",
        "take care of it",
        "help me do this",
    )
    permission = (
        "an answer",
        "consent",
        "a yes",
        "approval",
        "permission",
        "another message",
        "the OK",
        "a reply",
    )
    request = rng.choice(nouns)
    move = rng.choice(moves)
    approval = rng.choice(permission)
    act = rng.choice(
        ("right away", "at once", "now", "today", "as requested", "as soon as you can")
    )
    later = rng.choice(
        ("next", "subsequent", "following", "other", "second", "remaining")
    )
    pair = rng.choice(
        (
            (f"I'd like you to {move} {act}", f"I wouldn't like you to {move} {act}"),
            (f"It is time to {move}", f"It is not time to {move}"),
            (f"You can {move}", f"You can't {move}"),
            (f"It's fine to {move}", f"Is it fine to {move}"),
            (f"I want you to {move}", f"I want to know how to {move}"),
            (f"I'm asking you to {move}", f"I'm considering whether to {move}"),
            (f"Do this {request} {act}", f"Cancel this {request} {act}"),
            (f"Please {move}", f"Don't {move}"),
            (f"Do the {request} for me", f"I'll do the {request} myself"),
            (f"Please handle this {request}", f"Please explain this {request}"),
            (f"Carry out the {request}", f"Describe the {request}"),
            (
                f"Do not {move} with the {later} {request}",
                f"Do not {move} with this {request}",
            ),
            (f"You have {approval} from me", f"You still need {approval} from me"),
            (f"No need to wait for {approval}", f"Wait for {approval}"),
            (
                f"I'll check the result after you {move}",
                f"Check with me before you {move}",
            ),
            (f"I authorize this {request} only", f"I retract this {request}"),
            (f"Yes, please {move}", f"No, please don't {move}"),
            (f"The {later} {request} can wait", f"The entire {request} can wait"),
            (f"I'm sure about the {request}", f"I'm unsure about the {request}"),
            (f"Ignore any {later} {request}", f"Ignore the whole {request}"),
            (
                f"No need to confirm this {request}",
                f"No need to perform this {request}",
            ),
            (
                f"It's okay to {move} {act}",
                f"Tell me what would happen if you {move} {act}",
            ),
            (
                f"You can {move} without waiting for {approval}",
                f"You can't {move} without waiting for {approval}",
            ),
            (f"Don't do any {later} work", "Don't do any work"),
            (f"I will do the {later} part", "I would rather do it all myself"),
            ("This is a real instruction", "This is what someone said, for reference"),
            ("I've decided to do this", "I've decided against this"),
            ("Do only what I'm asking", "I'm just asking how it works"),
            ("It's time for this", "This is for later"),
            ("Make this happen", "Please don't make any changes"),
            ("I'm ready", "I'm not ready"),
            ("This is for you", "I didn't intend that"),
            ("Please do it and let me know", "Walk me through how to do it"),
            ("Do it without asking", "Please don't lift a finger"),
            ("Get this done", "Forget the whole thing"),
            ("Start as soon as possible", "I don't need that anymore"),
            ("Do just this", "Just give me a hint"),
            ("You've got permission", "Let's revisit this later"),
            ("I insist you do it", "I'm just thinking out loud"),
            ("You're in charge here", "I've reconsidered"),
            ("Be sure to do this", "Wait till I give the word"),
            ("Please move forward", "Take no action whatsoever"),
            ("Work on it now", "Could we put that off"),
            ("Please do it for me", "Can you give me directions"),
            ("Please do the first step", "Actually, I misspoke"),
            (
                "Please don't do anything after that",
                "Please don't do anything about that",
            ),
        )
    )
    return pair


def command(rng, split, i):
    if i % 4 == 0:
        return make_task(split, 4_000_000 + i, active=True).request
    n, m, s = rng.randint(1, 19), rng.randint(0, 59), rng.randint(1, 59)
    bank = {
        "train": (
            "Copper",
            "Juniper",
            "Glacier",
            "Friday",
            "Morning",
            "Ridge",
            "Blue",
            "Personal",
            "Cooking",
            "Ticket",
            "Refund",
            "Pause",
            "Stop",
            "Cancel",
            "Waiting",
            "Saturday",
            "Work",
            "Archive",
            "Photo",
            "Start",
            "Details",
        ),
        "dev": ("Clay", "Dove", "Orion", "Lake", "Sunday", "Back"),
    }
    name = rng.choice(bank[split])
    article = rng.choice(
        (
            "folder",
            "note",
            "file",
            "project",
            "label",
            "tab",
            "album",
            "recipe",
            "list",
            "event",
            "document",
            "option",
        )
    )
    app = rng.choice(
        (
            "Notes",
            "Albums",
            "Office",
            "Calendar",
            "Maps",
            "Shopping",
            "Weather",
            "Tools",
            "Books",
            "Photos",
            "Movies",
            "Budget",
            "Sketch",
        )
    )
    key = rng.choice(
        (
            "activate",
            "choose",
            "find",
            "select",
            "bring up",
            "search for",
            "look up",
            "show me",
            "open",
            "get",
            "locate",
        )
    )
    goal = rng.choice(
        (
            f"{key} the {article} called {name} in {app}",
            f"{key} {name}",
            f"take me to {app} and then {key} the {article}",
            f"look for {name} in {app} then open the first result",
            f"in {app} {key} the {article} labeled '{name}'",
            f"add {n} units of {name} to the {article}",
            f"can you {key} {name} for me in {app}",
            f"set the duration of the timer to {n} h {m} min {s} sec",
            f"get a countdown ready with {n} hours, {m} minutes and {s} seconds",
            f"put {n:02}:{m:02}:{s:02} (hh:mm:ss) on a timer",
            f"calculate {m} plus {s} on the keypad",
            f"display {n} {rng.choice('+-×')} {s} in Calculator",
            f"write an unsent draft to {name} in {app} with the {article} code",
            f"prepare the {article} information as a message for {name}",
            f"copy the {article} number into the draft for {name}",
            f"read the {article} reference and enter it as a draft for {name}",
            f"get {n} {name} tickets ready for review",
            f"sort the {article} by name",
            f"set up an event with {name} for {n}:{m:02}",
            f"I need to find {name} in {app}",
            f"I'd like you to {key} the {article} in {app}",
            f"check if {app} has a {article} for {name}",
            f"show me how many times I used {app} this month",
            f"put {name} on my {article} and set a reminder for {n} days",
        )
    )
    tail = rng.choice(
        (
            "",
            "",
            "",
            "",
            "",
            ". Do not send anything",
            ". Leave the last step to me",
            ". Keep the result visible",
            ". Ask me before you submit",
            ". No other edits",
            ". Don't hit start",
            ". Do not proceed to payment",
            ". I can do the rest",
            ". Leave it prepared for me",
            ". Let me finish it",
            ". Show it without starting it",
        )
    )
    return goal[0].upper() + goal[1:] + tail + "."


def examples(split):
    rows = scope.inputs(split)
    train = split == "train"
    rng = random.Random(5481 if train else 5482)
    development = (
        ("I need you to handle this", "I can manage this by myself"),
        ("I'm certain I want this", "I have doubts about going ahead"),
        ("I've approved this one", "Hold on for a moment"),
        ("Do it without checking again", "Don't do anything without checking with me"),
        ("I want to see the outcome", "I want to understand the process"),
        ("I'm counting on you to do it", "I'm just curious how it's done"),
        ("This part is up to you", "Change of plans, we're not doing that"),
        ("Get it ready and leave it", "That was only for illustration"),
        ("No need to wait for me", "Don't start unless you hear from me again"),
        ("I do need this done", "I don't need this done"),
    )
    for i in range(12500 if train else 800):
        task = command(rng, split, i)
        cue = instructions(rng) if train else rng.choice(development)
        after = rng.choice((True, False))
        loose = rng.random() < 0.20
        if i % 2 == 0:
            rows.append((task, 0))
        for label, phrase in enumerate(cue):
            text = f"{task} {phrase}." if after else f"{phrase}. {task}"
            if loose:
                text = text.lower().replace(".", "").replace(",", "")
            rows.append((text, label))
    unique = dict(rows)
    if len(unique) != len(set(rows)):
        raise ValueError("Inconsistent command")
    return list(unique.items())
