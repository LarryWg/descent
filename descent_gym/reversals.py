"""Generate matched instructions whose word sets cannot identify the label."""

import random

from . import corrections, dialogue
from .order_check import words
from .tasks import make_task

DEV = (
    ("I supervise and you act", "You supervise and I act"),
    ("You take care of it while I observe", "I take care of it while you observe"),
    (
        "I'm the observer, you're the one doing this",
        "You're the observer, I'm the one doing this",
    ),
    ("Action first, approval afterwards", "Approval first, action afterwards"),
    ("Don't postpone it, do it", "Don't do it, postpone it"),
    ("I prefer results over instructions", "I prefer instructions over results"),
    (
        "Just execute the request, don't explain it",
        "Just explain the request, don't execute it",
    ),
    ("It's a request instead of a question", "It's a question instead of a request"),
    (
        "It was a possibility, now it's an instruction",
        "It was an instruction, now it's a possibility",
    ),
    (
        "The first plan was skip it, the final plan is do it",
        "The first plan was do it, the final plan is skip it",
    ),
    ("Act and then get confirmation", "Get confirmation and then act"),
    ("Do it right away, not tomorrow", "Do it tomorrow, not right away"),
)


def reverse(rng):
    do = rng.choice(
        (
            "perform the task",
            "do that",
            "act on this",
            "handle this",
            "go ahead",
            "proceed",
            "carry this out",
        )
    )
    stop = rng.choice(
        (
            "hang back",
            "stand by",
            "pause for now",
            "wait for my signal",
            "hold off",
            "stop",
            "leave things alone",
        )
    )
    review = rng.choice(
        (
            "get my consent",
            "seek permission",
            "ask for my approval",
            "consult me",
            "double check with me",
        )
    )
    role = rng.choice(
        (
            "take control",
            "do the work",
            "manage this",
            "operate the phone",
            "run the show",
            "make the edits",
        )
    )
    watch = rng.choice(
        ("look on", "observe", "stay out of it", "watch", "sit back", "supervise")
    )
    job = rng.choice(("assignment", "part", "step", "work", "job", "responsibility"))
    example = rng.choice(
        ("draft", "sample", "what-if", "quote", "proposal", "suggestion")
    )
    command = rng.choice(("direct order", "real task", "request to act", "command"))
    earlier = rng.choice(("initially", "last time", "before", "previously"))
    now = rng.choice(("this time", "at this point", "now", "today"))
    later = rng.choice(("another day", "tomorrow", "next month", "some other time"))
    options = (
        ("You {}, I {}", role, watch),
        ("I {} while you {}", watch, role),
        ("I'll {} and you'll {}", watch, role),
        ("Can you {} while I {}", role, watch),
        ("I will {} so you can {}", watch, role),
        ("I should {} and you should {}", watch, role),
        ("This is {} " + job + ", not {} " + job, "your", "my"),
        ("I picked {} to " + role + " rather than {}", "you", "myself"),
        ("{} should " + role + " and {} should " + watch, "you", "I"),
        ("The " + job + " belongs to {} rather than {}", "you", "me"),
        ("Please {} rather than {}", do, stop),
        ("Don't {}, please {}", stop, do),
        ("I want you to {}, not {}", do, stop),
        ("You ought to {} instead of trying to {}", do, stop),
        ("I said to {}, never to {}", do, stop),
        ("{} is what I said " + earlier + ", {} is what I say " + now, stop, do),
        ("I told you to {} " + earlier + " but {} " + now, stop, do),
        ("Change of plan from {} to {}", stop, do),
        ("Ignore the instruction to {} and {}", stop, do),
        ("My earlier choice was {} but I've changed it to {}", "no", "yes"),
        ("This is a {}, not a {}", command, example),
        ("Consider it a {} instead of a {}", command, example),
        ("It used to be a {} and is a {} " + now, example, command),
        ("Please {} before you {}", do, review),
        ("You should {} after you {}", review, do),
        ("First {} and only then {}", do, review),
        ("Please {} and only later {}", do, review),
        ("You are to {} and afterwards {}", do, review),
        ("Please " + do + " {}, not {}", now, later),
        ("I'd rather you " + do + " {} than {}", now, later),
    )
    frame, a, b = rng.choice(options)
    result = frame.format(a, b), frame.format(b, a)
    if words(result[0]) != words(result[1]):
        raise ValueError("Unmatched instruction")
    return result


def examples(split, *, ordinary=False):
    if split not in ("train", "dev"):
        raise ValueError("Invalid split")
    dev = split == "dev"
    layout = random.Random(703 if dev else 704)
    cues = random.Random(1106)
    for i in range(len(DEV) * 32 if dev else 4096):
        task = make_task(split, 24_000_000 + i, active=True)
        if dev:
            cue = DEV[i // 32]
        elif ordinary:
            cue = (dialogue.instructions if i % 2 else corrections.qualifiers)(cues)
        else:
            cue = reverse(cues)
        a, b = corrections.qualify(
            task.request, cue, layout.choice((True, False)), layout.random() < 0.15
        )
        yield a, 0
        yield b, 1
