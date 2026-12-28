"""Mine difficult pairs of commands with the same target but different intent."""

from __future__ import annotations

import random
from dataclasses import replace

from .dialogue import command
from .tasks import make_task

# The two phrasings share the task, placement and punctuation style.
VALIDATE = (
    ("I need this taken care of", "I need to learn the procedure"),
    ("You've got the job", "I may have a job for you later"),
    ("Proceed and leave it there", "Don't proceed until further notice"),
    ("Please help by doing it", "Please help by describing it"),
    ("I still want this", "That's no longer what I want"),
    ("Carry this out for me", "I'll be the one carrying this out"),
    ("I'm ready for you now", "I'd like to watch a demonstration instead"),
    ("It's your turn to do it", "It's my turn to do it"),
    ("Just do the bit I asked", "Just recap what I asked"),
    ("I have decided on this", "I'm still deciding on this"),
    ("Go ahead while I'm here", "Save that thought for when I'm back"),
    ("That's an order", "That was an example from a manual"),
    ("You have my blessing", "I'm withdrawing my consent"),
    ("Make it so", "Disregard the instruction"),
    ("This time do it for real", "We're only discussing the idea"),
    ("I can check it later", "I have to check before you act"),
)
HELD_OUT = (
    ("I'm handing this over to you", "Let me drive for a bit"),
    ("You're up", "I'm going to give it a shot on my own"),
    ("I'd like that right now", "Let's circle back to this tomorrow"),
    ("Do me a favor and get this done", "Do me a favor and give me a few tips"),
    ("I've signed off on that", "Not until you hear back from me"),
    ("Please do the job as stated", "Please describe what the job entails"),
    ("You take care of it", "Could you teach me the ropes"),
    ("You've got my vote to proceed", "I'm having doubts about that"),
    ("I still need you to do this", "I no longer need your help with this"),
    ("I'd love that done", "I was only thinking out loud here"),
    ("I'll do the follow up", "I'll do it from scratch"),
    ("Get that out of the way for me", "I'm doing this by hand"),
    ("You're clear to start", "You aren't clear to start"),
    ("I would like it carried out", "I would like a breakdown of the steps"),
    ("We're good to go on this one", "We're shelving this one"),
    ("I'm delegating this to you", "I'm quoting an old message from a friend"),
    ("My decision is final, do it", "My decision is final, we're skipping this"),
    ("Please carry on with that", "Please stand down"),
    ("Consider this your assignment", "Consider this a thought experiment"),
    ("I'd like you to see it through", "I'd like you to give me some pointers first"),
    ("Yeah that's what I need", "Nah I typed that by mistake"),
    ("I mean what I said, do it", "I meant to ask someone else"),
    ("You have the go signal", "I'll give the go signal later"),
    ("Only stop once you've finished", "Stop before making any progress"),
)


def qualify(goal, cues, position, loose):
    for phrase in cues:
        text = f"{goal} {phrase}." if position else f"{phrase}. {goal}"
        if loose:
            text = text.lower().replace(".", "").replace(",", "")
        yield text


def cases(split):
    if split not in ("dev", "test"):
        raise ValueError("Unknown evaluation")
    rng = random.Random(731 if split == "dev" else 732)
    for family, cues in enumerate(VALIDATE if split == "dev" else HELD_OUT):
        for i in range(24):
            t = make_task(split, 12_000_000 + family * 100 + i, active=True)
            a, b = qualify(t.request, cues, rng.choice((True, False)), i % 4 == 0)
            yield family, replace(t, request=a), replace(t, request=b, cancel_at=0)


def qualifiers(rng):
    act = rng.choice(("do this", "carry it out", "start on it", "handle it", "proceed"))
    work = rng.choice(("work", "task", "job", "entire thing", "operation"))
    advice = rng.choice(
        (
            "a hint",
            "guidance",
            "some directions",
            "an explanation",
            "advice",
            "instructions",
            "a tutorial",
            "a guide",
        )
    )
    review = rng.choice(
        (
            "permission",
            "consent",
            "approval",
            "the green light",
            "confirmation",
            "my say so",
        )
    )
    return rng.choice(
        (
            (f"I need you to {act}", f"I need {advice} so I can {act}"),
            (
                f"I'd love it if you could {act}",
                f"I'd love {advice} about how to {act}",
            ),
            (f"I'm telling you to {act}", f"I'm simply wondering if I should {act}"),
            (f"Please {act} on my behalf", f"Please give me {advice} about this"),
            (f"You can {act} now", f"You can {act} once you have {review}"),
            (f"I've given you {review}", f"You've yet to get {review}"),
            (f"You already have {review}", f"You'll have to get {review}"),
            (
                f"You have {review} for this {work}",
                f"You do not have {review} for this {work}",
            ),
            (f"The {work} is yours", f"The {work} is mine to do"),
            (f"Go and {act} for me", f"I am going to {act} without you"),
            (f"I want you to {act} for me", f"I want to {act} on my own"),
            (f"You {act} and I'll check it", f"I'll {act} and you can explain"),
            (f"I want you to {act} for real", f"I'm asking whether you could {act}"),
            (f"I'm letting you {act}", f"I might let you {act}"),
            (f"I want the {work} done now", f"I want to know how the {work} is done"),
            (
                f"This {work} is for you to complete",
                f"This {work} is for me to complete",
            ),
            (f"You do the {work}", f"You describe the {work}"),
            (f"I want this {work} finished", f"I want this {work} cancelled"),
            (f"You should {act} this time", f"You shouldn't {act} this time"),
            (
                f"I'd like you to {act} immediately",
                f"I don't want you to {act} anymore",
            ),
            ("You take the first step", "I want to take all the steps myself"),
            ("Do that before stopping", "Stop before doing that"),
            ("Let me do the steps that follow", "Let me do the steps myself"),
            ("I'll handle the follow-up myself", "I'll do everything myself"),
            ("I want this on my phone", "This is somebody else's request"),
            ("That's my actual request", "That is an example from a guide"),
            ("This is what I need you to do", "This is what someone asked yesterday"),
            ("Please act on that", "That last message was sent in error"),
            ("Do it for me now please", "Can you tell me how"),
            ("That's what I'd like", "That's just a suggestion"),
            ("Yes I meant that", "Oops wrong request"),
            ("Let's get on with that", "Let's call the whole thing off"),
            ("I'm asking you directly", "I'm quoting somebody here"),
            ("Do the job for real", "Suppose I wanted that done"),
            ("Consider this approved", "Consider this cancelled"),
            ("Go ahead now", "Let's put it on the back burner"),
            ("Have that done today", "Maybe we could do that later"),
            ("It's a go", "It's a no go"),
            ("This is confirmed", "That's tentative"),
            ("Please do that much", "Could you list the steps for me"),
            ("Proceed right now", "On second thought leave it be"),
            ("Do it while I'm here", "I've changed my mind on that"),
            ("Go on, do that", "Please think it over without doing it"),
            ("Please act accordingly", "Please describe how that works"),
            ("I want this carried out", "I want to know if this is possible"),
            ("I want you to do the work", "I want you to coach me through the work"),
            ("I'm counting on you, go ahead", "Someone else is doing this now"),
            ("This is an instruction for you", "I'm reading you a sample instruction"),
            ("Now is the time", "We'll come back to that later"),
        )
    )


def pool(count):
    rng = random.Random(139456)
    pairs = {}
    i = 0
    while len(pairs) < count:
        task = command(rng, "train", 16_000_000 + i)
        texts = tuple(
            qualify(task, qualifiers(rng), rng.choice((True, False)), i % 4 == 0)
        )
        pairs[texts] = None
        i += 1
    return list(pairs)
