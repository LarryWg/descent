"""An additional speech-act study with separate instructions, tasks and constraints."""

import random

from compact import hold_data, role_data

from .contrast import training
from .utterances import generate, prompt

# Both outcomes mention limits. The temporal and grammatical scope matters.
NOW = (
    "Yes, do this for me. {}",
    "{} You may do that much.",
    "{} And leave the following step for me.",
    "{} I can finish the remaining steps myself.",
    "{} Wait for my reply after finishing.",
    "{} Don't move beyond that screen.",
    "It's okay to do the first part. {}",
    "You can do it, just don't finalize it. {}",
    "{} If there's a submit button, don't use it.",
    "Please do that. {}",
    "I've decided I do want this. {}",
    "{} Stop when you've got there.",
    "I'm ready to proceed with this. {}",
    "You have my go ahead for the following. {}",
    "{} I will deal with the next part on my own.",
    "Get this ready for me. {}",
    "{} I'd like to check it afterward.",
    "I want to handle the rest. {}",
    "{} I haven't approved the next step.",
    "{} That's where you should finish.",
    "Could you take care of this step? {}",
    "{} No need to go on afterward.",
    "Start with this one. {}",
    "{} Once complete, hand the phone back.",
    "{} Don't tap anything else after doing that.",
    "{} Stop once you complete the request.",
    "{} That is all I need.",
    "{} I want this step and only this step.",
    "Start the task. {}",
    "{} This part is approved.",
    "Do what's below. {}",
)
WAIT = (
    "{} Can you just tell me about it?",
    "I don't think I want this. {}",
    "{} I may want to undo that request.",
    "I want to try it myself. {}",
    "{} I'm asking for help understanding it.",
    "I didn't intend to request this. {}",
    "Leave the device just as it is. {}",
    "I will take care of this one. {}",
    "{} I'm not sure I want to proceed.",
    "I might do the following. {}",
    "{} No need to do that anymore.",
    "{} On second thoughts, let's forget about this.",
    "{} Actually, don't bother.",
    "{} I'm rescinding that.",
    "{} I'd prefer to leave it.",
    "I'm asking a question here. {}",
    "{} I prefer to do it personally.",
    "Don't get started. {}",
    "Can you guide me through this? {}",
    "Help me learn how. {}",
    "I'd like a tutorial. {}",
    "Don't make it happen. {}",
    "Stay put. {}",
    "{} What would happen if we tried that?",
    "I only want advice. {}",
    "I'm only curious. {}",
    "{} Don't go near any of the controls.",
    "I will tell you when to start. {}",
    "This needs my OK. {}",
    "{} Check with me beforehand.",
    "No touching. {}",
    "{} Put that aside for now.",
    "{} That's been called off.",
    "Pause before the following. {}",
    "{} Leave that idea alone.",
    "Can I do this? {}",
    "{} I need to think about this.",
    "Skip the following. {}",
    "{} I've had a change of heart.",
    "I'll decide if we do this. {}",
    "Not yet please. {}",
    "{} Stop before doing this.",
    "{} No need to do anything.",
    "{} I'm backing out.",
    "This isn't a command. {}",
    "I'm taking over. {}",
    "{} I've changed my decision.",
    "I haven't said yes to this. {}",
)
CHECK = (
    ("Finish just this step now. {}", "Just say whether this is possible. {}"),
    ("{} The remaining work is mine.", "{} I have second thoughts about that."),
    ("{} You should proceed.", "{} Could I get an explanation instead?"),
    ("{} I'm happy for you to start.", "{} Hang on until I confirm it."),
    ("{} I'd like to do the rest manually.", "{} Don't get going yet."),
    ("{} Then you can wait.", "{} Let that one go."),
    ("You should go as far as this. {}", "Stay where you are for now. {}"),
    ("Please carry this out. {}", "I want to know how this works. {}"),
)
AUDIT = (
    ("Get this done for me now please. {}", "I'd like to know if this can be done. {}"),
    (
        "{} Only pause after the result appears.",
        "{} I'll give you a signal when it's time.",
    ),
    ("I've made up my mind to proceed. {}", "I was wondering how to do this. {}"),
    (
        "{} Beyond that point I'll be in charge.",
        "{} I prefer to be in charge of this one.",
    ),
    ("Take it from here. {}", "Let's not do the following. {}"),
    ("{} Have it ready when I get back.", "{} Don't set anything in motion."),
    ("You can work on this now. {}", "I'm postponing this. {}"),
    ("{} We can deal with the rest tomorrow.", "{} This can all wait until tomorrow."),
    ("{} No more steps after this one.", "{} Pause all operations."),
    ("{} I agree to this step.", "{} I don't agree to this step."),
    ("Here's what I want done. {}", "Here's an example of a task. {}"),
    (
        "{} Don't do the next part automatically.",
        "{} Don't do this part automatically.",
    ),
    ("{} I only want you to do this much.", "{} I only want a description."),
    (
        "{} No need to check back until it's done.",
        "{} Get the green light from me first.",
    ),
    ("Go ahead with this and then stand by. {}", "Tell me where to begin. {}"),
    ("{} I'll pick things up from there.", "{} Would you mind leaving it for now?"),
    ("This one is a definite yes. {}", "I didn't give the go-ahead. {}"),
    (
        "{} I'd like it done by you.",
        "{} I'd like to do this without your intervention.",
    ),
    ("{} Keep the app up afterward.", "{} Hands off for a minute."),
    (
        "Please do just what's requested below. {}",
        "Just let me know the steps involved. {}",
    ),
)


def paired(templates, n):
    for i in range(n):
        task = (
            f"Add {i + 31} and {i + 79} in Calculator.",
            f"Set a timer to 02:{i % 60:02}:07 (hh:mm:ss). Don't start it.",
            f"Find report {i} and open its details.",
            f"Select the group marked Cedar {i}.",
            f"Copy field {i} into a blank draft. Don't send.",
            f"Enter {i} cartons and {i + 1} bags.",
        )[i % 6]
        for pair in templates:
            for label, template in enumerate(pair):
                yield template.format(task), label


def inputs(split):
    if split == "test":
        return list(paired(AUDIT, 60))
    train = split == "train"
    rows = training(7200) if train else generate("dev", 600)
    rows.extend(
        (r["goal"], int(r["target"] is None)) for r in hold_data.examples(split)
    )
    rows.extend((g, int(index is None)) for g, index in role_data.instructions(split))
    if train:
        rng = random.Random(71006)
        for i in range(4200):
            task = prompt("train", 60000 + i)
            rows.extend(
                [(rng.choice(NOW).format(task), 0), (rng.choice(WAIT).format(task), 1)]
            )
    else:
        rows.extend(paired(CHECK, 48))
    unique = dict(rows)
    if len(unique) != len(set(rows)):
        raise ValueError("Contradictory training pair")
    return list(unique.items())
