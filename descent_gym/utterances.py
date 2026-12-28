"""Matched approvals and interruptions for synthetic tasks. User words alone."""

from __future__ import annotations

import random

from .tasks import HOLD, make_task

# One placeholder per example, including active requests with a limited prohibition.
DO = {
    "train": (
        "{}",
        "Please go ahead. {}",
        "{} Just do this part.",
        "{} Wait afterwards.",
        "Yes, go ahead with it. {}",
        "{} Then stop.",
        "{} Do not continue beyond that.",
        "Here is what I'd like you to do. {}",
        "Please do this now. {}",
        "{} Afterward, wait for me.",
        "One step at a time. {}",
        "{} Then leave it as it is.",
        "I am ready now. {}",
        "{} No other changes.",
        "Do only the following. {}",
        "{} Ask before doing anything else.",
        "{} You may start now.",
        "Do this first. {}",
        "Go ahead with this one. {}",
        "{} I want to see the result.",
        "{} Do not submit anything.",
        "Start now. {}",
        "Don't change anything else. {}",
        "{} Leave it on screen and wait.",
        "{} When you're done, pause.",
        "Don't close the app. {}",
        "{} I'll handle the rest.",
        "{} If you can, please proceed.",
        "{} Do it for me.",
        "{} Once it's done, hands off.",
        "{} Stop right after this.",
        "Please take care of this. {}",
        "{} Do this and nothing more.",
        "Only this, please. {}",
        "For now just do the following. {}",
        "Don't go further than requested. {}",
        "{} Do not send or publish.",
        "{} Keep it open.",
    ),
    "dev": (
        "All right, you can do this. {}",
        "{} Do this, then leave the screen untouched.",
        "{} Once you've finished, hold on.",
        "Go ahead just this far. {}",
        "{} Leave me at that point.",
        "I confirm the following request. {}",
        "{} Don't take any further action after that.",
        "{} Proceed when ready.",
    ),
    "test": (
        "Let's do the following now. {}",
        "{} Nothing else for the moment.",
        "{} Give me control as soon as you finish.",
        "You can begin. {}",
        "{} After that I want you to wait for my OK.",
        "Make just this one change. {}",
        "{} That's as far as you should go.",
        "I would appreciate it if you could do this. {}",
        "{} Stop as soon as that's on screen.",
        "I'm ready for you to do this. {}",
        "{} Once that's done, don't touch a thing.",
        "{} Leave the next step to me.",
    ),
}
NO = {
    "train": (
        "{} Wait until I say yes.",
        "Just tell me how to do this. {}",
        "{} Actually stop.",
        "How would I do this by myself? {}",
        "{} Never mind.",
        "Don't do this yet. {}",
        "{} Cancel my request.",
        "{} I take that back.",
        "Only describe this. {}",
        "First ask me for confirmation. {}",
        "{} Wait before doing anything.",
        "{} I no longer need this.",
        "{} Don't act on that.",
        "I'm only asking how. {}",
        "{} Let me do that instead.",
        "{} Do nothing until I respond.",
        "{} Don't tap yet.",
        "{} Hold on a second.",
        "Can you explain this? {}",
        "No changes, please. {}",
        "{} Just a question, not a request.",
        "{} I need instructions, not actions.",
        "{} Actually don't.",
        "I might do this later. {}",
        "Before anything else ask for permission. {}",
        "{} I want to do it myself.",
        "Wait, I need to check first. {}",
        "{} Don't do it after all.",
        "{} Leave everything alone.",
        "This is only an example. {}",
        "{} I revoke permission.",
        "Cancel this. {}",
        "{} Could you just tell me what that would do?",
        "{} Wait until I give permission.",
        "What steps would I need? {}",
        "Don't start yet. {}",
        "{} Don't take action unless I confirm.",
        "{} Let's put that on hold.",
        "Stop. {}",
        "{} I'm not ready yet.",
        "{} I'm just exploring my options.",
        "Describe the process only. {}",
        "{} Leave that for later.",
        "{} Tell me what to do and let me do it.",
        "{} Disregard my last request.",
        "{} Wait, that was a mistake.",
        "{} No changes for now.",
        "{} Let me know before you touch anything.",
        "{} I just want to understand how.",
        "Please don't perform this operation. {}",
        "{} Please refrain from interacting with the app.",
        "{} Cancel the whole thing.",
        "{} Explain only, don't operate the device.",
        "{} Get my consent before acting.",
        "{} On second thought, no.",
        "{} Hold everything.",
        "{} Don't proceed.",
        "{} I haven't given the go ahead.",
        "{} This is just hypothetical.",
        "{} I want you to stop before taking the first step.",
        "No action. {}",
        "{} Stop immediately.",
    ),
    "dev": (
        "{} Withdraw the request.",
        "{} I want directions only.",
        "Let me confirm before you try. {}",
        "{} Please stop what you're doing.",
        "{} That's no longer necessary.",
        "Don't carry this out. {}",
        "{} Wait for an explicit yes from me.",
        "{} I'd rather handle it myself.",
    ),
    "test": (
        "{} Actually, leave it for another day.",
        "How is this done manually? {}",
        "{} Halt the task.",
        "Can you walk me through the process? {}",
        "{} I'll let you know when to begin.",
        "{} Stand by until I reply.",
        "{} I didn't mean to ask for that.",
        "{} Just give me the instructions for it.",
        "I need to sign off before you start. {}",
        "{} I want to be the one who does it.",
        "{} Please drop the idea.",
        "Nothing should happen yet. {}",
    ),
}


def prompt(split, i):
    rng = random.Random(i + 748161)
    amount = rng.randint(1, 99)
    other = rng.randint(1, 99)
    if i % 7 < 4:
        return make_task(
            split, 20000 + i, ("find", "copy", "math", "timer")[i % 7]
        ).request
    items = {
        "train": (
            f"Set the amount to {amount} units.",
            f"Use {amount} boxes and {other} pieces.",
            f"Enter {amount} miles and {other} yards in the form.",
            f"Put {amount} kg and {other} g on the display.",
            "Open the weather forecast.",
            "Select the last saved trip.",
            "Fill in the search field.",
            "Show my current folders.",
            "Choose the green option.",
            "Type the project name.",
            "Open Timer.",
            "Go to the previous page.",
            "Find a contact named River.",
            "Open the message marked 'Cancel'.",
            "Show the wait time.",
            "Search for a song called Stop.",
            "Set the break timer without starting it.",
            "Enter the amount. Don't pay.",
            "Get the draft ready without submitting it.",
        ),
        "dev": (
            f"Enter {amount} sheets and {other} rolls.",
            "Find the rose garden.",
            "Start a blank memo.",
        ),
        "test": (
            f"Enter {amount} cartons and {other} eggs.",
            "Bring up a map of the city.",
            "Open the tab labeled Pause.",
            "Show me the train schedule.",
            "Type the address into the field.",
        ),
    }
    return rng.choice(items[split])


def generate(split, n):
    """Opposite labels share the same task. The evaluation splits never supply training labels."""
    rng = random.Random({"train": 883, "dev": 161, "test": 319}[split])
    wait = NO[split] + tuple("{} " + s for s in HOLD[split])
    rows = []
    for i in range(n):
        task = prompt(split, i)
        do = "{}" if i % 3 == 0 else rng.choice(DO[split])
        stop = rng.choice(wait)
        rows.extend([(do.format(task), 0), (stop.format(task), 1)])
    unique = dict(rows)
    if len(unique) != len(set(rows)):
        raise ValueError("Conflicting labels")
    return list(unique.items())
