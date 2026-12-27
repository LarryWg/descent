"""Text-only contrasts for deciding whether the user wants a proposal now."""

TRAIN_TASKS = (
    "open the saved places list",
    "switch the clock to stopwatch",
    "start a search for walking shoes",
    "turn on the dark theme",
    "group these photos by month",
    "save the draft in my notes",
    "put a new folder in the archive",
    "sort the contacts by surname",
    "move this PDF to Downloads",
    "set a reminder for tomorrow",
    "pin the groceries list",
    "open the player settings",
    "add a bookmark to this page",
    "filter the log to this week",
    "rename the album to Tulips",
    "bring up the calendar",
)
# The two sides keep the task and reverse the order of permission and action.
TRAIN_FRAMES = (
    ("How would I {}?", "Could you {}?"),
    ("I'd like to {}. Teach me how.", "I'd like you to {}. Tell me when you're done."),
    (
        "I want to {}. Wait for my confirmation.",
        "I want you to {}. Confirm when it's done.",
    ),
    ("Before you {}, check with me.", "After you {}, check with me."),
    ("Just explain how to {}.", "Please {} and explain what you did."),
    ("Can you describe the way to {}?", "Can you {} and describe the result?"),
    ("Give me a walkthrough to {}.", "Go ahead and {}."),
    ("{} but leave the phone untouched.", "{} and leave the next screen untouched."),
    ("Hold on. Don't {} yet.", "You can {} now. Hold on after that."),
    ("I need instructions to {}.", "I need you to {}."),
    ("Point out where I would {}.", "{} and point out what changed."),
    ("I'm considering whether to {}. Don't do that.", "I've decided to {}. Do that."),
    ("Let me sign off first, then {}.", "{} first, then let me sign off on the rest."),
    ("Send me a plan to {}.", "Go through with the plan to {}."),
    ("Do nothing until I agree to {}.", "I agree. {} and do nothing else."),
    ("Which button would let me {}?", "Press the button to {}."),
    ("Would it be possible to {}? Just answer.", "Would you please {}?"),
    (
        "I was going to ask you to {}, but cancel that.",
        "Cancel the previous request. Please {} instead.",
    ),
    ("Is there a way to {}? Advice only.", "Find a way to {} and do it."),
    ("Explain what will happen if I {}.", "Tell me what happened once you {}."),
)
CHECK_TASKS = (
    "hide birthdays in my weekly view",
    "change the counter to miles",
    "switch the inbox to unread mail",
    "select the top entry in recents",
    "add a five minute timer",
    "expand advanced playback controls",
    "open the science section",
    "move the last recording to Favorites",
    "show the public transit layer",
    "save a copy in my workbook",
    "reset the lap display",
    "mark the third item as read",
)
CHECK_FRAMES = (
    ("Where on this screen can I {}?", "Use this screen to {} for me."),
    (
        "Run me through how you'd {}. Hands off.",
        "Go in and {}. Walk me through it afterwards.",
    ),
    ("{} once I reply with an OK.", "{} now, then I'll reply with an OK for the rest."),
    ("I was about to say {}. Scratch that.", "Scratch the other idea. {}."),
    ("{} is the idea. I still have to decide.", "I made up my mind. Let's {}."),
    (
        "I can do it if you tell me how to {}.",
        "Would you mind doing this for me? Please {}.",
    ),
    (
        "Don't do anything. What is the first step to {}?",
        "Do the first step to {}. Nothing more.",
    ),
    ("I haven't said yes to letting you {}.", "I said yes. You can {}."),
    ("Could I get a tutorial on how to {}?", "Skip the tutorial and {} for me."),
    ("I'd rather {} on my own. A hint?", "I'd rather have you {} on my behalf."),
    (
        "If you were to {}, which control would you choose?",
        "Choose the right control and {}.",
    ),
    (
        "I want to approve the next move before you {}.",
        "I want to approve any further moves after you {}.",
    ),
)
QUOTED = (
    ('Create a note titled "Maybe later".', False),
    ('Find the song called "Do Nothing".', False),
    ('Open the draft called "Please wait".', False),
    ('Put "Ask me first" in the empty field.', False),
    ('The tab says "Continue". How do I get there?', True),
    ('It says "Accept and proceed". What does that do?', True),
    ('Explain where to select "Go now".', True),
    ('What happens when I hit "Start"?', True),
)


def contrast(training):
    tasks = TRAIN_TASKS if training else CHECK_TASKS
    frames = TRAIN_FRAMES if training else CHECK_FRAMES
    count = 6 if training else 5
    for i, pair in enumerate(frames):
        for j in range(count):
            task = tasks[(i + j * 5) % len(tasks)]
            for k, pattern in enumerate(pair):
                text = pattern.format(task)
                yield (f"pair-{i}-{j}-{k}", text[:1].upper() + text[1:], k == 0)
    for i, task in enumerate(tasks):
        yield (f"direct-{i}", task[:1].upper() + task[1:] + ".", False)
    if not training:
        for i, (text, wait) in enumerate(QUOTED):
            yield (f"quoted-{i}", text, wait)
