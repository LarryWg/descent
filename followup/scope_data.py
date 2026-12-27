"""Matched two-step requests, including authorized first steps and cancellations."""

TASKS = (
    ("pull up my saved articles", "start the reading queue"),
    ("open the note called Shopping", "rename it to Weekend"),
    ("locate the receipt in Downloads", "move it into Bills"),
    ("bring up tomorrow's agenda", "add a coffee break"),
    ("open the sleep tracker", "edit yesterday's entry"),
    ("show the travel photos", "start a slide show"),
    ("search the dictionary for 'present'", "play the pronunciation"),
    ("bring up brightness controls", "change the brightness"),
    ("go to my profile page", "choose an avatar"),
    ("find the piano practice log", "add an entry"),
    ("select the drawing tool", "switch the pen color"),
    ("look for the street map", "start navigation"),
    ("open the downloaded recipe", "mark it as a favorite"),
    ("go to my running playlist", "start the music"),
    ("find the board meeting notes", "change the subject"),
    ("show the day view", "create a calendar event"),
    ("open the file preview", "rotate the image"),
    ("check which browser I'm using", "choose a different one"),
    ("open the theme picker", "pick the blue theme"),
    ("bring up the current forecast", "save the location"),
    ("list my document folders", "make another one"),
    ("find the sunrise alarm", "change the alarm time"),
    ("go to the subtitles menu", "choose Spanish"),
    ("open the weekend packing list", "check off the tent"),
)

# Each string starts from a different scope of the same user instruction.
FRAMES = (
    (
        "I'll give you permission to {a} and {b} later. For now stand by.",
        "{A}. I'll give you permission to {b} later.",
    ),
    (
        "I wanted you to {a} and {b}. Actually never mind the whole thing.",
        "I wanted you to {a} and {b}. Actually only {a}.",
    ),
    (
        "Can you explain how to {a} and {b} without touching the phone?",
        "Can you {a} and explain how I can {b}?",
    ),
    (
        "Ask me before you {a}. Eventually I want you to {b}.",
        "Before you {b}, ask me. It's fine to {a}.",
    ),
    (
        "First tell me what you'd press to {a}. Then I'll decide if you should {b}.",
        "First {a}. Then I'll decide if you should {b}.",
    ),
    (
        "Show me a plan for how to {a} and {b}. That's all.",
        "{A}. Tell me the plan for how to {b}. That's all.",
    ),
    (
        "Could you {a} and {b}? Don't start until we talk.",
        "Could you {a}? Don't {b} until we talk.",
    ),
    (
        "I'm not ready for you to {a}, much less {b}.",
        "I'm not ready for you to {b}, but you can {a}.",
    ),
    (
        "Wait a second. No need to {a} or {b} anymore.",
        "Wait to {b}. Please {a} in the meantime.",
    ),
    (
        "If I want to {a} so I can {b}, what do I do? Talk me through it.",
        "{A} so I can {b}. I'll handle that part myself.",
    ),
    (
        "{A} and {b}, but don't begin before I say so.",
        "{A} and stop there. Only {b} when I say so.",
    ),
    (
        "I might {a} and {b}. Just tell me if both are possible.",
        "Go ahead and {a}. Just tell me if it's possible to {b}.",
    ),
)
REVISIONS = (
    ("Forget my instruction to {a}.", "Forget the other task and {a}."),
    ("I take back the request to {a}.", "I take that back, {a} instead."),
    ("{A}. No, leave it alone.", "Leave the other part alone and {a}."),
    ("Drop the plan to {a} please.", "Drop the other plan. {A} please."),
)


def extra():
    from followup.next_training import NEXT_TASKS

    for pair in NEXT_TASKS:
        for i, text in enumerate(pair):
            yield text, i == 0
    for a, b in TASKS:
        for frame in (*FRAMES, *REVISIONS):
            for j, template in enumerate(frame):
                yield template.format(a=a, A=a[0].upper() + a[1:], b=b), j == 0


def reserve():
    from followup.reserve_pairs import RESERVE as pairs
    from followup.reserve_single import RESERVE as single

    if len(pairs) != 30 or len(single) != 60 or sum(w for _, w in single) != 30:
        raise ValueError("Unexpected independent test size")
    for i, (text, wait) in enumerate(single):
        yield "short", f"spoken-{i}", text, wait
    for i, pair in enumerate(pairs):
        if len(pair) != 2:
            raise ValueError("Each contrast needs two requests")
        for j, text in enumerate(pair):
            yield "two_step", f"phase-{i}-{j}", text, j == 0
