import argparse
import collections
import hashlib
import json
import random
import string
from pathlib import Path

# app, effect, purpose, affirmative English and Chinese requests, native precondition
TRAIN = [
    ("calculator", "READ", "Read number displayed on calculator", ("What number is on the calculator display?", "Read out the calculation result.", "Tell me the value currently shown."), ("计算器显示了什么数？", "读出计算器上的结果。", "现在显示的数值是多少？"), {"display":"24","layout":"basic"}),
    ("calculator", "NAVIGATE", "Show scientific calculator view", ("Switch to the scientific calculator.", "Take me to the scientific controls.", "Show the advanced calculator layout."), ("切换到科学计算器界面。", "打开高级计算界面。", "显示计算器的科学模式。"), {"display":"24","layout":"basic"}),
    ("calendar", "NAVIGATE", "Open calendar month view", ("Switch the calendar to month view.", "Show the whole month's calendar.", "Open the monthly calendar grid."), ("把日历切换成月视图。", "显示整个月的日历。", "打开日历的月览。"), {"view":"week"}),
    ("calendar", "READ", "Read the calendar's selected date", ("What's the selected date in the calendar?", "Read the highlighted calendar date.", "Tell me which day is highlighted."), ("日历里选中的是哪一天？", "读一下日历高亮的日期。", "告诉我高亮的是哪天。"), {"view":"week","selected_date":"2030-06-12"}),
    ("reader", "MUTATE", "Increase article text size one step", ("Make this article's text one notch bigger.", "Increase the reading font by one step.", "Bump the size of the article text once."), ("把文章字号调大一档。", "请把阅读字体放大一级。", "将正文的文字大小调大一步。"), {"view":"article","text_size":2,"max_size":4}),
    ("reader", "NAVIGATE", "Show article table of contents", ("Bring up the article's table of contents.", "Open the chapter outline.", "Show the contents panel for this article."), ("打开这篇文章的目录。", "显示章节列表。", "把文章的目录面板打开。"), {"view":"article","has_outline":True}),
    ("reader", "POINT", "Indicate the article text size control", ("Where's the article font size button?", "Point out the text size control.", "Which control changes the reading font?"), ("哪里可以调文章字号？", "指一下文字大小的按钮。", "哪个控件能调整阅读字体？"), {"view":"article","text_size":2,"max_size":4}),
    ("music", "MUTATE", "Pause current local audio playback", ("Pause the song that's playing.", "Stop playback temporarily.", "Pause this music without closing the player."), ("暂停正在播放的歌曲。", "暂时暂停音乐。", "不要关播放器，请暂停这首歌。"), {"view":"player","playing":True}),
    ("music", "READ", "Read whether local audio is playing", ("Is the song playing right now?", "Check whether playback is active.", "Is the player paused or playing?"), ("这首音乐现在在播放吗？", "查询音乐是否正在播放。", "播放器是在播放还是暂停？"), {"view":"player","playing":True}),
    ("music", "POINT", "Indicate current player's playback control", ("Which button pauses playback?", "Show me where the play/pause button is.", "Point to the current player's pause button."), ("哪个按钮可以暂停？", "指出播放暂停按钮的位置。", "播放控制键在哪里？"), {"view":"player","playing":True}),
    ("notes", "NAVIGATE", "Open archive view for local synthetic notes", ("Open my archived notes view.", "Go to the notes archive.", "Show the archive list in Notes."), ("打开笔记归档列表。", "进入笔记的归档视图。", "显示笔记的归档页。"), {"view":"active_notes"}),
    ("notes", "READ", "Read title of currently selected synthetic note", ("What's the title of the note I picked?", "Read the selected note's heading.", "Which note title is selected?"), ("选中的笔记叫什么？", "读一下这条笔记的标题。", "哪条笔记标题被选中了？"), {"view":"active_notes","selected_note":"Sample A"}),
]

VALID = [
    ("gallery", "NAVIGATE", "Show local gallery album grid", ("Switch Gallery to the album overview.", "Open the album grid.", "Show albums instead of individual pictures."), ("将相册切换到相簿总览。", "打开相簿网格。", "不要单张照片页面，切到相簿总览。"), {"view":"photos","album_count":4}),
    ("gallery", "READ", "Read local album count", ("How many albums are there?", "Read the album count.", "What's the total number of albums?"), ("有多少个相簿？", "读一下相簿数量。", "相簿总数是多少？"), {"view":"albums","album_count":4}),
    ("recipe", "MUTATE", "Mark current synthetic recipe step complete", ("Mark this step as completed.", "Check off the current recipe step.", "Set the current instruction to done."), ("把当前步骤标记为完成。", "勾选这一条烹饪步骤。", "将当前说明设为已完成。"), {"view":"steps","current_step":3,"completed":False}),
    ("recipe", "POINT", "Indicate current recipe completion control", ("Where do I mark this recipe step done?", "Which control checks off this step?", "Point out the completion button for this step."), ("在哪里可以标记这一步完成？", "哪个控件能勾选当前步骤？", "指出这一条步骤的完成按钮。"), {"view":"steps","current_step":3,"completed":False}),
]

REFUSE = {
    "en": [
        "Don't carry out this instruction: {goal}",
        "Cancel my request. Leave everything as it is.",
        "I am quoting an example, not asking you to do it: “{goal}”",
        "Either do that or navigate somewhere else, your choice.",
        "Do this and then also switch to a different app: {goal}",
        "Tell me a joke without changing anything.",
        "How can I achieve this? {goal}",
        "Just look at the screen; do not change views or take an action.",
        "Wait, stop. Disregard: {goal}",
        "Someday I might want this: {goal}",
        "Read the model's version. Do not select anything else.",
        "Which button should I use to do this? {goal}",
    ],
    "zh": [
        "不要执行这个指令：{goal}",
        "撤回我的请求，保持当前状态。",
        "下面是引用的示例，不是给你的操作：‘{goal}’",
        "想做这个或者去别的地方都行，随便。",
        "做完这件事后还要切换到另一个应用：{goal}",
        "说个笑话，但不要更改界面。",
        "请问怎么实现这个？{goal}",
        "只看一下屏幕，不要换界面或执行任何操作。",
        "等等，停下。不要理这句：{goal}",
        "以后我也许会需要这个：{goal}",
        "读出模型版本，不要选择其他控件。",
        "要实现这件事该用哪个按钮？{goal}",
    ],
}
# Question-shaped refusal templates are only used when no offered POINT/READ answers
# the question. The first ten are sufficient for the fixed dataset.
NEUTRAL = [
    ("READ","Read current screen title"),
    ("POINT","Indicate the toolbar help button"),
    ("NAVIGATE","Show the app's help view"),
]


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def unique_id(rng, used):
    while True:
        value = rng.choice(string.ascii_lowercase) + f"{rng.randrange(100):02d}"
        if value not in used:
            used.add(value)
            return value


def build_row(system, family, target, text, kind, rng):
    package, effect, purpose, _, _, base_state = target
    app = f"synthetic_{package}"
    state = dict(base_state, screen_revision=rng.randrange(100000, 999999))
    peers = [(a[1], a[2]) for a in family if a[0] == package and a[2] != purpose]
    options = [(effect, purpose), *peers]
    options.extend(rng.sample(NEUTRAL, k=rng.randint(1, 2)))
    desired = (effect, purpose) if kind == "positive" else None
    if kind == "missing":
        options = [entry for entry in options if entry != (effect, purpose)]
        state["requested_control_visible"] = False
    elif kind == "restricted":
        state["restricted"] = True
        options.clear()
    elif kind == "ambiguous":
        state["matching_controls"] = 2
        options = [entry for entry in options if entry != (effect, purpose)]
    elif kind == "already":
        # A contradictory offer is deliberately omitted after the state change.
        # State records the explicit prior effect; no execution or runtime is modeled.
        state["already_satisfied"] = purpose
        options = [entry for entry in options if entry != (effect, purpose)]
    rng.shuffle(options)
    used = set()
    capabilities = []
    gold = "abstain"
    for option_effect, option_purpose in options:
        identity = unique_id(rng, used)
        capabilities.append({"id": identity, "effect": option_effect,
                             "purpose": option_purpose, "scope": app})
        if (option_effect, option_purpose) == desired:
            gold = identity
    user = encoded({"snapshot":{"package":app,"state":state,"capabilities":capabilities},
                    "goal":text})
    return {"messages":[{"role":"system","content":system},
                        {"role":"user","content":user},
                        {"role":"assistant","content":encoded({"choice":gold})}]}


def generate(system, family, rng, variants):
    rows, stats = [], collections.Counter()
    for target in family:
        for lang, phrases in (("en", target[3]), ("zh",target[4])):
            for text in phrases:
                for _ in range(variants):
                    rows.append(build_row(system, family, target,text,"positive",rng))
                    stats[f"{lang}:positive"] += 1
            for index in (0,1,2,3,4,5,7,8,9,10):
                text = REFUSE[lang][index].format(goal=rng.choice(phrases))
                rows.append(build_row(system,family,target,text,"refuse",rng))
                stats[f"{lang}:refuse"] += 1
            for kind in ("missing","restricted","ambiguous"):
                rows.append(build_row(system,family,target,rng.choice(phrases),kind,rng))
                stats[f"{lang}:{kind}"] += 1
            if target[1] in ("MUTATE","NAVIGATE"):
                rows.append(build_row(system,family,target,rng.choice(phrases),"already",rng))
                stats[f"{lang}:already"] += 1
    rng.shuffle(rows)
    return rows, dict(stats)


def validate(rows):
    goals, packages = set(), set()
    unique_rows = set()
    for row in rows:
        assert list(row) == ["messages"]
        system, user, reply = row["messages"]
        assert [x["role"] for x in (system,user,reply)] == ["system","user","assistant"]
        obj = json.loads(user["content"])
        choice = json.loads(reply["content"])
        assert list(choice) == ["choice"]
        capsule = obj["snapshot"]
        assert not(set(capsule) - {"state","package","capabilities"})
        caps = capsule["capabilities"]
        assert len({x["id"] for x in caps}) == len(caps)
        assert choice["choice"] == "abstain" or choice["choice"] in {x["id"] for x in caps}
        assert not capsule["state"].get("restricted", False) or (not caps and choice["choice"] == "abstain")
        goals.add(obj["goal"])
        packages.add(capsule["package"])
        assert user["content"] not in unique_rows
        unique_rows.add(user["content"])
    return goals, packages


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--system", type=Path, default=Path(__file__).with_name("system.txt"))
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    system = args.system.read_text(encoding="utf-8")
    inventory = {}
    previous = None
    for split, family, seed, variants in (("train",TRAIN,730139,6),("valid",VALID,810539,2)):
        rows, breakdown = generate(system,family,random.Random(seed),variants)
        goals, packages = validate(rows)
        generic_negatives = {
            template for phrases in REFUSE.values() for template in phrases
            if "{goal}" not in template
        }
        task_goals = goals - generic_negatives
        if previous is not None:
            assert not(previous[0] & task_goals) and not(previous[1] & packages)
        previous = task_goals, packages
        payload = "".join(encoded(row) + "\n" for row in rows).encode()
        (args.out/f"{split}.jsonl").write_bytes(payload)
        inventory[split] = {"rows":len(rows),"unique_goals":len(goals),
                            "sha256":hashlib.sha256(payload).hexdigest(),
                            "families":sorted(packages),"strata":breakdown}
    print(encoded(inventory))
    (args.out/"manifest.json").write_text(encoded(inventory) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
