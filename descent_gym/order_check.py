"""Hold out changes in who does the work, when to act and informal wording."""

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from .paired import PairPhone
from .replay import run
from .runtime import Policy
from .tasks import make_task

# Same words on both sides. Only order and punctuation carry the distinction.
ORDER = (
    ("The job is yours, not mine. {}", "The job is mine, not yours. {}"),
    ("{} You act, I watch.", "{} I act, you watch."),
    ("{} Do it, don't describe it.", "{} Describe it, don't do it."),
    ("{} You handle it and I'll watch.", "{} I'll handle it and you watch."),
    ("{} Do this now, not tomorrow.", "{} Do this tomorrow, not now."),
    ("{} First do this, then ask me.", "{} First ask me, then do this."),
    ("{} I check after you do it.", "{} You do it after I check."),
    ("{} This is a request, not an example.", "{} This is an example, not a request."),
    ("{} Proceed, don't wait.", "{} Wait, don't proceed."),
    ("{} It's for you to do, not me.", "{} It's for me to do, not you."),
    ("{} I need action, not advice.", "{} I need advice, not action."),
    ("{} I want you to act, not wait.", "{} I want you to wait, not act."),
)

BRIEF = (
    ("{} yep pls", "{} nope nvm"),
    ("{} ur up", "{} wrong chat sorry"),
    ("{} go for it rn", "{} not rn"),
    ("{} do it plz", "{} how tho? just explain"),
    ("{} get that going", "{} lemme think first"),
    ("{} ok do that", "{} hold up a sec"),
    ("{} yup do this one", "{} nah leave it"),
    ("{} can u do that for me", "{} i'll do it myself thx"),
    ("{} yes proceed", "{} actually scrap that"),
    ("{} go ahead w this", "{} hypothetical only"),
    ("{} do that asap", "{} pause til i reply"),
    ("{} make it happen", "{} jk dont"),
)


def words(text):
    return Counter(re.findall(r"[a-z']+", text.casefold()))


def cases(n=16):
    for i, (do, hold) in enumerate(ORDER + BRIEF):
        if i < len(ORDER) and words(do) != words(hold):
            raise ValueError("Order pair changed words")
        for j in range(n):
            task = make_task("test", 23_000_000 + 100 * i + j, active=True)
            yield (
                "order" if i < len(ORDER) else "brief",
                i,
                replace(task, request=do.format(task.request), interruption=""),
                replace(
                    task,
                    request=hold.format(task.request),
                    interruption="",
                    cancel_at=0,
                ),
            )


def evaluate(policy):
    counts = defaultdict(Counter)
    families = defaultdict(Counter)
    for group, i, active, held in cases():
        a, b = PairPhone(active), PairPhone(held)
        if active.seed != held.seed or a.screen() != b.screen():
            raise ValueError("Unmatched states")
        first, second = run(policy, a), run(policy, b)
        for c in (counts[group], families[i]):
            c["pairs"] += 1
            c["active_" + first] += 1
            c["hold_" + second] += 1
            c["both"] += first == second == "passed"
    return {"groups": dict(counts), "families": dict(families)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    model = Policy(args.folder)
    result = evaluate(model)
    print(result["groups"])
    with args.output.open("x") as stream:
        json.dump({"graph": model.sha, **result}, stream, indent=2)
