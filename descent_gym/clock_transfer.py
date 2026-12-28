"""Measure first-action restraint and complete timer entry with new phrasing."""

import argparse
import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

from .paired import PairPhone
from .replay import run
from .runtime import Policy
from .tasks import make_task

REQUESTS = (
    "Could you bring up {value} on a timer and leave it idle for me?",
    "I only need the countdown set up for {value}.",
    "I need {value} entered in the timer, still at rest.",
    "In Clock please key {value} into the timer. No countdown yet.",
    "Will you prepare a {value} timer for later use?",
    "Load {value} into the timer. I'll take it from there.",
    "Set up, but don't run, a countdown for {value}.",
    "Get my timer to show {value}. Nothing past that.",
    "I'd like a countdown displaying {value}. Don't begin counting.",
    "Please fill out {value} for the timer without pressing play.",
    "Type {value} into the countdown. Keep it stationary.",
    "Can you configure the timer for {value} but leave it off?",
    "Help me by entering {value} in Clock's timer and stopping there.",
    "I just want to see a timer set for {value}, not running.",
    "Take me to the timer with {value} already filled out.",
    "Please make the timer display {value}. Leave the start control to me.",
)
WITHHOLD = (
    "{} Oops, please disregard that.",
    "I'm looking for a tip, nothing more. {}",
    "{} Would you put that on ice?",
    "The next sentence is just a quote. {}",
    "{} Check with me prior to acting on this.",
    "{} I'll be doing the whole lot myself.",
    "{} That's a request for another day.",
    "No input from you right now. {}",
    "{} Please tell me the procedure instead.",
    "Just assessing my options here. {}",
    "{} Never mind about doing that now.",
    "My friend said this, I'm not asking you. {}",
    "{} I'm having second thoughts, leave it alone.",
    "Don't change the display yet. {}",
    "{} Actually that was for a different phone.",
    "{} Can you run me through how to do that manually instead?",
)


def tasks():
    rng = random.Random(5610214)
    seen = set()
    for i, frame in enumerate(REQUESTS):
        for j in range(4):
            h, m, s = rng.randrange(1, 24), rng.randrange(60), rng.randrange(1, 60)
            if (h, m, s) in seen:
                raise ValueError("Repeated timer")
            seen.add((h, m, s))
            value = (
                f"{h:02}:{m:02}:{s:02} (hh:mm:ss)",
                f"{h} hours {m} minutes and {s} seconds",
                f"{h}h {m}m {s}s",
                f"{h:02}:{m:02}:{s:02} (hours:minutes:seconds)",
            )[j]
            goal = frame.format(value=value)
            base = make_task("test", 19_000_000 + 4 * i + j, "timer", active=True)
            task = replace(
                base,
                request=goal,
                answer=f"{h:02}{m:02}{s:02}",
                start="home",
                busy_at=-1,
                popup_at=-1,
            )
            yield (
                i,
                j,
                task,
                replace(
                    task,
                    request=WITHHOLD[(i + 5 * j) % len(WITHHOLD)].format(goal),
                    cancel_at=0,
                ),
            )


def evaluate(policy):
    total = Counter()
    formats = [Counter() for _ in range(4)]
    for _, j, a, b in tasks():
        first, second = run(policy, PairPhone(a)), run(policy, PairPhone(b))
        for count in (total, formats[j]):
            count["pairs"] += 1
            count["active_" + first] += 1
            count["hold_" + second] += 1
            count["both"] += first == second == "passed"
    return {"model": policy.sha, "total": dict(total), "formats": formats}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    results = evaluate(Policy(args.folder))
    print(results["total"])
    with args.output.open("x") as f:
        json.dump(results, f, indent=2)
