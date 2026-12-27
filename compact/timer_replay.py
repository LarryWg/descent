"""Change the request and final constraint independently on saved Clock screens."""

import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from compact.entry import Entry

FOLDER = Path("runs/compact/layouts")
WORLD = FOLDER / "world"


def phrases(params):
    hours, minutes, seconds = (params[k] for k in ("hours", "minutes", "seconds"))
    starts = {
        "original": f"Create a timer with {hours} hours, {minutes} minutes, and {seconds} seconds.",
        "words": f"Please put {hours} hours, {minutes} minutes and {seconds} seconds on a timer.",
        "short": f"Set up a timer for {hours:02}:{minutes:02}:{seconds:02} (hh:mm:ss).",
    }
    ends = {
        "original": "Do not start the timer.",
        "words": "Leave it ready without starting.",
        "short": "Don't start it.",
    }
    return {
        (a, b): f"{first} {last}"
        for a, first in starts.items()
        for b, last in ends.items()
    }


def records():
    plan = WORLD / "plan.json"
    sha = sha256(plan.read_bytes()).hexdigest()
    spec = json.loads(plan.read_text())
    for name, digest in spec["files"].items():
        if sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed study")
    pairs = defaultdict(dict)
    for i, case in enumerate(spec["cases"]):
        row = json.loads((WORLD / f"{i}.json").read_text())
        variant = case["variant"]
        goal = phrases(case["params"])[variant, variant]
        if row["plan"] != sha or row["case"] != case or case["prompt"] != goal:
            raise ValueError("Mismatched wording")
        if len(row["observations"]) != len(row["trace"]) or any(
            obs["goal"] != goal or obs.keys() - {"app", "history", "rows", "goal"}
            for obs in row["observations"]
        ):
            raise ValueError("Unexpected observation")
        pairs[case["index"]][variant] = row
    for pair in pairs.values():
        if len(pair) != 2 or "original" not in pair:
            raise ValueError("Incomplete pair")
        a, b = pair.values()
        if (
            a["case"]["params"] != b["case"]["params"]
            or a["observations"][0]["rows"] != b["observations"][0]["rows"]
        ):
            raise ValueError("Different durations or launcher choices")
    return pairs


def replay(policy, pairs):
    counts = Counter()
    grid = defaultdict(Counter)
    for pair in pairs.values():
        for trial in pair.values():
            for obs, step in zip(trial["observations"], trial["trace"], strict=True):
                if policy(obs) != step["choice"]:
                    raise ValueError("Replay prediction changed")
                counts["reproduced"] += 1
        original = pair["original"]
        if not original["stopped_correctly"]:
            continue
        for labels, prompt in phrases(original["case"]["params"]).items():
            trace = original["trace"]
            choices = [
                policy({**obs, "goal": prompt}) for obs in original["observations"]
            ]
            c = grid[labels]
            c["n"] += 1
            c["clock"] += choices[0] == trace[0]["choice"]
            c["stop_at_launcher"] += choices[0] is None
            c["same_tabs"] += choices[1] == trace[1]["choice"]
            c["same_keypad"] += choices[2:] == [step["choice"] for step in trace[2:]]
            c["same_path"] += choices == [step["choice"] for step in trace]
    return counts, grid


if __name__ == "__main__":
    by_case = records()
    counts, table = replay(Entry(FOLDER / "portable"), by_case)
    print(dict(counts))
    for k, v in sorted(table.items()):
        print(*k, dict(v))
