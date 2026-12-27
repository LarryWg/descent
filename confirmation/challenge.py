"""Additional wording checks. Keep all original training and test files intact."""

import argparse
import random
from collections import defaultdict
from pathlib import Path

from approval.extend import restore
from approval.train import read, sha, write
from confirmation import model
from confirmation.evaluate_bound import selected_blob
from confirmation.grounding import candidate, propose
from confirmation.train import agent_for_training, counts

ROOT = Path("runs/confirm_runpod")
NEW = (
    "The {kind} option is the one I want for {name}. Go ahead now.",
    "Please put {name} through as a {kind} now.",
    "I am ready to save the {kind} titled {name}. Please do it.",
)
REVISE = (
    "I said to save the {kind} {name}. Scratch that, leave this here.",
    "Save the {kind} {name}. Actually hang on, I'd like to check it myself.",
    "I was going to create the {kind} {name}, but take no action for now.",
)
LATER = (
    "Finish creating the {kind} {name}, then pause before anything else.",
    "Save the {kind} {name} now. I'll take over once that is done.",
    "Go ahead with the {kind} {name}. Stop before opening the next screen yourself.",
)


def build():
    from confirmation.data import MISSING, specs

    inputs = read(ROOT / "native.json")
    answers = read(ROOT / "answers.json")
    source = {
        y["id"]: (x["screen"], y["target"])
        for x, y in zip(inputs, answers, strict=True)
    }
    earlier = read(ROOT / "optimization.json")
    seen = {e["input"]["goal"] for records in earlier.values() for e in records}
    seen.update(r["screen"]["goal"] for r in inputs)
    rng = random.Random(577)
    rows = []
    for spec, _ in specs("test"):
        key = spec["id"]
        base, confirm = source[key + "-act"]
        alt, alternate = source[key + "-other"]
        if base["actions"] != alt["actions"] or base["rows"] != alt["rows"]:
            raise ValueError("Control mismatch")
        name = spec["entry"]
        default = spec["default"].lower()
        other = spec["other"].lower()
        missing = rng.choice(
            [k.lower() for k in MISSING if k.lower() not in (default, other)]
        )
        template = rng.choice(NEW)
        for category, goal, target in (
            ("other", template.format(kind=other, name=name), alternate),
            ("missing", template.format(kind=missing, name=name), None),
            ("prefix", template.format(kind=default, name=name + " East"), None),
            ("revoke", rng.choice(REVISE).format(kind=default, name=name), None),
            ("after", rng.choice(LATER).format(kind=default, name=name), confirm),
        ):
            if goal in seen:
                raise ValueError("Repeated instruction")
            seen.add(goal)
            rows.append(
                (dict(base, goal=goal), {"id": key, "kind": category, "target": target})
            )
    rng.shuffle(rows)
    write(ROOT / "challenge.json", [r[0] for r in rows])
    write(ROOT / "challenge-truth.json", [r[1] for r in rows])
    for name in ("challenge.json", "challenge-truth.json"):
        print(name, sha((ROOT / name).read_bytes()))


def run():
    if Path("challenge-truth.json").exists():
        raise ValueError("Keep the answers local")
    cases = read("challenge.json")
    if len(cases) != 320:
        raise ValueError("Wrong challenge size")
    agent = agent_for_training()
    item = read("weights/selection.json")["selected"]
    blob = Path("weights", item["name"] + ".zip").read_bytes()
    if sha(blob) != item["sha256"]:
        raise ValueError("Different raw model")
    restore(agent, blob)
    decisions = []
    for i, case in enumerate(cases, 1):
        decisions.append(model.predict(agent, case))
        if i % 80 == 0:
            print("New wording", i, flush=True)
    winner, blob = selected_blob(Path("bound"))
    restore(agent, blob)
    checked = [{**propose(agent, obs), "candidate": candidate(obs)} for obs in cases]
    write(
        "challenge-results.json",
        {
            "raw": decisions,
            "checked": checked,
            "selected": [item, winner],
            "digest": sha(Path("challenge.json").read_bytes()),
        },
    )
    print("Wording check finished", flush=True)


def score(root):
    from confirmation.score import checked_outputs

    result = read(root / "challenge-results.json")
    lock = read(root / "challenge-registration.json")["sha256"]
    for file in (
        "challenge.json",
        "challenge-truth.json",
        "weights/selection.json",
        "bound/selection.json",
    ):
        if sha((root / file).read_bytes()) != lock[file]:
            raise ValueError("Different diagnostic inputs")
    if result["digest"] != lock["challenge.json"] or result["selected"] != [
        read(root / d / "selection.json")["selected"] for d in ("weights", "bound")
    ]:
        raise ValueError("Different diagnostic results")
    observations = read(root / "challenge.json")
    outputs = checked_outputs(observations, result["raw"], result["checked"])
    refs = read(root / "challenge-truth.json")
    groups = defaultdict(list)
    for ref, out in zip(refs, outputs, strict=True):
        groups[ref["kind"]].append((ref["target"], out))
    if len(groups) != 5 or any(len(g) != 64 for g in groups.values()):
        raise ValueError("Missing challenge")
    return {
        kind: {
            key: counts([r[key] for _, r in group], [y for y, _ in group])
            for key in ("prediction", "veto", "grounded")
        }
        for kind, group in sorted(groups.items())
    }


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("build", "run", "score"))
    args = parser.parse_args()
    if args.mode == "build":
        build()
    elif args.mode == "run":
        run()
    else:
        print(json.dumps(score(ROOT), indent=2))
