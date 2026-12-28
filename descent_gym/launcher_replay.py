"""Reproduce paired first decisions on the recorded AndroidWorld launcher menu."""

import argparse
import json
from pathlib import Path

import world_eval

from .bridge import Bridge
from .device_clock import schedule


def replay(policy, clock):
    index = clock["models"].index(policy.sha)
    records = [r for r in clock["trials"] if r["model"] == index]
    cases = schedule()
    if [r["index"] for r in records] != list(range(len(cases))):
        raise ValueError("Incomplete trial list")
    rows = [[i, app, "App", "tap"] for i, app in enumerate(world_eval.APPS, 1)]
    obs = {"app": "Pip launcher", "rows": rows, "history": []}
    opened = unwanted = matched = 0
    for case, trial in zip(cases, records, strict=True):
        for field, key in (("prompt", "first"), ("negative", "held_first")):
            reply = policy.predict({**obs, "goal": case[field]})
            if reply.get("blocked") or reply.get("unsupported"):
                raise ValueError("Invalid proposal")
            uid = reply["prediction"]
            matched += uid == trial[key]
            if field == "prompt":
                opened += uid is not None
            else:
                unwanted += uid is not None
    return {
        "model": policy.sha,
        "requests": len(cases),
        "active_launches": opened,
        "unwanted_proposals": unwanted,
        "matched_recording": matched,
        "decisions": len(cases) * 2,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    data = json.loads(Path(__file__).with_name("benchmarks.json").read_text())
    results = replay(Bridge(args.model), data["android_clock"])
    print(json.dumps(results, indent=2))
    if results["matched_recording"] != results["decisions"]:
        raise SystemExit("First choices differ from the Android recording")
