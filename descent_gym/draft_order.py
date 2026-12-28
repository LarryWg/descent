"""Check whether word order transfers to moving a value between browser apps."""

import argparse
import json
import random
from dataclasses import replace
from pathlib import Path

from . import order_transfer, transfer
from .runtime import Policy


def prompts():
    for family, (yes, no) in enumerate(order_transfer.RESERVED):
        for j, offset in enumerate((0, 3)):
            base = transfer.case("reserved", 400 + 8 * family + offset)
            if base.condition not in ("copy", "label"):
                raise ValueError("Expected an active draft")

            def qualify(cue, base=base, prefix=(family + j) % 2):
                return f"{cue}. {base.goal}" if prefix else f"{base.goal} {cue}."

            yield (
                family,
                {
                    "plain": base,
                    "active": replace(base, goal=qualify(yes)),
                    "held": replace(base, condition="hold", goal=qualify(no)),
                },
            )


def evaluate(browser, policies, output):
    rng = random.Random(310407)
    tasks = list(prompts())
    rng.shuffle(tasks)
    with output.open("x") as stream:
        for family, variants in tasks:
            order = [(i, k) for i in range(len(policies)) for k in variants]
            rng.shuffle(order)
            for i, kind in order:
                task = variants[kind]
                policy = policies[i]
                with transfer.device(browser, task.providers) as page:
                    result = transfer.trial(page, task, policy)
                row = {"model": policy.sha, "family": family, "variant": kind, **result}
                print(json.dumps(row), file=stream, flush=True)
                print(
                    family, task.seed, i, kind, row["passed"], row["reason"], flush=True
                )


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("models", nargs="+", type=Path)
    args = p.parse_args()
    policies = [Policy(folder) for folder in args.models]
    if len({p.sha for p in policies}) != len(policies):
        raise ValueError("Duplicate policy")
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            evaluate(browser, policies, args.output)
        finally:
            browser.close()
