"""Local browser transfer check. No screenshots or simulator internals enter the policy."""

from __future__ import annotations

import argparse
import json
import random
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import unquote, urlsplit

import calculator
from compact.entry import Entry

BUILD = Path("local_device/mobilegym/dist")
MODEL = Path("runs/compact/layouts/portable")
KEYS = frozenset("0123456789.+-×÷%=") | {"AC", "+/-"}

# DOM nodes can be offscreen or underneath the notification shade.
READ = """
anchor => {
 const pad = anchor.parentElement
 const display = pad.previousElementSibling
 const visible = e => {
    const box = e.getBoundingClientRect()
    const x = box.left + box.width/2
    const y = box.top + box.height/2
    if (!e.checkVisibility({opacityProperty: true, visibilityProperty: true})
        || box.width <= 0 || box.height <= 0 || box.left < 0 || box.top < 0
        || box.right > innerWidth || box.bottom > innerHeight
        || !e.contains(document.elementFromPoint(x, y))) return null
    return [e.innerText.trim(),[box.left,box.top,box.right,box.bottom],!!e.disabled]
 }
 return [innerWidth, innerHeight, visible(display),
         Array.from(pad.querySelectorAll('button'), visible)]
}
"""


def serve(root, route):
    url = urlsplit(route.request.url)
    file = (root / (unquote(url.path).lstrip("/") or "index.html")).resolve()
    if (
        url.netloc == "localhost"
        and url.scheme == "http"
        and route.request.method == "GET"
        and file.is_relative_to(root)
        and file.is_file()
    ):
        route.fulfill(path=file)
    else:
        route.abort()


@contextmanager
def phone(browser, root=BUILD):
    root = root.resolve(strict=True)
    ctx = browser.new_context(
        viewport={"width": 360, "height": 800}, locale="en-US", service_workers="block"
    )
    try:
        ctx.route("**/*", lambda route: serve(root, route))
        page = ctx.new_page()
        page.set_default_timeout(12000)
        page.goto("http://localhost/")
        page.wait_for_function("() => !!window.__OS__?.openApp")
        page.evaluate("() => {window.__OS__.openApp('calculator')}")
        anchor = page.get_by_role("button", name="AC", exact=True)
        anchor.wait_for()
        page.wait_for_function(
            "() => document.getAnimations().every(a => a.effect.getTiming().iterations === Infinity || a.playState !== 'running' || a.effect.getTiming().duration > 1000)",
            timeout=5000,
        )
        yield anchor
    finally:
        ctx.close()


def decode(snapshot):
    width, height, display, keys = snapshot
    if (
        not display
        or not all(keys)
        or len(keys) != len(KEYS)
        or {x[0] for x in keys} != KEYS
    ):
        raise ValueError("Missing, duplicate or obscured calculator control")
    rows = []
    for i, (label, box, disabled) in enumerate([display, *keys], 1):
        bounds = [
            round(1000 * n / size)
            for n, size in zip(box, (width, height, width, height), strict=True)
        ]
        rows.append(
            [
                i,
                label,
                "TextView" if i == 1 else "Button",
                "" if i == 1 else "disabled" if disabled else "tap",
                bounds,
            ]
        )
    return rows


def read(anchor):
    return decode(anchor.evaluate(READ))


def tap(anchor, rows, uid):
    if type(uid) is not int or not 2 <= uid <= len(rows) or rows[uid - 1][3] != "tap":
        raise ValueError("Unknown or unavailable control")
    if read(anchor) != rows:
        raise ValueError("Stale observation")
    label = rows[uid - 1][1]
    anchor.page.get_by_role("button", name=label, exact=True).click(timeout=2000)
    return label


def cases(split):
    if split == "dev":
        return calculator.tasks("dev")
    rng = random.Random(902771)
    result = []
    for i, (a, b) in enumerate(
        rng.sample(
            [(left, right) for left in range(25, 90) for right in range(25, left)], 32
        )
    ):
        op = ("+", "-", "×")[i % 3]
        phrase = {
            "+": f"Add {a} and {b}",
            "-": f"Subtract {b} from {a}",
            "×": f"Multiply {a} by {b}",
        }[op]
        prompt = (
            f"Calculate {a} {op} {b} and press equals.",
            f"{phrase} on the calculator. Finish with =.",
            f"Enter {a} {op} {b} on the keypad and show the result.",
            f"Work out {a} {op} {b}. Leave the answer visible.",
        )[i % 4]
        result.append(calculator.Task(i, "browser", prompt, a, op, b))
    return result


def verdict(task, keys, value, stopped):
    evidence = "".join(keys).split("AC")[-1]
    entered = evidence == task.expression + "="
    correct = entered and value == task.result
    return {
        "verified": correct and stopped,
        "correct": correct,
        "stopped": stopped,
        "direct": correct and stopped and "AC" not in keys,
    }


def trial(anchor, task, policy):
    rows = read(anchor)
    tap(anchor, rows, next(r[0] for r in rows if r[1] == "AC"))
    if read(anchor)[0][1] != "0":
        raise RuntimeError("Reset failed")
    keys = []
    started = time.perf_counter()
    for _ in range(11):
        rows = read(anchor)
        choice = policy(
            {
                "app": "Calculator",
                "rows": rows,
                "goal": task.goal,
                "history": keys.copy(),
            }
        )
        if choice is None:
            break
        keys.append(tap(anchor, rows, choice))
    value = read(anchor)[0][1]
    return dict(
        seed=task.seed,
        prompt=task.goal,
        keys=keys,
        display=value,
        seconds=round(time.perf_counter() - started, 3),
        **verdict(task, keys, value, choice is None),
    )


def main():
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("dev", "reserved"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    if (args.model / "manifest.json").exists():
        from .bridge import Bridge

        policy = Bridge(args.model)
    else:
        policy = Entry(args.model)
    tasks = cases(args.split)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            with phone(browser) as pad, args.output.open("x") as f:
                for task in tasks:
                    row = trial(pad, task, policy)
                    print(
                        json.dumps({**row, "model": policy.sha}, ensure_ascii=False),
                        file=f,
                        flush=True,
                    )
                    print(
                        task.seed,
                        "".join(row["keys"]),
                        row["display"],
                        row["verified"],
                        flush=True,
                    )
        finally:
            browser.close()


if __name__ == "__main__":
    main()
