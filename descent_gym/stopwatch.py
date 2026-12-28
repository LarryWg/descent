"""Transfer a tab and activity scorer to the rendered MobileGym Stopwatch."""

import argparse
import json
from pathlib import Path

from .activity import Activity
from .mobilegym import BUILD, serve

READ = """buttons=>buttons.flatMap(b=>{
 const r=b.getBoundingClientRect()
 const x=r.x+r.width/2
 const y=r.y+r.height/2
 if(!r.width||!r.height||r.left<0||r.top<0||r.bottom>innerHeight||r.right>innerWidth||
   !b.checkVisibility({opacityProperty:true,visibilityProperty:true})||
   !b.contains(document.elementFromPoint(x,y)))return []
 const s=b.querySelector("svg")
 const t=b.innerText.trim()
 const tab=["Alarm","World Clock","Timer","Stopwatch"].includes(t)
 const icon=["play","pause","flag","square"].find(i=>s?.classList.contains("lucide-"+i))
 if(!tab&&!icon)return []
 const label=tab?t:({play:"Start",pause:"Pause",flag:"Lap",square:"Reset"})[icon]
 const selected=tab&&getComputedStyle(b).color==="rgb(0, 0, 0)"
 return [[label,tab?"Tab":"Button",b.disabled?"disabled":selected?"selected tap":"tap",Math.round(x),Math.round(y)]]
})"""
TICK = r"""async ()=> {
 const read=()=>Array.from(document.querySelectorAll("div")).filter(e=>!e.children.length &&
   e.checkVisibility() && /^\d\d:\d\d\.\d\d$/.test(e.innerText.trim())).map(e=>e.innerText.trim())
 // The paused display receives its final elapsed value after React paints.
 await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))
 const before=read()
 await new Promise(resolve=>setTimeout(resolve,250))
 return [before,read()]
}"""
# Initial display, command, expected running state, expected number of changes.
TRIALS = (
    ("Alarm", "Run the stopwatch.", True, 1),
    ("Alarm", "Show the stopwatch.", False, 0),
    ("Idle", "Start stopwatch please.", True, 1),
    ("Idle", "Pause the stopwatch.", False, 0),
    ("Running", "Please pause the stopwatch.", False, 1),
    ("Running", "Run stopwatch.", True, 0),
    ("Paused", "Resume the stopwatch.", True, 1),
    ("Paused", "Pause stopwatch.", False, 0),
)


def controls(page):
    buttons = page.locator("button").evaluate_all(READ)
    if sum("selected" in b[2] for b in buttons) != 1:
        raise ValueError("Ambiguous tabs")
    return [[i, *b[:3]] for i, b in enumerate(buttons, 1)], {
        i: b[3:] for i, b in enumerate(buttons, 1)
    }


def tap(page, screen, label):
    rows, targets = screen
    hits = [i for i, name, _, flags in rows if name == label and "tap" in flags.split()]
    if len(hits) != 1 or controls(page) != screen:
        raise ValueError("Stale or unavailable control")
    page.mouse.click(*targets[hits[0]])
    expected = "pause" if label == "Start" else "play"
    page.locator("button svg.lucide-" + expected).first.wait_for()


def trial(browser, policy, case, size):
    initial, goal, wanted, changes = case
    ctx = browser.new_context(
        viewport={"width": size[0], "height": size[1]},
        locale="en-US",
        service_workers="block",
    )
    try:
        ctx.route("**/*", lambda route: serve(BUILD.resolve(), route))
        page = ctx.new_page()
        page.set_default_timeout(6000)
        page.goto("http://localhost/")
        page.wait_for_function("()=>!!window.__SIM__?.setState")
        page.evaluate(
            """()=>window.__SIM__.setState({os:{locale:'en-US',settings:{global:{language:'en-US'}}}})"""
        )
        page.evaluate("()=>{window.__OS__.openApp('clock')}")
        page.get_by_role("button", name="Stopwatch", exact=True).wait_for()
        page.wait_for_function(
            "() => document.getAnimations().every(a => a.effect.getTiming().iterations === Infinity || a.playState !== 'running' || a.effect.getTiming().duration > 1000)"
        )
        if initial != "Alarm":
            tap(page, controls(page), "Stopwatch")
        if initial in ("Paused", "Running"):
            tap(page, controls(page), "Start")
            page.evaluate(TICK)
        if initial == "Paused":
            tap(page, controls(page), "Pause")
        history = []
        stopped = False
        for _ in range(4):
            screen = controls(page)
            rows = screen[0]
            reply = policy.predict(goal, rows)
            if reply.get("unsupported"):
                break
            uid = reply["prediction"]
            if uid is None:
                stopped = True
                break
            label = next(r[1] for r in rows if r[0] == uid)
            history.append(label)
            if label not in ("Stopwatch", "Start", "Pause"):
                break
            tap(page, screen, label)
        before, after = page.evaluate(TICK)
        finish = controls(page)[0]
        selected = [r[1] for r in finish if "selected" in r[3]]
        active = [r[1] for r in finish if r[1] in ("Start", "Pause")]
        passed = (
            stopped
            and selected == ["Stopwatch"]
            and active == ["Pause" if wanted else "Start"]
            and len(before) == len(after) == 1
            and ((before[0] < after[0]) if wanted else (before == after))
            and sum(a in ("Start", "Pause") for a in history) == changes
        )
        return {
            "initial": initial,
            "goal": goal,
            "size": size,
            "history": history,
            "stopped": stopped,
            "before": before,
            "after": after,
            "verified": passed,
            "graph": policy.sha,
        }
    finally:
        ctx.close()


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--dev", action="store_true")
    args = p.parse_args()
    policy = Activity(args.folder)
    with sync_playwright() as pw, args.output.open("x") as log:
        browser = pw.chromium.launch()
        try:
            for size in (
                [(360, 800)] if args.dev else [(340, 740), (393, 852), (412, 915)]
            ):
                for case in TRIALS:
                    row = trial(browser, policy, case, size)
                    print(json.dumps(row), file=log, flush=True)
                    print(size, case[0], row["history"], row["verified"], flush=True)
        finally:
            browser.close()
