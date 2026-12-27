"""Evaluate a frozen policy on a small AndroidWorld Clock subset."""

from __future__ import annotations

import io
import json
import os
import random
import subprocess
import time
from pathlib import Path

CLOCK = "com.google.android.deskclock"
HOME = "com.google.android.apps.nexuslauncher"
APPS = {
    "Calendar": "com.google.android.calendar",
    "Camera": "com.android.camera2",
    "Clock": CLOCK,
    "Contacts": "com.google.android.contacts",
    "Files": "com.google.android.documentsui",
    "Gmail": "com.google.android.gm",
    "Maps": "com.google.android.apps.maps",
    "Photos": "com.google.android.apps.photos",
    "Settings": "com.android.settings",
    "YouTube": "com.google.android.youtube",
}


def check_avd():
    if os.environ.get("ANDROID_SERIAL") != "emulator-5686":
        raise RuntimeError("Expected emulator-5686")
    adb = Path(os.environ["ANDROID_SDK_ROOT"], "platform-tools/adb")

    def shell(*args):
        return subprocess.check_output(
            [adb, "-s", "emulator-5686", "shell", *args], timeout=12, text=True
        ).strip()

    if (
        shell("getprop", "ro.boot.qemu.avd_name"),
        shell("getprop", "ro.build.version.sdk"),
    ) != ("DescentWorld33", "33"):
        raise RuntimeError("Expected the disposable DescentWorld33 Android 13 emulator")
    installed = set(shell("pm", "list", "packages").splitlines())
    if any("package:" + name not in installed for name in APPS.values()):
        raise RuntimeError("The set of installed apps changed")


def controls(elements):
    rows, targets = [], {}
    for element in elements:
        if element.package_name != CLOCK or not element.is_visible:
            continue
        text = element.text or element.content_description
        box = element.bbox_pixels
        if not text or not box or box.area <= 0:
            continue
        if not (
            0 <= box.x_min < box.x_max <= 1080 and 0 <= box.y_min < box.y_max <= 2400
        ):
            continue
        state = []
        uid = len(rows) + 1
        rid = (element.resource_name or "").split("/")[-1]
        if element.is_enabled and element.is_clickable:
            state.append("tap")
            targets[uid] = (text, rid, tuple(map(int, box.center)))
        if element.is_selected:
            state.append("selected")
        dims = (box.x_min, box.y_min, box.x_max, box.y_max)
        bounds = [int(d * 1000 / size) for d, size in zip(dims, (1080, 2400) * 2)]
        role = (element.class_name or "View").split(".")[-1]
        rows.append([uid, text, role, " ".join(state), bounds])
    if not targets:
        raise RuntimeError("No foreground Clock controls")
    return rows, targets


def valid_tap(item, fresh, elements):
    """Allow tab navigation, editable timer digits and the resettable stopwatch."""
    label, rid, _ = item
    if [t for t in fresh.values() if t[0] == label] != [item]:
        return False
    if rid in {
        "tab_menu_clock",
        "tab_menu_stopwatch",
        "tab_menu_timer",
        "tab_menu_alarm",
    }:
        return True
    if rid.startswith("timer_setup_digit_") or rid == "timer_setup_delete":
        return True
    if rid == "fab" and label in {"Pause", "Start"}:
        return any(
            e.package_name == CLOCK
            and e.is_visible
            and e.is_selected
            and (e.resource_name or "").endswith("/tab_menu_stopwatch")
            for e in elements
        )
    return False


def frame(state):
    from PIL import Image

    im = Image.fromarray(state.pixels).convert("RGB")
    if im.size != (1080, 2400):
        raise RuntimeError("Unexpected AndroidWorld display")
    im.thumbnail((512, 1024), Image.Resampling.LANCZOS)
    output = io.BytesIO()
    im.save(output, format="JPEG", quality=88)
    return output.getvalue()


def active(env):
    from android_world.env import adb_utils

    name = adb_utils.get_current_activity(env.controller)[0]
    return (name or "").split("/")[0]


class TabTimeout(RuntimeError):
    """The requested tab never became selected."""


def clock_screen(env, selected_tab=None):
    """The old accessibility tree can outlive a launch or tab change."""
    for attempt in range(8):
        if active(env) != CLOCK:
            raise RuntimeError("Clock lost foreground focus")
        state = env.get_state()
        arrived = selected_tab is None or any(
            e.package_name == CLOCK
            and e.is_visible
            and e.is_selected
            and (e.resource_name or "").split("/")[-1] == selected_tab
            for e in state.ui_elements
        )
        if arrived and any(
            e.package_name == CLOCK and e.is_visible and e.is_clickable and e.is_enabled
            for e in state.ui_elements
        ):
            rows, targets = controls(state.ui_elements)
            return state, rows, targets
        if attempt < 7:
            time.sleep(0.4)
    if selected_tab:
        raise TabTimeout("Clock did not select the requested tab")
    raise RuntimeError("Clock did not expose its controls")


def trial(env, task, choose, *, vision, limit=12):
    from android_world.env.json_action import JSONAction

    task.initialize_task(env)
    actions, trace = [], []
    outcome = "step_limit"
    selected_tab = None
    try:
        try:
            env.reset(go_home=True)
        except RuntimeError as error:
            # A reset to an unchanged launcher can produce no accessibility event.
            if str(error) != "Could not get a11y tree." or active(env) != HOME:
                raise
            print("Home confirmed without a launcher tree", flush=True)
        for step in range(limit):
            package = active(env)
            if package != (HOME if step == 0 else CLOCK):
                outcome = "focus_lost"
                break
            obs = {"goal": task.goal, "app": package, "history": actions.copy()}
            if step == 0:
                # Pip offers installed app names before a screen is shared.
                obs["app"] = "Pip launcher"
                obs["rows"] = [
                    [i, name, "App", "tap"] for i, name in enumerate(APPS, 1)
                ]
            else:
                try:
                    state, obs["rows"], targets = clock_screen(env, selected_tab)
                except TabTimeout:
                    outcome = "tab_timeout"
                    break
                if vision:
                    obs["pixels"] = frame(state)
            uid, prob, p_stop = choose(obs)
            trace.append(
                {
                    "choice": uid,
                    "p": prob,
                    "p_stop": p_stop,
                    "image_bytes": len(obs.get("pixels") or b""),
                }
            )
            if uid is None:
                outcome = "stopped"
                break
            if type(uid) is not int or active(env) != package:
                outcome = "invalid_or_stale"
                break
            if step == 0:
                app = next((r[1] for r in obs["rows"] if r[0] == uid), None)
                trace[-1]["proposal"] = app
                if APPS.get(app) != CLOCK:
                    outcome = "blocked_app"
                    break
                env.execute_action(
                    JSONAction(action_type="open_app", app_name=app.lower())
                )
                actions.append("Open " + app)
                time.sleep(1.3)
            else:
                try:
                    fresh, _, new = clock_screen(env, selected_tab)
                except TabTimeout:
                    outcome = "tab_timeout"
                    break
                target = targets.get(uid)
                if target:
                    trace[-1]["proposal"] = target[0]
                if (
                    not target
                    or not valid_tap(target, new, fresh.ui_elements)
                    or active(env) != CLOCK
                ):
                    outcome = "blocked_or_stale"
                    break
                label, resource, (x, y) = target
                env.execute_action(JSONAction(action_type="click", x=x, y=y))
                if resource.startswith("tab_menu_"):
                    selected_tab = resource
                actions.append(label)
                time.sleep(0.65)
        score = task.is_successful(env)
        return {
            "task": type(task).__name__,
            "goal": task.goal,
            "official_score": float(score),
            "stopped_correctly": score == 1 and outcome == "stopped",
            "outcome": outcome,
            "actions": actions,
            "trace": trace,
        }
    finally:
        task.tear_down(env)


def main(args):
    import modal
    from android_world.env import env_launcher
    from android_world.task_evals.single import clock

    from interactive import app, connect

    check_avd()
    log = Path("runs", args.name)
    log.mkdir(exist_ok=False)
    (log / "config.json").write_text(json.dumps(vars(args), indent=2))
    random.seed(args.seed)
    tests = [clock.ClockStopWatchRunning({}), clock.ClockStopWatchPausedVerify({})]
    tests.extend(
        clock.ClockTimerEntry(clock.ClockTimerEntry.generate_random_params())
        for _ in range(args.timers)
    )
    if not 0 <= args.start_at < len(tests):
        raise ValueError("Invalid first case")
    env = env_launcher.load_and_setup_env(
        console_port=5686,
        grpc_port=8686,
        adb_path=str(Path("../freedive/eval/android_world/adb").resolve()),
        emulator_setup=False,
    )
    results = []
    try:
        with modal.enable_output(), app.run():
            (log / "app.txt").write_text(app.app_id)
            session = connect(args)
            for task in tests[args.start_at :]:
                check_avd()
                result = trial(
                    env,
                    task,
                    lambda obs: session.choose.remote(obs, 0, 0),
                    vision=args.vision,
                )
                results.append(result)
                (log / "results.json").write_text(json.dumps(results, indent=2))
                print(
                    task.goal,
                    result["actions"],
                    result["official_score"],
                    result["outcome"],
                    flush=True,
                )
    finally:
        env.close()


if __name__ == "__main__":
    from interactive import parser

    p = parser()
    p.add_argument("--timers", type=int, default=4)
    p.add_argument("--start-at", type=int, default=0)
    main(p.parse_args())
