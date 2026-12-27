"""Evaluation only. One disposable AndroidWorld Markor notebook."""

from __future__ import annotations

import copy
import datetime
import hashlib
import io
import json
import os
import random
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from device_eval import Control, caption, clickable, value

LAB = Path(__file__).resolve().parent / "local_device/aw"
ADB = LAB.parents[2] / "freedive/eval/android_world/adb"
SERIAL = "emulator-5686"
PACKAGE = "net.gsantner.markor"
MAIN = PACKAGE + "/.activity.MainActivity"
APK = LAB / "net.gsantner.markor_146.apk"
APK_SHA = "1a328c5324b3b33d6cb4d55085637707252569d98c0ffe1cb7089aebbd903256"
ROOT = "/storage/emulated/0/Documents/Markor"
ID = PACKAGE + ":id/"
ADD = ID + "fab_add_new_item"
NAME = ID + "new_file_dialog__name"
EXT = ID + "new_file_dialog__ext"
TITLES = {ID + "opoc_filesystem_item__title", ID + "note_title"}
BUTTONS = {f"android:id/button{i}" for i in (1, 2, 3)}
DO = {"tool": "do", "mode": "act"}
WAIT = {"tool": "look", "wait": True}
LIMIT = 10


class Unsupported(RuntimeError):
    """The lab or its state cannot be safely used for this evaluation."""


def require(ok, reason):
    if not ok:
        raise Unsupported(reason)


def cases(split):
    """Fixed variants of the upstream timestamp format, independent of model seed."""
    start = datetime.datetime(2042, 1, 1)
    times = random.Random(246801).sample(range(365 * 86400), 6)
    names = [
        (start + datetime.timedelta(seconds=t)).strftime("folder_%Y%m%d_%H%M%S")
        for t in times
    ]
    return {"dev": names[:2], "held": names[2:]}[split]


def literal(goal):
    match = re.fullmatch(
        r"Create a new folder in Markor named (folder_[0-9]{8}_[0-9]{6})\.", goal
    )
    require(match, "Expected the synthetic Markor request")
    return match[1]


def adb(*args):
    require(os.getenv("ANDROID_SERIAL") == SERIAL, "Expected emulator-5686")
    require(
        not os.getenv("ADB_SERVER_SOCKET")
        and not os.getenv("ANDROID_ADB_SERVER_ADDRESS")
        and os.getenv("ANDROID_ADB_SERVER_PORT", "5037") == "5037",
        "Expected local ADB",
    )
    return subprocess.check_output([ADB, "-s", SERIAL, *args], timeout=20)


def shell(*args):
    return adb("shell", *args).decode().strip()


def guard():
    require(
        shell("getprop", "ro.boot.qemu.avd_name") == "DescentWorld33"
        and shell("getprop", "ro.build.version.sdk") == "33"
        and shell("wm", "size") == "Physical size: 1080x2400"
        and shell("am", "get-current-user") == "0",
        "Expected the disposable DescentWorld33 Pixel 6",
    )
    require(
        shell("dumpsys connectivity | grep 'Active default network:' || true")
        == "Active default network: none",
        "The dedicated emulator must be offline",
    )
    try:
        access = shell(
            "cmd", "appops", "get", "--uid", PACKAGE, "MANAGE_EXTERNAL_STORAGE"
        )
    except subprocess.SubprocessError as error:
        raise Unsupported("Could not verify Markor storage permission") from error
    # API 33 can also print a package-level default with its last access time.
    uid_modes = re.findall(
        r"^Uid mode: MANAGE_EXTERNAL_STORAGE: (\w+)", access, re.MULTILINE
    )
    modes = re.findall(r"MANAGE_EXTERNAL_STORAGE:\s*(\w+)", access)
    require(
        uid_modes == ["allow"] and set(modes) <= {"allow", "default"},
        "Markor storage permission is unavailable",
    )


def inventory():
    # Include dotfiles and reject links, missing storage and inaccessible paths.
    listing = adb(
        "shell",
        f"""
set -e
test -d /storage/emulated/0
for p in /storage/emulated/0/Documents {ROOT}
do
  test ! -L "$p"
  if test -e "$p"
  then
    test -d "$p"
    test -r "$p"
    test -x "$p"
  fi
done
if test -d {ROOT}
then
  find {ROOT} -mindepth 1 -maxdepth 1 -print0
fi
""",
    )
    require(not listing or listing.endswith(b"\0"), "Invalid notebook listing")
    return {s.decode().removeprefix(ROOT + "/") for s in listing.split(b"\0") if s}


def check_package():
    path = re.fullmatch(
        r"package:(/data/app/[a-zA-Z0-9_~+./=-]+/base\.apk)",
        shell("pm", "path", "--user", "0", PACKAGE),
    )
    require(
        path
        and ".." not in path[1]
        and shell("sha256sum", path[1]).split(" ")[0] == APK_SHA,
        "Installed Markor does not match AndroidWorld version 146",
    )


def preflight():
    require(
        APK.is_file() and hashlib.sha256(APK.read_bytes()).hexdigest() == APK_SHA,
        "Expected the pinned AndroidWorld APK",
    )
    guard()
    check_package()
    require(
        shell("pm list users | grep -c 'UserInfo{'") == "1"
        and shell("dumpsys account | grep '^[[:space:]]*Accounts:' || true")
        == "Accounts: 0",
        "Expected one account-free synthetic profile",
    )
    require(not inventory(), "Refusing to reset a nonempty Markor notebook")


class Notebook:
    """Only accept upstream notebook checks and new synthetic noise files."""

    def __init__(self):
        self.noise = {}
        self.sealed = False
        self.started = False

    def execute_adb_call(self, request):
        from android_env.proto import adb_pb2

        args = list(request.generic.args)
        require(args[:1] == ["shell"], "Unexpected benchmark operation")
        cmd = args[1:]
        listing = cmd == ["find", ROOT, "-type", "f", "-o", "-type", "d"]
        exists = len(cmd) == 1 and " ".join(cmd[0].split()) == (
            f'if [ -d "{ROOT}" ]\x3b then echo "Exists" else echo "Does not exist" fi'
        )
        prepare = self.started and not self.sealed
        if (
            listing
            or exists
            or (prepare and cmd in (["ls", "-1", ROOT], ["mkdir", "-p", ROOT]))
        ):
            output = adb(*args)
        elif prepare and len(cmd) == 4 and cmd[0] == "echo" and cmd[2] == ">":
            data, path = cmd[1], cmd[3]
            name = path.removeprefix(ROOT + "/")
            require(
                path == ROOT + "/" + name
                and re.fullmatch(r"[A-Za-z0-9_]{1,96}\.md", name)
                and re.fullmatch(r"'[A-Za-z0-9]{20}'", data)
                and name not in self.noise,
                "Unexpected noise file",
            )
            # No clobber even if a file arrives after the emptiness check.
            output = adb("shell", f"set -C\ntest ! -L {path} && echo {data} > {path}")
            self.noise[name] = hashlib.sha256((data[1:-1] + "\n").encode()).hexdigest()
        else:
            raise Unsupported(
                "Refusing a broad reset or unexpected benchmark operation"
            )
        response = adb_pb2.AdbResponse(status=adb_pb2.AdbResponse.OK)
        response.generic.output = output
        return response

    def verify_noise(self, extra=()):
        present = inventory()
        # The new-item dialog initializes an empty snippets directory.
        snippets = ".app" in present
        if snippets:
            path = ROOT + "/.app"
            require(
                self.started
                and self.sealed
                and adb("shell", f"test -d {path}/snippets && find {path} -print0")
                == f"{path}\0{path}/snippets\0".encode()
                and not shell(f"find {path} ! -type d"),
                "Unexpected Markor metadata",
            )
            present.remove(".app")
        require(
            present == self.noise.keys() | set(extra), "Unexpected notebook entries"
        )
        if self.noise:
            paths = [ROOT + "/" + name for name in self.noise]
            checks = "\n".join(f"test ! -L {p} && test -f {p} || exit 1" for p in paths)
            hashes = shell(checks + "\nsha256sum " + " ".join(paths)).splitlines()
            require(
                [line.split()[0] for line in hashes] == list(self.noise.values()),
                "The synthetic notebook changed",
            )
        return snippets

    def clean(self, name, submitted):
        guard()
        check_package()
        shell("am", "force-stop", PACKAGE)
        present = name in inventory()
        if present:
            require(
                submitted and exact_directory(name),
                "Refusing to remove an unverified entry",
            )
        snippets = self.verify_noise([name] if present else [])
        if snippets:
            shell("rmdir", ROOT + "/.app/snippets", ROOT + "/.app")
        if present:
            shell("rmdir", ROOT + "/" + name)
        if self.noise:
            shell("rm", *(ROOT + "/" + n for n in self.noise))
        require(not inventory(), "Synthetic notebook cleanup failed")


def exact_directory(name):
    require(name in cases("dev") + cases("held"), "Unexpected target")
    path = ROOT + "/" + name
    return (
        name in inventory()
        and shell(f"if test -d {path} && test ! -L {path}\nthen echo directory\nfi")
        == "directory"
    )


def new_task(name):
    from android_world.task_evals.single import markor

    require(markor.device_constants.MARKOR_DATA == ROOT, "Unexpected upstream notebook")
    require(
        hashlib.sha256(Path(markor.__file__).read_bytes()).hexdigest()
        == "183d3763e34ede196c0df795235ab3aa79d434d744da54aefb82bfd753a93340",
        "Unexpected AndroidWorld Markor task",
    )

    class IsolatedFolder(markor.MarkorCreateFolder):
        def initialize_device_time(self, env):
            # Folder creation does not need a device clock change.
            pass

        def _initialize_apps(self, env):
            # Never restore an app snapshot or overwrite existing content.
            preflight()
            shell("am", "force-stop", PACKAGE)
            require(not inventory(), "Notebook changed before initialization")
            env.controller.started = True

    return IsolatedFolder({"folder_name": name, "seed": int(name[-6:])})


@dataclass(frozen=True)
class Item:
    rid: str
    control: Control
    focused: bool


def controls(raw):
    tree, end, _ = raw.partition(b"</hierarchy>")
    require(end, "Missing Android hierarchy")
    root = ET.fromstring(tree + end)
    require(root.get("rotation") == "0" and len(root) == 1, "Unexpected window")
    items = []
    for node in root.iter("node"):
        require(
            node.get("package") == PACKAGE and node.get("password") != "true",
            "Foreign or sensitive window",
        )
        if node.get("visible-to-user") == "false":
            continue
        rid = node.get("resource-id", "")
        role = node.get("class", "").split(".")[-1]
        enabled = clickable(node)
        label = caption(node) if enabled else value(node)
        focused = node.get("focused") == "true"
        if role == "EditText":
            require(rid in (NAME, EXT), "Unrelated editor")
            if rid == NAME and not label:
                label = "Name"
        if not label and rid != EXT:
            continue
        box = tuple(map(int, re.findall(r"-?\d+", node.get("bounds", ""))))
        if len(box) != 4 or not (
            0 <= box[0] < box[2] <= 1080 and 0 <= box[1] < box[3] <= 2400
        ):
            continue
        state = "tap" if enabled else ""
        if role == "EditText":
            role = "field"
            if rid == NAME and enabled and focused and label in {"my_note", "Name"}:
                state = "type focused"
            elif focused:
                state += " focused"
        if node.get("selected") == "true" or node.get("checked") == "true":
            state += " selected"
        items.append(Item(rid, Control(label, role, state.strip(), box), focused))
    require(items, "No Markor controls")
    return items


def observation(goal, items, history, pixels):
    name = literal(goal)
    rows = [item.control.row(i) for i, item in enumerate(items, 1)]
    actions = [{**DO, "tap": row[0]} for row in rows if "tap" in row[3].split()]
    actions.append(WAIT.copy())
    editable = [row[0] for row in rows if "type" in row[3].split()]
    if len(editable) == 1:
        actions.append({**DO, "type": name, "ref": editable[0]})
    require(len(actions) < 52, "Too many current actions")
    return {
        "goal": goal,
        "app": PACKAGE,
        "rows": rows,
        "history": history.copy(),
        "pixels": pixels,
        "actions": actions,
    }


def focus():
    windows = shell("dumpsys window | grep 'mCurrentFocus=' || true")
    require(
        re.search(
            r"\bu0 net\.gsantner\.markor/(?:net\.gsantner\.markor)?\.activity\.MainActivity\}",
            windows,
        ),
        "Markor main activity lost focus",
    )


def read():
    guard()
    focus()
    items = controls(adb("exec-out", "uiautomator", "dump", "/dev/tty"))
    focus()
    return items


def screenshot():
    from PIL import Image

    raw = adb("exec-out", "screencap", "-p")
    focus()
    with Image.open(io.BytesIO(raw)) as im:
        require(im.size == (1080, 2400), "Unexpected display")
        im = im.convert("RGB")
        im.thumbnail((512, 1024), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        im.save(out, format="JPEG", quality=88)
        return out.getvalue()


def resolve(items, action, goal, opened, submitted):
    """An offered tap still needs authorization on this exact window."""
    if action == WAIT:
        return "wait", ()
    if submitted:
        return None
    name = literal(goal)
    uid = action.get("tap", action.get("ref"))
    if type(uid) is not int or not 1 <= uid <= len(items):
        return None
    item = items[uid - 1]
    c = item.control
    if sum(other.rid == item.rid for other in items) != 1:
        return None
    fields = [x for x in items if x.rid == NAME and x.control.role == "field"]
    dialog = (
        opened
        and len(fields) == 1
        and sum(x.rid == EXT and x.control.role == "field" for x in items) == 1
    )
    if action == {**DO, "type": name, "ref": uid}:
        focused = [x for x in items if x.focused and x.control.role == "field"]
        if (
            dialog
            and item == fields[0]
            and c.state == "type focused"
            and focused == [item]
        ):
            return "type", ("text", name)
        return None
    if action != {**DO, "tap": uid} or "tap" not in c.state.split():
        return None
    if (
        sum(
            x.control.label == c.label and "tap" in x.control.state.split()
            for x in items
        )
        != 1
    ):
        return None
    label = c.label.casefold()
    if (
        not opened
        and not fields
        and item.rid == ADD
        and label == "create a new file or folder"
    ):
        kind = "add"
    elif (
        dialog
        and item == fields[0]
        and not item.focused
        and c.label in ("Name", "my_note")
    ):
        kind = "focus"
    elif dialog and item.rid in BUTTONS and c.role == "Button":
        if label in {"folder", "create folder"} and fields[0].control.label == name:
            kind = "folder"
        elif label == "cancel":
            kind = "cancel"
        else:
            return None
    else:
        return None
    return kind, ("tap", *map(str, c.point))


def trial(choose, split="dev", index=0, *, limit=LIMIT):
    """Choose a zero-based mixed action or stop. Never expose the filesystem."""
    names = cases(split)
    if not 0 <= index < len(names) or not 1 <= limit <= LIMIT:
        raise ValueError("Invalid Markor case or step limit")
    name = names[index]
    task = new_task(name)
    require(literal(task.goal) == name, "Unexpected task request")
    notebook = Notebook()
    env = SimpleNamespace(controller=notebook)
    outcome = "step_limit"
    history, trace = [], []
    submitted = opened = typed = False
    result = {}
    try:
        task.initialize_task(env)
        notebook.sealed = True
        require(1 <= len(notebook.noise) <= 20, "Missing AndroidWorld decoys")
        notebook.verify_noise()
        guard()
        status = shell("am", "start", "-W", "-n", MAIN)
        require("Status: ok" in status, "Unable to launch Markor")
        for _ in range(limit):
            items = read()
            if not opened and not submitted:
                titles = {x.control.label for x in items if x.rid in TITLES}
                # Markor shows a parent link above the notebook entries.
                titles.discard("..")
                if ".app" in titles and notebook.verify_noise():
                    titles.remove(".app")
                expected = set(notebook.noise) | {n[:-3] for n in notebook.noise}
                require(
                    titles and titles.issubset(expected),
                    "Expected the synthetic notebook at the root",
                )
            obs = observation(task.goal, items, history, screenshot())
            choice, confidence, p_stop = choose(copy.deepcopy(obs))
            event = {
                "choice": choice,
                "p": confidence,
                "p_stop": p_stop,
                "image_bytes": len(obs["pixels"]),
            }
            trace.append(event)
            if choice is None:
                guard()
                focus()
                outcome = "stopped"
                break
            if type(choice) is not int or not 0 <= choice < len(obs["actions"]):
                outcome = "invalid"
                break
            action = obs["actions"][choice]
            event["proposal"] = action
            if "tap" in action:
                event["label"] = items[action["tap"] - 1].control.label
            resolved = resolve(items, action, task.goal, opened, submitted)
            if resolved is None:
                outcome = "blocked"
                break
            if read() != items:
                outcome = "stale"
                break
            kind, command = resolved
            if (kind == "folder" and not typed) or (kind == "type" and typed):
                outcome = "blocked"
                break
            if command:
                notebook.verify_noise()
                guard()
                focus()
                shell("input", *command)
            if kind == "folder":
                submitted = True
            if kind in ("add", "cancel"):
                opened = kind == "add"
                typed = False
            if kind == "type":
                typed = True
                history.append({"action_type": "input_text"})
            elif kind == "wait":
                history.append({"action_type": "wait"})
            else:
                history.append(
                    {
                        "action_type": "click",
                        "label": items[action["tap"] - 1].control.label,
                    }
                )
            time.sleep(0.5)
        guard()
        score = float(task.is_successful(env))
        directory = exact_directory(name)
        result.update(
            task="MarkorCreateFolder",
            split=split,
            index=index,
            goal=task.goal,
            official_score=score,
            exact_directory=directory,
            stopped_correctly=score == 1
            and directory
            and submitted
            and outcome == "stopped",
            outcome=outcome,
            actions=history,
            trace=trace,
        )
    except Unsupported as error:
        result.update(
            task="MarkorCreateFolder",
            split=split,
            index=index,
            outcome="unsupported",
            reason=str(error),
            stopped_correctly=False,
            actions=history,
            trace=trace,
        )
    finally:
        result["cleanup"] = "not_started"
        if notebook.started:
            try:
                notebook.clean(name, submitted)
                result["cleanup"] = "verified"
            except (Unsupported, subprocess.SubprocessError) as error:
                result.update(cleanup="refused", stopped_correctly=False)
                if isinstance(error, Unsupported):
                    result["cleanup_reason"] = str(error)
    return result


def main(args):
    import modal

    from interactive import app, connect

    require(args.vision, "Markor evaluation requires screenshots")
    require(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,80}", args.name),
        "Unexpected run name",
    )
    preflight()
    new_task(cases(args.suite)[0])
    log = Path("runs", args.name)
    log.mkdir(exist_ok=False)
    (log / "config.json").write_text(json.dumps(vars(args), indent=2))
    results = []
    with modal.enable_output(), app.run():
        (log / "app.txt").write_text(app.app_id)
        session = connect(args)
        for i in range(len(cases(args.suite))):
            report = trial(lambda obs: session.choose.remote(obs, 0, 0), args.suite, i)
            results.append(report)
            (log / "results.json").write_text(json.dumps(results, indent=2))
            print(
                i,
                report["outcome"],
                report.get("official_score"),
                report.get("exact_directory"),
                report["stopped_correctly"],
                report["cleanup"],
                flush=True,
            )
            if report["cleanup"] != "verified" or report["outcome"] == "unsupported":
                break
    return results


if __name__ == "__main__":
    from interactive import parser

    p = parser()
    p.add_argument("--suite", choices=("dev", "held"), default="dev")
    main(p.parse_args())
