"""A read-only observer and restricted keypad driver for the DescentEval35 AVD."""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import re
import select
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import device_eval as device

NAME = "Calculator"
PACKAGE = "org.fossify.math"
DIGEST = "7c5443c22d6d62c67dfe80df33ea9161ff0fa440f92590bcb45d7008b57613ed"
ROOT = Path("local_device/calc")
KEYS = {
    **{str(i): str(i) for i in range(10)},
    "plus": "+",
    "minus": "-",
    "multiply": "×",
    "equals": "=",
    "clear": "C",
}
OTHER = {"percent": "%", "power": "^", "root": "√", "divide": "÷", "decimal": "."}
_SESSION = None


@dataclass(frozen=True)
class Task:
    seed: int
    family: str
    goal: str
    left: int
    op: str
    right: int

    @property
    def expression(self):
        return f"{self.left}{self.op}{self.right}"

    @property
    def result(self):
        a, b = self.left, self.right
        return str({"+": a + b, "-": a - b, "×": a * b}[self.op])


def _tasks():
    rng = random.Random("fossify-1.4.0-v1")
    pools = [[], [], []]
    for a, b in combinations(range(2, 25), 2):
        pools[int(a > 9) + int(b > 9)].append((a, b))
    for pool in pools:
        rng.shuffle(pool)
    result = []
    for i in range(120):
        a, b = pools[(0, 1, 1, 2, 1)[i % 5]].pop()
        op = ("+", "-", "×")[i % 3]
        if op == "-" or rng.randrange(2):
            a, b = b, a
        family, phrase = {
            "+": ("addition", f"Add {a} and {b}"),
            "-": ("subtraction", f"Subtract {b} from {a}"),
            "×": ("multiplication", f"Multiply {a} by {b}"),
        }[op]
        goal = rng.choice(
            (
                f"Calculate {a} {op} {b} and press equals.",
                f"{phrase} on the calculator. Finish with =.",
                f"Enter {a} {op} {b} on the keypad and show the result.",
            )
        )
        result.append(Task(82000 + i, family, goal, a, op, b))
    return {
        "train": tuple(result[:96]),
        "dev": tuple(result[96:104]),
        "test": tuple(result[104:]),
    }


_TASKS = _tasks()


def tasks(split):
    return list(_TASKS[split])


def reference_labels(task):
    if task not in _TASKS["train"]:
        raise ValueError("References are limited to training")
    return tuple(task.expression + "=")


# The SDK test runner receives only read requests. No input dispatch happens here.
_PROBE = r"""import android.graphics.Rect
import android.view.accessibility.AccessibilityNodeInfo
import com.android.uiautomator.core.Configurator
import com.android.uiautomator.core.UiObject
import com.android.uiautomator.core.UiSelector
import com.android.uiautomator.testrunner.UiAutomatorTestCase
import java.io.BufferedReader
import java.io.InputStreamReader
import org.json.JSONArray

private const val PKG = "org.fossify.math"

class CalculatorProbe : UiAutomatorTestCase() {
    class Keypad : UiObject(UiSelector().packageName(PKG).resourceId("$PKG:id/calculator_holder")) {
        fun current() = findAccessibilityNodeInfo(0)
    }
    private fun visit(n: AccessibilityNodeInfo, rows: JSONArray) {
        if (!n.refresh() || !n.isVisibleToUser || n.packageName?.toString() != PKG || n.isPassword) return
        val id = n.viewIdResourceName
        if (id != null && (id == "$PKG:id/formula" || id == "$PKG:id/result" || id.startsWith("$PKG:id/btn_"))) {
            val b = Rect()
            n.getBoundsInScreen(b)
            val box = JSONArray().put(b.left).put(b.top).put(b.right).put(b.bottom)
            rows.put(JSONArray().put(id).put(n.text?.toString() ?: "").put(n.isClickable && n.isEnabled).put(box))
        }
        for (i in 0 until n.childCount) {
            n.getChild(i)?.let { visit(it, rows) }
        }
    }
    fun testRead() {
        Configurator.getInstance().setWaitForIdleTimeout(5)
        uiDevice.setCompressedLayoutHeirarchy(false)
        val input = BufferedReader(InputStreamReader(System.`in`))
        val keypad = Keypad()
        var root: AccessibilityNodeInfo? = null
        while (input.readLine() == "read") {
            val rows = JSONArray()
            if (root == null || !root.refresh()) root = keypad.current()
            root?.let { visit(it, rows) }
            System.out.println("@CALC@" + rows.toString())
            System.out.flush()
        }
    }
}"""


def _compile():
    sdk = Path(os.environ.get("ANDROID_HOME", Path.home() / "Library/Android/sdk"))
    platform = sdk / "platforms/android-35"
    lib = Path(shutil.which("gradle") or "gradle").resolve().parents[1] / "lib"
    stdlib = next(lib.glob("kotlin-stdlib-[0-9]*.jar"))
    jar = ROOT / ("probe-" + hashlib.sha256(_PROBE.encode()).hexdigest()[:12] + ".jar")
    if jar.exists():
        return jar
    ROOT.mkdir(exist_ok=True, parents=True)
    cp = os.pathsep.join(
        map(
            str,
            (
                platform / "android.jar",
                platform / "uiautomator.jar",
                platform / "optional/android.test.base.jar",
                stdlib,
            ),
        )
    )
    with tempfile.TemporaryDirectory(dir=ROOT) as path:
        folder = Path(path)
        src = folder / "CalculatorProbe.kt"
        src.write_text(_PROBE)
        subprocess.run(
            [
                "java",
                "-cp",
                str(lib / "*"),
                "org.jetbrains.kotlin.cli.jvm.K2JVMCompiler",
                "-nowarn",
                "-no-reflect",
                "-no-stdlib",
                "-classpath",
                cp,
                src,
                "-d",
                folder / "probe.jar",
            ],
            check=True,
            timeout=45,
        )
        subprocess.run(
            [
                sdk / "build-tools/36.0.0/d8",
                "--lib",
                platform / "android.jar",
                "--min-api",
                "35",
                "--output",
                folder / "test.jar",
                folder / "probe.jar",
                stdlib,
            ],
            check=True,
            timeout=45,
        )
        (folder / "test.jar").replace(jar)
    return jar


def _guard(serial):
    if serial != device.SERIAL:
        raise ValueError("Requires the dedicated DescentEval35 emulator")
    device.check_device()
    if device.shell(
        "settings", "get", "secure", "enabled_accessibility_services"
    ) not in ("", "null"):
        raise RuntimeError("Unexpected accessibility service")


def _focus():
    raw = device.shell("dumpsys window displays | grep mCurrentFocus=")
    if raw.count("mCurrentFocus=") != 1 or not raw.endswith(
        f" u0 {PACKAGE}/{PACKAGE}.activities.MainActivity}}"
    ):
        raise RuntimeError("Calculator lost focus")
    return raw


@dataclass
class _Session:
    process: subprocess.Popen
    current: Screen | None = None


@contextmanager
def reader(serial):
    """Own the only SDK observer for one exclusive session."""
    global _SESSION
    if _SESSION is not None:
        raise RuntimeError("Calculator observer already running")
    _guard(serial)
    if device.shell("settings", "get", "secure", "accessibility_enabled") not in (
        "0",
        "",
        "null",
    ):
        raise RuntimeError("Another automation client may be running")
    path = device.shell("pm", "path", PACKAGE).removeprefix("package:")
    if (
        not re.fullmatch(r"/data/app/[-A-Za-z0-9_~+=./]+/base\.apk", path)
        or device.shell("sha256sum", path).split()[0] != DIGEST
    ):
        raise RuntimeError("Install the pinned Fossify Calculator APK")
    jar = _compile()
    _guard(serial)
    device.shell(
        "am", "start", "-W", "-n", f"{PACKAGE}/.activities.SplashActivity.Green"
    )
    time.sleep(0.35)
    _focus()
    remote = f"/data/local/tmp/descent-calc-{os.getpid()}-{time.monotonic_ns()}.jar"
    device.adb("push", jar, remote)
    try:
        with subprocess.Popen(
            [
                "adb",
                "-s",
                serial,
                "shell",
                "-T",
                "uiautomator",
                "runtest",
                remote,
                "-s",
                "-c",
                "CalculatorProbe",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        ) as proc:
            _SESSION = _Session(proc)
            try:
                _observe(timeout=15)
                yield
            finally:
                _SESSION = None
                try:
                    proc.communicate(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.communicate()
    finally:
        device.shell("rm", "-f", remote)


@dataclass(frozen=True)
class Snapshot:
    window: str
    formula: str
    result: str
    controls: tuple[device.Control, ...]


@dataclass(frozen=True)
class Screen:
    task: Task
    snapshot: Snapshot
    trace: tuple

    @property
    def rows(self):
        return [c.row(i) for i, c in enumerate(self.snapshot.controls, 1)]


def _decode(data, window):
    expected = {
        "formula": None,
        "result": None,
        **{"btn_" + k: v for k, v in {**KEYS, **OTHER}.items()},
    }
    display = {}
    readouts = {}
    keys = []
    controls = []
    for name, text, enabled, box in data:
        field = name.removeprefix(PACKAGE + ":id/")
        if field == name or field not in expected or not isinstance(text, str):
            raise RuntimeError("Unexpected calculator controls")
        left, top, right, bottom = box
        if not (0 <= left < right <= 1080 and 0 <= top < bottom <= 2400):
            raise RuntimeError("Invalid calculator bounds")
        label = expected.pop(field)
        if label is None:
            if enabled:
                raise RuntimeError("Unexpected display")
            readouts[field] = (top, bottom)
            display[field] = text
            if text:
                controls.append(device.Control(text, "TextView", field, tuple(box)))
        else:
            if not enabled or label != text:
                raise RuntimeError("Keypad changed")
            if any(
                left < r and right > lft and top < b and bottom > t
                for lft, t, r, b in keys
            ):
                raise RuntimeError("Overlapping keys")
            keys.append(tuple(box))
            state = "tap" if field[4:] in KEYS else ""
            controls.append(device.Control(label, "TextView", state, tuple(box)))
    if expected or not display["result"]:
        raise RuntimeError("Incomplete calculator view")
    # Insets change with Android navigation mode. Check the actual row boundaries.
    if readouts["formula"][1] > readouts["result"][0] or readouts["result"][1] > min(
        box[1] for box in keys
    ):
        raise RuntimeError("Overlapping calculator controls")
    return Snapshot(window, display["formula"], display["result"], tuple(controls))


def _observe(timeout=6):
    if _SESSION is None:
        raise RuntimeError("Enter calculator.reader first")
    focus = _focus()
    proc = _SESSION.process
    proc.stdin.write(b"read\n")
    deadline = time.monotonic() + timeout
    while (left := deadline - time.monotonic()) > 0 and select.select(
        [proc.stdout], [], [], left
    )[0]:
        line = proc.stdout.readline()
        if not line:
            break
        if b"@CALC@" in line:
            if _focus() != focus:
                raise RuntimeError("Calculator window changed")
            return _decode(json.loads(line.split(b"@CALC@", 1)[1]), focus)
    raise RuntimeError("Calculator observer failed")


def _fresh(serial, task, screen):
    _guard(serial)
    if (
        _SESSION is None
        or _SESSION.current is not screen
        or screen.task != task
        or screen.snapshot != _observe()
    ):
        raise RuntimeError("Stale calculator observation")


def _remember(task, snapshot, trace):
    _SESSION.current = Screen(task, snapshot, trace)
    return _SESSION.current


def reset(serial, task):
    _guard(serial)
    if not any(task in pool for pool in _TASKS.values()):
        raise ValueError("Unknown calculator task")
    _SESSION.current = None
    view = _observe()
    window = view.window
    for _ in range(3):
        if not view.formula and view.result == "0":
            break
        (clear,) = [c for c in view.controls if c.label == "C" and c.state == "tap"]
        if view != _observe():
            raise RuntimeError("Clear target changed")
        # A busy emulator can interpret a short hold as one backspace.
        device.shell("input", "swipe", *clear.point, *clear.point, 1100)
        time.sleep(0.12)
        view = _observe()
        if view.window != window:
            raise RuntimeError("Window changed while resetting")
    if view.formula or view.result != "0":
        raise RuntimeError("Reset did not clear the readouts")
    return _remember(task, view, ())


def tap(serial, task, screen, uid):
    if type(uid) is not int or not 1 <= uid <= len(screen.snapshot.controls):
        raise ValueError("Invalid calculator ID")
    button = screen.snapshot.controls[uid - 1]
    if button.state != "tap" or button.label not in KEYS.values():
        raise ValueError("Not a supported keypad button")
    _fresh(serial, task, screen)
    _SESSION.current = None
    device.shell("input", "tap", *button.point)
    time.sleep(0.065)
    after = _observe()
    # An unchanged display can be a valid no-op. Never repeat the tap.
    for _ in range(3):
        if after != screen.snapshot:
            break
        time.sleep(0.12)
        after = _observe()
    if after.window != screen.snapshot.window:
        raise RuntimeError("Window changed after tap")
    return _remember(
        task, after, screen.trace + ((button.label, after.formula, after.result),)
    )


def _verified(task, screen):
    entered = ""
    for i, (key, formula, result) in enumerate(screen.trace):
        if key == "=":
            return (
                i == len(screen.trace) - 1
                and entered == task.expression == formula == screen.snapshot.formula
                and result == task.result == screen.snapshot.result
            )
        entered = entered[:-1] if key == "C" else entered + key
        if formula or result != (entered or "0"):
            return False
    return False


def success(serial, task, screen):
    """Score live expression evidence. The caller separately requires a voluntary stop."""
    _fresh(serial, task, screen)
    return _verified(task, screen)


def capture_image(serial, task, screen):
    from PIL import Image

    _fresh(serial, task, screen)
    raw = device.adb("exec-out", "screencap", "-p")
    _fresh(serial, task, screen)
    with Image.open(io.BytesIO(raw)) as image:
        if image.format != "PNG" or image.size != device.SIZE:
            raise RuntimeError("Unexpected calculator screenshot")
        image = image.convert("RGB")
        image.thumbnail((512, 1024), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        image.save(out, "JPEG", quality=86)
        return out.getvalue()
