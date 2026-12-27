"""Capture real Android menu transitions and independent stop receipts."""

from __future__ import annotations

import hashlib
import io
import json
import random
import subprocess
import time
from pathlib import Path

import training_app as lab

ROOT = Path("local_device")
SERIAL = "emulator-5674"


def _key(t):
    return t.family, t.path


def dev_tasks():
    return [lab.task(i) for i in range(100000, 100009)]


def test_tasks():
    blocked = {_key(t) for t in dev_tasks()}
    blocked.update(_key(lab.task(i)) for i in range(100, 112))
    rng = random.Random(5938)
    held = []
    for family in lab.CATALOG:
        candidates = []
        for seed in rng.sample(range(200000, 210000), 256):
            t = lab.task(seed)
            if t.family == family and _key(t) not in blocked:
                candidates.append(t)
                blocked.add(_key(t))
                if len(candidates) == 6:
                    break
        if len(candidates) != 6:
            raise RuntimeError("Could not build the test split")
        held.extend(candidates)
    rng.shuffle(held)
    return held


def train_tasks():
    used = {_key(t) for t in dev_tasks() + test_tasks()}
    training = []
    for seed in range(100, 100 + 3 * 108):
        t = lab.task(seed)
        if _key(t) not in used:
            training.append(t)
            used.add(_key(t))
    random.Random(847).shuffle(training)
    return training


def _check_focus(serial, t, view):
    if serial != SERIAL:
        raise ValueError("Use the dedicated training emulator")
    current = lab._adb(serial, "shell", "dumpsys window | grep mCurrentFocus=")
    if current.count("mCurrentFocus=") != 1 or f"{lab.PACKAGE}/" not in current:
        raise RuntimeError("Training app is not in focus")
    if lab.snapshot(serial, t) != view:
        raise RuntimeError("Training screen changed during capture")


def capture_image(serial, t, view):
    """Capture a stable foreground fixture and return a compact JPEG."""
    from PIL import Image

    # Android can keep fading in a launched activity after the first layout.
    time.sleep(0.40 if view.rows[0][0] == 1 else 0.055)
    _check_focus(serial, t, view)
    frame = subprocess.run(
        ["adb", "-s", serial, "exec-out", "screencap", "-p"],
        stdout=subprocess.PIPE,
        check=True,
        timeout=10,
    ).stdout
    _check_focus(serial, t, view)
    with Image.open(io.BytesIO(frame)) as png:
        if png.format != "PNG" or png.size != (1080, 2400):
            raise RuntimeError("Unexpected training display")
        image = png.convert("RGB")
        # The empty lower panel stays clear on the portrait fixture.
        if (
            max(
                abs(a - b) for a, b in zip(image.getpixel((540, 2010)), (244, 247, 250))
            )
            > 10
        ):
            raise RuntimeError("Training window is still obscured")
        image.thumbnail((512, 1024), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        image.save(out, format="JPEG", quality=86)
        return out.getvalue()


def _screen_key(view):
    return tuple(
        (name, role, action, tuple(box)) for _, name, role, action, box in view.rows
    )


def _options(view):
    options = {
        name: uid for uid, name, _, action, _ in view.rows if "tap" in action.split()
    }
    if len(options) != len(view.points):
        raise RuntimeError("Ambiguous control label")
    return options


def _mistake(t, training):
    # Only take a detour along an edge that also belongs to a training route.
    rng = random.Random(f"detour/{t.seed}")
    if rng.random() >= 0.55:
        return None
    depth = rng.randrange(len(t.path))
    choices = sorted(
        {
            other.path[depth]
            for other in training
            if other.family == t.family
            and other.path[:depth] == t.path[:depth]
            and other.path[depth] != t.path[depth]
        }
    )
    return (depth, rng.choice(choices)) if choices else None


def demonstrate(t, training, record):
    view = lab.reset(SERIAL, t)
    detour = _mistake(t, training) if training else None
    history = []

    def advance(before, name):
        uid = _options(before)[name]
        after = lab.tap(SERIAL, t, before, uid)
        expected = before.path[:-1] if name == "Back" else (*before.path, name)
        if after.path != expected:
            raise RuntimeError(f"Unexpected result after {name}")
        history.append(name)
        return after

    for depth, target in enumerate(t.path):
        if detour and depth == detour[0]:
            wrong = advance(view, detour[1])
            if lab.success(SERIAL, t):
                raise RuntimeError("A wrong route received success")
            record(t, wrong, history.copy(), _options(wrong)["Back"])
            view = advance(wrong, "Back")
        if view.path != t.path[:depth] or view.terminal:
            raise RuntimeError("Unexpected navigation state")
        record(t, view, history.copy(), _options(view)[target])
        view = advance(view, target)
    if not view.terminal or not lab.success(SERIAL, t):
        raise RuntimeError("Missing independent terminal receipt")
    record(t, view, history.copy(), None)


def capture():
    from device_eval import check_device

    check_device()
    held_views, held_images = set(), set()
    folder = ROOT / "lab_frames"
    folder.mkdir(parents=True, exist_ok=True)
    for split, tasks in (
        ("dev", dev_tasks()),
        ("test", test_tasks()),
        ("train", train_tasks()),
    ):
        _capture_split(split, tasks, folder, held_views, held_images)


def _capture_split(split, tasks, folder, held_views, held_images):
    output = ROOT / f"lab_{split}.jsonl"
    frames = {}
    rows = []
    started = time.monotonic()

    def record(t, view, history, target):
        key = _screen_key(view)
        if split == "train" and key in held_views:
            return
        if key not in frames:
            image = capture_image(SERIAL, t, view)
            digest = hashlib.sha256(image).hexdigest()
            if split == "train" and digest in held_images:
                held_views.add(key)
                return
            path = folder / f"{digest}.jpg"
            if not path.exists():
                path.write_bytes(image)
            frames[key] = str(path)
            if split != "train":
                held_images.add(digest)
                held_views.add(key)
        rows.append(
            {
                "id": f"lab-{split}-{t.seed}-{len(history)}",
                "app": lab.CATALOG[t.family]["name"],
                "goal": t.goal,
                "instruction": t.goal,
                "history": history,
                "rows": view.rows,
                "target": target,
                "image": frames[key],
            }
        )

    for i, t in enumerate(tasks, 1):
        demonstrate(t, tasks if split == "train" else [], record)
        if i % 10 == 0 or i == len(tasks):
            print(
                split,
                f"{i}/{len(tasks)}",
                len(rows),
                "rows",
                len(frames),
                "frames",
                round(time.monotonic() - started, 1),
                "seconds",
                flush=True,
            )
    tmp = output.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    tmp.replace(output)


if __name__ == "__main__":
    capture()
