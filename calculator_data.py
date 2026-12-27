"""Collect supervised keypad decisions from verified training expressions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _key(screen, label):
    matches = [r[0] for r in screen.rows if r[1] == label and "tap" in r[3].split()]
    if len(matches) != 1:
        raise RuntimeError("Expected one available keypad control")
    return matches[0]


def demonstrate(env, serial, task, *, correction=False):
    labels = list(env.reference_labels(task))
    if correction:
        # Teach erasing an extra digit, never the mistake itself.
        boundary = next(i for i, s in enumerate(labels) if not s.isdigit())
        labels.insert(boundary if (task.seed // 4) % 2 else len(labels) - 1, "C")
    screen = env.reset(serial, task)
    history = []
    episode = []
    for step, label in enumerate([*labels, None]):
        if label == "C":
            stray = str(1 + task.seed % 9)
            screen = env.tap(serial, task, screen, _key(screen, stray))
            history.append(stray)
        if label is None:
            if not env.success(serial, task, screen):
                raise RuntimeError("Expression or result did not match the request")
            uid = None
        else:
            uid = _key(screen, label)
        record = {
            "id": f"calculator-{task.seed}-{'edit' if correction else 'entry'}-{step}",
            "app": env.NAME,
            "goal": task.goal,
            "rows": screen.rows,
            "history": history.copy(),
            "target": uid,
        }
        episode.append((record, env.capture_image(serial, task, screen)))
        if uid is not None:
            screen = env.tap(serial, task, screen, uid)
            history.append(label)
    return episode


def collect(count, corrections=False):
    import calculator
    import device_eval

    device_eval.check_device()
    tasks = calculator.tasks("train")
    if not 0 < count <= len(tasks):
        raise ValueError("Requested count outside training split")
    root = Path("local_device", "calc", "demonstrations")
    root.mkdir(parents=True, exist_ok=True)
    data = Path("local_device", "calc_train.jsonl")
    staging = data.with_suffix(".partial")
    rows = 0
    with calculator.reader(device_eval.SERIAL), staging.open("w") as output:
        for idx, task in enumerate(tasks[:count], start=1):
            episode = demonstrate(
                calculator,
                device_eval.SERIAL,
                task,
                correction=corrections and idx % 4 == 0,
            )
            for record, jpeg in episode:
                image = root / (record["id"] + ".jpg")
                image.write_bytes(jpeg)
                record["image"] = str(image)
                print(json.dumps(record), file=output)
            rows += len(episode)
            print(f"{idx}/{count} verified expressions, {rows} decisions", flush=True)
    staging.replace(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("count", type=int)
    parser.add_argument("--corrections", action="store_true")
    args = parser.parse_args()
    collect(args.count, args.corrections)
