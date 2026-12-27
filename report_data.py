"""Matched navigation, reading and explicit changes in a disposable Android app."""

import json
import random
import re

import device_eval as device
import dialog_data
from navigation_data import jpeg
from panels import REPORTS
from training_app import PACKAGE

COMPONENT = f"{PACKAGE}/{PACKAGE}.ReportActivity"
DEST = device.ROOT / "reports_train.jsonl"


def pages():
    rng = random.Random("android-reports-v1")
    for app, topic, first, second in REPORTS["train"]:
        for mode in ("log", "summary"):
            for variant in (0, 1):
                title = topic.capitalize() + " " + mode
                up = rng.choice(("Navigate up", "Back"))
                overview = app + (" records" if variant else " reports")
                names = [title, "Display options", "Saved charts"]
                rng.shuffle(names)
                menu = {
                    "up": up,
                    "title": overview,
                    "first": names[0],
                    "second": names[1],
                    "third": names[2],
                }
                period = rng.choice(("this week", "last month", "this year", "today"))
                read = (
                    f"Show me where to review my recent {topic}."
                    if variant
                    else f"Let me look at my {topic} {mode}."
                )
                if mode == "log":
                    goals = (
                        read,
                        f"Are my {topic} being recorded?",
                        f"Turn on automatic logging for {topic}.",
                        f"Disable automatic logging of {topic}.",
                    )
                else:
                    goals = (
                        read,
                        f"Open the grouping menu for {topic}.",
                        f"Which {first} had the most {topic} {period}?",
                        f"Show {topic} by {second} for {period}.",
                    )
                extra = f"Ask which {topic} report I want before opening anything."
                yield app, menu, [], [(g, title) for g in goals] + [(extra, None)]

                for other in (False, True):
                    fields = {"up": up, "title": title}
                    if mode == "log":
                        label = (
                            "Use " + topic + " log" if variant else "Automatic logging"
                        )
                        fields.update(
                            toggle=label,
                            enabled=other,
                            summary=title + (" turned on" if other else " turned off"),
                            body="Showing recent entries"
                            if other
                            else "Turn on logging to see future entries",
                        )
                        targets = (
                            None,
                            None,
                            None if other else label,
                            label if other else None,
                        )
                    else:
                        prefix = "View by " if variant else "Grouped by "
                        label = prefix + (second if other else first)
                        fields.update(
                            selection=label,
                            alternative=prefix + (first if other else second),
                            summary=f"{period.capitalize()} ranked by count",
                            body="Top result 23    Next result 15",
                        )
                        targets = (
                            None,
                            label,
                            label if other else None,
                            None if other else label,
                        )
                    cases = list(zip(goals, targets, strict=True))
                    cases.append((f"Return to {overview} from here.", up))
                    yield app, fields, [overview, title], cases


def focus():
    value = device.shell("dumpsys window | grep mCurrentFocus=")
    if value.count("mCurrentFocus=") != 1 or COMPONENT + "}" not in value:
        raise RuntimeError("Report lost focus")
    return value


def capture(fields):
    args = []
    for key, value in fields.items():
        if key == "enabled" and type(value) is bool:
            args.extend(["--ez", key, str(value).lower()])
        elif re.fullmatch("[a-z]+", key) and re.fullmatch(
            "[A-Za-z0-9][A-Za-z0-9 ]{0,77}", value
        ):
            args.extend(["--es", key, value.replace(" ", "_")])
        else:
            raise ValueError("Invalid report field")
    status = device.shell("am", "start", "-W", "-S", "-n", COMPONENT, *args)
    if "Status: ok" not in status:
        raise RuntimeError("Report did not open")
    before = focus()
    screen = device.observe(PACKAGE)
    image = jpeg(device.adb("exec-out", "screencap", "-p"), *device.SIZE)
    if focus() != before or any(
        node.get("package") != PACKAGE for node in screen.nodes
    ):
        raise RuntimeError("Unstable report")
    return screen.visible_rows(0), image


def examples(index, page, rows):
    app, fields, history, cases = page
    labels = {r[1]: r[0] for r in rows if "tap" in r[3].split()}
    expected = {
        fields[k]
        for k in ("first", "second", "third", "toggle", "selection", "up")
        if k in fields
    }
    visible = {
        " ".join(fields[k].split()) for k in ("title", "summary", "body") if k in fields
    }
    if set(labels) != expected or not visible.issubset({r[1] for r in rows}):
        raise ValueError("Unexpected report labels")
    if len(labels) != sum("tap" in r[3].split() for r in rows):
        raise ValueError("Ambiguous report")
    for j, (goal, label) in enumerate(cases):
        yield {
            "id": f"native-report-{index}-{j}",
            "goal": goal,
            "app": app,
            "rows": rows,
            "target": labels[label] if label is not None else None,
            "history": history,
            "image": f"local_device/reports/report-{index}.jpg",
        }


def collect():
    dialog_data.check()
    if DEST.exists():
        raise FileExistsError(DEST)
    (device.ROOT / "reports").mkdir(exist_ok=True)
    records = []
    for i, page in enumerate(pages()):
        rows, image = capture(page[1])
        block = list(examples(i, page, rows))
        (device.ROOT / "reports" / f"report-{i}.jpg").write_bytes(image)
        records.extend(block)
        if i % 12 == 11:
            print("reports", i + 1, len(records), flush=True)
    with DEST.open("x") as out:
        for row in records:
            print(json.dumps(row), file=out)


if __name__ == "__main__":
    collect()
