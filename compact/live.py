"""Check greedy navigation against Descent Lab's independent Android receipts."""

import argparse
import json
import random
import subprocess
import time

import torch

import calculator
import device_eval
import lab_data
import search_lab
import training_app as lab
from compact.evaluate import load_policy
from compact.train import ROOT

SERIAL = lab_data.SERIAL
LIMITS = {"menus": 6, "recovery": 7, "search": 16, "calculator": 11}


def menu_observation(task, view, history):
    return {
        "goal": task.goal,
        "app": lab.CATALOG[task.family]["name"],
        "rows": view.rows,
        "history": list(history),
    }


def menu_reference(task, view):
    if view.path == task.path:
        if not view.terminal:
            raise ValueError("Invalid destination")
        return None
    next_label = (
        task.path[len(view.path)]
        if task.path[: len(view.path)] == view.path
        else "Back"
    )
    return lab_data._options(view)[next_label]


def search_reference(task, view):
    # The training oracle can see the requested result and receipt. The student cannot.
    if search_lab._reached(task, view):
        return None
    ordered = not task.order or view.order == task.order
    first = not task.first or search_lab._visited_first(task, view)
    incorrect = view.query != task.query and (view.page != "search" or view.query)
    if (
        incorrect
        or view.page in {"tips", "detail"}
        or (
            view.page == "item" and (view.item != task.item or not ordered or not first)
        )
    ):
        return search_lab.actions(task, view).index(search_lab.nav.BACK)
    return search_lab._expert(task, view)


def wrong_turn(task, view):
    wrong = [
        (r[0], r[1])
        for r in view.rows
        if "tap" in r[3].split() and r[1] != task.path[0]
    ]
    return random.Random(task.seed).choice(wrong)


def trial(policy, task, suite, labels=None, *, draw=None):
    search = suite == "search"
    calc = suite == "calculator"
    env = calculator if calc else search_lab if search else lab
    if hasattr(policy, "cache"):
        policy.cache.clear()
    try:
        view = env.reset(SERIAL, task)
    except subprocess.TimeoutExpired:
        # Retry only the reset, before a proposal or a tap.
        print("Retrying Android reset", suite, task.seed, flush=True)
        view = env.reset(SERIAL, task)
    history, trace = [], []
    if suite == "recovery":
        wrong, label = wrong_turn(task, view)
        view = lab.tap(SERIAL, task, view, wrong)
        history.append(label)
    stopped = False
    started = time.monotonic()
    for step in range(LIMITS[suite]):
        if search:
            obs = search_lab.observation(SERIAL, task, view, history)
        elif calc:
            obs = {
                "app": calculator.NAME,
                "goal": task.goal,
                "rows": view.rows,
                "history": list(history),
            }
        else:
            obs = menu_observation(task, view, history)
        begin = time.monotonic()
        reply = (
            policy.predict(obs, sample=True)
            if draw is not None
            else policy.predict(obs)
        )
        choice = reply["prediction"]
        trace.append({**reply, "ms": round(1000 * (time.monotonic() - begin), 2)})
        if labels is not None:
            target = (
                search_reference(task, view) if search else menu_reference(task, view)
            )
            trace[-1]["matched"] = target == choice
            suffix = f"-{draw}" if draw is not None else ""
            labels.append(
                {
                    **obs,
                    "id": f"rollout-{suite}-{task.seed}-{step}{suffix}",
                    "target": target,
                }
            )
        if choice is None:
            stopped = True
            break
        if search:
            view, label = search_lab.execute(SERIAL, task, view, choice)
        else:
            label = next(r[1] for r in view.rows if r[0] == choice)
            view = env.tap(SERIAL, task, view, choice)
        history.append(label)
    if calc:
        reached = calculator.success(SERIAL, task, view)
    elif search:
        reached = search_lab.reached(SERIAL, task)
    else:
        reached = lab.success(SERIAL, task)
    return {
        "seed": task.seed,
        "draw": draw,
        "suite": suite,
        "family": task.family,
        "actions": history,
        "trace": trace,
        "verified": reached and stopped,
        "reached": reached,
        "stopped": stopped,
        "seconds": round(time.monotonic() - started, 3),
    }


def run(args):
    device_eval.check_device()
    if args.android and (not args.int8 or args.split == "train"):
        raise ValueError("Android inference requires an INT8 evaluation run")
    torch.set_num_threads(2)
    source = ROOT / args.model
    if args.draws is not None and (args.split != "train" or args.draws < 2):
        raise ValueError(
            "Repeated draws require training tasks and a group of at least two"
        )
    torch.manual_seed(args.seed)
    if "pip" in args.suites and args.split != "test":
        raise ValueError("Pip smoke cases require frozen weights")
    if args.split == "train" and not set(args.suites) <= {
        "menus",
        "recovery",
        "search",
    }:
        raise ValueError("Teacher labels are only available in the training lab")
    if args.int8 and args.draws is not None:
        raise ValueError("Sampling for reward updates requires full precision weights")
    policy = load_policy(source, args.split == "test", args.int8)
    output = ROOT / args.model / args.output
    output.mkdir(mode=0o700)
    (output / "settings.json").write_text(
        json.dumps({**vars(args), "sha256": policy.sha}, indent=2)
    )
    if args.android:
        from compact.android import on_device

        with on_device(policy, SERIAL, output) as android:
            evaluate(args, android, output)
    else:
        evaluate(args, policy, output)


def evaluate(args, policy, output):
    for suite in args.suites:
        folder = device_eval.ROOT / "compact" / args.model / args.output
        if suite == "device":
            results = device_eval.evaluate(
                policy, args.split, folder / "device", score_stop=True
            )
            print(
                "Verified or correct stop",
                sum(r["passed"] for r in results),
                "/",
                len(results),
            )
        elif suite == "pip":
            import pip_smoke

            for case in pip_smoke.GOALS:
                if hasattr(policy, "cache"):
                    policy.cache.clear()
                print(
                    pip_smoke.main(
                        policy, folder / "pip" / case, vision=False, case=case
                    ),
                    flush=True,
                )
        elif suite == "calculator":
            with calculator.reader(SERIAL):
                collect(args, policy, output, suite, calculator.tasks(args.split))
        elif suite == "search":
            collect(args, policy, output, suite, search_lab.tasks(args.split))
        else:
            tasks = {
                "dev": lab_data.dev_tasks,
                "test": lab_data.test_tasks,
                "train": lab_data.train_tasks,
            }[args.split]()
            collect(args, policy, output, suite, tasks)


def collect(args, policy, output, suite, tasks):
    results = []
    draws = range(args.draws) if args.draws else [None]
    for task, draw in ((t, d) for t in tasks[: args.limit] for d in draws):
        labels = [] if args.split == "train" else None
        r = trial(policy, task, suite, labels, draw=draw)
        if labels is not None:
            with (output / "corrections.jsonl").open("a") as f:
                for row in labels:
                    print(json.dumps(row), file=f)
        with (output / "episodes.jsonl").open("a") as f:
            print(json.dumps(r), file=f)
        print(suite, r["seed"], r["verified"], r["stopped"], r["actions"], flush=True)
        results.append(r)
    print(suite, "verified", sum(r["verified"] for r in results), "/", len(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("output")
    parser.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    parser.add_argument(
        "--suites",
        choices=[*LIMITS, "pip", "device"],
        nargs="+",
        default=["menus", "recovery", "search"],
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--draws", type=int)
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--android", action="store_true")
    parser.add_argument("--seed", type=int, default=502)
    run(parser.parse_args())
