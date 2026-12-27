"""Optimize terminal reward on Modal using a disposable Android emulator."""

from __future__ import annotations

import json
import time
from contextlib import nullcontext
from pathlib import Path

import modal

from interactive import app, connect, parser
from policy import describe


def rollout(
    env,
    serial,
    task,
    session,
    temperature,
    version,
    limit,
    vision=False,
    *,
    mixed=False,
    recovery=False,
    calculator=False,
):
    screen = env.reset(serial, task)
    history, actions, trace = [], [], []
    started = time.monotonic()
    stopped = False
    if recovery:
        import random

        wrong = [
            r for r in screen.rows if "tap" in r[3].split() and r[1] != task.path[0]
        ]
        uid, label, *_ = random.Random(task.seed).choice(wrong)
        screen = env.tap(serial, task, screen, uid)
        history.append(label)
    for _ in range(limit):
        if mixed:
            view = env.observation(serial, task, screen, history.copy(), vision=vision)
            obs = {k: view[k] for k in ("app", "goal", "rows", "history", "actions")}
            if vision:
                obs["pixels"] = view["pixels"]
        else:
            obs = {
                "goal": task.goal,
                "app": env.NAME if calculator else env.CATALOG[task.family]["name"],
                "rows": screen.rows,
                "history": history.copy(),
            }
            if vision:
                if calculator:
                    capture_image = env.capture_image
                else:
                    from lab_data import capture_image

                obs["pixels"] = capture_image(serial, task, screen)
        allowed = describe(obs)[1]
        choice, p, stop = session.choose.remote(obs, temperature, version)
        if choice not in allowed or (choice is not None and type(choice) is not int):
            raise RuntimeError("Stale choice")
        actions.append((obs, choice))
        trace.append(
            {
                "id": choice,
                "p": p,
                "p_stop": stop,
                "image_bytes": len(obs.get("pixels") or b""),
            }
        )
        if choice is None:
            stopped = True
            break
        if mixed:
            screen, label = env.execute(serial, task, screen, choice)
        else:
            label = next(r[1] for r in screen.rows if r[0] == choice)
            screen = env.tap(serial, task, screen, choice)
        history.append(label)
    if calculator:
        reached = env.success(serial, task, screen)
    elif mixed:
        reached = env.reached(serial, task)
    else:
        reached = env.success(serial, task)
    verified = reached and stopped
    episode = {"reward": int(verified), "actions": actions}
    summary = {
        "seed": task.seed,
        "family": task.family,
        "policy": version,
        "actions": history,
        "forced_prefix": int(recovery),
        "trace": trace,
        "verified": verified,
        "stopped": stopped,
        "reached": reached,
        "seconds": time.monotonic() - started,
    }
    return episode, summary


def main(args):
    import device_eval

    device_eval.check_device()
    if args.limit is None:
        args.limit = {"search": 16, "menus": 6, "recovery": 7, "calculator": 11}[
            args.environment
        ]
    if args.eval_tasks is None:
        args.eval_tasks = {"search": 12, "calculator": 8}.get(args.environment, 9)
    if args.limit <= 0 or min(args.groups, args.offset, args.eval_tasks) < 0:
        raise ValueError("Invalid rollout count or length")
    if args.groups and (args.samples < 2 or args.temperature <= 0):
        raise ValueError(
            "Need at least two independent samples per group and positive temperature"
        )
    if args.final and args.groups:
        raise ValueError("Use --groups 0 for final evaluation")
    if args.review and args.groups:
        raise ValueError("Use --groups 0 for decision review")
    if args.environment in ("search", "calculator"):
        if args.environment == "calculator":
            import calculator as env
        else:
            import search_lab as env

        held = env.tasks("test") if args.final else env.tasks("dev")[: args.eval_tasks]
        train = env.tasks("train")[args.offset : args.offset + args.groups]
    else:
        import training_app as env
        from lab_data import dev_tasks, test_tasks, train_tasks

        held = test_tasks() if args.final else dev_tasks()[: args.eval_tasks]
        train = train_tasks()[args.offset : args.offset + args.groups]
    if len(train) != args.groups:
        raise ValueError("Requested groups exceed the available training routes")
    root = Path("runs", args.name)
    root.mkdir(parents=True, exist_ok=False)
    (root / "config.json").write_text(json.dumps(vars(args), indent=2))
    version = 0
    reader = (
        env.reader(device_eval.SERIAL)
        if args.environment == "calculator"
        else nullcontext()
    )
    with (
        reader,
        modal.enable_output(),
        app.run(),
        (root / "episodes.jsonl").open("x") as out,
    ):
        (root / "app.txt").write_text(app.app_id)
        session = connect(args)

        def sample(task, phase, temperature):
            episode, summary = rollout(
                env,
                device_eval.SERIAL,
                task,
                session,
                temperature,
                version,
                args.limit,
                args.vision,
                mixed=args.environment == "search",
                recovery=args.environment == "recovery",
                calculator=args.environment == "calculator",
            )
            print(json.dumps({"phase": phase, **summary}), file=out, flush=True)
            return episode

        def evaluate(phase):
            hits = sum(sample(t, phase, 0)["reward"] for t in held)
            print(phase, hits, "/", len(held), flush=True)

        if held:
            evaluate("before")
        for group, task in enumerate(train):
            batch = [
                sample(task, "train", args.temperature) for _ in range(args.samples)
            ]
            rewards = [ep["reward"] for ep in batch]
            version, loss = session.update.remote(batch, args.temperature, version)
            print(
                f"group {group + 1}/{args.groups} rewards={rewards} updates={version} loss={loss:.3f}",
                flush=True,
            )
            if version and (group + 1) % 10 == 0:
                (root / f"group-{group + 1}.zip").write_bytes(session.save.remote())
        if version:
            (root / "online.zip").write_bytes(session.save.remote())
        if args.eval_tasks and args.groups:
            evaluate("after")


if __name__ == "__main__":
    p = parser()
    p.set_defaults(vision=False)
    p.add_argument(
        "--environment",
        choices=("menus", "recovery", "search", "calculator"),
        default="menus",
    )
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--final", action="store_true")
    p.add_argument("--groups", type=int, default=12)
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--temperature", type=float, default=1.5)
    p.add_argument("--eval-tasks", type=int)
    p.add_argument("--limit", type=int)
    main(p.parse_args())
