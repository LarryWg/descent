"""Run one bounded Android experiment and keep the results outside git."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import modal

import curriculum
from platform_modal import MODELS, app, read_adapter
from policy import candidates, decision_rows, describe


def fit(config, data, views, adapter):
    from learner import run

    return run(config, data, views, adapter)


def fresh_rows(rows, earlier, limit, *, mixed=False, used=()):
    """Prefer unseen episodes, broad app coverage and new Android actions."""
    old = {r["episode_id"] for r in earlier}
    pool = [r for r in rows if r["episode_id"] not in old]
    if not pool or limit <= 0:
        raise ValueError("Need new training episodes and a positive sample count")

    def balanced(subset):
        # Input was shuffled with the run seed. Keep that order within ties.
        counts = Counter()
        ordered = []
        for row in subset:
            app = row["app"]
            ordered.append((counts[app], row))
            counts[app] += 1
        return [row for _, row in sorted(ordered, key=lambda item: item[0])]

    if not mixed:
        return balanced(pool)[:limit]
    taps, other = [], []
    for row in pool:
        (taps if row["kind"] == "click" else other).append(row)
    seen = {(r["episode_id"], r["step"]) for r in used}
    taps = sorted(
        balanced(taps),
        key=lambda r: (r["episode_id"], r["step"]) in seen,
    )
    other = balanced(other)
    reserve = max(limit // 2, limit - len(taps))
    return (other[:reserve] + taps + other[reserve:])[:limit]


def previous_six(folder, split):
    if split != "train20":
        raise ValueError("Fresh sampling requires train20")
    with Path(folder, "train6.jsonl").open() as f:
        return [json.loads(line) for line in f]


def load_rows(
    folder,
    split,
    *,
    limit=0,
    seed=0,
    vision=True,
    max_taps=40,
    labeled_history=True,
    exclude_contacts=True,
    fresh=False,
):
    path = Path(folder, split + ".jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if folder == "local_data":
        from android_data import has_contact_text, with_click_labels

        if labeled_history:
            rows = with_click_labels(rows)
        if exclude_contacts:
            original = len(rows)
            rows = [row for row in rows if not has_contact_text(row)]
            print(path, "contact filter excluded", original - len(rows), flush=True)
    random.Random(seed).shuffle(rows)
    allowed = []
    for row in rows:
        if sum("tap" in r[3].split() for r in row["rows"]) > max_taps:
            continue
        if row["target"] not in candidates(row["rows"]):
            raise ValueError(row["id"])
        allowed.append(row)
    print(path, "eligible", len(allowed), "/", len(rows), flush=True)
    if fresh:
        selected = fresh_rows(allowed, previous_six(folder, split), limit)
        print("new taps", len(selected), "apps", len({r["app"] for r in selected}))
    else:
        selected = allowed[:limit] if limit else allowed
    if vision:
        for row in selected:
            path = Path(row["image"])
            if Path(folder).is_relative_to(Path("local_data")):
                path = Path(folder) / path
            if not path.resolve().is_relative_to(Path(folder).resolve()):
                raise ValueError("Images must stay inside their dataset")
            row["pixels"] = path.read_bytes()
    return selected


def navigation_history(records):
    """Name only earlier taps observed in this same demonstration."""
    from android_data import has_contact_text, with_click_labels

    taps = []
    for row in records:
        index = row["target"]
        if type(index) is not int or not 0 <= index < len(row["actions"]):
            raise ValueError("Expected a demonstrated Android operation")
        taps.append(dict(row, target=row["actions"][index].get("tap")))
    enriched = with_click_labels(taps)
    output = []
    for original, labeled in zip(records, enriched, strict=True):
        if has_contact_text(labeled):
            raise ValueError("Contact data in mixed navigation")
        output.append(dict(original, history=labeled["history"]))
    return output


def navigation(
    split,
    limit,
    seed,
    vision,
    root=Path("local_data/nav"),
    *,
    fresh=False,
    used=(),
    prior_labels=False,
):
    rows = [
        json.loads(line) for line in (root / f"{split}.jsonl").read_text().splitlines()
    ]
    if prior_labels:
        rows = navigation_history(rows)
    random.Random(seed).shuffle(rows)
    kept = []
    for row in rows:
        if len(row["actions"]) >= 52:
            continue
        if row["target"] not in describe(row)[1]:
            raise ValueError("Invalid target in navigation data")
        kept.append(row)
        if not fresh and len(kept) == limit:
            break
    if fresh:
        kept = fresh_rows(kept, previous_six(root, split), limit, mixed=True, used=used)
        print("new mixed actions", dict(Counter(r["kind"] for r in kept)))
    if vision:
        for row in kept:
            path = (root / row["image"]).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError("Unexpected navigation image path")
            row["pixels"] = path.read_bytes()
    print(root, split, len(kept), "/", len(rows))
    return kept


def make_sets(cfg):
    train, views = [], {}
    real = []
    fresh = cfg.get("fresh20", False)
    if fresh and not (cfg["real_train"] or cfg["nav_train"]):
        raise ValueError("Use fresh sampling with training data")
    if cfg.get("blind_eval") and not cfg["final"]:
        raise ValueError(
            "Reserve the extra official test episodes for final evaluation"
        )
    if cfg["final"] and any(
        v
        for k, v in cfg.items()
        if k.endswith("_train") or k in ("endpoints", "destinations", "destinations20")
    ):
        raise ValueError("Final test is evaluation only")
    seed = cfg["seed"]
    held = "test" if cfg["final"] else "val"
    vision = cfg["vision"]

    def add_examples(source, key, name, **options):
        if count := cfg.get(key + "_train"):
            train.extend(source.examples("train", seed=seed, samples=count, **options))
        if count := cfg.get(key + "_eval"):
            views[name] = list(source.examples(held, samples=count, **options))

    import consent
    import grouped_entry
    import sequences

    add_examples(curriculum, "synthetic", "menus")
    add_examples(consent, "consent", "consent")
    if cfg.get("panel_train") or cfg.get("panel_eval"):
        import panels

        add_examples(panels, "panel", "panels")
    if cfg.get("preview_train"):
        import preview_pairs

        train.extend(preview_pairs.examples(seed=seed, samples=cfg["preview_train"]))
    if cfg.get("arrival_train") or cfg.get("arrival_eval"):
        import arrival

        add_examples(arrival, "arrival", "arrival")
    add_examples(sequences, "sequence", "sequences", vision=vision)
    add_examples(grouped_entry, "grouped", "grouped", vision=vision)
    folders = [k for k in ("destinations", "destinations20") if cfg.get(k)]
    if cfg.get("continuations") and not folders:
        raise ValueError("Select destination pairs for the continuation examples")
    for folder in folders:
        for subset in ("train", "continue") if cfg.get("continuations") else ("train",):
            train.extend(
                load_rows(f"local_data/{folder}", subset, seed=seed, vision=vision)
            )
    if cfg["real_train"]:
        real = load_rows(
            "local_data",
            cfg["train_split"],
            limit=cfg["real_train"],
            seed=seed,
            vision=vision,
            max_taps=cfg["max_taps"],
            labeled_history=cfg["labeled_history"],
            exclude_contacts=cfg["exclude_contacts"],
            fresh=fresh,
        )
        rng = random.Random(seed)
        for row in real:
            row["step_prompt"] = rng.random() < cfg["step_fraction"]
        train.extend(real)
        if cfg["pairs"]:
            from transitions import paired_goals

            paired = paired_goals(real, cfg["pairs"], seed)
            if not paired:
                raise ValueError("No matched click transitions")
            print("paired stop and continue examples", len(paired))
            train.extend(paired)
        if cfg.get("clarifications"):
            from transitions import clarification_pairs

            train.extend(clarification_pairs(real, cfg["clarifications"], seed))
    split = "test" if cfg["final"] else "dev"
    if cfg.get("launch_train"):
        train.extend(
            load_rows(
                "local_data/launch",
                "train",
                limit=cfg["launch_train"],
                seed=seed,
                vision=False,
            )
        )
    if cfg.get("launch_eval"):
        views["launch"] = load_rows(
            "local_data/launch", split, limit=cfg["launch_eval"], vision=False
        )
    search = Path("local_device/search")
    if cfg.get("search_train"):
        workflows = navigation("train", cfg["search_train"], seed, vision, search)
        train.extend(workflows)
        if cfg.get("wait_examples"):
            from transitions import unchanged_after_wait

            train.extend(unchanged_after_wait(workflows, cfg["wait_examples"], seed))
    if cfg.get("search_eval"):
        views["search"] = navigation(split, cfg["search_eval"], 0, vision, search)
    dialogs = Path("local_device/dialogs")
    if cfg.get("dialog_train"):
        train.extend(navigation("train", cfg["dialog_train"], seed, vision, dialogs))
    if cfg.get("contrast_train"):
        train.extend(
            navigation("contrast", cfg["contrast_train"], seed, vision, dialogs)
        )
    if cfg.get("dialog_eval"):
        views["dialogs"] = navigation(split, cfg["dialog_eval"], 0, vision, dialogs)
    if cfg["nav_train"]:
        train.extend(
            navigation(
                cfg.get("nav_split", "train"),
                cfg["nav_train"],
                seed,
                vision,
                fresh=fresh,
                used=real,
                prior_labels=cfg.get("nav_history", False),
            )
        )
    if cfg.get("endpoints"):
        train.extend(
            load_rows(
                "local_data",
                "endpoints6",
                seed=seed,
                vision=vision,
                labeled_history=False,
            )
        )
    if cfg["nav_eval"]:
        nav = navigation(
            split,
            cfg["nav_eval"],
            0,
            vision,
            prior_labels=cfg.get("nav_history", False),
        )
        views["navigation"] = nav
        views["navigation_step"] = [dict(r, step_prompt=True) for r in nav]
        if vision and cfg["ablate"]:
            views["navigation_text"] = [dict(r, pixels=None) for r in nav]
    if cfg["lab_train"]:
        lab = load_rows(
            "local_device",
            "lab_train",
            seed=seed,
            vision=vision,
            limit=0 if cfg.get("lab_routes") else cfg["lab_train"],
        )
        if cfg.get("lab_routes"):
            from lab_data import train_tasks

            first, count = cfg["lab_offset"], cfg["lab_routes"]
            seeds = {r.seed for r in train_tasks()[first : first + count]}
            lab = [r for r in lab if int(r["id"].split("-")[-2]) in seeds]
            if len(seeds) != count or sum(r["target"] is None for r in lab) != count:
                raise ValueError(
                    "Expected one verified stop per requested training route"
                )
        train.extend(lab)
        if cfg.get("waypoints"):
            from transitions import waypoint_pairs

            train.extend(waypoint_pairs(lab, cfg["waypoints"], seed))
    if cfg["lab_eval"]:
        views["lab"] = load_rows("local_device", "lab_" + split, vision=vision)
        if vision and cfg["ablate"]:
            views["lab_text"] = [dict(r, pixels=None) for r in views["lab"]]
    if cfg.get("calc_train"):
        train.extend(
            load_rows(
                "local_device",
                "calc_train",
                seed=seed,
                vision=vision,
                limit=cfg["calc_train"],
            )
        )
    if cfg.get("report_train"):
        train.extend(
            load_rows(
                "local_device",
                "reports_train",
                seed=seed,
                vision=vision,
                limit=cfg["report_train"],
            )
        )
    if cfg.get("decisions"):
        train.extend(decision_rows(train, cfg["decisions"], random.Random(seed)))
    if cfg.get("plan_train"):
        from policy import plan_examples

        train.extend(plan_examples(train, cfg["plan_train"], seed))
        for row in train:
            if row.get("step_prompt"):
                row["step_prompt"] = False
                row["suggestion"] = row["instruction"]
    if cfg["drop_images"]:
        rng = random.Random(seed)
        for row in train:
            if "pixels" in row and rng.random() < cfg["drop_images"]:
                row.pop("pixels")
    if cfg["real_eval"]:
        real = load_rows(
            "local_data",
            split,
            limit=cfg["real_eval"],
            vision=vision,
            max_taps=cfg["max_taps"],
            labeled_history=cfg["labeled_history"],
            exclude_contacts=cfg["exclude_contacts"],
        )
        views["goal"] = real
        views["instruction"] = [dict(r, step_prompt=True) for r in real]
        if vision and cfg["ablate"]:
            views["goal_text"] = [dict(r, pixels=None) for r in real]
            views["instruction_text"] = [
                dict(r, pixels=None, step_prompt=True) for r in real
            ]
    if cfg.get("blind_eval"):
        views["blind"] = load_rows(
            "local_data",
            "blind20",
            limit=cfg["blind_eval"],
            vision=vision,
            max_taps=cfg["max_taps"],
            labeled_history=cfg["labeled_history"],
        )
        if vision and cfg["ablate"]:
            views["blind_text"] = [dict(r, pixels=None) for r in views["blind"]]
    if cfg["device"]:
        views["device"] = load_rows("local_device", split, vision=vision)
        terminal = split + "_terminal"
        if Path("local_device", terminal + ".jsonl").exists():
            views["terminal"] = load_rows("local_device", terminal, vision=vision)
        if cfg.get("readouts"):
            from device_eval import include_readouts

            for view in ("device", "terminal"):
                if view in views:
                    views[view + "_readouts"] = [
                        include_readouts(r) for r in views[view]
                    ]
    if cfg["planner"]:
        for view in ("goal", "device", "terminal", "lab"):
            if view in views:
                views[view + "_planned"] = views[view]
    if not views or any(not v for v in views.values()):
        raise ValueError("Cannot run without an evaluation set")
    if cfg["final"] and train:
        raise ValueError("Final test is evaluation only")
    if not train and not cfg["baseline"]:
        raise ValueError("Evaluation without training requires baseline scoring")
    if {r["id"] for r in train}.intersection(
        r["id"] for v in views.values() for r in v
    ):
        raise ValueError("Training and evaluation IDs overlap")
    # Tap and mixed-operation records can use the same image. Send it once.
    images = {}
    for rows in [train, *views.values()]:
        for row in rows:
            if row.get("pixels"):
                blob = row["pixels"]
                row["pixels"] = images.setdefault(blob, blob)
    print(
        "unique JPEG/PNG payload MB", round(sum(map(len, images)) / 1e6, 2), flush=True
    )
    return train, views


def execute(cfg):
    adapter = read_adapter(cfg["adapter"], cfg["size"])
    if cfg.get("blind_eval") and cfg["final"]:
        from blind_data import audit_blind

        print("Checked blind split against", audit_blind(), "files", flush=True)
    data, views = make_sets(cfg)
    print("train", len(data), "eval", {k: len(v) for k, v in views.items()}, flush=True)
    root = Path("runs", cfg["name"])
    root.mkdir(exist_ok=False, parents=True)
    model, revision, image = MODELS[cfg["size"]]
    runtime = image.add_local_python_source(
        "policy", "learner", "curriculum", "platform_modal"
    )
    provenance = {
        "model": model,
        "revision": revision,
        "config": cfg,
        "train_ids": [r["id"] for r in data],
        "files": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(".").glob("*.py")
        },
        "adapter_sha256": hashlib.sha256(adapter).hexdigest() if adapter else None,
    }
    (root / "config.json").write_text(json.dumps(provenance, indent=2))
    job = app.function(
        image=runtime,
        gpu=cfg["gpu"],
        timeout=cfg["timeout"],
        retries=0,
        max_containers=1,
        cpu=2,
    )(fit)
    with modal.enable_output(), app.run():
        (root / "app.txt").write_text(app.app_id)
        run_config = dict(cfg, model_id=model, model_revision=revision)
        metrics, snapshots, timing = job.remote(run_config, data, views, adapter)
        for stage, archive in snapshots.items():
            (root / f"{stage}.zip").write_bytes(archive)
        (root / "metrics.json").write_text(json.dumps(metrics, indent=2))
        (root / "timing.json").write_text(json.dumps(timing, indent=2))
        print(timing)


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--adapter")
    parser.add_argument("--size", choices=MODELS, default="2b")
    parser.add_argument("--objective", choices=("sft", "bandit"), default="sft")
    parser.add_argument("--gpu", choices=("L4", "A100-80GB", "H100"), default="L4")
    for key, default in {
        "timeout": 600,
        "seed": 42,
        "batch": 4,
        "epochs": 1,
        "rank": 8,
        "pixels": 196608,
        "max_taps": 40,
        "synthetic_train": 0,
        "synthetic_eval": 0,
        "consent_train": 0,
        "consent_eval": 0,
        "preview_train": 0,
        "panel_train": 0,
        "panel_eval": 0,
        "arrival_train": 0,
        "arrival_eval": 0,
        "sequence_train": 0,
        "sequence_eval": 0,
        "grouped_train": 0,
        "grouped_eval": 0,
        "launch_train": 0,
        "launch_eval": 0,
        "search_train": 0,
        "wait_examples": 0,
        "search_eval": 0,
        "dialog_train": 0,
        "contrast_train": 0,
        "report_train": 0,
        "dialog_eval": 0,
        "real_train": 0,
        "lab_train": 0,
        "calc_train": 0,
        "lab_offset": 0,
        "lab_routes": 0,
        "waypoints": 0,
        "nav_train": 0,
        "nav_eval": 0,
        "pairs": 0,
        "clarifications": 0,
        "decisions": 0,
        "plan_train": 0,
        "real_eval": 0,
        "blind_eval": 0,
    }.items():
        parser.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    parser.add_argument("--lr", type=float, default=0.00005)
    parser.add_argument("--step-fraction", type=float, default=0.5)
    parser.add_argument(
        "--train-split", choices=("train", "train6", "train20"), default="train"
    )
    parser.add_argument(
        "--nav-split", choices=("train", "train6", "train20"), default="train"
    )
    parser.add_argument("--fresh20", action="store_true")
    parser.add_argument("--nav-history", action="store_true")
    parser.add_argument("--endpoints", action="store_true")
    parser.add_argument("--destinations", action="store_true")
    parser.add_argument("--destinations20", action="store_true")
    parser.add_argument("--continuations", action="store_true")
    for key in (
        "vision",
        "coordinates",
        "baseline",
        "ablate",
        "labeled-history",
        "exclude-contacts",
    ):
        parser.add_argument(
            "--" + key, action=argparse.BooleanOptionalAction, default=True
        )
    parser.add_argument("--device", action="store_true")
    parser.add_argument("--readouts", action="store_true")
    parser.add_argument("--full-state", action="store_true")
    parser.add_argument("--action-state", action="store_true")
    parser.add_argument("--numeric-context", action="store_true")
    parser.add_argument("--keypad-progress", action="store_true")
    parser.add_argument("--planner", action="store_true")
    parser.add_argument("--learned-planner", action="store_true")
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--review-threshold", type=float, default=0.75)
    parser.add_argument("--lab-eval", action="store_true")
    parser.add_argument("--drop-images", type=float, default=0.0)
    parser.add_argument("--final", action="store_true")
    return vars(parser.parse_args())


if __name__ == "__main__":
    execute(arguments())
