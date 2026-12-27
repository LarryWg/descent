"""Walk one recovery per app or check every native forward and back edge."""

import argparse
import time

from . import CATALOG, labels, reset, success, tap, task


def controls(view):
    visible = {name: uid for uid, name, _, action, _ in view.rows if action == "tap"}
    if len(visible) != len(view.points):
        raise RuntimeError("Ambiguous visible control")
    return visible


def advance(serial, t, view, name):
    following = tap(serial, t, view, controls(view)[name])
    expected = view.path[:-1] if name == "Back" else (*view.path, name)
    if following.path != expected:
        raise RuntimeError(f"Expected {expected}, received {following.path}")
    return following


def sweep(serial, t, view):
    options = labels(t.family, view.path)
    expected = set(options)
    if view.path:
        expected.add("Back")
    if set(controls(view)) != expected:
        raise RuntimeError(f"Unexpected menu at {view.path}")
    count = 0
    for name in options:
        next_view = advance(serial, t, view, name)
        leaf, traversed = sweep(serial, t, next_view)
        view = advance(serial, t, leaf, "Back")
        count += traversed + 2
    return view, count


def recover(serial, t, view):
    for name in t.path[:-1]:
        view = advance(serial, t, view, name)
    wrong = next(name for name in controls(view) if name not in ("Back", t.path[-1]))
    failed = advance(serial, t, view, wrong)
    if not failed.terminal or success(serial, t):
        raise RuntimeError("Wrong terminal receipt")
    view = advance(serial, t, failed, "Back")
    advance(serial, t, view, t.path[-1])
    if not success(serial, t):
        raise RuntimeError("Missing terminal receipt")
    return len(t.path) + 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial")
    parser.add_argument("--all", action="store_true", help="Traverse every menu edge")
    args = parser.parse_args()
    for family in CATALOG:
        t = task(7, family)
        start = time.monotonic()
        initial = reset(args.serial, t)
        count = recover(args.serial, t, initial)
        repeated = reset(args.serial, t)
        if repeated.rows != initial.rows or repeated.generation == initial.generation:
            raise RuntimeError("Reset must reproduce the layout in a fresh episode")
        if args.all:
            _, traversed = sweep(args.serial, t, repeated)
            count += traversed
        elapsed = time.monotonic() - start
        print(f"{family} passed {count} transitions in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
