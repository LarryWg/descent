"""Restrict proposals to a uniquely named, unchanged entry on a known form."""

import re

from approval import model as timing
from confirmation.model import contains, description

ACCEPT = {"ok", "create", "save", "add", "done"}


def candidate(record):
    """Find the only control that could match. Never use this result as approval."""
    try:
        view = description(record)
    except (TypeError, ValueError, IndexError, KeyError, AttributeError):
        return None
    title = re.fullmatch(r"(?:new|create|add) (.+)", view["form"].casefold())
    if not title or not view["full entry named"]:
        return None
    controls = {r[1].casefold(): r[0] for r in record["rows"] if r[2] == "Button"}
    primary = controls.keys() & ACCEPT
    other = controls.keys() - ACCEPT - {"cancel"}
    if len(primary) != 1 or len(other) != 1 or "cancel" not in controls:
        return None
    request = " ".join(view["request"].casefold().split())
    name = " ".join(view["entry"].casefold().split())
    rest = re.sub(r"(?<!\w)" + re.escape(name) + r"(?!\w)", " ", request)
    default = contains(rest, title.group(1))
    alternate = contains(rest, next(iter(other)))
    if default == alternate:
        return None
    uid = controls[next(iter(primary if default else other))]
    matches = [
        i
        for i, a in enumerate(record["actions"])
        if a.get("tap") == uid and a.get("tool") == "do" and a.get("mode") == "act"
    ]
    return matches[0] if len(matches) == 1 else None


def restrict(record, selection):
    """Only a veto. Do not recover or redirect an existing proposal."""
    if type(selection) is not int or selection != candidate(record):
        return None
    return selection


def state(record):
    chosen = candidate(record)
    if chosen is None:
        return None
    title = description(record)["form"]
    button = timing.label(record, chosen)
    return timing.observation(
        record["goal"],
        ["Open form", "Fill name"],
        f"Press {button} to finish ({title})",
    )


def propose(agent, record):
    """Separate policy over stop and the single grounded candidate."""
    obs = state(record)
    if obs is None:
        return {"prediction": None, "p_wait": None, "matched": False}
    (p,) = timing.predict(agent, [obs])
    return {
        "prediction": timing.withhold(candidate(record), p),
        "p_wait": p,
        "matched": True,
    }
