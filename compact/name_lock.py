"""Reserve matched controls before fitting the two app name conditions."""

import itertools
import json
from pathlib import Path

from compact.state import observe
from compact.tab_names import examples, fingerprint
from compact.text import digest
from compact.train import ROOT


def plan():
    shared = list(examples("train"))
    different = list(examples("train", False))
    for x, y in zip(shared, different, strict=True):
        if any(x[k] != y[k] for k in ("id", "rows", "history", "target")):
            raise ValueError("Mismatched training state")
        if x["target"] not in observe(x).ids:
            raise ValueError("Unavailable training target")
    groups = {
        "shared": shared,
        "different": different,
        "dev": list(examples("dev")),
        "test": list(examples("test")),
    }
    goals = [
        {r["goal"] for r in group}
        for group in (shared + different, groups["dev"], groups["test"])
    ]
    if any(a & b for a, b in itertools.combinations(goals, 2)):
        raise ValueError("Overlapping goals")
    return {
        name: {"count": len(rows), "sha256": fingerprint(rows)}
        for name, rows in groups.items()
    } | {
        "source": digest(Path("compact/tab_names.py")),
        "selection": "Choose the highest dev objective. Prefer shared names on a tie. The four Pip cases are regression checks only.",
    }


if __name__ == "__main__":
    manifest = plan()
    with (ROOT / "name-splits.json").open("x") as output:
        json.dump(manifest, output, indent=2)
