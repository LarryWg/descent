"""Remove redundant text inside an identically labeled tappable control."""

from collections import defaultdict


def _inside(child, parent):
    if len(child) != 5 or len(parent) != 5 or not child[4] or not parent[4]:
        return False
    left, top, right, bottom = child[4]
    x1, y1, x2, y2 = parent[4]
    return (
        x1 <= left < right <= x2
        and y1 <= top < bottom <= y2
        and tuple(child[4]) != tuple(parent[4])
    )


def compact_rows(record):
    if "actions" in record:
        return record
    rows = record["rows"]
    parents = defaultdict(list)
    for row in rows:
        flags = row[3].split()
        if "tap" in flags and "disabled" not in flags:
            parents[row[1].strip().casefold()].append(row)
    keep = []
    for row in rows:
        label = row[1].strip().casefold()
        controls = parents.get(label, ())
        if (
            label
            and row[2].casefold() == "textview"
            and not row[3].strip()
            and len(controls) == 1
            and _inside(row, controls[0])
        ):
            continue
        keep.append(row)
    return {**record, "rows": keep}
