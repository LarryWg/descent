"""Count correct proposals and abstentions by request using paired form scores."""

import argparse
import json

from compare import outcomes, paired_interval, read

REQUESTS = {
    "ask_first": ("ask-default", "ask-other"),
    "plain": ("default", "other"),
    "ask_later": ("default-after", "other-after"),
    "missing": ("missing",),
    "edited": ("edited",),
}


def paired_scores(before, after):
    a, b = outcomes(before), outcomes(after)
    ids = [
        f"scope-permission-new-{n}-{suffix}"
        for n in range(48)
        for group in REQUESTS.values()
        for suffix in group
    ]
    if set(ids) != a.keys() or a.keys() != b.keys():
        raise ValueError("Expected eight paired requests on each of 48 forms")
    if any(a[k]["target"] != b[k]["target"] for k in a):
        raise ValueError("Reference choices changed")

    def group_score(suffixes, *, entire=False):
        counts = []
        for n in range(48):
            keys = [f"scope-permission-new-{n}-{tag}" for tag in suffixes]
            counts.append(
                [
                    sum(d[k]["prediction"] == d[k]["target"] for k in keys)
                    for d in (a, b)
                ]
            )
        width = len(suffixes)
        if entire:
            counts = [[int(v == width) for v in pair] for pair in counts]
            width = 1
        return {
            "n": width * len(counts),
            "before": sum(pair[0] for pair in counts),
            "after": sum(pair[1] for pair in counts),
            "delta_95_pct_points": paired_interval([(y - x, width) for x, y in counts]),
        }

    all_requests = [s for group in REQUESTS.values() for s in group]
    return {
        **{key: group_score(tags) for key, tags in REQUESTS.items()},
        "overall": group_score(all_requests),
        "complete_forms": group_score(all_requests, entire=True),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    run = parser.parse_args().run
    print(
        json.dumps(
            paired_scores(
                read(run + "/start")["fresh"]["predictions"],
                read(run + "/sft-1")["fresh"]["predictions"],
            ),
            indent=2,
        )
    )
