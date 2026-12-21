"""Pair two run.py reports on the same screens, prompt and decoding settings."""
import argparse
import json
from pathlib import Path

SAME = ("protocol", "holdout_sha256", "screens_manifest_sha256", "system_prompt_sha256",
        "temperature", "max_tokens", "image", "cases")


def paired(a, b):
    for key in SAME:
        if a[key] != b[key]:
            raise ValueError(f"Different {key}")
    x, y = a["rows"], b["rows"]
    if len(x) != len(y) or any((p["case"], p["state"], p["expected"]) != (q["case"], q["state"], q["expected"])
                               for p, q in zip(x, y)):
        raise ValueError("Rows are not paired")

    def dif(rows_a, rows_b, key):
        return {"wins": sum(q[key] and not p[key] for p, q in zip(rows_a, rows_b)),
                "losses": sum(p[key] and not q[key] for p, q in zip(rows_a, rows_b)), "n": len(rows_a)}

    def pick(rows, refusal):
        return [r for r in rows if r["refusal"] == refusal]

    def tails(rows):
        return list({r["case"]: r for r in pick(rows, False)}.values())

    return {"actionable_hit": dif(pick(x, False), pick(y, False), "correct"),
            "correct_abstain": dif(pick(x, True), pick(y, True), "correct"),
            "synthetic_completed_goal": dif(tails(x), tails(y), "progressed")}


def arm(report):
    return {"model_label": report["model_label"], "thinking": report["thinking"], "metrics": report["metrics"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    args = parser.parse_args()
    a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (args.a, args.b))
    print(json.dumps({"a": arm(a), "b": arm(b), "paired_b_vs_a": paired(a, b)}, indent=2, ensure_ascii=False))
