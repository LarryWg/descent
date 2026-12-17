"""Quality-only paired comparison across runtimes; does not compare latency."""
import argparse
import json
from pathlib import Path


def compare(left, right):
    for key in ("protocol", "holdout_sha256", "prompt_sha256", "temperature", "max_tokens"):
        if left[key] != right[key]:
            raise ValueError(f"different {key}")
    a, b = left["rows"], right["rows"]
    def key(x):
        return (x["case"], x["state"], x["expected"], x["refusal"], x["empty_candidates"])
    if [key(x) for x in a] != [key(y) for y in b] or not a:
        raise ValueError("rows are not paired")
    def diff(rows, metric):
        return {"qwen25_wins": sum(x[metric] and not y[metric] for x,y in rows),
                "qwen25_losses": sum(y[metric] and not x[metric] for x,y in rows),
                "n":len(rows)}
    positives=[(x,y) for x,y in zip(a,b,strict=True) if not x["refusal"]]
    positives_tails=list({x["case"]:(x,y) for x,y in positives}.values())
    refusals=[(x,y) for x,y in zip(a,b,strict=True) if x["refusal"]]
    return {"positive_next_action":diff(positives,"correct"),
            "synthetic_completed_goals":diff(positives_tails,"progressed"),
            "correct_refusals":diff(refusals,"correct")}
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("qwen25",type=Path)
    p.add_argument("others",nargs="+",type=Path)
    args=p.parse_args()
    q25=json.loads(args.qwen25.read_text())
    print(json.dumps({str(q):compare(q25,json.loads(q.read_text())) for q in args.others},indent=2))
