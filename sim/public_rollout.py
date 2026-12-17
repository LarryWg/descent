"""Create a path-free aggregate and task receipt from a matched rollout pair."""

import argparse
import hashlib
import json
import math
from pathlib import Path

BASE_MODEL = "mlx-community/Qwen3-0.6B-4bit"
BASE_REVISION = "73e3e38d981303bc594367cd910ea6eb48349da8"
BASE_WEIGHTS_SHA = "392e8d466d56100ada00eb82031fb854297fc9e389b7d303eba3af114e87bce2"


def public(lane, raw_bytes):
    def quantile(values, fraction):
        return sorted(values)[math.ceil(fraction * len(values)) - 1] if values else None

    times = [case["trace"][0]["model_ms"] for case in lane["rows"] if case["trace"]]
    return {
        "raw_result_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "metrics": lane["metrics"],
        "warm_first_decision_ms": {"p50": quantile(times, .5), "p95": quantile(times, .95), "n": len(times)},
        "cases": [
            {
                "id": case["id"], "language": case["lang"], "goal_type": case["goal_type"],
                "fault": case["fault"], "status": case["status"], "reward": case["reward"],
                "model_decisions": len(case["trace"]),
                "false_proposals": case["false_proposals"],
                "stop_snapshot_unchanged": case["stop_snapshot_unchanged"],
                "end": case["end"],
            }
            for case in lane["rows"]
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--tuned", type=Path, required=True)
    parser.add_argument("--adapter-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    a, b = args.base.read_bytes(), args.tuned.read_bytes()
    base, tuned = json.loads(a), json.loads(b)
    if base["adapter"] is not None or tuned["adapter"] is None:
        raise SystemExit("Expected separate base and adapter results")
    keys = ("protocol", "cases_sha256", "prompt_sha256", "source_sha256",
            "temperature", "max_tokens", "mlx_lm_version")
    if any(base[key] != tuned[key] for key in (*keys, "model")):
        raise SystemExit("Rollout metadata differs between lanes")
    if [r["id"] for r in base["rows"]] != [r["id"] for r in tuned["rows"]]:
        raise SystemExit("Rollout case order differs between lanes")
    value = {key: base[key] for key in keys}
    value.update({
        "base_model": BASE_MODEL, "base_revision": BASE_REVISION,
        "base_weights_sha256": BASE_WEIGHTS_SHA,
        "adapter_weights_sha256": args.adapter_sha256,
        "scope": "Synthetic state outcomes only. Warm model latency on Mac; not Android or Skydive.",
        "base": public(base, a), "tuned": public(tuned, b),
    })
    with args.output.open("x") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
