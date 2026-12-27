"""Estimate proposal coverage from matched saved predictions, without any dispatch."""

import argparse
import json

import compare


def replay(compact, reference, threshold=0.95):
    compact = list(compact)
    reference = list(reference)
    summary = compare.proposal_confidence(compact, threshold)
    small = compare.outcomes(compact)
    large = compare.outcomes(reference)
    if small.keys() != large.keys() or any(
        r["target"] != large[k]["target"] for k, r in small.items()
    ):
        raise ValueError("Decisions or targets differ")
    combined = [
        r if r["prediction"] is not None and r["confidence"] >= threshold else large[k]
        for k, r in small.items()
    ]
    comparison = compare.compare(reference, combined, episodes=True)
    return {
        "local_proposals": summary,
        "reference_calls": len(large) - summary["proposals"],
        "reference_correct": sum(
            r["target"] == r["prediction"] for r in large.values()
        ),
        "combined_vs_reference": comparison,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("compact")
    parser.add_argument("reference")
    args = parser.parse_args()
    compact, reference = compare.read(args.compact), compare.read(args.reference)
    for key in ("blind", "navigation"):
        result = replay(compact[key]["predictions"], reference[key]["predictions"])
        print(key, json.dumps(result, indent=2))
