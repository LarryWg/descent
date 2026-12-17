"""Convert the pinned MLX-LM table log into simple numeric series."""
import argparse
import json
import re
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
VALID = re.compile(r"^\s*(\d+)\s+val\s+(\d+\.\d+)\s+(\d+\.\d+)s\s*$")
TRAIN = re.compile(r"^\s*(\d+)\s+(\d+\.\d+)(?:\s+[▲▼])?\s+([\d,.]+)\s+([\d.,]+[kM]?)\s*$")

def summary(log):
    training, validation = [], []
    for row in ANSI.sub("", log).splitlines():
        if match := VALID.fullmatch(row):
            step, loss, seconds = match.groups()
            validation.append({"iteration": int(step), "loss": float(loss), "seconds": float(seconds)})
        elif match := TRAIN.fullmatch(row):
            step, loss, speed, _ = match.groups()
            training.append({"iteration": int(step), "loss": float(loss), "target_tokens_per_s": float(speed.replace(",", ""))})
    return {"training": training, "validation": validation}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--expected-iters", type=int, required=True)
    args = p.parse_args()
    result = summary(args.log.read_text())
    if not result["training"] or result["training"][-1]["iteration"] != args.expected_iters:
        raise SystemExit("Training log has not reached the expected final iteration.")
    args.output.write_text(json.dumps(result, indent=2) + "\n")

if __name__ == "__main__":
    main()
