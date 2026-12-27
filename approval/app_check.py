"""Drive the training-only Kitchen app with the same warmed model as Pip."""

import argparse
import base64
import json
import subprocess
from pathlib import Path

import dialog_data
import training_app as lab
from approval.kitchen import run
from approval.live import receive


def check(command, output, winner):
    dialog_data.check()
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as process:
        try:
            if receive(process, "READY") != winner:
                raise ValueError("Different timing weights")

            def policy(record):
                if record["app"] != lab.CATALOG["kitchen"]["name"]:
                    raise ValueError("Unknown lab app")
                data = {**record, "pixels": base64.b64encode(record["pixels"]).decode()}
                process.stdin.write(json.dumps(data) + "\n")
                process.stdin.flush()
                reply = json.loads(receive(process, "REPLY"))
                if (reply["proposed"] is None) != (reply["p_wait"] is None):
                    raise ValueError("Missing or unexpected timing decision")
                return reply

            result = run(policy, output)
            print(json.dumps(result, indent=2), flush=True)
        finally:
            process.stdin.close()
    if process.returncode:
        raise RuntimeError("Unexpected model exit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("winner")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    check(args.command, args.output, args.winner)
