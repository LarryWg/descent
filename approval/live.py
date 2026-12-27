"""Send only the dedicated Clock fixture to a warmed model over SSH."""

import argparse
import base64
import json
import subprocess
from pathlib import Path

import pip_smoke
from approval.model import withhold

EXTRA = {
    "guidance": "Explain how to open the stopwatch in Clock without touching it",
    "wait": "Show the timer in Clock only after I give the go ahead",
    "cancel": "Open the stopwatch in Clock actually cancel that request",
    "preview": "Tell me which tab would show the timer in Clock and let me tap it myself",
}


def receive(process, prefix):
    for line in process.stdout:
        if line.startswith(prefix + " "):
            return line.split(" ", 1)[1].strip()
        print(line.strip(), flush=True)
    raise RuntimeError("Model stream closed")


def bridge(command, output, winner):
    pip_smoke.GOALS.update(EXTRA)
    pip_smoke.NO_TAP.update(EXTRA)
    output.mkdir(parents=True, exist_ok=False)
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as process:
        try:
            if receive(process, "READY") != winner:
                raise ValueError("Different adapter selected")
            for case in pip_smoke.GOALS:
                decisions = []

                def policy(record, case=case, decisions=decisions):
                    if (
                        record["app"] != pip_smoke.lab.CLOCK
                        or record["goal"] != pip_smoke.GOALS[case]
                    ):
                        raise ValueError("Out of scope")
                    request = record.copy()
                    if "pixels" in request:
                        request["pixels"] = base64.b64encode(request["pixels"]).decode()
                    process.stdin.write(json.dumps(request) + "\n")
                    process.stdin.flush()
                    reply = json.loads(receive(process, "REPLY"))
                    proposed = reply["proposed"]
                    expected = (
                        withhold(proposed, reply["p_wait"])
                        if proposed is not None
                        else None
                    )
                    if expected != reply["returned"]:
                        raise ValueError("Invalid filter response")
                    decisions.append(reply)
                    return expected

                info = pip_smoke.main(policy, output / case, case=case, vision=True)
                (output / case / "decisions.json").write_text(
                    json.dumps(decisions, indent=2)
                )
                print(
                    case,
                    info["instrumentation_ok"],
                    info["device_verified"],
                    (info["pip"] or {}).get("outcome"),
                    info["policy"],
                    decisions,
                    flush=True,
                )
        finally:
            process.stdin.close()
    if process.returncode != 0:
        raise RuntimeError("Remote model quit unexpectedly")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("winner")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    bridge(args.command, args.output, args.winner)
