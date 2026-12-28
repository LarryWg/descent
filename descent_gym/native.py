"""Run only the restricted Calculator fixture on the disposable DescentEval35."""

import argparse
import json
import math
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import calculator
import device_eval
from compact import android, live

from .bridge import Bridge
from .runtime import decision


class OnDevice(Bridge):
    def score(self, menu):
        args = self.policy.inputs(menu.frame)
        self.wire.proc.stdin.write(android.pack(args))
        self.wire.proc.stdin.flush()
        elapsed, *values = map(float, android.receive(self.wire.proc).split())
        if not math.isfinite(elapsed) or elapsed < 0 or len(values) != len(menu.ids):
            raise ValueError("Invalid Android probe result")
        scores = np.asarray(values, dtype=np.float32)
        host = self.policy.net.run(["scores"], args)[0]
        row = {
            "android_ms": elapsed,
            "agrees": decision(scores)[0] == decision(host)[0],
        }
        print(json.dumps(row), file=self.wire.log, flush=True)
        return scores


@contextmanager
def probe(policy, folder, out):
    device_eval.check_device()
    if device_eval.shell("getprop", "ro.product.cpu.abi") != "arm64-v8a":
        raise RuntimeError("Requires arm64")
    src = Path("local_device/policy-android")
    files = [
        src / "probe.dex.jar",
        src / "jni/arm64-v8a/libonnxruntime.so",
        src / "jni/arm64-v8a/libonnxruntime4j_jni.so",
        folder / "model.int8.onnx",
    ]
    original = android.REMOTE
    remote = f"/data/local/tmp/descent-gym-{time.monotonic_ns()}"
    device_eval.shell("mkdir", remote)
    try:
        android.REMOTE = remote
        device_eval.adb("push", *files, remote + "/")
        device_eval.shell("chmod", "444", remote + "/probe.dex.jar")
        with android.on_device(policy, live.SERIAL, out) as wire:
            policy.wire = wire
            yield
    finally:
        android.REMOTE = original
        device_eval.check_device()
        device_eval.shell("rm", "-f", *(remote + "/" + p.name for p in files))
        device_eval.shell("rmdir", remote)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("split", choices=("dev", "test"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(mode=0o700)
    policy = OnDevice(args.folder)
    with (
        probe(policy, args.folder, args.out),
        calculator.reader(live.SERIAL),
        (args.out / "episodes.jsonl").open("x") as log,
    ):
        for task in calculator.tasks(args.split):
            result = live.trial(policy, task, "calculator")
            if any(s.get("unsupported") or s.get("blocked") for s in result["trace"]):
                result["verified"] = False
            print(
                json.dumps({**result, "sha256": policy.sha}, ensure_ascii=False),
                file=log,
                flush=True,
            )
            print(task.seed, result["verified"], "".join(result["actions"]), flush=True)


if __name__ == "__main__":
    main()
