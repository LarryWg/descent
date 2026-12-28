"""Measure both ONNX paths on the same synthetic frames on DescentEval35."""

import argparse
import json
import os
import statistics
import struct
import subprocess
import time
from pathlib import Path

import device_eval
from compact.android import pack

from .runtime import Policy, digest
from .tasks import make_task
from .world import Phone


def fixture(policy, handle, n=256, warmup=8):
    if n < 1 or warmup < 1 or n + warmup > 1024:
        raise ValueError("Invalid fixture size")
    handle.write(struct.pack(">ii", n + warmup, warmup))
    steps = 0
    for i in range(n + warmup):
        env = Phone(make_task("dev", 15_000_000 + i, active=True))
        goal = env.observe().goal
        session = policy.start(goal)
        frames = []
        while not env.done:
            frame = env.observe()
            if frame.changed or frame.goal != goal:
                raise ValueError("Cannot reuse a changed request")
            index = session.evaluate(frame)[0]
            frames.append(struct.pack(">i", index) + pack(policy.inputs(frame)))
            env.step(frame.choices[index])
        session.close()
        handle.write(struct.pack(">i", len(frames)))
        handle.writelines(frames)
        if i >= warmup:
            steps += len(frames)
    return n, steps


def summarize(text, requests, steps):
    groups = {}
    for line in text.splitlines():
        name, count, median, tail, total = line.split()
        if name not in ("first", "repeated", "cached") or name in groups:
            raise ValueError("Unexpected timing")
        n = int(count)
        if n != (requests if name == "first" else steps - requests):
            raise ValueError("Incomplete replay")
        a, b, c = map(int, (median, tail, total))
        if not 0 < a <= b <= c:
            raise ValueError("Invalid latency")
        groups[name] = {
            "count": n,
            "p50_ms": a / 1e6,
            "p95_ms": b / 1e6,
            "total_ms": c / 1e6,
        }
    if len(groups) != 3:
        raise ValueError("Missing timing")
    start = groups["first"]["total_ms"]
    groups["full_ms"] = start + groups["repeated"]["total_ms"]
    groups["reuse_ms"] = start + groups["cached"]["total_ms"]
    groups["speedup"] = groups["full_ms"] / groups["reuse_ms"]
    return groups


def check():
    if (
        os.environ.get("ANDROID_SERIAL") != "emulator-5674"
        or device_eval.SERIAL != "emulator-5674"
    ):
        raise RuntimeError("Not the dedicated lab")
    device_eval.check_device()
    if device_eval.shell("getprop", "ro.product.cpu.abi") != "arm64-v8a":
        raise RuntimeError("Unsupported Android ABI")


def measure(folder, output):
    check()
    output.mkdir(mode=0o700)
    policy = Policy(folder)
    sample = output / "timing.bin"
    with sample.open("xb") as handle:
        n, steps = fixture(policy, handle)
    binaries = Path("local_device/policy-android")
    files = [
        sample,
        folder / "model.int8.onnx",
        folder / "actions.int8.onnx",
        binaries / "timing.dex.jar",
        binaries / "jni/arm64-v8a/libonnxruntime.so",
        binaries / "jni/arm64-v8a/libonnxruntime4j_jni.so",
    ]
    spec = {
        "model": policy.sha,
        "fixture": digest(sample),
        "requests": n,
        "steps": steps,
        "trials": [],
    }
    remote = f"/data/local/tmp/descent-timing-{time.monotonic_ns()}"
    check()
    device_eval.shell("mkdir", remote)
    try:
        device_eval.adb("push", *files, remote + "/")
        device_eval.shell("chmod", "444", remote + "/timing.dex.jar")
        for _ in range(3):
            check()
            command = f"LD_LIBRARY_PATH={remote}:$LD_LIBRARY_PATH CLASSPATH={remote}/timing.dex.jar app_process -Djava.library.path={remote} /system/bin TimingKt {remote}"
            reply = subprocess.check_output(
                ["adb", "-s", device_eval.SERIAL, "shell", command],
                text=True,
                timeout=180,
            )
            result = summarize(reply, n, steps)
            spec["trials"].append(result)
            print(result, flush=True)
    finally:
        check()
        device_eval.shell("rm", "-f", *(remote + "/" + p.name for p in files))
        device_eval.shell("rmdir", remote)
    spec["median_speedup"] = statistics.median(t["speedup"] for t in spec["trials"])
    (output / "results.json").write_text(json.dumps(spec, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    measure(args.folder, args.output)
