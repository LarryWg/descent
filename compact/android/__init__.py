"""Stream current lab observations to the Android graph over a local ADB pipe."""

import json
import math
import select
import struct
import subprocess
from contextlib import contextmanager

import numpy as np

from compact.state import observe

REMOTE = "/data/local/tmp/descent-compact"


def receive(proc):
    if not select.select([proc.stdout], [], [], 30)[0]:
        raise TimeoutError("No Android graph response")
    line = proc.stdout.readline()
    if not line:
        raise ConnectionError("Android graph exited")
    return line.strip()


def pack(sample):
    n, width = sample["ids"].shape
    count = int(sample["counts"][0])
    features = sample["features"].shape[1]
    if not (1 <= count <= n <= 256 and 1 <= width <= 96 and 1 <= features <= 512):
        raise ValueError("Invalid Android input dimensions")
    if sample["mask"].shape != (n, width) or sample["features"].shape[0] != n:
        raise ValueError("Inconsistent Android input")
    return b"".join(
        [
            struct.pack(">4i", n, width, features, count),
            sample["ids"].astype(">i8").tobytes(),
            sample["mask"].astype(">i8").tobytes(),
            sample["features"].astype(">f4").tobytes(),
        ]
    )


class AndroidPolicy:
    def __init__(self, policy, proc, log):
        self.host = policy
        self.proc = proc
        self.log = log

    def predict(self, record):
        obs = observe(record)
        sample = self.host.inputs(obs)
        self.proc.stdin.write(pack(sample))
        self.proc.stdin.flush()
        elapsed, *scores = map(float, receive(self.proc).split())
        if len(scores) != len(obs.ids) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Invalid Android response")
        result = self.host.choose(obs, np.asarray(scores, dtype=np.float32))
        # The host checks agreement after the emulator has made its decision.
        reference = self.host.choose(obs, self.host.net.run(None, sample)[0])
        result["host_agrees"] = result["prediction"] == reference["prediction"]
        result["android_ms"] = elapsed
        print(json.dumps(result), file=self.log, flush=True)
        return result

    def __call__(self, record):
        return self.predict(record)["prediction"]


@contextmanager
def on_device(policy, serial, output):
    if serial != "emulator-5674":
        raise ValueError("Dedicated DescentEval35 required")
    adb = ["adb", "-s", serial, "shell", "-T"]
    model = f"{REMOTE}/model.int8.onnx"
    name = subprocess.check_output(
        adb + ["getprop", "ro.boot.qemu.avd_name"], timeout=10
    )
    if name.strip() != b"DescentEval35":
        raise ValueError("Unexpected emulator")
    digest = subprocess.check_output(adb + ["sha256sum", model], timeout=20)
    if digest.split()[0].decode() != policy.sha:
        raise ValueError("Android model differs from selected weights")
    command = (
        f"export LD_LIBRARY_PATH={REMOTE}:$LD_LIBRARY_PATH && "
        f"export CLASSPATH={REMOTE}/probe.dex.jar && "
        f"app_process -Djava.library.path={REMOTE} /system/bin ProbeKt {model} -"
    )
    with (
        (output / "android.jsonl").open("x") as log,
        subprocess.Popen(
            adb + [command], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as proc,
    ):
        try:
            if receive(proc) != b"READY":
                raise ConnectionError("Android graph failed to start")
            yield AndroidPolicy(policy, proc, log)
            proc.stdin.write(struct.pack(">i", 0))
            proc.stdin.flush()
            if proc.wait(timeout=10):
                raise RuntimeError("Android graph failed to close")
        finally:
            if proc.poll() is None:
                proc.kill()
