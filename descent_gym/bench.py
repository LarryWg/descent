"""Time the same local phones at several policy batch sizes, without a teacher."""

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import torch

from .controller import Actor
from .features import encode
from .rollout import rollout
from .study import digest, selected
from .tasks import make_task
from .world import Phone


@torch.inference_mode()
def measure(net, tasks, device, widths=(1, 8, 32, 64, 128, 256), repeats=3):
    # The inputs for the model-only test are pre-encoded. End-to-end starts at reset.
    frames = [Phone(t).observe() for t in tasks]
    results = []
    expected = None
    for width in widths:
        if len(frames) < width:
            raise ValueError("Need at least one full batch")
        sample = torch.from_numpy(encode(frames[:width])).to(device)
        loops = max(32, 2048 // width)
        net.predict(frames[:width])
        full, model = [], []
        for _ in range(repeats):
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(loops):
                net(sample)[0].argmax(-1)
            if device == "cuda":
                torch.cuda.synchronize()
            model.append(width * loops / (time.perf_counter() - start))
            start = time.perf_counter()
            episodes = rollout(tasks, net, width=width, collect=False)
            elapsed = time.perf_counter() - start
            signature = [(e.seed, e.outcome, e.steps) for e in episodes]
            if expected is not None and signature != expected:
                raise ValueError("Different outcomes or step counts across widths")
            expected = signature
            steps = sum(e.steps for e in episodes)
            full.append(steps / elapsed)
        result = {
            "width": width,
            "episodes": len(tasks),
            "decisions": steps,
            "model_per_s": round(statistics.median(model)),
            "end_to_end_per_s": round(statistics.median(full)),
            "samples": [round(x) for x in full],
        }
        print(result, flush=True)
        results.append(result)
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    path = args.folder / selected(args.folder)["winner"]
    net = Actor.load(path).eval().to(args.device)
    tasks = [make_task("dev", i) for i in range(1024, 1536)]
    result = {
        "weights": digest(path),
        "device": torch.cuda.get_device_name()
        if args.device == "cuda"
        else platform.machine(),
        "torch": str(torch.__version__),
        "rows": measure(net, tasks, args.device),
    }
    with (args.folder / f"batch-{args.device}.json").open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
