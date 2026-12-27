"""Short-lived Modal policy for a disposable Android emulator."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import modal

from platform_modal import MODELS, app, read_adapter
from policy import candidates

MODEL_SIZE = os.getenv("DESCENT_SIZE", "2b")
if MODEL_SIZE not in MODELS:
    raise ValueError("Use DESCENT_SIZE=2b, 4b or 8b")


@app.cls(
    image=MODELS[MODEL_SIZE][2].add_local_python_source(
        "policy", "learner", "platform_modal"
    ),
    gpu="L40S" if MODEL_SIZE == "8b" else "L4",
    timeout=180,
    cpu=2,
    max_containers=1,
    scaledown_window=120,
    retries=0,
)
class Session:
    @modal.method()
    def initialize(self, config, adapter):
        import torch

        from learner import Agent

        torch.manual_seed(config["seed"])
        torch.set_num_threads(2)
        self.agent = Agent(config, adapter)
        self.agent.model.eval()
        self.params = [p for p in self.agent.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=config["lr"], weight_decay=0)
        self.version = 0
        return torch.cuda.get_device_name()

    @modal.method()
    def choose(self, obs, temperature, version):
        import torch

        if version != self.version:
            raise RuntimeError("Policy changed within rollout")
        if self.agent.cfg.get("review"):
            if temperature:
                raise ValueError("Review is only available in greedy evaluation")
            prediction = self.agent.predict([obs])[0]
            checked = self.agent.review(
                [obs], [prediction], self.agent.cfg["review_threshold"]
            )[0]
            return checked["prediction"], checked["confidence"], checked["p_stop"]
        with torch.no_grad():
            logits, ids = self.agent.score([obs])
            probs = (logits[0] / (temperature or 1.0)).softmax(-1)
            index = (
                torch.multinomial(probs, 1).item()
                if temperature
                else probs.argmax().item()
            )
            return ids[0][index], probs[index].item(), probs[0].item()

    @modal.method()
    def update(self, batch, temperature, version):
        """REINFORCE using complete emulator trajectories and a leave-one-out baseline."""
        import torch

        if self.version != version or not temperature:
            raise ValueError("Updates require fresh sampled episodes")
        n = len(batch)
        rewards = [item["reward"] for item in batch]
        advantages = leave_one_out(rewards)
        if not any(advantages):
            return self.version, 0.0
        self.opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for trajectory, advantage in zip(batch, advantages):
            if advantage == 0:
                continue
            for obs, chosen in trajectory["actions"]:
                logits, ids = self.agent.score([obs])
                logp = (logits[0] / temperature).log_softmax(0)[ids[0].index(chosen)]
                loss = -advantage * logp / n
                loss.backward()
                loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_(self.params, 1, error_if_nonfinite=True)
        self.opt.step()
        self.version += 1
        return self.version, loss_sum

    @modal.method()
    def save(self):
        return self.agent.save()


def leave_one_out(rewards):
    if len(rewards) < 2:
        raise ValueError("Sample at least two rollouts per task")
    total = sum(rewards)
    return [r - (total - r) / (len(rewards) - 1) for r in rewards]


def observation(record, *, vision):
    """Only send the public observation, never the verifier state."""
    obs = {k: record[k] for k in ("goal", "app", "rows", "history")}
    candidates(obs["rows"])
    if vision:
        path = Path(record["image"])
        if not path.resolve().is_relative_to(Path("local_device").resolve()):
            raise ValueError("Only disposable emulator images are allowed")
        obs["pixels"] = path.read_bytes()
    return obs


def connect(args):
    session = Session()
    adapter = read_adapter(args.adapter, MODEL_SIZE)
    config = {
        "pixels": args.pixels,
        "seed": args.seed,
        "model_id": MODELS[MODEL_SIZE][0],
        "model_revision": MODELS[MODEL_SIZE][1],
        "rank": 8,
        "lr": args.lr,
        "coordinates": args.coordinates,
        "full_state": args.full_state,
        "action_state": args.action_state,
        "numeric_context": args.numeric_context,
        "keypad_progress": args.keypad_progress,
        "size": MODEL_SIZE,
        "review": args.review,
        "review_threshold": args.review_threshold,
    }
    log = Path("runs", args.name)
    if log.is_dir():
        manifest = {
            "config": config,
            "adapter_sha256": hashlib.sha256(adapter).hexdigest() if adapter else None,
            "files": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in Path(".").glob("*.py")
            },
        }
        (log / "policy.json").write_text(json.dumps(manifest, indent=2))
    print("GPU", session.initialize.remote(config, adapter), flush=True)
    return session


def live(args):
    import device_eval

    device_eval.check_device()
    root = Path("local_device", args.name)
    if root.exists():
        raise FileExistsError(root)
    log = Path("runs", args.name)
    log.mkdir(exist_ok=False)
    (log / "settings.json").write_text(json.dumps(vars(args), indent=2))
    with modal.enable_output(), app.run():
        (log / "app.txt").write_text(app.app_id)
        session = connect(args)

        def policy(record):
            if args.readouts and args.split != "pip":
                record = device_eval.include_readouts(record)
            obs = (
                record
                if args.split == "pip"
                else observation(record, vision=args.vision)
            )
            start = time.monotonic()
            choice, confidence, stop = session.choose.remote(obs, 0, 0)
            info = {
                "index": candidates(obs["rows"]).index(choice),
                "confidence": confidence,
                "p_stop": stop,
                "image_bytes": len(obs.get("pixels") or b""),
                "seconds": time.monotonic() - start,
            }
            with (log / "actions.jsonl").open("a") as out:
                print(json.dumps(info), file=out)
            print(info, flush=True)
            return choice

        if args.split == "pip":
            import pip_smoke

            if args.pip_suite:
                for case in pip_smoke.GOALS:
                    print(
                        pip_smoke.main(
                            policy, root / case, vision=args.vision, case=case
                        )
                    )
            else:
                print(pip_smoke.main(policy, root, vision=args.vision))
        else:
            device_eval.evaluate(policy, split=args.split, output=root, score_stop=True)


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.set_defaults(size=MODEL_SIZE)
    p.add_argument("--adapter")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pixels", type=int, default=196608)
    p.add_argument("--lr", type=float, default=0.000003)
    p.add_argument("--vision", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--coordinates", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--review", action="store_true")
    p.add_argument("--readouts", action="store_true")
    p.add_argument("--full-state", action="store_true")
    p.add_argument("--action-state", action="store_true")
    p.add_argument("--numeric-context", action="store_true")
    p.add_argument("--keypad-progress", action="store_true")
    p.add_argument("--review-threshold", type=float, default=0.75)
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("--split", choices=("dev", "test", "pip"), default="dev")
    p.add_argument("--pip-suite", action="store_true")
    live(p.parse_args())
