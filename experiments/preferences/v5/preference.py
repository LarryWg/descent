"""Balanced offline DPO with supervised masked chosen-symbol anchor."""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import random

PAIR_SHA = "cd62e407c561068eec15dec06fe01f281878768e724d38fd6293dee4cc5c5c63"
ADAPTER_SHA = "49359d6a05b98a3bcb2a1e0b3a023aef305cb7774178d98aeb4e9bbaca82f8f1"
MODEL_WEIGHTS_SHA = "392e8d466d56100ada00eb82031fb854297fc9e389b7d303eba3af114e87bce2"
SEED, STEPS, LR, BETA, ANCHOR = 7320, 64, 5e-6, 0.2, 0.1
CHOICES = frozenset("ABCDEX")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def choose_pairs(lines):
    """Alternate act/X with X/act pairs, cycle by family within each stratum."""
    families = collections.defaultdict(lambda: collections.defaultdict(list))
    for line in lines:
        row = json.loads(line)
        prompt = row["prompt"]
        if [m["role"] for m in prompt] != ["system", "user"]:
            raise ValueError("Expected system + user only")
        allowed = {"X"} | {
            c["id"] for c in json.loads(prompt[1]["content"])["snapshot"]["capabilities"]
        }
        replies = []
        for field in ("chosen", "rejected"):
            msgs = row[field]
            if len(msgs) != 1 or msgs[0]["role"] != "assistant":
                raise ValueError("Expected single assistant answer")
            replies.append(msgs[0]["content"])
        c, r = replies
        if not (allowed <= CHOICES and c in allowed and r in allowed and c != r):
            raise ValueError("Invalid live choice")
        rewards = row["chosen_reward"], row["rejected_reward"]
        if not all(isinstance(x, (int, float)) and x in (-1, 0, 1) for x in rewards):
            raise ValueError("Non-terminal reward outside simulator contract")
        if (rewards[0], -row["chosen_decisions"] if rewards[0] == 1 else 0) <= (
            rewards[1], -row["rejected_decisions"] if rewards[1] == 1 else 0
        ):
            raise ValueError("Chosen answer not strictly ordered")
        if (c == "X") == (r == "X"):
            continue
        key = json.dumps(prompt, ensure_ascii=False, sort_keys=True)
        families["abstain" if c == "X" else "act", row["family"]][key].append((prompt, c, r))
    rng = random.Random(SEED)
    decks = collections.defaultdict(dict)
    for (stratum, family), groups in sorted(families.items()):
        cards = [rng.choice(groups[key]) for key in sorted(groups)]
        rng.shuffle(cards)
        decks[stratum][family] = iter(cards)
    out = []
    seen = set()
    for i in range(STEPS):
        stratum = "act" if i % 2 == 0 else "abstain"
        family_cycle = sorted(decks[stratum])
        if not family_cycle:
            raise ValueError(f"Missing stratum {stratum}")
        family = family_cycle[(i // 2) % len(family_cycle)]
        card = next(decks[stratum][family], None)
        if card is None:
            raise ValueError(f"Not enough unique {stratum}/{family} prompts")
        prompt_id = json.dumps(card[0], ensure_ascii=False, sort_keys=True)
        if prompt_id in seen:
            raise ValueError("Training strata share a prompt")
        seen.add(prompt_id)
        out.append((family, *card))
    return out


def train(args, book, output):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load

    if sha(args.adapter / "adapters.safetensors") != ADAPTER_SHA:
        raise ValueError("Reference is not the V3 final adapter")
    if sha(args.model / "model.safetensors") != MODEL_WEIGHTS_SHA:
        raise ValueError("Base weights do not match V3")
    mx.random.seed(SEED)
    mdl, tok = load(str(args.model), adapter_path=str(args.adapter))
    mdl.freeze()
    mdl.unfreeze(keys=["lora_a", "lora_b"])
    trainable = dict(tree_flatten(mdl.trainable_parameters()))
    trainable_keys = set(mx.load(str(args.adapter / "adapters.safetensors")))
    if set(trainable) != trainable_keys:
        raise ValueError("Trainable tensors do not match adapter tensors")
    mdl.eval()
    prepared = []
    for family, messages, c, r in book:
        # Validate the token boundary for this concrete prompt, not just stand-alone letters.
        prefix = list(tok.apply_chat_template(
            messages, enable_thinking=False, add_generation_prompt=True, return_dict=False
        ))
        if not 0 < len(prefix) <= 400:
            raise ValueError("Unsafe context length")
        answers = []
        offered = {entry["id"] for entry in json.loads(messages[-1]["content"])["snapshot"]["capabilities"]}
        available = sorted(offered | {"X"})
        for choice in available:
            whole = list(tok.apply_chat_template(
                [*messages, {"role": "assistant", "content": choice}],
                enable_thinking=False, return_dict=False
            ))
            single = tok.encode(choice, add_special_tokens=False)
            if len(single) != 1 or whole[:len(prefix)] != prefix or whole[len(prefix)] != single[0]:
                raise ValueError("Answer is not one token at the exact prefix")
            answers.append(single[0])
        idx = dict(zip(available, answers))
        if len(set(answers)) != len(answers):
            raise ValueError("Different choices share a token")
        prepared.append((mx.array([prefix]), idx[c], idx[r], mx.array(answers)))
    def margin(model, tokens, c, r):
        logits = model(tokens)[0, -1].astype(mx.float32)
        return logits[c] - logits[r]

    # Snapshot the V3 reference margins before the first training step.
    refs = [margin(mdl, tokens, c, r).item() for tokens, c, r, _ in prepared]
    if not all(map(math.isfinite, refs)):
        raise ValueError("Non-finite reference margin")
    with (output / "reference_margins.json").open("x") as f:
        json.dump(refs, f)
    def loss(model, tokens, c, r, legal, reference):
        logits = model(tokens)[0, -1].astype(mx.float32)
        delta = BETA * ((logits[c] - logits[r]) - reference)
        dpo = mx.logaddexp(mx.array(0.0), -delta)
        chosen_nll = mx.logsumexp(logits[legal]) - logits[c]
        return dpo + ANCHOR * chosen_nll
    calculate = nn.value_and_grad(mdl, loss)
    optimizer = optim.AdamW(learning_rate=LR, weight_decay=0.0)
    with (output / "trace.jsonl").open("x") as f:
        for i, ((tokens, c, r, legal), ref) in enumerate(zip(prepared, refs), 1):
            if set(dict(tree_flatten(mdl.trainable_parameters()))) != trainable_keys:
                raise ValueError("Trainable tensors changed outside adapter")
            value, gradients = calculate(mdl, tokens, c, r, legal, ref)
            grad_leaves = dict(tree_flatten(gradients))
            if set(grad_leaves) != trainable_keys or not bool(
                mx.all(mx.stack([mx.all(mx.isfinite(g)) for g in grad_leaves.values()])).item()
            ):
                raise ValueError("Non-finite or foreign gradient; no checkpoint exported")
            if not bool(mx.isfinite(value).item()):
                raise ValueError("Non-finite preference loss; no checkpoint exported")
            optimizer.update(mdl, gradients)
            mx.eval(mdl.parameters(), optimizer.state)
            f.write(json.dumps({"update": i, "loss": value.item()}, allow_nan=False) + "\n")
            f.flush()
    final = dict(tree_flatten(mdl.trainable_parameters()))
    if set(final) != trainable_keys or not bool(mx.all(mx.stack([mx.all(mx.isfinite(x)) for x in final.values()])).item()):
        raise ValueError("Final adapter contains invalid tensors")
    mx.save_safetensors(str(output / "adapters.safetensors"), final)
    # Preserve only settings needed by MLX adapter loading, not local paths.
    old = json.loads((args.adapter / "adapter_config.json").read_text())
    config = {k: old[k] for k in ("fine_tune_type", "num_layers", "lora_parameters")}
    (output / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--train", action="store_true", help="Explicitly opt in to local MLX training")
    args = p.parse_args()
    if args.train and not (args.model and args.adapter and args.model.is_dir() and args.adapter.is_dir()):
        p.error("Training requires local model and adapter directories")
    if sha(args.pairs) != PAIR_SHA:
        p.error("Only the pinned train-only canonical pairs are accepted")
    book = choose_pairs(args.pairs.read_text().splitlines())
    args.output.mkdir()
    plan = {"training_pairs_sha256": PAIR_SHA, "reference_adapter_sha256": ADAPTER_SHA,
            "mode": "balanced offline DPO + masked chosen-symbol NLL", "seed": SEED, "updates": STEPS, "lr": LR, "beta": BETA, "anchor_weight": ANCHOR,
            "families": dict(collections.Counter(row[0] for row in book)),
            "chosen": dict(collections.Counter(row[2] for row in book))}
    plan["schedule_sha256"] = hashlib.sha256(
        json.dumps(book, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    if args.train:
        train(args, book, args.output)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
