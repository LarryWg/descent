"""Offline Qwen3 chat QLoRA runner for mlx-lm 0.32.2."""
import json
import os
import re
import sys
from pathlib import Path

from mlx_lm import lora
from mlx_lm.tokenizer_utils import TokenizerWrapper

original_template = TokenizerWrapper.apply_chat_template

def no_thinking(self, *args, **kwargs):
    kwargs.setdefault("enable_thinking", False)
    return original_template(self, *args, **kwargs)

TokenizerWrapper.apply_chat_template = no_thinking
original_datasets = lora.load_dataset

def checked_datasets(args, tokenizer):
    data = Path(args.data)
    if not data.is_dir() or not Path(args.model).is_dir() or args.test:
        raise ValueError("Use a local base and local train/dev; this runner never loads held-out evaluation.")
    if (data / "test.jsonl").exists():
        raise ValueError("Keep test.jsonl outside the training data directory")
    counts = {}
    for split in ("train", "valid"):
        rows = [json.loads(line) for line in (data / f"{split}.jsonl").read_text().splitlines() if line.strip()]
        longest = 0
        seen = set()
        for row in rows:
            messages = row["messages"]
            if [message["role"] for message in messages] != ["system", "user", "assistant"]:
                raise ValueError(f"Invalid message roles in {split}")
            target = messages[-1]["content"]
            shortlist = {cap["id"] for cap in json.loads(messages[1]["content"])["snapshot"]["capabilities"]}
            if not re.fullmatch(r"[A-EX]", target) or (target != "X" and target not in shortlist):
                raise ValueError(f"Expected one valid slot letter or X in {split}")
            full = tokenizer.apply_chat_template(messages, return_dict=False)
            prefix = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, return_dict=False)
            if not (len(prefix) < len(full) <= args.max_seq_length and full[:len(prefix)] == prefix):
                raise ValueError(f"Invalid completion mask or sequence truncation in {split}")
            key = (messages[0]["content"], messages[1]["content"])
            if key in seen:
                raise ValueError(f"Duplicate prompt in {split}")
            seen.add(key)
            longest = max(longest, len(full))
        counts[split] = (seen, longest)
    if counts["train"][0] & counts["valid"][0]:
        raise ValueError("Train/dev overlap")
    for k, (seen, longest) in counts.items():
        print(f"{k}: {len(seen)} rows; longest {longest} tokens", flush=True)
    return original_datasets(args, tokenizer)

lora.load_dataset = checked_datasets
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
if not {"--train", "--mask-prompt"}.issubset(sys.argv):
    raise SystemExit("--train and --mask-prompt are required")
lora.main()
