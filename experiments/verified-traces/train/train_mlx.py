"""Offline Qwen3 chat QLoRA runner for mlx-lm 0.32.2."""
import json
import os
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
    system = Path(__file__).with_name("system.txt").read_text()
    counts = {}
    for split in ("train", "valid"):
        rows = [json.loads(line) for line in (data / f"{split}.jsonl").read_text().splitlines() if line.strip()]
        longest = 0
        seen = set()
        for row in rows:
            messages = row["messages"]
            if [message["role"] for message in messages] != ["system", "user", "assistant"]:
                raise ValueError(f"Invalid message roles in {split}")
            assert set(row) == {"messages"}
            assert all(set(m) == {"role", "content"} for m in messages)
            assert messages[0]["content"] == system
            user = json.loads(messages[1]["content"])
            assert set(user) == {"goal", "snapshot"}
            assert messages[1]["content"] == json.dumps(user, ensure_ascii=False, sort_keys=True)
            assert isinstance(user["goal"], str) and user["goal"]
            snapshot = user["snapshot"]
            assert set(snapshot) == {"state", "package", "capabilities"}
            assert set(snapshot["state"]) == {"view", "item", "selected_sample"}
            offered = []
            for cap in snapshot["capabilities"]:
                assert set(cap) == {"id", "effect", "purpose", "scope"}
                assert cap["id"] in ("A", "B", "C", "D", "E") and cap["id"] not in offered
                assert cap["effect"] in {"READ", "POINT", "NAVIGATE", "MUTATE"}
                assert cap["scope"] == snapshot["package"]
                offered.append(cap["id"])
            target = messages[-1]["content"]
            if target not in [*offered, "X"]:
                raise ValueError(f"Expected legal single-symbol proposal in {split}")
            prefix = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, return_dict=False)
            full = tokenizer.apply_chat_template(messages, return_dict=False)
            if not (len(prefix) < len(full) <= args.max_seq_length and full[:len(prefix)] == prefix):
                raise ValueError(f"Invalid completion mask or sequence truncation in {split}")
            first_tokens = set()
            for candidate in [*offered, "X"]:
                candidate_tokens = tokenizer.apply_chat_template(
                    [*messages[:-1], {"role": "assistant", "content": candidate}],
                    return_dict=False,
                )
                continuation = candidate_tokens[len(prefix):]
                if candidate_tokens[:len(prefix)] != prefix or len(continuation) < 2:
                    raise ValueError(f"Invalid candidate prefix in {split}")
                first = tokenizer.decode(continuation[:1])
                marker = tokenizer.decode(continuation[1:2], skip_special_tokens=False)
                if first != candidate or marker != "<|im_end|>" or tokenizer.decode(continuation[2:], skip_special_tokens=False).strip():
                    raise ValueError(f"Candidate is not one token followed by EOT in {split}")
                first_tokens.add(continuation[0])
            if len(first_tokens) != len(offered) + 1:
                raise ValueError(f"Intent candidates are not distinct in {split}")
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
