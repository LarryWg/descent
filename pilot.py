"""Pip single-tap experiment on synthetic Android accessibility rows."""

import json
import random

TRAIN = [
    ("Clock", "Alarm", "Set my wake-up time"),
    ("Clock", "Timer", "Start a countdown"),
    ("Clock", "Stopwatch", "Time my run"),
    ("Clock", "World clock", "Check the time in Tokyo"),
    ("Settings", "Display", "Adjust brightness"),
    ("Settings", "Sound", "Change my ringtone"),
    ("Settings", "Battery", "Check remaining power"),
    ("Settings", "Network", "Connect to Wi-Fi"),
]
TEST = [
    ("Files", "Images", "Find a photo"),
    ("Files", "Audio", "Browse music"),
    ("Files", "Documents", "Find a PDF"),
    ("Files", "Videos", "Find a movie"),
    ("Phone", "Recents", "Check missed calls"),
    ("Phone", "Contacts", "Find a saved number"),
    ("Phone", "Keypad", "Enter a number manually"),
    ("Phone", "Favorites", "Show starred people"),
]
PREFIX = '{"tool":"do","mode":"act","tap":'


def examples(tasks, repeats, seed):
    rng = random.Random(seed)
    for _ in range(repeats):
        for app, target, goal in tasks:
            labels = [label for name, label, _ in tasks if name == app]
            rng.shuffle(labels)
            ids = rng.sample(range(1, 10), len(labels))
            rows = [
                [i, label, "button", "tap", [0, y, 1000, y + 100]]
                for y, (i, label) in enumerate(zip(ids, labels), start=1)
                for y in [y * 150]
            ]
            prompt = f"Goal: {goal}. App: {app}. Tap the best control by id. Rows [id,label,role,actions,bounds]: {json.dumps(rows)}"
            yield prompt, ids, labels.index(target)


def run():
    import io
    import tempfile
    import zipfile
    from pathlib import Path

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(42)
    name = "Qwen/Qwen2.5-1.5B-Instruct"
    revision = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    tok = AutoTokenizer.from_pretrained(name, revision=revision, padding_side="left")
    base = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, torch_dtype=torch.bfloat16
    ).cuda()
    model = get_peft_model(
        base,
        LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    model.config.use_cache = False

    def batch(items):
        prompts, choices, targets = zip(*items)
        texts = [
            tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            + PREFIX
            for p in prompts
        ]
        inputs = tok(texts, padding=True, return_tensors="pt").to("cuda")
        tokens = torch.tensor(
            [
                [tok.encode(str(i), add_special_tokens=False)[0] for i in row]
                for row in choices
            ],
            device="cuda",
        )
        return inputs, tokens, torch.tensor(targets, device="cuda")

    def scores(b):
        inputs, tokens, _ = b
        return model(**inputs, logits_to_keep=1).logits[:, -1].float().gather(1, tokens)

    held = list(examples(TEST, 8, 73))
    results = {"model": name, "revision": revision, "test_size": len(held)}
    output = io.BytesIO()

    @torch.no_grad()
    def evaluate(stage):
        model.eval()
        hits = []
        for i in range(0, len(held), 8):
            b = batch(held[i : i + 8])
            hits.extend((scores(b).argmax(1) == b[2]).tolist())
        results[stage] = hits
        print(stage, sum(hits), "/", len(hits), flush=True)
        if stage != "base":
            with tempfile.TemporaryDirectory() as folder:
                model.save_pretrained(folder)
                with zipfile.ZipFile(output, "a") as archive:
                    for path in Path(folder).glob("*"):
                        if path.is_file():
                            archive.write(path, stage + "/" + path.name)

    evaluate("base")
    for stage, seed, lr in [("sft", 11, 0.0001), ("rl", 12, 0.00001)]:
        model.train()
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=lr
        )
        data = list(examples(TRAIN, 24, seed))
        for i in range(0, len(data), 8):
            b = batch(data[i : i + 8])
            logits = scores(b)
            if stage == "sft":
                loss = torch.nn.functional.cross_entropy(logits, b[2])
            else:
                # Exact expected reward over the four allowed taps.
                reward = logits.softmax(1).gather(1, b[2][:, None])
                loss = -reward.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        evaluate(stage)
    return results, output.getvalue()


if __name__ == "__main__":
    from pathlib import Path

    results, adapters = run()
    Path("results.json").write_text(json.dumps(results, indent=2))
    Path("adapters.zip").write_bytes(adapters)
