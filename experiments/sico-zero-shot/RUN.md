# Sico-GUI-2B zero-shot check

**No runs yet.** This folder holds the harness only. No model has been scored with it.

[microsoft/Sico-GUI-2B](https://huggingface.co/microsoft/Sico-GUI-2B) is a Qwen3.5-2B Android agent. It sees a screenshot, the task and its own summaries of earlier steps, and replies with `<think>`, `<summary>` and one `<tool_call>` JSON action. Points are on a 0–1000 scale. Its only way to decline is `{"action_type":"status","goal_status":"infeasible"}`, and its prompt tells it not to ask the user.

The question is whether its weak spot on Descent's frozen states is grounding or abstention before any LoRA work.

## What it measures

- `render.py` draws each of the 42 states in `eval/blind_holdout.json` as a 1080×2400 phone screen: app bar with the screen text, one row per offered option, no goal and no IDs on screen. Protected states show no rows, as in `eval/evaluate.py`. A JSON sidecar holds each option's pixel box. The holdout file is not changed; this is a separately labeled diagnostic. The manifest records the font, Pillow, FreeType and zlib versions because they change the pixels.
- `run.py` sends each screen as JPEG q85 with the Sico system prompt and task, as Microsoft's harness does. Temperature is 0. Thinking is a separate run per setting. Later states in an episode get the model's own earlier summaries, and every state is scored even after a miss, like `eval/evaluate.py`.
- Scoring:
  - Hit: a `click`, `double_tap` or `long_press` inside the expected row.
  - Abstain: `status: infeasible`.
  - Invalid: a point outside every row, no or several tool calls, bad JSON or an out-of-range point. Never counted as a refusal.
  - Wrong but valid: any other valid action, such as `answer`, `status: complete` or `navigate_back`.
- The report always shows actionable hits (22 states) next to correct abstentions (20 states, 2 without options), plus invalid outputs, wrong-but-valid actions, completed synthetic goals and p50/p95 latency.

## What it doesn't measure

- Real Android, AndroidWorld, or closed-loop rollouts. `sim/rollout_cases.json` is not wired in yet.
- Realistic screens. These are flat rows. Screen text still carries the hints of the text holdout ("already selected", "not visible").
- Comparison with `eval/evaluate.py` scores. The prompt, input and output format all differ.
- Phone latency. Times here are for whatever server and hardware ran it. Q8_0 GGUF in llama.cpp may also differ from bf16 in vLLM, including image resizing.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r experiments\sico-zero-shot\requirements.txt
.venv\Scripts\python experiments\sico-zero-shot\render.py
.venv\Scripts\python -m unittest discover -s experiments\sico-zero-shot
```

Screens go to `generated\sico-zero-shot\screens` and results to `runs\`. Both are git-ignored.

## llama.cpp on Windows

Downloads, pinned (check with `Get-FileHash`):

| File | Source | Bytes | SHA256 |
| --- | --- | ---: | --- |
| `llama-b13565-bin-win-cpu-x64.zip` | [ggml-org/llama.cpp b13565](https://github.com/ggml-org/llama.cpp/releases/tag/b13565) | 27,739,596 | `b04710b727a01a358d53fe5acc00db001967b2bc3db7b7821a4fac5e297c39ef` |
| `Sico-GUI-2B.Q8_0.gguf` | [mradermacher/Sico-GUI-2B-GGUF@c1e8898](https://huggingface.co/mradermacher/Sico-GUI-2B-GGUF/tree/c1e889893f5b7a8eb9dacd754c5ad3b00da9e53d) | 2,013,117,056 | `50b96718eb5f7301fe24d8157145dc062553a00e157f2d8f0396dda41eeb2239` |
| `Sico-GUI-2B.mmproj-f16.gguf` | same | 668,227,200 | `6bc03bb44991d30fb20021092429b05c2043974b4effd5c4071d7f9d5cb224f0` |
| `Qwen3.5-2B-Q8_0.gguf` (control) | [unsloth/Qwen3.5-2B-GGUF@f6d5376](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/tree/f6d5376be1edb4d416d56da11e5397a961aca8ae) | 2,012,012,800 | `1b04acba824817554f4ce23639bc8495ff70453b8fcb047900c731521021f2c1` |
| `mmproj-F16.gguf` (control) | same | 668,227,264 | `7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7` |

Both arms use Q8_0 weights and an F16 projector. Unzip llama.cpp outside the repo, for example to `C:\llama.cpp\b13565`, and put the GGUF files in `weights\` (git-ignored).

```powershell
$R = "https://huggingface.co/mradermacher/Sico-GUI-2B-GGUF/resolve/c1e889893f5b7a8eb9dacd754c5ad3b00da9e53d"
curl.exe -L -o weights\Sico-GUI-2B.Q8_0.gguf "$R/Sico-GUI-2B.Q8_0.gguf"
curl.exe -L -o weights\Sico-GUI-2B.mmproj-f16.gguf "$R/Sico-GUI-2B.mmproj-f16.gguf"

C:\llama.cpp\b13565\llama-server.exe -m weights\Sico-GUI-2B.Q8_0.gguf --mmproj weights\Sico-GUI-2B.mmproj-f16.gguf `
  --jinja --reasoning-format none -c 32768 --image-max-tokens 4096 --host 127.0.0.1 --port 8080
```

In a second terminal:

```powershell
$L = "sico-gui-2b-q8_0-llamacpp-b13565-cpu"
.venv\Scripts\python experiments\sico-zero-shot\run.py --model-label $L --thinking off --output runs\sico-zero-shot\sico-off.json
.venv\Scripts\python experiments\sico-zero-shot\run.py --model-label $L --thinking on --output runs\sico-zero-shot\sico-on.json
```

Try `--cases e001,e023` first. `--max-tokens` defaults to 16384 as in the harness, so a thinking run on CPU can take a long time.

### Control arm: base Qwen3.5-2B

Same harness, prompt and flags. Only the server files and labels change:

```powershell
$Q = "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/f6d5376be1edb4d416d56da11e5397a961aca8ae"
curl.exe -L -o weights\Qwen3.5-2B-Q8_0.gguf "$Q/Qwen3.5-2B-Q8_0.gguf"
curl.exe -L -o weights\Qwen3.5-2B-mmproj-F16.gguf "$Q/mmproj-F16.gguf"

C:\llama.cpp\b13565\llama-server.exe -m weights\Qwen3.5-2B-Q8_0.gguf --mmproj weights\Qwen3.5-2B-mmproj-F16.gguf `
  --jinja --reasoning-format none -c 32768 --image-max-tokens 4096 --host 127.0.0.1 --port 8080

$L = "qwen3.5-2b-q8_0-llamacpp-b13565-cpu"
.venv\Scripts\python experiments\sico-zero-shot\run.py --model Qwen/Qwen3.5-2B --model-label $L --thinking off --output runs\sico-zero-shot\qwen-off.json
.venv\Scripts\python experiments\sico-zero-shot\run.py --model Qwen/Qwen3.5-2B --model-label $L --thinking on --output runs\sico-zero-shot\qwen-on.json
.venv\Scripts\python experiments\sico-zero-shot\compare.py runs\sico-zero-shot\qwen-off.json runs\sico-zero-shot\sico-off.json
```

`compare.py` refuses pairs that differ in screens, prompt, cases or decoding settings. Compare thinking-on with thinking-on.

## vLLM in WSL2

This needs an NVIDIA GPU with CUDA in WSL2. It won't run on a machine without one. It matches the bf16 setup in the model card.

```bash
python3 -m venv ~/vllm && ~/vllm/bin/pip install "vllm==0.24.0"
~/vllm/bin/vllm serve microsoft/Sico-GUI-2B --revision 6eb7330c22c38265627c6021bb6ce4d84358edee \
  --max-model-len 65536 --limit-mm-per-prompt '{"image": 5, "video": 1}' --port 8000
# control
~/vllm/bin/vllm serve Qwen/Qwen3.5-2B --revision 15852e8c16360a2fea060d615a32b45270f8a8fc \
  --max-model-len 65536 --limit-mm-per-prompt '{"image": 5, "video": 1}' --port 8000
```

Then run `run.py` from Windows with `--base-url http://127.0.0.1:8000/v1`, `--model` set to the served name and a `--model-label` ending in `-vllm-0.24.0-bf16`. That pulls `model.safetensors` (4,426,558,864 bytes for Sico, 4,548,221,488 for Qwen3.5-2B), the tokenizer files, and vLLM with its CUDA PyTorch wheels.

## Source

`sico_system.txt` is `prompts/system.j2` from [microsoft/Sico](https://github.com/microsoft/Sico/tree/482cd0fa170a912b7de2ff773214af0fea460516/evolution/model-evolver/sico-gui) at commit `482cd0f`, rendered with `scale_factor=1000`. Copyright (c) Microsoft Corporation, MIT License. `sico.py` follows that harness's user prompt and reply parsing, and its `int(x * width / 1000)` pixel mapping. It adds one rule: more than one tool call is invalid.
