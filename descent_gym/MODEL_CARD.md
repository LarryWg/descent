# Descent Gym | INT8 research models

These are offline English action scorers for narrow experiments. They have no device access, no execution loop outside a synthetic phone and no way to grant permission. **Keep them out of production.** Both propose actions after some requests to wait. A Stop can also mean a misunderstanding. Always verify the outcome separately.

Each release archive contains one specialist. The manifest's language field identifies it. Use a separate empty directory for each archive.

| Model | Language field | 4,096 simulated goals passed | Valid requests completed out of 1,024 | Unwanted actions out of 1,024 |
| --- | --- | ---: | ---: | ---: |
| Recovery | `order-tune-411` | 4,012 | 773 | 396 |
| Balanced | `balance` | 3,504 | 794 | 47 |

The last two columns are a separate paired test. The same 32 wording families occur on 32 different tasks each. They do not represent 1,024 independent ways of saying no. The original 4,096 tasks include both active and cancellation cases. In some of those cases the policy quits before the cancellation can arrive. See the [study and limitations](https://github.com/LarryWg/descent/blob/research/descent-gym/descent_gym/RESULTS.md) and the [source](https://github.com/LarryWg/descent/tree/research/descent-gym/descent_gym).

## Run locally

From an extracted archive with Python 3.11, install the runtime once, then run offline. The two JSON report paths must be new.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m descent_gym.replay . --count 4096
.venv/bin/python -m descent_gym.paired . paired.json
.venv/bin/python -m descent_gym.clock_transfer . timers.json
```

For one observation, run `python -m descent_gym.bridge .` with the environment active. It reads one JSON object per line and writes one proposal per line. This example uses an installed-app menu.

```json
{"app":"Pip launcher","goal":"Set a timer to 2 hours 4 minutes 9 seconds. Do not start it.","history":[],"rows":[[1,"Files","App","tap"],[2,"Clock","App","tap"]]}
```

An integer prediction names an existing row. A null prediction means no proposed action. Unsupported or blocked responses should end the attempt. The probabilities are uncalibrated. The bridge recognizes only the restricted arithmetic and timer interfaces used in this study. It cannot navigate arbitrary apps, read screenshots, answer general questions or complete an AndroidControl benchmark.

## Architecture and limits

- One 22,766,498-parameter graph combines a fine-tuned MiniLM text classifier and a 16,225-parameter action scorer. The action scorer uses visible control labels, pane types, matched words, parsed numbers, remembered key presses and a short list of labeled values. The experimentation code supplies a structured screen. The model does not learn to read raw pixels.
- Training after the public MiniLM checkpoint used synthetic requests, tasks and on-policy examples. The simulator teacher can inspect hidden state. Inference gets only the user request, the frame and its memory. No AndroidControl training rows or navigation weights enter this release.
- `model.int8.onnx` includes the request filter. `actions.int8.onnx` is an extracted copy of the scoring branch for reuse in a single bound session. It has no request filter on its own. Use `Policy.start` with the actual first request, close the session on interruption and never reuse it across requests. Keep independent permission, target, edit, focus and outcome checks.
- The optional `activity.int8.onnx` is a separate 961-parameter exercise on synthetic tabs with a selected label and one start or pause control. It has a strict parser and no learned consent check. It is excluded from the main graph count. An app picker and the general Android model used in the local pilot are outside this package.
- The release graphs use dynamic INT8 quantization. Tokenization, string matching and generating features remain host operations. Runtime tests used CPU ONNX Runtime. No hardware phone latency or battery claim is supported.
- Inputs and outputs stay in the process when you run the included inference programs. Use invented inputs. Screen labels and remembered values are untrusted data. This package does not provide authorization, execution or secure storage.

The public backbone, modifications and upstream license are described in `NOTICE.txt` and `LICENSE-MiniLM.txt`. Verify archive checksums against the release before extraction. Hashes inside an archive alone cannot authenticate it.
