# Frozen local evaluation

An independently authored synthetic holdout of 36 English and Chinese
episodes, 42 screen states, and 20 requests where abstaining is correct. Two
refusals have no candidate actions, reported separately. The train/validation
JSONL files contain no exact holdout goal strings. App families can overlap.

`evaluate.py` accepts a pinned local Qwen3-0.6B MLX checkpoint, optionally
with a LoRA adapter trained on separate data. It uses deterministic greedy
decoding with thinking disabled and an equal token budget. Run the two arms
serially, after training has stopped:

```sh
python eval/evaluate.py --model "$LOCAL_MLX_MODEL" --output base.json
python eval/evaluate.py --model "$LOCAL_MLX_MODEL" --adapter "$ADAPTER" --output tuned.json
python eval/compare.py base.json tuned.json
```

The shared training prompt specifies a single capability or abstain but
does not explicitly spell out the JSON wrapper. For a sensitivity comparison,
run **both** arms again with `--explicit-json` and distinct filenames. Never
mix results between prompt conditions. The original run is a test of learned
protocol compliance, not intelligence in isolation.

Exact next-action choice scores all frozen states, even if an earlier state
failed. Simulated episode completion requires correct choices through the
whole path. Wrong or invalid responses do not progress the episode. No
arbitrary commands, files, device data, or apps are controlled. Diagnostic
mentions of offered IDs in refusals are reported independently of the strict
JSON parser and are not treated as executed actions.

Reported p50 and p95 measure warm, synchronous model calls on Mac MLX only.
They include prompt and decoding but not load time, Android UI, or speech.
They are not comparable to Skydive or physical Android latency. No release
or readiness decision should follow from this synthetic suite alone.

Syntax-only diagnostic for the shared training prompt: `python
eval/bare_diagnostic.py base.json` also accepts an exact bare ID or
exact bare `abstain`. It does not parse prose. This does not count as
contract conformance and should not replace either paired result.

## Version 0 observation

The model was trained on a letter plus two decimal digits for capability
IDs. This independently authored suite uses `x` plus three digits, so
it also stresses generalization to a changed opaque-ID encoding. In the
explicit-JSON run, 29 of the adapter's 32 invalid responses were JSON
objects naming a nonoffered ID; 3 were malformed. An invalid output is
not a correct refusal. Fewer parseable wrong-action proposals do not
establish a safety gain. Do not change this frozen fixture in place;
a format-matched follow-up would be a separately labeled diagnostic.
