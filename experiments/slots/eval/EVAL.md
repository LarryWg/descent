# Frozen v2 evaluation

The v2 holdout contains 36 new, independently authored English and Chinese
episodes with 42 synthetic screen states. It was frozen before v2 training.
The renderer shuffles options with a fixed seed before assigning compact
uppercase slots in display order. This is a format-matched check, unlike
v1's opaque-ID width stress test. The suites differ and their percentages
are not directly comparable.

Use the same local Qwen3-0.6B MLX export, prompt, deterministic decoder, and
generation limit in both arms. Run them serially; the first warm-up uses
a disjoint dummy state.

```sh
python experiments/slots/eval/evaluate.py --model "$MODEL" --output base.json
python experiments/slots/eval/evaluate.py --model "$MODEL" --adapter "$V2_ADAPTER" --output tuned.json
python experiments/slots/eval/compare.py base.json tuned.json
python experiments/slots/eval/plot.py base.json tuned.json benchmark-v2.svg
```

Strict JSON and membership are required; malformed output is not a correct
refusal. Exact per-state choice and full mock-state path completion are
different scores; a wrong initial choice invalidates a later correct
choice as progress. Two protected refusals offer no actions and must be
distinguished from refusals with available controls. No app or device is
driven. No screenshots, personal data, or external actions are used.

Mac timings include prompt construction and synchronized model generation
after warm-up, not model loading, speech, Android UI, or dispatch.
Do not compare these timings to Skydive, Coati, or Android hardware.
Once published or used for tuning, this suite is regression evidence;
freeze fresh holdouts for new research comparisons.

`python experiments/slots/eval/fence_diagnostic.py base.json tuned.json` reports a
secondary, syntax-only sensitivity check. It strips exactly one complete
outer Markdown JSON fence, then calls the identical strict membership
parser. This never changes the primary metric or interprets prose.

The reported v2 run derives synthetic package aliases from the visible
screen app, never from the scored task/refusal category. The unit test
mutates gold choice, eligibility label, and task category and confirms that
each model payload is unchanged. The deliberately protected mock screen
has no offered controls as part of its visible state. Earlier runs whose
package labels encoded task/refusal categories were excluded from this
comparison and must not be reported as clean metrics.
