# Local SFT pilot

**Result: hold the adapter.** On the matched explicit-JSON condition, the base completed 5 of 16 simulated goals; the adapter completed 1. Correct refusals fell from 5 of 20 to 0. The adapter's lower count of valid false choices reflects 32 invalid replies, not a safety improvement.

- **Training:** 756 generated EN/ZH examples, 156 validation examples from separate app families. Qwen3-0.6B MLX 4-bit with a rank-8 adapter, 256 minibatches / 128 optimizer updates. No RL. See [model and data digests](run_manifest.json) and [numeric training trace](training_metrics.json).
- **Evaluation:** 36 synthetic episodes, 42 frozen observations. Both arms use the same local checkpoint, prompt, greedy decoding, and 32-token cap. [Primary paired report](paired.json), [original-prompt report](original-paired.json), and [protocol](../eval/EVAL.md).
- **Diagnosis:** 29 of the adapter's 32 invalid replies in the primary run were valid JSON containing an ID that was not in the offered list. Training used one letter and two digits; the frozen challenge used `x` and three digits. This stresses target ID copying. It does not isolate semantic capability from output representation.
- **Timing and limits:** Warm synchronous model calls on one Apple M5, not Android device latency, speech or verified task execution. No comparable Skydive run. The MLX training adapter is not an Android model release.

The shared training prompt without explicit JSON was also measured: both arms completed 0/16 simulated goals; the base had 42 invalid outputs, the adapter 30. Do not mix prompt conditions when calculating gains. Do not reuse these published cases as blind data for future tuned checkpoints.

## Closed-loop simulator

A separate 28-case run actually advanced a deterministic simulator after each allowed choice, with independent state checks. The base verified 6/12 goals and refused 3/12 negated or unsupported requests correctly. The adapter verified 1/12 goals and refused 0/12 correctly. See [paired evidence](rollout-paired.json). Both runs passed the two harness-level Stop checks and never reported verified completion with the clock tick withheld. This is not live Android execution. The regression also appeared with compact two-digit IDs, so ID width alone does not explain it.

## Benchmark metadata caveat

The first frozen replay rendered a synthetic package name from the scenario family, exposing hints such as a refusal category. Its numbers are useful as published diagnostics, not as a clean generalization estimate. The independent closed-loop run derives app identity from the current simulated screen. The [slot experiment](v2/RUN.md) uses visible app metadata on a fresh fixture and tests that hidden labels cannot enter the prompt.
