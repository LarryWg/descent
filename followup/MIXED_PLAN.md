# Independent instruction check

This follow-up holds the frozen selector, prompt, hidden state, ridge penalty and zero cutoff fixed. It tests whether training with a wider range of Android requests improves the [first classifier](INTENT_RESULTS.md). No new action reaches a phone. Nothing here authorizes a tap or changes the chosen 8B weights.

## Before evaluation

Two separate workers each supplied 80 fresh English requests. Neither had access to the other's new cases or the classifier results while writing. One set has 40 requests to wait and 40 for immediate action. The other has 40 pairs, with both wordings of each underlying task. A different worker wrote 100 requests for training. I checked test counts and digests without reading the test requests before training. All three contributors used the same model family. This is a test of different authored language, with no real user traffic.

Count missed waits and unnecessary stops separately on each set. Count fully correct pairs. Report fixes and regressions compared with the first learned classifier under the same feature extraction. The two sets together contain 80 requests for immediate proposals and 80 requiring no proposal. Even zero observed misses would leave risk on unfamiliar language.

Train a fresh linear readout on 1,252 examples, including 618 wait requests. Use the original 256, the new 100 and 896 requests based on 448 distinct public AndroidControl training goals. The [mixture](intent_mix.py) modifies each public task in two ways. The generated language can be awkward or ambiguous. Public goals come from the filtered training split. No screen or target control enters this classifier.

Score both classifiers on the same forward pass. Revisit the original synthetic language cases and the cached screen proposals as exploratory diagnostics. On the 85 distinct public development goals that have human tap demonstrations, count how often each classifier would suppress the first proposal. A human tap in a demonstration is an imperfect proxy for the user's intended timing.

## Reproduce

Use the data prepared for [the first classifier](INTENT.md) and the frozen release. The first command checks the sizes, overlap, prompts and input digests. The second uses free credits if available, then incurs costs under the workspace's billing terms. It runs one L40S with a 128 second function timeout and no retries.

```sh
python -m followup.mixed_head
python -m followup.mixed_head --run repeat_mixed
```
