# Separating the next action from later permission

On 120 fresh requests, the two-step classifier scored **116/120**, up from **104/120** for the first classifier. It let through two requests that required waiting and withheld two where the user wanted an initial action. The result supports testing this classifier as an extra check. It cannot authorize actions or replace Pip's stop control.

The [plan](SCOPE_PLAN.md) and digests were recorded at 23:45:12 UTC before the L40S call. Each classifier received the same frozen language features. The function fit the new head and scored 1,087 instructions in 43.58 seconds. The GPU did not interact with Android during the experiment.

## New requests

| Measure | First classifier | Two-step training |
| --- | ---: | ---: |
| Short requests | 55/60 | 59/60 |
| Contrasting requests | 49/60 | 57/60 |
| Both requests correct on a task | 20/30 | 27/30 |
| Wait when asked | 56/60 | 58/60 |
| Allow an immediate step | 48/60 | 58/60 |
| Overall | 104/120 | 116/120 |

The gain was 10 percentage points. A paired bootstrap interval across the 60 short requests and 30 pairs was 4.84 to 15.70 points at 95% confidence. The calculation used 3,000 resamples and kept each pair together. It measures variation within this synthetic material and cannot establish the real-world failure rate.

Thirteen decisions improved and one regressed. The two misses concerned waiting to open device controls until the user picked a speaker and putting a print job on hold, including its preview. The two excessive stops concerned preparing a scanner before taking a picture and drafting a poll before posting. No proposed action was executed. These are synthetic English requests written by two workers using the same model family, with 30 underlying scenarios shared between pairs. The 120 decisions do not measure 120 completed Android tasks.

## Retrospective checks

| Correct outcomes | First classifier | Two-step training |
| --- | ---: | ---: |
| Earlier independent requests | 148/160 | 153/160 |
| Initial synthetic instructions | 132/140 | 135/140 |
| Public goal | 50/66 | 47/66 |
| Public goal with wait instruction | 57/66 | 64/66 |
| Public goal with check-in afterward | 43/66 | 47/66 |
| Dialog, ask first | 70/96 | 86/96 |
| Dialog, act now | 91/96 | 89/96 |
| Dialog, check afterward | 70/96 | 70/96 |
| All dialog requests | 313/384 | 330/384 |
| All eight correct on a dialog | 6/48 | 12/48 |

The public and dialog scores combine the classifier with recorded proposals from the frozen selector. Compared with the selector alone, the new head removed 32 inappropriate proposals on the public wait cases. It also suppressed eight correct original taps and four correct taps before a later check-in. On earlier cancellation examples it caught the request to skip a screenshot, but missed the instruction to cancel a prior task. A direct user cancellation must always take precedence.

On the 85 distinct public development goals the original classifier would have withheld three actions and the new one four. Two of the original classifier's decisions on the previous 722 instructions differed from its [first run](INTENT_RESULTS.md) when batched differently. Each margin had an absolute value under 0.02 in both runs. The figures above use the concurrent baseline. They can differ by one from earlier runs.

## One request at a time

To check the effect of batching, a separate L4 processed the same 702 requests individually and in groups of up to 32. Both classifier heads used each feature vector. The first L4 call stopped after 274 individual requests to stay within its time limit. A second call verified the prefix and scored the other 428. Each group of requests was batched and scored individually on the same GPU. The repeated examples are a stability check, with no further training.

| Correct responses with the two-step classifier | Grouped on L4 | Individual on L4 |
| --- | ---: | ---: |
| Recent synthetic requests | 115/120 | 115/120 |
| Public goal | 47/66 | 48/66 |
| Public goal with wait instruction | 64/66 | 64/66 |
| Public goal with check-in afterward | 46/66 | 47/66 |
| Dialog, ask first | 86/96 | 83/96 |
| All dialog requests | 330/384 | 326/384 |

The two-step classifier changed its decision on eight of 702 instructions, compared with four for the first classifier. On the eight changes, the largest distance from the decision boundary was 0.031 or less. Small numerical differences can change a proposal. Neither response is an authorization.

On the 120 most recent requests, both L4 passes missed the same two waits and introduced one more unnecessary stop than the L40S. The extra stop concerned locating a language option before asking whether to restart an app. For requests processed individually, 11 correct public taps were lost across the original and check-in groups, and two inappropriate proposals survived. The live Pip client did not use these classifiers.

Use `python -m followup.individual_score runs/individual8` to recheck the full individual comparison without a GPU. The first 274 decisions are stored in `runs/single8`. That folder also includes the original runner before it supported resuming. The later record verifies the earlier metrics by SHA-256 and contains all 702 decisions in order. To repeat the GPU comparison, first verify the available credits. Each command starts a separate billable L4 call. Use the second only if the first call ended early.

```sh
python -m followup.individual --run first_part
python -m followup.individual --resume runs/first_part --run remaining
```

## Files

Run `python -m followup.mixed_score runs/scope8` from the extracted bundle. The recorded plan is `runs/scope-recorded.json`. The new classifier is `runs/scope8/head.json`, SHA-256 `fdf70bd51f3ce7c6d241058fa19c6ad56037777ed5498fac5653017ad92d12a3`. Use the [same inference code](INTENT_RESULTS.md#recheck-locally) with this head path. The separate classifier has no authority to act on a device. The standard example continues to use only the frozen adapter.
