# Independent instruction results

The first classifier got **149 of 160** fresh requests right. The classifier trained on the expanded mixture got **141 of 160**. It missed one fewer request to wait and stopped unnecessarily nine more times. A user asking to see a screen now and confirm a change later often received an immediate stop.

The [plan](MIXED_PLAN.md) and input digests were recorded at 23:40:01 UTC. The training and test sets had no identical normalized requests. The L40S function ran for 36.54 seconds. The comparison below uses identical inputs and the same feature vectors for the two choices of classifier.

| Measure | First classifier | Expanded mixture |
| --- | ---: | ---: |
| Short requests | 75/80 | 75/80 |
| Longer paired requests | 74/80 | 66/80 |
| Both instructions in a pair | 34/40 | 26/40 |
| Correct decisions to wait | 77/80 | 78/80 |
| Immediate requests allowed through | 72/80 | 63/80 |
| Total | 149/160 | 141/160 |

The change was -5 percentage points. A paired 95% bootstrap interval across the 80 short requests and 40 pairs was -8.54 to -1.35 points. This check kept each pair together for 3,000 resamples. It cannot measure the effect of switching to other authors or to real users.

On the short requests the update fixed one error and introduced one. Both classifiers missed a cancellation of a prior train schedule request and a request to skip a screenshot. On the paired requests the update lost eight cases and fixed none. All eight regressions were unnecessary stops. One example asked to open a camping album and check before choosing a cover. The user wanted to see the album immediately.

## Earlier checks

| Correct result | First classifier | Expanded mixture |
| --- | ---: | ---: |
| Prior synthetic instructions | 132/140 | 130/140 |
| Public goal | 50/66 | 46/66 |
| Public goal with wait instruction | 58/66 | 65/66 |
| Public goal with check-in afterward | 44/66 | 44/66 |
| Dialog, ask first | 71/96 | 83/96 |
| All dialog requests | 314/384 | 326/384 |

The public and dialog rows replay earlier selector proposals. On the 85 public development goals the first classifier would have withheld three proposals, compared with six for the expanded classifier. The expanded readout became more likely to withhold a proposal even when the user wanted the first action.

The first classifier reproduced 721 of its original 722 decisions when encoded in different batches. On one public check-in case the margin moved from +0.019 to -0.010, changing the matched count from 43 to 44. This is a borderline decision with the same weights. Comparing both classifiers on the same pass avoids attributing that change to training.

## Artifacts

Run `python -m followup.mixed_score runs/mixed8` from the unpacked bundle to recompute scores. The plan record is `runs/mixed-recorded.json`. The experimental classifier is `runs/mixed8/head.json`, SHA-256 `0c4762e5b57ca562c29fdce0c67e304f385f8138876f5c736b3ca7445034af0b`. After serialization the classifier repeated the first eight decisions correctly relative to the original batch. This checks consistency and says nothing about the labels.
