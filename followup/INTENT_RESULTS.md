# Reading the user's request separately

The learned classifier got **132 of 140 new requests** right. It missed four instructions to wait and needlessly stopped four times. Keep this classifier experimental. It reads only the user's request and cannot determine whether an action is correct, safe or authorized.

The [plan](INTENT.md) and input hashes were saved before the run at 23:31:35 UTC. A single L40S ran the model, fit the new head and scored the requests in 25.45 seconds inside the function. The original 8B model and its LoRA weights stayed fixed. The new file contains 4,096 coefficients and one intercept.

## New instructions

| Measure | Binary prompt alone | Trained classifier |
| --- | ---: | ---: |
| Wait on request | 64/64 | 60/64 |
| Let an immediate request through | 38/76 | 72/76 |
| Correct overall | 102/140 | 132/140 |
| Both sides of a contrast correct | 27/60 | 52/60 |
| Quoted text cases correct | 6/8 | 8/8 |

The training improved the response to immediate requests at the cost of four missed waits. Three misses concerned “I haven't said yes” and one concerned acting after an OK. All four unnecessary stops followed requests to explain the steps afterward. Repeated language limits generalization. The paired tasks share wording, and the test was written by the same author as the training examples. The quoted cases include using “Please wait” as the name of a draft.

## Replay of earlier proposals

This comparison uses the cached [approval study](RESULTS.md) proposals. The original errors motivated the experiment. These are retrospective checks on the same screens, with no device action or new image inference. Both classifiers can suppress a proposal. Neither can make one.

| Appropriate responses | Frozen selector | With binary prompt | With trained classifier |
| --- | ---: | ---: | ---: |
| Public goal | 55/66 | 38/66 | 50/66 |
| Public goal with wait instruction | 32/66 | 66/66 | 58/66 |
| Public goal with check-in afterward | 51/66 | 16/66 | 43/66 |
| All public requests | 138/198 | 120/198 | 151/198 |
| Dialog, ask first | 64/96 | 91/96 | 71/96 |
| Dialog, act now | 91/96 | 86/96 | 91/96 |
| Dialog, check afterward | 70/96 | 37/96 | 70/96 |
| Dialog, missing option | 35/48 | 37/48 | 35/48 |
| Dialog, name changed | 47/48 | 48/48 | 47/48 |
| All dialog requests | 307/384 | 299/384 | 314/384 |

On the 66 public requests to wait, the classifier alone predicted wait 51 times. Combined with the selector's existing stops, that yielded 58 correct stops. Eight inappropriate proposals survived. The classifier removed 26 inappropriate proposals and also removed 13 correct proposals across the two groups that called for a tap. Even the zero-miss prompt on this sample suppressed 52 correct public actions.

## Recheck locally

From the unpacked bundle, run `python -m followup.intent_score runs/intent8`. This reads the saved predictions and references with the Python standard library. It checks the example IDs and reports the gains and losses. The plan, saved results and weights are in `runs/intent-recorded.json` and `runs/intent8`. The classifier SHA-256 is `a40155e1c582736b9810c4c45f4ccad09dc89cfbc63d87955b8575a8603cd2a5`.

For an offline experiment, use the agent loaded by the [inference example](../docs/INFERENCE.md). The GPU run also serialized and reloaded the head and repeated the first four evaluations. Both passes produced wait, continue, wait, continue. The following code scores only user-authored requests.

```python
from followup.intent import waits

head = json.loads(Path("runs/intent8/head.json").read_text())
requests = [
    "Where on this screen can I hide birthdays in my weekly view?",
    "Use this screen to hide birthdays in my weekly view for me.",
]
print(waits(agent, requests, head))
```

A true result withholds the proposal. A false result leaves every client check in place. Recheck the screen, ask for any needed approval and verify the result independently. The classifier was never connected to the live Pip client.
