# Should Pip propose an action now?

Recorded before the GPU run. The Android selector's frozen evaluations remain closed. This experiment asks whether Pip can better distinguish guidance from immediate action when it reads the user's request separately. No phone receives a proposal.

The primary check counts failures to wait on 64 new requests and unnecessary stops on 76 requests to act. The [synthetic dataset](intent_data.py) holds out whole task names and sentence frames. It includes 60 contrasting pairs, 12 plain requests and eight examples with quoted text. Count pairs for which both sides are right. The same author designed the training and evaluation language. Repeated sentence frames mean the 140 requests are not independent samples of user behavior.

The secondary analysis replays the first frozen adapter's cached decisions on the [earlier study](RESULTS.md). Those errors motivated this experiment. Treat those results as retrospective. Evaluate all 66 original public instructions, 66 wait requests, 66 instructions to check in afterward and all 384 dialog requests. Compare how many correct proposals are lost and how many inappropriate ones are suppressed. A wait prediction may only turn a proposal into a stop. A request for immediate action can still be impossible, ambiguous or already complete.

## Method

Use the same Qwen3-VL-8B base and frozen release adapter. Supply only the user goal under a binary instruction, without the screen, labels or history. Compare two readings of the same last token. The first uses the existing output scores for A and B. The second fits a regularized linear classifier on length-normalized hidden states using 256 synthetic training requests. Use a fixed ridge penalty of 0.1 and a zero cutoff for both methods. A tie means wait. No example from the evaluation fits the classifier. The learned score is a margin, not a probability.

Reproduce with the [approval experiment](README.md) and [public transfer files](RESULTS.md#transfer-to-public-android-screens) in place. The first command validates the inputs. The second launches one L40S with no retries and a 75 second function timeout. Check the available credits first.

```sh
python -m followup.intent
python -m followup.intent --run repeat_intent
```
