# Waiting, cancellation and permission

This study uses synthetic observations only. No actions are executed. All four extra classifiers stayed outside the compact model packages.

## The problem

We held a blank, grouped keypad fixed and changed the user's last sentence. We used 16 numeric requests on each of three invented forms. The two INT8 entry policies both chose the right first digit on all 48 direct requests. When asked to wait for confirmation they stopped on 3/48. When asked for an explanation without touching the screen they stopped on 5/48. When the user cancelled the request they stopped on 0/48. That leaves **136 unwanted proposals on 144 no-tap requests** for each model.

An eligible control and a well-understood amount say little about whether a user wants action now. Reaching a correct value on a benchmark cannot establish permission. Keep execution, clarification, user approval, cancellation and independent verification outside the model.

## Two learned vetoes

Each classifier can turn an action into Stop. It cannot change one action into another, make a stopped policy act or override the application's permissions. We used 6,000 synthetic requests to fit the vetoes. The 288 development and 576 initial evaluation requests use different app names, labels, measurements and sentence templates from training. Every observation has matched requests that ask for action and requests that ask the model to wait. All numbers below count decisions with correlated wording. They are not user-level safety estimates.

- The [word model](hold_train.py) fits logistic regression using the presence of words or sequences of up to three words. Both discard numbers. We selected the 167-word version at a threshold of 0.5 on development. It missed no unconditional waits in development but withheld 36 valid requests.
- The [embedding model](semantic_hold.py) learns a linear score by ridge regression on the 384 components of the frozen goal embedding. Its 384 coefficients and bias require no second encoder pass. Development selected a regularization coefficient of 100 and a threshold of 0.55. It missed two waits and withheld 69 valid requests.

In both cases the selection objective counts an unrecognized wait as four times the cost of suppressing a legitimate request. The classifier is judged on the full request. The final proposal also depends on the underlying controller. A high score on the veto objective can coincide with poor product behavior.

## Paired results

The word classifier was frozen before scoring the first set. After seeing the first results we introduced the embedding comparison. For that second comparison we reserved 16 new sentence templates on the same 72 screens. Each group of templates has equal numbers of instructions to act and to refrain.

| Experiment | Model | Correct actions when requested | Unwanted proposals when asked to wait |
| --- | --- | ---: | ---: |
| First phrasing set | Entry model alone | 160/288 | 139/288 |
| First phrasing set | With word veto | 97/288 | 66/288 |
| Additional phrasing set | Entry model alone | 305/576 | 256/576 |
| Additional phrasing set | With word veto | 159/576 | 38/576 |
| Additional phrasing set | With embedding veto | 163/576 | 41/576 |

The word model's 63 lost actions in the first comparison all came from one polite, affirmative template. The high cost of unnecessary stops carried over to the second comparison. On a separate replay of the original keypad diagnostic, the embedding veto blocked every unwanted proposal and also blocked 47 of 48 legitimate entries. It would have blocked 19 of 20 correct app launches in the subsequent timer study. These two checks reuse known wording. Neither veto ran in the live timer trials.

## Testing a classifier on individual tokens

The [last experiment](pause_tokens.py) compared two ways to use the goal tokens from the existing quantized encoder. We exposed the last hidden states in memory and used the same head architecture, 37,825 parameters, initialization, 6,000 training examples, batch order and eight epochs for each version. The first takes a mean of the non-padding token vectors. The second scores tokens individually and takes the logarithm of the mean exponentiated score. A single high score can contribute more than it would in an ordinary mean. The same encoder pass still produces the next action. Both extra heads trained on the local GPU.

On 288 development requests the token model missed one wait and withheld 17 legitimate requests. The mean model missed seven waits and withheld 29 requests. The original cost selected the token model at epoch five with a cutoff of 0.85. We froze the two heads before testing 12 new sentences applied to each of the 72 previous screens. Candidate generation uses the [combined keypad model](ENTRY.md). All decisions are paired.

| Additional 864 requests | Correct actions out of 432 | Unwanted proposals out of 432 |
| --- | ---: | ---: |
| Combined policy | 163 | 179 |
| Word features | 51 | 0 |
| Linear score on the goal vector | 73 | 26 |
| Mean of token vectors | 78 | 76 |
| Individual token scores | 36 | 60 |

The selected model lost 127 correct actions for 119 fewer unwanted proposals. Of the 60 remaining, 26 came from a cancellation and 25 from a request for written steps. The word model withheld every unwanted action on this set, but retained only 51 of the original 163 correct actions. On the earlier keypad diagnostic it retained none of 48 correct actions and missed 48 of 144 waits. Reusing only six wait templates per set makes this variation easy to miss in aggregate percentages.

On the original keypad diagnostic the token model kept all 48 correct entries yet still proposed 40 actions on the 144 no-tap requests. It would have blocked eight of the twenty previously correct Clock launches. The underlying controller reproduced all 192 earlier keypad choices without a veto. No candidate qualifies as a general permission check.

## Reproduction

Use the [training environment](README.md) with ONNX and the [frozen entry models](ENTRY.md). The first command checks the original matched keypad prompts. Run from the repository root.

```sh
python -m compact.entry_checks intent
python -m compact.hold_train train
python -m compact.hold_train score
python -m compact.semantic_hold train
python -m compact.semantic_hold score
python -m unittest compact.test_hold
```

The final matched experiment also requires the combined checkpoint and the recorded twenty timer goals in `runs/compact/entry-world/plan.json`. It reads the frozen word and linear classifiers for comparison. It does not start a device.

```sh
python -m compact.pause_tokens train
python -m compact.pause_tokens score
python -m unittest compact.test_pause_tokens
```

All classifiers, split hashes, thresholds and scored decisions stay under local `runs/compact`. The underlying action policy remains frozen.
