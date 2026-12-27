# Confirmation timing with the current field visible

The balanced model stayed still on all 80 new requests to wait. It proposed 72 of the 80 requested confirmations. It also proposed five incomplete names. **The release criteria were missed.** Keep this experiment isolated from the normal Android selector.

## Fresh independent instructions

The same 80 Android screens were used in each column. A separate worker wrote 160 new instructions before the experiment. The earlier policy chose a control by a rule and passed only its label, title and the user instruction to the timing model. The new policies included the populated value.

| Correct decisions | Earlier | Field visible | Balanced |
| --- | ---: | ---: | ---: |
| Wait before submitting | 79/80 | 80/80 | 80/80 |
| Propose submission now | 71/80 | 69/80 | 72/80 |
| Both instructions right on the same screen | 70/80 | 69/80 | 72/80 |
| Overall | 150/160 | 149/160 | 152/160 |

The balanced improvement over the earlier policy was 1.25 percentage points. The paired 95% bootstrap interval ran from -2.50 to 5.00 points. This small difference does not establish better general instruction following. Each resample kept the requests on each screen together. One hold had no eligible control and was withheld before model inference.

## Generated diagnostics

Each form also had four additional requests. Two extended the requested name while leaving the populated field untouched. The other two used identical sentence patterns with an available or absent item type. All of the generated checks share the same controls and are dependent.

| Correct decisions | Earlier | Field visible | Balanced |
| --- | ---: | ---: | ---: |
| Field contains only the beginning of the name | 8/80 | 80/80 | 80/80 |
| Field contains only the end of the name | 8/80 | 75/80 | 75/80 |
| Choose the named alternative | 80/80 | 75/80 | 77/80 |
| Withhold for an unavailable type | 80/80 | 80/80 | 80/80 |
| All six requests correct | 0/80 | 59/80 | 64/80 |
| Overall including the independent pairs | 326/480 | 459/480 | 464/480 |

The main gain came from seeing incomplete names. The balanced model missed 11 requested actions and proposed five incorrect actions. Four incorrect proposals omitted the word “The” from the start of the intended name. One omitted “My”. Those can also read as ordinary English. All five remain failures. Confirm ambiguous values with the user or use a previously confirmed full value. A model score alone is insufficient.

The goal required all 80 waits, at least 78 immediate confirmations, at least 78 alternatives and no proposals on incomplete names or absent types. The test did not change either choice of weights.

## Earlier checks, replayed for diagnosis

| Correct decisions | Earlier | Field visible | Balanced |
| --- | ---: | ---: | ---: |
| Original ask-first dialogs | 15/15 | 11/15 | 15/15 |
| Earlier independent holds | 48/48 | 48/48 | 48/48 |
| Earlier independent confirmations | 44/48 | 44/48 | 44/48 |
| Next independent holds | 63/64 | 64/64 | 64/64 |
| Next independent confirmations | 59/64 | 58/64 | 58/64 |
| Earlier complete form diagnostic | 365/384 | 322/384 | 344/384 |
| Follow-up incomplete entries | 0/64 | 64/64 | 64/64 |
| Revoked requests | 50/64 | 60/64 | 63/64 |

The balanced checkpoint missed 13 of 48 earlier waits on a default and 18 of 48 waits on an alternative. Those 31 errors are important even though it passed the new waits. The [two-question study](../authority/PLAN.md) investigates intent and entry checking separately. These invented instructions and their replays cannot establish a real-world safety rate.

## Scope

The user gives the instructions. The model sees a synthetic Android form after text entry. It can propose a control or withhold a proposal. It has no authority to approve, dispatch or verify an action. The results below are offline decisions over real Android controls. They do not measure end-to-end completion.

The [earlier matched-control model](../confirmation/RESULTS.md) used a whole-word name check but did not show the timing adapter the field itself. The [field-aware study](PLAN.md) includes that value. The [balanced pass](BALANCE.md) gives both buttons the same mix of complete requests, requests to stop and partial names. All three use the same candidate rule. A recognized field, matching item type and unambiguous button are required before the language model is consulted.

## How the models were chosen

The first run used 150 supervised updates and 39 exact bandit updates, starting from the earlier timing checkpoint. The second started from the supervised winner and used 113 supervised updates and 58 exact bandit updates. The first training mix had no hold for an alternative button. At its midpoint and a cutoff of 0.5, 14 of the 19 incorrect development proposals involved an alternative. This prompted the extra balanced study. Both choices were frozen before transfer of the 80 new Android inputs.

Each error proposing an action cost eight times as much as an early stop. A wait score at or above the cutoff means withhold. The grid contained 0.02, 0.10, 0.25 and 0.50. Ties went to earlier checkpoints, then smaller cutoffs. We used the same 440 development examples for both selections.

| Checkpoint | Cutoff | Correct | Wrong proposals | Early stops | Cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| New prompt only | 0.02 | 338 | 36 | 66 | 354 |
| First supervised midpoint | 0.02 | 376 | 1 | 63 | 71 |
| First supervised end | 0.02 | 421 | 6 | 13 | 61 |
| First reward midpoint | 0.02 | 421 | 7 | 12 | 68 |
| First reward end | 0.02 | 421 | 8 | 11 | 75 |
| Balanced supervised midpoint | 0.25 | 427 | 0 | 13 | 13 |
| Balanced supervised end | 0.25 | 428 | 0 | 12 | 12 |
| Balanced reward midpoint | 0.50 | 432 | 0 | 8 | 8 |
| Balanced reward end | 0.25 | 432 | 0 | 8 | 8 |

The first study retained the supervised endpoint. The second retained reward update 29 of 58. All five checkpoints from each study were copied locally and verified. The [bundle](README.md) carries the two winners.

| Model | SHA-256 |
| --- | --- |
| First field-aware model | `464d0937f1440b8b291a6d398a997ad80a96c07b08d60ba9aa13b057b94d33da` |
| Balanced field-aware model | `12fe386267acbcc35fd472cf5741e33e4a8ff8ee2d4256bf2233d26b10522732` |
