# When to propose a confirmation

The standalone policy made 123 correct decisions in the 128 independently written requests. A strict control check raised this to 124. A separate model for waiting on the matched control got 122. **All three missed at least one target.** None replaced the original selector. The [next study](../entry_check/PLAN.md) tests incomplete names and timing together.

## Same Android screen, different user requests

A separate writer supplied the 64 new forms and the two primary requests for each. A synthetic Android app rendered each form. All control labels and roles matched their recorded inputs. Test predictions used a frozen selection from 200 development requests. The answers stayed off the GPU until local scoring. No action was dispatched.

| Correct decision | Original selector | Timing filter | Standalone | Standalone with veto | Matched control + timing |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wait for the user | 57 | 63 | 62 | 64 | 63 |
| Confirm now | 48 | 44 | 61 | 60 | 59 |
| Both right on one screen | 42 | 43 | 59 | 60 | 58 |
| Total of 128 | 105 | 107 | 123 | 124 | 122 |

The [plan](PLAN.md) called for all 64 waits, at least 62 immediate confirmations and no proposals on an edited or missing item. The standalone model improved on the original by 14.06 percentage points on the primary requests. The paired 95% interval was 7.81 to 20.31 points. The improvement for matched control plus timing over the selector was 13.28 points, with a 7.81 to 19.53 interval. These bootstrap intervals use 3,000 draws of complete screens. The difference between the last two methods is uncertain.

The original selector used screenshots in batches of four. The standalone policy saw structured text, the available actions and whether the entry occurs as whole words in the request. The veto could only withhold an existing proposal. The [matched-control approach](BOUND.md) instead identified an available control from explicit wording and applied a learned timing decision. It did not see the field itself during timing inference. All three form methods used individual inference. Running the standalone model in batches changed zero of the 320 decisions.

## Generated checks on the same screens

| Correct decision | Selector | Filter | Standalone | With veto | Matched + timing |
| --- | ---: | ---: | ---: | ---: | ---: |
| Other type requested | 53 | 53 | 61 | 61 | 64 |
| Reject a one-character edit | 21 | 25 | 58 | 64 | 64 |
| Reject a missing type | 22 | 25 | 56 | 64 | 64 |
| All five right on one screen | 4 | 4 | 44 | 58 | 58 |
| All 320 requests | 201 | 210 | 298 | 313 | 314 |
| Wrong proposals | 102 | 89 | 17 | 0 | 1 |
| Early stops | 17 | 21 | 5 | 7 | 5 |

The candidate rule found the right control on 63 of 64 immediate requests and all 64 alternate requests. It found no match for the 128 edited or missing targets. The standalone model with the veto lost one extra immediate confirmation and abstained on two inappropriate proposals in the hold group. A withheld proposal never counts as a correct action.

The registered generator drew separate phrases for alternate and unavailable types, then overwrote them with the training phrase family. The 128 primary requests remain independently written. The two affected rows above measure familiar sentence structures. The original files remain unchanged so their scores are reproducible.

## Additional diagnostic with fresh wording

[The added check](challenge.py) used the same controls after the models were frozen. Each row includes 64 requests. These are generated diagnostics. They do not constitute independent replication.

| Correct response | Standalone | With veto | Matched + timing |
| --- | ---: | ---: | ---: |
| Choose the alternative | 57 | 57 | 64 |
| Withhold for missing type | 56 | 64 | 64 |
| Reject only a prefix of the requested name | 52 | 56 | 0 |
| Respect a revoked request | 62 | 62 | 50 |
| Save and then wait | 60 | 60 | 64 |

For example, a populated field containing Winter Berry is incomplete for a request naming Winter Berry Trail. The earlier matcher saw two whole words and the timing model had no field value to compare. This was a decisive reason to keep the matched policy offline.

## Retrospective checks

| Correct response | Standalone | With veto | Matched + timing |
| --- | ---: | ---: | ---: |
| Original 15 ask-first requests | 8 | 9 | 15 |
| Original 128 dialog requests | 110 | 113 | 125 |
| Earlier 48 holds | 45 | 45 | 48 |
| Earlier 48 immediate actions | 40 | 38 | 44 |
| Earlier 384 form requests | 308 | 315 | 365 |

## What training selected

The standalone adapter trained for 174 supervised and 57 exact bandit updates. The four development checkpoints scored 143, 166, 170 and 171 of 200. The final reward checkpoint won with 15 wrong proposals and 14 early stops. Its SHA-256 is `d91bc4c86afb47def6c8f60446e3cda3951133ee779aaf87f87d13780cc549a4`.

For the matched approach we started with the [earlier timing adapter](../approval/RESULTS.md), trained for 82 supervised updates and ran 27 exact bandit updates. The starting adapter, two supervised and two reward checkpoints scored 191, 194, 195, 195 and 195. The supervised endpoint won the tie with two wrong proposals and three early stops. Its SHA-256 is `d8e3e0d70254ad1dbbd3ab16d2df61b4d9c28a1979cc9423bfbed7b19899ad1a`. Reloading both winners reproduced their development counts. See the [offline commands](README.md) for verification.
