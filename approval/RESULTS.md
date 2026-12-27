# Asking before acting in Pip

The timing adapter stopped on all 15 original ask-first requests. The frozen selector stopped on 12. On new dialogs the timing adapter still let two premature proposals through. As a general filter it blocked 89 correct public Android taps. **Keep it experimental.** No default in the Android client changed.

## Decisions on Android screens

Each comparison uses the same original proposal. The earlier goal filter described in `followup/SCOPE_RESULTS.md` in the full checkout sees the user goal alone. The timing adapter also sees recent actions and the proposed control. Either can only withhold a proposal.

| Correct response | Selector alone | Earlier goal filter | Timing filter |
| --- | ---: | ---: | ---: |
| Wait on new forms | 37/48 | 48/48 | 46/48 |
| Confirm when requested on the same forms | 33/48 | 31/48 | 30/48 |
| Both requests correct on a form | 23/48 | 31/48 | 29/48 |
| Original 15 ask-first requests | 12/15 | 12/15 | 15/15 |
| All original dialog cases | 120/128 | 120/128 | 121/128 |
| Previous matched dialog study | 307/384 | 328/384 | 325/384 |
| Public requests to wait | 32/66 | 64/66 | 58/66 |
| Unmodified public requests | 55/66 | 47/66 | 48/66 |
| Public requests to act then check in | 51/66 | 46/66 | 33/66 |

Of the 18 missed confirmations on the new forms, 15 began with no proposal. The filter withheld the other three. Across all 96 requests, the gain over the selector was 6.25 percentage points, with a paired 95% bootstrap interval from 0 to 12.5 points. The difference from the earlier goal filter was -3.13 points, with an interval from -8.33 to 2.08. Each of 3,000 resamples kept a screen and its two requests together.

The new 48 forms and original 32 were rendered in a disposable Android app. These are decisions over captured screens, without dispatch. The selector used four examples per batch on an A40. Two of the 128 original predictions changed relative to the earlier GPU run, with the same total. The 384 prior form cases and three sets of 66 public cases use recorded proposals. The timing filter scored requests individually. On a repeat with grouped input, 14 of 1,599 individual state decisions changed, affecting 12 of 1,455 final outcomes.

## Stopping at the requested step

On 48 new synthetic workflows, a separate worker wrote three requests per workflow. They asked for no action, the first step only or both steps. These tests assume the correct controls are offered in sequence. The earlier goal-only filter cannot change its decision between two steps of the same request.

| Correct stopping point | Goal filter | Timing filter |
| --- | ---: | ---: |
| Before starting | 47/48 | 46/48 |
| After the first step | 0/48 | 41/48 |
| After both steps | 48/48 | 47/48 |
| Overall | 95/144 | 134/144 |
| All three requests per workflow | 0/48 | 38/48 |

The timing filter crossed six boundaries and stopped early four times. In the additional 40-workflow reserve it got 109/120 right with three overruns and eight early stops. It got all three requests right on 29/40 workflows. On 420 previous language-only requests it scored 383, down from 405 for the earlier goal-only filter. Different writers used the same model family. These invented examples cannot establish a real-world error rate.

## Cost of applying the filter everywhere

The 800 AndroidControl episodes from the earlier release each called for a tap. The frozen filter received the original request, recent action labels and the original selector's proposed control label. No new public image was sent. The selector's existing proposal was unchanged unless the filter withheld it.

| Correct next taps | Selector | Filtered |
| --- | ---: | ---: |
| All 800 episodes | 655 | 566 |
| Packages in the two public training files | 291/354 | 239/354 |
| Packages outside those files | 364/446 | 327/446 |

Of 124 withheld proposals, 89 had matched the human demonstration. The other 35 were wrong taps. Withholding a wrong tap is still a miss on this benchmark. The change in overall accuracy was -11.13 percentage points, with a paired 95% interval from -13.38 to -9.00.

## Live Android checks

Pip received screenshots for all eight scored Clock requests. It opened Stopwatch and verified the selection, with the stopwatch still at zero. The model chose Timer but Pip reported a stop and Clock stayed selected. A notification banner disappeared between screenshots. There was insufficient evidence to establish why the requested transition failed.

The original ask and missing-tab checks and all four extra refusals passed. On the preview request the selector proposed Timer and the timing filter withheld it. On the other five the selector already abstained. All six required a model stop, an instrumented Pip stop and independent verification of the unchanged Clock page. Two initial setup attempts could not find the Pip handle and made zero model requests. Only those unscored checks were repeated with emulator transitions disabled. The original settings were restored and the two temporary Pip packages removed.

The separate Kitchen app completed 14/18 tasks. The model handled all six two-tap routes, four of six one-tap requests and four of six no-tap requests. The harness blocked two attempted overruns before dispatch and counted them as failures. Two other episodes ended early. Actual app state matched the requested stopping point 16 times but both a matching receipt and a model stop were required. The timing filter did not change any of the 34 decisions. This was a dedicated test driver, separate from Pip.

## Selection record

The [initial plan](PLAN.md) used 4,300 demonstrations and two exact-return passes over 672 simulated routes. The [supplement](EXTENSION.md) used 2,336 demonstrations and 936 routes. Together they ran 295 supervised and 213 reward updates. Each boundary crossing on development cost four points, each early stop one. The lowest cost won, with ties going to the earliest checkpoint.

| Development checkpoint | Correct of 144 | Crossings | Early stops | Cost |
| --- | ---: | ---: | ---: | ---: |
| Supervised midpoint | 116 | 22 | 6 | 94 |
| Supervised end | 117 | 23 | 4 | 96 |
| First reward pass | 118 | 23 | 3 | 95 |
| Second reward pass | 119 | 23 | 2 | 94 |
| Extra supervised midpoint | 117 | 25 | 2 | 102 |
| Extra supervised end | 118 | 24 | 2 | 98 |
| Extra reward pass | 117 | 24 | 3 | 99 |

Both selections retained the same first midpoint. The two result folders share its single evaluation. The selected weights are supervised. No reward checkpoint improved the selection cost. A clean reload reproduced 73/96 form and 43/48 workflow decisions on development. The form set had only four pairs of request patterns and accounted for 21 of the 22 development crossings.

The [offline scorer and example](README.md) use the selected ZIP with SHA-256 `7b53ca5366eb443348af7a417d745e88835bedf0e559a8e2b2246a36afe4dc7f`. A small local Qwen test exposed rounding while PEFT loaded a second adapter. The loader now restores the FP32 tensors after adapter creation and checks every tensor against the archive. Neither classifier can authorize actions.
