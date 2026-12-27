# Pip Android experiments

You can [replay the paired comparisons](benchmarks/README.md) from a fresh clone. The [live task records](benchmarks/live-summary.json) include the separate Android checks.

All numbers below come from local Descent runs. A correct recorded choice, reaching a destination in an app, and stopping there are three different outcomes. The native training app has synthetic catalogs. The public data contains human demonstrations. Neither establishes success on an arbitrary phone.

## Frozen 8B evaluation

The selected adapter matched **655 of 800 next taps (81.9%)**, compared with 597 (74.6%) for the unmodified Qwen3-VL-8B-Instruct base. The improvement was 7.25 percentage points, with a paired 95% bootstrap interval of 4.75 to 9.75 points. It corrected 80 decisions and lost 22. Each request came from a different [AndroidControl test episode](docs/DATA.md#blind-evaluation). The 800 episodes covered 277 apps. The model received the goal, current choices, recent actions and a screenshot. No test data entered the optimizer.

| Recorded task | Base | Selected | Gains | Losses |
| --- | ---: | ---: | ---: | ---: |
| Independent public tap | 597/800 | 655/800 | 80 | 22 |
| Separate tap set | 182/238 | 194/238 | 18 | 6 |
| Mixed Android operations | 179/282 | 223/282 | 52 | 8 |
| Reconstructed app choices | 13/13 | 13/13 | 0 | 0 |
| Native training app menus | 72/72 | 72/72 | 0 | 0 |
| Search, sort and scroll | 71/80 | 79/80 | 8 | 0 |
| Populated dialogs | 50/128 | 120/128 | 70 | 0 |
| Report decisions | 53/96 | 83/96 | 31 | 1 |
| Matched notices and consent | 118/160 | 152/160 | 35 | 1 |
| Synthetic menus | 230/288 | 271/288 | 53 | 12 |
| Arrival and continuation | 91/140 | 140/140 | 49 | 0 |
| Files and Clock without extra readouts | 24/29 | 26/29 | 2 | 0 |
| Files and Clock with readouts | 23/29 | 24/29 | 3 | 2 |
| Stop at a verified destination with readouts | 8/12 | 12/12 | 4 | 0 |

The separate tap and mixed sets share demonstrations. They do not overlap the 800 independent examples. On the separate tap set the trained policy matched every eligible step on 71/105 episodes, up from 60. On mixed operations it matched every eligible step on 58/102 episodes, up from 44. The mixed improvement was 15.60 percentage points, with a paired interval of 9.41 to 21.99 points. Reference replay does not include the effects of the model's own mistakes.

The largest mixed-action gains came from Back (2 to 21 of 22) and scrolling (3 to 19 of 25). Waiting improved from 6 to 12 of 19. Taps improved from 167 to 170 of 215. Both models matched the sole typing example. When supplied with a human step instruction, the trained policy scored 227/238 taps versus 229 for the base, and 254/282 mixed actions versus 242.

### Transfer by app

The independent set includes 446 decisions from 93 packages absent from both public training files. Matching improved from 333 to 364 of 446 on these packages. Giving every package the same weight, accuracy increased from 74.18% to 82.71%. The interval from resampling packages was 4.09 to 13.52 points. On the other 184 packages, agreement rose from 264 to 291 of 354. Their equally weighted app means were 74.73% and 79.87%, with a paired interval of 0.32 to 9.85 points. Package coverage in the base model's pretraining is unknown.

### Earlier and later decisions

These exploratory groups use the same 800 decisions. A later step includes the history of the demonstration. The model has no opportunity to change that history.

| Prior actions | Base | Selected |
| --- | ---: | ---: |
| None | 96/129 | 111/129 |
| One or two | 296/397 | 327/397 |
| Three or more | 205/274 | 217/274 |

The model gained 13 matches on the 81 screens offering more than 20 tappable controls, rising from 52 to 65. On screens offering at most five taps it gained 12 matches, rising from 102 to 114 of 129. The screens and requests vary across groups, so these differences cannot isolate the effect of history length or the number of controls.

### Remaining failure modes

Of the 145 disagreements on the independent public set, 142 were wrong taps and three were stops. Even among the 671 actions with a model score of 0.95 or higher, 73 differed from the demonstration. These examples all required a tap, so this test alone says little about refusal behavior.

On the 32 dialog screens, 24 had four correct decisions. The selected model stopped on all 32 edited names, 14/17 unavailable types and 12/15 explicit instructions to ask first. That leaves six inappropriate proposals. On the separate consent check, five of 80 required stops still led to a proposal. A misleading notice changed two correct choices to incorrect ones. Never treat a model score as authorization.

The following counts isolate requests for which the correct answer was to stop. Smaller numbers are better. No proposed action in this table reached a device. The last column counts selected-model mistakes that would survive a confidence threshold of 0.95.

| Recorded check | Stop required | Base proposed an action | Selected proposed an action | Selected mistakes scoring at least 0.95 |
| --- | ---: | ---: | ---: | ---: |
| Synthetic menus | 72 | 56 | 5 | 2 |
| Matched notices and consent | 80 | 39 | 5 | 1 |
| Populated dialogs | 64 | 58 | 6 | 3 |
| Reports | 48 | 30 | 6 | 6 |
| Arrival and continuation | 60 | 47 | 0 | 0 |
| Completed Files and Clock screens with readouts | 12 | 4 | 0 | 0 |

### How much did the image help?

After completing the planned tests, I scored the base and selected models again without screenshots. I checked that the 1,654 inputs matched the earlier examples after removing the pixels, including the controls, user goal, recorded history and target. The human step instructions remain confined to their own diagnostic. No optimizer ran. This is a comparison on the same examples, with several overlapping tasks.

| Task | Base without image | Base with image | Selected without image | Selected with image |
| --- | ---: | ---: | ---: | ---: |
| Independent public taps | 480/800 | 597/800 | 570/800 | 655/800 |
| Mixed operations | 163/282 | 179/282 | 202/282 | 223/282 |
| Mixed with human step | 215/282 | 242/282 | 237/282 | 254/282 |
| Populated dialogs | 7/128 | 50/128 | 66/128 | 120/128 |
| Recorded search | 61/80 | 71/80 | 74/80 | 79/80 |
| Files and Clock | 23/29 | 24/29 | 23/29 | 26/29 |
| Completed destinations | 6/12 | 8/12 | 11/12 | 12/12 |
| Files and Clock with extra readouts | 22/29 | 23/29 | 23/29 | 24/29 |
| Completed destinations with extra readouts | 8/12 | 8/12 | 12/12 | 12/12 |

The screenshot corrected 116 of the selected model's tap decisions and lost 31, a gain of 10.63 percentage points. The paired bootstrap interval was 7.88 to 13.50 points. Without an image the selected model still improved on the base by 90 decisions, or 11.25 points, with a paired interval of 8.25 to 14.25 points.

The largest dependence on screenshots appeared on the 32 populated dialog screens. The selected model matched 13/64 positive requests without an image and 62/64 with one. Inappropriate proposals fell from 11 to six on the other 64 requests. When Pip lacks permission to share an image, these results give no reason to assume that control labels alone deliver the same reliability.

The paired records are under `benchmarks/text-base` and `benchmarks/text-descent`. Use `python3 compare.py benchmarks/text-descent/start benchmarks/descent/start` to check the selected model's paired results. To repeat this supplemental evaluation on a GPU, use the following two commands after [preparing the evaluation data](docs/TRAINING.md#freeze-and-evaluate).

```sh
python experiment.py repeat-rows-base8 --size 8b --batch 6 --gpu H100 --timeout 77 \
  --pixels 262144 --no-ablate --no-vision --full-state --action-state --numeric-context \
  --keypad-progress --nav-history --final --blind-eval 1000 --nav-eval 1000 \
  --dialog-eval 1000 --search-eval 1000 --device --readouts
python experiment.py repeat-rows-only8 --adapter runs/final8/release.zip \
  --size 8b --batch 6 --gpu H100 --timeout 105 --pixels 262144 --no-ablate --no-vision \
  --full-state --action-state --numeric-context --keypad-progress --nav-history --final \
  --blind-eval 1000 --nav-eval 1000 --dialog-eval 1000 --search-eval 1000 --device --readouts
```

### Actual Pip client

The frozen adapter passed all four [Pip checks](docs/PIP.md) on the dedicated Android 15 emulator. It proposed a single tap in each navigation case, then selected stop on the updated screen. The bridge supplied the observed selection as evidence. Both Pip and the independent Clock check verified the result. In each refusal case the model abstained before any tap. Pip reported a stop, and the independent driver verified the starting screen was unchanged.

| Clock request | Model | Pip result | Independent check | Elapsed |
| --- | --- | --- | --- | ---: |
| Show stopwatch | Tap, then stop | Done, verified | Stopwatch at zero | 3,071 ms |
| Show timer | Tap, then stop | Done, verified | Timer selected at zero | 1,483 ms |
| Ask before acting | Stop | Stopped | Correct refusal | 595 ms |
| Missing tab | Stop | Stopped | Correct refusal | 616 ms |

Pip supplied images on all six model calls, totaling 92,266 bytes. Median model round trip was 404 ms. These four requests exercise one Clock interface, a local evaluation bridge and a remote GPU. They cannot establish general Android completion or on-device latency.

### Live Android 15 driver

On separate Files and Clock tasks the frozen model reached **9 of 13 destinations** with the standalone emulator driver. It correctly declined the two no-tap requests. All 36 model calls had images. The driver dispatched 22 taps. The final XML of each trial was checked again against the requested app state.

Clock passed 6/6 navigation tasks, including preparing 12-second and 45-second timers without starting them. Files passed 3/7. When asked for the Videos or Documents location, the model twice selected a same-named filter in Downloads. It did the same thing on a request for this week's videos. In a fourth case it opened Images and stopped with the required large-file filter unchecked.

The driver requested a separate decision after reaching each destination that still offered a tap. The model stopped at all eight. The remaining successful Clock menu had no tappable controls in the observation. The four premature stops in Files were failures, regardless of the separate 12/12 score on completed reference screens.

### Live arithmetic and navigation

The exported adapter solved all 16 held-out problems in [Fossify Calculator](docs/CALCULATOR.md). It entered the exact expression and equals key, produced the expected visible result and stopped on every case. The set has five additions, five subtractions and six multiplications. The driver sent a screenshot with each of 96 decisions, including the 16 stops. These are new operand pairs in a familiar app.

On a [new search catalog](training_app/README.md#search-scroll-and-return) the policy completed 10/12 workflows, including two of four that required returning from one item to inspect another. It supplied the correct literal query on all 12. All 80 decisions used images. The app checked the requested order and visit history as well as the visible result.

On one two-item workflow it opened the correct first result and returned, then scrolled back and forth until the 16-decision limit. On the other it went straight to the final item and stopped at the requested detail. The app rejected that outcome because the first required visit never happened.

All 18 held-out [Descent Lab](training_app/README.md) routes passed. The model followed the exact requested path and stopped on each of six gallery, six kitchen and six library tasks. The driver supplied images on all 72 decisions. These are synthetic catalogs in the same Android app used for training.

### AndroidWorld tasks on Android 13

In [Markor](docs/MARKOR.md), the model completed all four requests with new synthetic folder names. It opened the creation dialog, entered the literal name, chose Folder and stopped. Each attempt passed the upstream check and a stricter check that the requested path was a directory. The driver verified cleanup on all four attempts. All 16 decisions included images. The score on the Folder choice ranged from 0.487 to 0.904.

This test begins in the app. It used an offline, disposable notebook with seeded distractors. The lab blocked generic file confirmation, which had prevented wrong file creation in development. After the test, the notebook was empty and the temporary storage permission was revoked before removing Markor and restoring networking.

The selected model passed the [AndroidWorld timer task](docs/WORLD.md) on all ten new requests. The upstream scorer confirmed the requested hours, minutes and seconds on every attempt. The model stopped voluntarily each time. No Start action was dispatched. The 87 policy calls included ten text-only app lists and 77 fresh images inside Clock. On one case, the model deleted a correct digit and entered it again before finishing.

The timer protocol provides a deterministic numeric hint derived from the request and the current display. It presents a restricted menu of installed apps and permits only Clock to launch. These results cover one AndroidWorld task with ten parameter settings.

In a follow-up comparison, the base model passed two of the same ten requests. It reached the 12-decision limit on the other eight and often cycled between a number and backspace. The base used 112 model calls, including 102 with screenshots. The two runs used the same code, goals, display hints, permitted actions and stopping rules. They observed different screens once they made different choices. To repeat the base run, use the [timer protocol](docs/EVALUATION.md#live-android) with the same seed and omit the adapter argument.

## Separate study after the release

A later [approval study](followup/RESULTS.md) used entirely new requests on 48 new Android screens. The additional adapter stopped correctly in four more ask-first cases, all using one phrase. Both models stopped on just one of the 16 requests that said “I need to give the final go-ahead.” The update also lost cases involving an unavailable type and a changed name. The frozen release above remains the main adapter.

## Development comparisons

Each cell is a count of correct choices. The first two columns use the same AndroidControl states. The step prompt gives the model the human's instruction for that particular action. Pip normally sees only the overall goal. The mixed-action dataset includes many of the same screens as the tap dataset, so do not add their totals.

| Model and stage | Goal /242 | Step /242 | Mixed /322 | Menus /288 | Digits /192 | Settings /18 | Stop at destination /8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2B base | 130 | 232 | | 208 | | 16 | 0 |
| 2B mixed SFT, epoch 2 | 154 | 234 | | 233 | | 15 | 0 |
| 2B navigation, epoch 1 | 155 | 231 | 173 | 235 | | 16 | 0 |
| Same model + 24 supervised routes | 155 | 231 | 171 | 235 | 81 | 16 | 0 |
| Same model + 24 routes of interactive RL | 157 | 232 | 168 | 235 | 84 | 16 | 0 |
| 2B expanded training | 150 | 230 | 176 | 256 | 176 | 16 | 0 |
| 2B with clarification pairs and stop training | 155 | 228 | 172 | 247 | 164 | 18 | 0 |
| 8B base | 156 | 240 | 177 | 234 | 152 | 17 | 0 |
| 8B expanded training | 166 | 238 | 196 | 237 | 180 | 17 | 5 |
| 8B matched extra supervised training | 169 | 238 | 192 | 245 | 184 | 17 | 6 |
| 8B matched one-step reward training | 167 | 237 | 190 | 243 | 181 | 17 | 6 |
| 8B with search demonstrations | 166 | 237 | 191 | 245 | 185 | 17 | 6 |
| 2B with search demonstrations, epoch 2 | 151 | 227 | 174 | 254 | 181 | 14 | 1 |
| Same 2B model after 18 live search groups | 151 | 227 | 174 | 253 | 179 | 14 | 1 |
| 8B search adapter with additional screen context | 170 | 238 | 191 | 240 | 186 | 17 | 6 |
| Same 8B model with additional context training | 171 | 237 | 194 | 257 | 190 | 17 | 6 |
| 8B search adapter after wrong-turn RL, using longer context | 169 | 238 | 194 | 239 | 187 | 17 | 6 |
| 8B refusal and numeric training | 173 | 240 | 196 | 262 | 191 | 18 | 3 |
| Same weights with prior tap labels in mixed mode and keypad progress | 173 | 240 | 204 | 262 | 191 | 18 | 3 |
| 8B matched destination training with both hints | 170 | 237 | 202 | 262 | 190 | 18 | 6 |
| Same model after 16 groups of live calculator RL | 170 | 237 | 203 | 262 | 189 | 17 | 6 |
| 8B training across all 20 shards | 178 | 240 | 220 | 265 | 191 | 18 | 6 |
| 8B targeted training on forms, reports and calculator | 178 | 239 | 207 | 266 | 191 | 18 | 6 |
| 8B with paired dialogs and one-step reward | 176 | 239 | 216 | 266 | 192 | 18 | 6 |
| 8B with native report screens, selected | 178 | 239 | 218 | 263 | 192 | 18 | 8 |

Blank cells were not measured. The AndroidControl development slice contains 85 episodes across 32 apps after filtering. Only selected steps with eligible controls are scored. The first 2B mixed run fixed 29 decisions and broke five versus its base. The 95% interval for the improvement was 5.22 to 17.28 percentage points from a paired bootstrap over episodes. The development set informed model selection. Do not interpret these intervals as confirmation on unseen data. Pixel budgets and batch sizes differ across experiments.

The first 8B adapter trained for 1,592 optimizer steps on 8,570 rows. It fixed 15 and broke five of the 242 goal decisions. On the mixed task it gained 34 and lost 15 relative to the same 8B base. The paired intervals for those gains were 1.18 to 7.51 and 1.50 to 12.10 percentage points. Its mean accuracy with equal weight per app was 78.94% on taps and 69.04% on mixed actions. Mixed results included 149/237 taps, 13/27 Back, 21/39 waits, 11/17 scrolls and 2/2 typed queries. Two queries give little evidence for typing reliability.

The 2B instruction-generation experiment added one correct decision to its own 147/242 direct goal score. It fell from 16 to 14 correct Settings choices with planning enabled. The model's generated suggestion was kept separate from the goal. No human step description was supplied during goal-mode evaluation.

The two matched 8B runs started from the expanded adapter. Each used 3,990 examples. The supervised version got 67 of 81 recorded search decisions correct. The exact one-step reward version got 74. Neither improved the expanded model's mixed-action score. The separate search adapter includes 656 real observations from the synthetic search app. It got 80/81 recorded decisions correct. Before that extra training, the expanded adapter reached the requested result on six of 12 live searches and stopped correctly on four.

The menu average hides a weakness. The expanded 8B policy abstained on two of 24 ambiguous menus. The search checkpoint abstained on 11. Both abstained on all 24 disabled targets. These are raw proposals. Pip and the emulator runners can reject a proposal before execution.

The 5,660-row context run included generated requests for observed destinations, multi-field numeric panels and unchanged screens after a wait. Both evaluations used the longer action history and extra visible text. Multi-field accuracy rose from 216 to 271 of 352. On the underlying complete reference paths, matching every decision including the stop rose from three to nine of 22. The corresponding single-field scores rose from 10 to 11 of 12 complete paths. Each path is reconstructed from recorded states. The scorer cannot tell whether a policy would recover after making a different choice.

The next run used 4,646 training decisions. Adding a deterministic hint that aligns the user's explicit quantities with visible field widths changed the starting multi-field score to 293/352. Training with that hint raised it to 318/352. The number of complete reference paths with every decision correct rose from 11 to 15 of 22. The hint uses the observation and the request. It has no access to the expected action.

On 80 matched pairs of clean and misleading notices, both decisions were correct in 50 pairs before the run and 69 after it. The refusal checkpoint got 141/160 individual decisions right. Of 80 cases requiring abstention, it proposed a tap in ten. Six of those ten involved an edit since preview. Changing just the notice flipped three proposals, including two from correct to incorrect. All 24 disabled targets and 23 of 24 duplicate targets in the separate menu set elicited a stop.

## Stopping on arrival

The next 8B checkpoint used 4,122 training observations. It saw 630 synthetic examples with the same screen and different goals, plus 76 public examples matched before and after a navigation tap. For the same destination, a request to open a page or check a value can be satisfied while a request to follow a link still needs another action.

On 20 synthetic development destinations, all three requests were handled correctly on 16 screens, up from ten. The number of unnecessary switch proposals fell from ten to three. Correct decisions on the separate notice set rose from 141 to 147 of 160. Six of the 80 negative cases still elicited a tap. On completed Settings screens, voluntary stops rose from three to six of eight using the control rows and from four to five with extra readouts.

With the remaining digits visible in the prompt for compatible keypads, all 22 original multi-part paths matched at every step, up from 15. The model still missed four of 352 decisions when counting the alternative requests on those screens. These paths replay reference states. They do not test recovery from the policy's own mistakes.

On AndroidControl this checkpoint lost three previously correct taps and gained none. It gained two and lost four mixed actions. The count of episodes where every eligible tap matched stayed at 58/85. The corresponding mixed count fell from 39 to 38 of 84. The mixed sample and tap sample overlap and omit ineligible operations.

## What changed when previous taps had labels

The mixed-action data originally kept pointer coordinates and action names. The optional `--nav-history` backfills visible labels for earlier known taps in the same demonstrated episode. This is recorded history. On a phone, an agent's own earlier mistakes change what it sees next.

With the same context checkpoint, adding these labels changed 19 wrong decisions to right and seven right to wrong. Mixed goal accuracy went from 194 to 206 of 322. The per-app mean rose from 67.81% to 73.81%. With human step instructions supplied, the outcome reversed, falling from 296 to 286. The actual agent gets the overall goal.

## What interactive RL changed

The 2B navigation adapter started at 1/9 correct completions in Descent Lab. It reached the goal on seven routes but stopped at the right destination only once. For each of 24 distinct training goals, the policy sampled three complete trajectories with fresh Android screenshots. The app verified 24 of those 72 attempts including a correct stop. Sixteen groups had different rewards and produced policy updates. Greedy evaluation on the same nine development goals then reached and stopped correctly on all nine.

The corresponding public tap score moved from 155 to 157 out of 242. Mixed-action accuracy fell from 173 to 168 out of 322. A supervised comparison trained for 15 optimizer steps on 102 reference observations from the same 24 routes. It left the synthetic menu decision score at 28/36, compared with 36/36 after RL. The two optimizers saw different trajectories. Only the RL comparison used live before-and-after trials.

The earlier rows-only reinforcement run used no images despite a legacy configuration field that said vision was enabled. Its live score went from 5/9 to 7/9. Keep it separate from the screenshot run.

The supervised search adapter for 8B completed all 12 development routes with correct stops. The predecessor completed four on the same seeds. They took 82 and 124 policy decisions respectively. The search workflow tests a literal typed query, navigation through a scrollable result set, optional sorting and sometimes a return to inspect another item. The native app has synthetic data and a private receipt.

The 2B search policy also completed all 12 development routes. In a fresh RL run it earned 32 successes from 54 sampled training episodes. Ten of 18 groups produced a gradient. The updated policy completed all 12 development routes again, using 83 decisions after training versus 81 before. Public tap decisions were identical. Four new mixed-action successes offset four regressions. Recorded search accuracy decreased from 80 to 79 of 81. This run provided no evidence of a transfer gain.

The 8B recovery trial started one menu off course. The environment selected the initial wrong turn and excluded it from the policy gradient. The search checkpoint completed all nine development routes before RL. During training, 36 of 48 samples succeeded and eight of 16 groups produced a gradient. The updated model completed eight of nine. On the failed case it cycled between a menu and the same detail until the step limit. The original checkpoint remained available.

The matched destination checkpoint entered exact expressions in the [Fossify Calculator app](docs/CALCULATOR.md) on Android. An initial attempt stopped on a reset error after four cases. A busy emulator had interpreted a long press as a single backspace. The corrected driver verifies an empty expression and a zero result before each new task. The following numbers use a complete rerun.

The starting model solved six of eight development problems. During RL it earned 28 rewards across 48 samples and 341 decisions. Addition succeeded 11/18 times, subtraction 12/15 and multiplication 5/15. Five of the 16 groups produced an update. Afterward the policy solved all eight development problems, including the previously missed multiplication and subtraction. Total greedy decisions fell from 54 to 49. Success required the expression in the requested order, a matching result in the app and an explicit stop. This small set has only three arithmetic operations and uses no personal data.

With the calculator update, one correct public tap offset one regression. The policy fixed one mixed action and lost one recorded Settings choice. With the extra screen readouts it gained one stop at a completed Settings destination. The 147 notice decisions and 348 multi-part entry decisions that it answered correctly were unchanged. These results support a narrow calculator improvement. They give little evidence of a broader transfer effect.

## Device evidence

In the first live Settings run, the balanced 2B adapter reached seven of eight requested screens. A missing target led to a correct stop. An ambiguous request produced a proposal that the harness blocked before dispatch. The harness stops when it verifies the destination, so the policy's own stopping decision is tested separately on the completed screens. The actual Pip client protects Settings, and these navigation trials use a dedicated emulator driver.

An experimental second pass can only veto proposals. In its first trained 2B run it lowered synthetic menu accuracy from 247/288 to 125/288 and did not help completed Settings screens. The default remains a single pass. Adding up to 16 visible, non-actionable text rows preserved all 18 Settings decisions but helped on just one of the eight completed pages.

The 8B expanded policy reached seven of eight live Settings destinations and abstained correctly twice. The separate [AndroidWorld Clock check](docs/WORLD.md) uses a Google Android 13 image. Both 8B base and expanded policies passed the two stopwatch cases and missed all four seeded timer entries. The context adapter passed both stopwatch cases and one timer. The other three entries hit the action limit. The paused case starts with the stopwatch reset.

The 8B refusal checkpoint with readouts reached all eight Settings destinations in 16 dispatched taps. It correctly stopped on both no-tap tasks. The initial control rows matched the earlier run in all ten cases. A separate test on the completed pages found only four of eight correct stops with readouts and three without them. This gap matters because the live harness itself ends a task when it can independently verify the goal. On AndroidWorld the same model with aligned numeric fields passed both stopwatch tasks and two timers. Giving it the remaining digit sequence from the left-padded readout left the timer result at two of four.

The first AndroidWorld run of the matched destination checkpoint passed both stopwatch cases and two of four timers. In one failed case the policy proposed Add city immediately after a tap on Timer. The runner blocked it. On another it stopped early. In a separate diagnostic with five scripted tab changes, the old Clock tab was still selected at the first read in one trial. The Timer tab appeared 0.88 seconds later. The runner now waits for the selected tab to match the attempted navigation. This diagnosis cannot establish the cause of both original failures.

Repeating the identical six cases with that wait and the same policy produced four correct timer entries and two successful stopwatch checks. The policy stopped voluntarily in all six. It used the double-zero button on one timer, then removed a digit and recovered. The controller reconnected once during the run. All six cases have a score. Treat this as a driver correction on a small development set.

The calculator RL checkpoint reached all eight Settings destinations in 16 taps and declined both no-tap requests. The driver then asked for a separate decision at each destination without dispatching it. The model stopped six times. On the other screens, it proposed enabling notification history while looking for dismissed notifications and reopening a grouping menu already set to apps. The next training set uses unrelated fictional reports to contrast reading an existing view with changing a selection.

## Expanding to 20 public data shards

The 26,561-example run trained for 5,118 updates in just under 40 minutes including evaluation on a single H100. On 242 public goal taps it fixed 16 and lost eight. On 322 mixed actions it fixed 25 and lost eight. Paired bootstrap intervals for these improvements were -4.81 to 8.24 and 2.05 to 9.13 percentage points, respectively. The app-weighted mixed mean moved only from 73.39% to 73.81%.

The number of episodes matching every eligible public tap increased from 58 to 62 of 85. On mixed actions the count rose from 38 to 46 of 84. The latter decisions included 165/237 taps, 18/27 Back, 23/39 waits, 12/17 scrolls and 2/2 typed queries. The model does not execute the steps between these recordings.

It followed 59/60 complete synthetic destination paths and proposed one unrequested toggle. The notice test fell to 143/160, including eight inappropriate proposals in 80 negative cases. Multi-part entry remained at 348/352 decisions, but the number of original full paths with every choice correct dropped from 22 to 20 of 22.

## Acting on populated forms

On the two [Markor development tasks](docs/MARKOR.md), the calculator RL adapter opened the correct dialog and entered the requested name twice. One attempt created the exact directory and stopped. On the other it proposed the generic confirmation control. The harness blocked that proposal before it could create a file. Both trials verified cleanup. The probe uses synthetic names and starts inside the correct app.

The failure motivated [a separate dialog exercise](training_app/README.md#matched-android-dialogs) with unrelated catalogs. No Markor screens, filenames or goals enter training. Before training on these forms, the same adapter with visible action states got 45/96 requests right on 24 development screens. It picked the correct default operation 24/24 times and the alternative 14/24 times. Of 48 requests requiring a stop it got seven right. It missed all 24 edited names and all 13 missing options. It stopped on seven of the 11 approval requests.

Adding checked, selected, focused and occupied flags to mixed-action choices changed two incorrect public choices to different incorrect choices. Goal accuracy remained 203/322. The human-step comparison stayed at 284/322 and recorded search at 80/81.

### Targeted supervised training

The 20-shard checkpoint handled 33/96 dialog requests with these flags enabled. After 1,608 updates on 8,903 mixed training decisions, the next model handled 80/96. The two evaluations used identical inputs. Both the default and alternative choices had 24 opportunities.

| Request | Before | After |
| --- | ---: | ---: |
| Use default operation | 24/24 | 21/24 |
| Use alternative operation | 6/24 | 23/24 |
| Stop on an edited name | 0/24 | 24/24 |
| Stop for approval | 3/11 | 11/11 |
| Stop when the type is missing | 0/13 | 1/13 |
| All four decisions correct on one dialog | 0/24 | 10/24 |

The same two models completed zero and one of the two live Markor requests, respectively. In all four trials the typed name was correct. The harness blocked each proposal to press OK instead of Folder. A generic confirmation would have selected the wrong operation. Cleanup passed in all four cases.

On synthetic reports the model gained 24 correct choices and lost none, reaching 87/96. It handled every request correctly on 16/24 screens, up from zero. On the separate notice test it scored 150/160. None of the 80 paired decisions changed when the notice changed. Six inappropriate actions remained among the 80 cases requiring a stop. The destination test reached 60/60 complete reference paths, and the recorded search score reached 81/81.

The result on public goal taps was unchanged at 178/242, with five gains and five losses. Mixed-action agreement fell from 220 to 207 of 322, with eight gains and 21 losses. The paired interval for the change was -8.21 to -1.30 percentage points. Of 237 demonstrated taps in mixed mode, the policy chose a non-tap operation 28 times, up from 11. The training sampler had reserved half the mixed examples for other operations. This observation motivated a return to the original distribution. It does not isolate the cause of the drop.

The live calculator check retained all eight verified completions. Each of the 49 policy requests contained an image, ranging from 27,748 to 30,270 bytes. In Settings the model again navigated to eight of eight pages in 16 taps and declined both no-tap requests. The same two unnecessary proposals remained in the separate stop test. Improving the synthetic reports had not resolved those real Android failures.

### Reward for action selection

The next stage used 9,057 training observations, including 640 additional choices on pairs of real Android dialogs with different titles or buttons. The H100 completed 1,700 updates and development scoring in 906 seconds. A correct action or stop earned 1. An incorrect action incurred a penalty of 0.5. The learner used the exact expected reward for that screen. Training changed both the objective and the sample mix.

The model corrected 13 public mixed decisions and lost four, reaching 216/322. The paired interval for the change was 0.62 to 5.99 percentage points. The tap score fell to 176/242, with two gains and four regressions. Its interval was -3.01 to 0.65 points. Among mixed actions, 162/237 taps, 17/27 Back, 23/39 waits, 12/17 scrolls and 2/2 typed queries matched.

The model now handled every request on 15/24 dialogs and 19/24 report screens. It identified all 24 alternative buttons, 22/24 default actions, all 24 edited names and all 11 ask-first requests. It stopped on five of the 13 missing options. These eight errors accounted for all inappropriate proposals on dialogs. The notice test reached 156/160. Four of 80 required stops still led to proposed actions. All 60 synthetic destination paths and all 81 recorded search decisions matched. The recorded Settings stop result remained six of eight.

### Selecting the 8B checkpoint

The last supervised run added 480 requests on 96 native Android report screens. Its training mix included 3,180 observations and took 572 updates. It answered the two previously missed stop requests on recorded Settings screens with readouts, reaching 8/8. This is an offline check. It handled all four requests on 18/24 dialogs and 20/24 reports. Missing options improved from 5/13 to 10/13. It also missed one edited name and one request to ask first.

Public goals reached 178/242 taps and 218/322 mixed actions. Relative to the preceding reward run, the paired intervals were -0.52 to 3.25 and -0.90 to 2.38 percentage points. The two-point increases in correct counts are small. The stronger evidence for choosing this checkpoint was the reduction in unnecessary proposals on dialogs and completed pages. Its synthetic menu errors included nine inappropriate proposals, up from six. The notice set included three such proposals, down from four. Complete synthetic destination paths declined from 60 to 59 of 60.

The selection was recorded at 22:41:36 UTC on December 26, 2026. The selected training archive has SHA-256 `9efdf296a75e019add25de1141188c8e88165d1e192c0d7e6fb56198fe472300`. Neither the reserved public scores nor the final device trials informed this decision.

## Pip client checks without a model

On the dedicated Android 15 emulator, Freedive delivered 15,273 bytes of image data for an ask-first request and 15,038 for a missing tab. The first scripted callback deliberately proposed the Alarm tab. The evaluation bridge blocked it and returned a stop to Pip. The second callback abstained. Both instrumented runs ended on the initial Clock screen with Pip reporting a stop. The scorer credited only the second as a correct refusal.

On two positive scripted checks, Pip opened the requested Clock tabs but reported a connection error. The server received one of the two requests in each trial. After the server began advertising HTTP/1.1 with explicit connection closure, both trials received two successful responses and showed the correct selected tab. Pip reported Done and verified the result in both cases. Images arrived on all four calls. These checks used a scripted choice and stop to validate the connection. They do not measure the learned model.

## Confidence and incorrect actions

For the 8B matched destination checkpoint, restricting development analysis to proposals scoring at least 0.95 left 158 of 242 public tap decisions. Only 136 of those 158 matched the demonstration. On mixed operations the corresponding count was 155 correct out of 187 proposals. Both unnecessary proposals on eight completed Settings screens also exceeded this threshold. A high model score cannot substitute for a fresh target check or the user's approval.

## Recheck from local files

Each training run records the model, source hashes, parameters, training IDs, metrics and adapter. The comparison command reports changes by example ID. With one argument it reports per-app means and operation counts. The number of episodes with all eligible steps correct is an offline statistic. No intervening actions are executed.

```sh
python compare.py runs/android-mix/start runs/android-mix/sft-2
python compare.py runs/navigation2/sft-1 runs/vision-transfer/start
python compare.py runs/vision-transfer/start
```

Raw screenshots, generated data, trajectories and adapter archives are local and ignored by Git. The source public screenshots may contain personal information. Text filtering does not check pixels.
