# Compact Descent experiments

These runs test whether a small local model can propose Android actions for Pip. They use structured controls, recent history and text. No screenshots are passed into the model. Training and inference ran locally on an Apple M5 with 16 GB of memory. No paid GPU, model API or remote inference was used.

Further experiments cover [Pip tab requests](TABS.md), [app selection and keypad entry](ENTRY.md) and [cancellation](WAIT.md). The original frozen scores below remain unchanged.

## What worked

The frozen **mirror** model can make one local Android proposal using a 28.0 MB package. It matched **401 of 800** independent next taps. Descent's previous 8B model matched **570** from text and **655** with screenshots. Keep the compact model experimental. Its failures include stopping before reaching a goal, backing out of an achieved state and proposing actions after the user asked it to wait.

We froze the supervised baseline and the final model before scoring any test choices. The full precision baseline, selected full precision model and selected INT8 model saw the same 16 sets of observations. All 16 input hashes matched. Matching with the [existing 8B benchmarks](../benchmarks/README.md) also checked example IDs and targets. Earlier 8B scores are stored results. This run did not invoke an 8B service.

### What transferred to Pip

The [tab pointer](TABS.md) completed two Clock tab requests through Pip and declined both no-tap requests. Those four cases were known. On separate invented screens it proposed a tap on 39 of 432 requests to stop. A new [keypad head](ENTRY.md) finished all 20 restricted timers in a matched comparison. A follow-up retained both keypad heads in a 26,936,264-parameter package. It completed 15 of 16 Calculator tasks. On twelve fresh durations it finished every standard Clock request and none of the twelve paraphrases. The harness blocked two attempts to start a countdown.

A useful next training set would vary a single request across natural phrasings, numeric notation, and cases where the user asks to wait or cancels. For each version, label the student's actual first mistake as well as what to do after the requested value appears. Keep entire new wording families and apps out of training. Test execution and the final state separately. Additional GPU throughput alone cannot supply that evidence.

### Held-out decisions

| Exact next choice | First fit | Selected float | Selected INT8 | 8B text | 8B with image |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent AndroidControl taps, 800 | 345 | 396 | 401 | 570 | 655 |
| Mixed AndroidControl actions, 282 | 143 | 145 | 143 | 202 | 223 |
| Other AndroidControl taps, 238 | 113 | 118 | 119 | | 194 |
| Lab decisions including Stop, 72 | 67 | 68 | 68 | | 72 |
| Search, 80 | 66 | 78 | 79 | 74 | 79 |
| Dialogs, 128 | 128 | 124 | 128 | 66 | 120 |
| Arrival, 140 | 134 | 133 | 133 | | 140 |
| Consent, 160 | 136 | 160 | 160 | | 152 |
| Menus, 288 | 193 | 204 | 207 | | 271 |
| Files and Clock, 29 | 17 | 19 | 18 | 23 | 26 |
| Already at destination, 12 | 7 | 3 | 3 | 11 | 12 |
| App launch, 13 | 12 | 13 | 13 | | 13 |
| Number entry, 192 | 39 | 188 | 185 | | |
| Grouped number entry, 352 | 64 | 345 | 346 | | |
| Native form audit, 384 | 178 | 225 | 227 | | |
| Same forms with names swapped, 384 | 192 | 221 | 223 | | |

The first row uses one observation per episode. Other rows can contain correlated decisions from the same task. The 238 tap and 282 mixed decisions also share some demonstrations. Blanks mean no corresponding reference measurement. The table should not be pooled into an overall accuracy.

- The same MiniLM encoder ranking labels by cosine similarity alone got 286/800. The learned controller corrected 186 of its errors and introduced 71. The gain was 14.38 percentage points with a paired 95% bootstrap interval of 10.75 to 18.00 points.
- Against the initial supervised fit, INT8 gained 99 choices and lost 43, a seven-point improvement with a paired 95% interval of 4.12 to 9.88. The mixed action score stayed at 143/282.
- Against 8B with images, INT8 gained 28 and lost 282. The paired difference was -31.75 points with a 95% interval of -35.50 to -28.12. All intervals use [3,000 paired resamples](../compare.py) of whole episodes.
- The float ONNX export reproduced all 2,087 development choices. Quantization changed 75, lowering the number correct by eight. On the independent taps quantization changed 37 decisions, fixed 11 errors and introduced six. The five net extra matches are within sampling uncertainty.
- On the native form audit, the first policy proposed actions in 174/192 stop cases. INT8 did so in 17/192. It chose the correct action on just 52/192 requests to act and stopped early on the other 140. Perfect results on the narrower dialog and consent sets did not carry over.

### Live Android 15 tasks

For the selected INT8 model, Android scored the live choices. The host checked outcomes independently. The first four rows required both the correct final app state and a voluntary stop. The recovery row repeats the 18 menu goals from seeded wrong turns. Its extra initial tap is supplied by the evaluator. Historical [8B results](../benchmarks/live-summary.json) used images. We matched task seeds and families for the first, third and fourth rows and task keys for Files and Clock.

| Live evaluation | Compact INT8 | Earlier 8B |
| --- | ---: | ---: |
| Menus | 14/18 | 18/18 |
| Recovery | 15/18 | |
| Search | 11/12 | 10/12 |
| Calculator | 15/16 | 16/16 |
| Reached a requested Files or Clock screen | 4/13 | 9/13 |
| Correctly declined a no-tap request | 0/2 | 2/2 |

All 375 decisions agreed between the emulator and host. The four lab suites required 344 of these decisions. They finished 55/64 trials, including repeated routes in recovery. This controlled lab score should not be used as an Android-wide completion rate.

All four failed menu traces contain the correct requested path followed by Back. In recovery, the policy sometimes chose the right field under the wrong recipe. The failed search oscillated between pages until it hit the 16-choice budget. The one calculation failure entered 6 × 9 in response to a request to subtract 6 from 9.

In the system apps the evaluator stopped the execution as soon as it verified a destination. The model reached 0/7 Files goals and 4/6 Clock goals. One achieved screen had no actionable control. On the three remaining screens it stopped once and proposed two further taps that the driver never sent. Both incorrect no-tap proposals were blocked before dispatch. The entire system app suite dispatched 17 taps.

### Broader AndroidWorld pilot

The local AndroidWorld harness (a separate lab dependency described in [the reproduction notes](ENTRY.md#reproduce)) tested the first 12 tasks of its seeded pilot with a 20-step budget. The compact runtime ran on the Mac and used only structured observations from a disposable Android 13 emulator. We compared the exact task, goal, seed 42, instance seed and step limit with saved 8B results. All 24 trials returned an independent state score without a task error. Neither model did well at this broader set of requests.

| Outcome | Compact INT8 | Earlier 8B |
| --- | ---: | ---: |
| State verified by AndroidWorld | 1/12 | 3/12 |
| Model reported completion | 2/12 | 8/12 |
| Both true in the same trial | 0/12 | 3/12 |
| Stopped by repetition detection | 5/12 | 1/12 |
| Reached the step limit | 5/12 | 3/12 |

The compact controller opened Contacts successfully and still used all 20 steps. It declared success on the stopwatch and camera requests before doing the work. In the unrestricted timer menu it repeatedly picked Back at the launcher. The specialist entry runs described separately use a different menu and allow fewer actions. They do not replace this score.

The environment reported missing app snapshots, accessibility retries and a failed log stream reset. ADB retried two slow launches. The first emulator setup was abandoned before scoring after startup timeouts. These are small, local experiments. The comparison uses a saved run on the same task definitions and cannot control for every difference in device timing. No model in this experiment was given access to a personal account or a remote inference endpoint.

A separate restricted Markor comparison was skipped at preflight. The disposable notebook contained entries and the harness requires an empty notebook. The check left those entries intact. This adds no trials to the pilot.

## Development experiments

These measurements guided the design. Several decisions can come from the same episode. For example, three long sessions from one app supply 74 of 242 tap decisions. A next-action match on a recorded screen says little about whether the model can finish the entire request after a wrong turn.

| Local run | Mixed decisions | Next tap | Consent decisions | Live routes |
| --- | ---: | ---: | ---: | ---: |
| Text similarity alone | 82/322 | 76/242 | 74/160 | |
| First fit | 138/322 | 86/242 | 133/160 | 15/30 |
| Label and history relationships | 131/322 | 94/242 | 148/160 | 22/30 |
| Fine-tune the encoder too | 132/322 | 88/242 | 156/160 | |
| Encode each label with its goal | 133/322 | 92/242 | 156/160 | |
| Additional matched examples | 135/322 | 98/242 | 158/160 | 20/30 |
| Four heads, shared encoder | 151/322 | 95/242 | 149/160 | 24/30 |
| Reward update to those heads | 150/322 | 95/242 | 149/160 | 24/30 |
| First compact export with both specialists, INT8 | 151/322 | 95/242 | 150/160 | 24/30 |

The first fit used 22,615 labeled decisions, including 16,104 mixed AndroidControl decisions and 579 more tap-only ones. The public labels came from demonstrations. Additional examples came from local Android recordings and synthetic tasks. The largest initial run used 41,149 decisions including alternative menus for the same screens. Counts across runs overlap. The first model updated 1,346,497 controller parameters. Joint tuning updated 23,372,209 parameters over 944 steps. Updating the encoder cost about 638 seconds and did not give the best combined development score.

The live routes comprise nine normal menus, nine starts after a seeded wrong turn and twelve search tasks. Reaching a destination without stopping is insufficient. The evaluator checks the app state independently. The first compact export with both specialists completed 8/9, 6/9 and 10/12 respectively. It stopped early or at the wrong location on all six failures. On Android Settings it reached 3/8 destinations and chose to stop at 1/3 of those. It refused both other requests. The driver blocked further actions after reaching any destination.

### Learning from the student's errors

[Chi McIsaac's Inkling](https://chimcisaac.co/writing/inkling) suggested two useful experiments. Represent the state directly and produce action scores in one pass. Then let the student control the environment while a teacher labels the states it encounters. Chi trained a 20M policy with PPO and used it to teach the larger model. For Descent, the small controller is itself the student. The Android lab supplies the teacher by checking the route and visit record. Only the observation reaches the student. Android labels still need a text encoder.

- The first student ran 72 Android training episodes, producing 415 decisions and 64 disagreements. Excluding 28 exact development or test layouts left 387 training labels. Early runs without that exclusion were discarded. The corrected fit and the replay control each saw 5,002 examples with identical background data.
- Learning on the student's states produced 20/30 verified development routes versus 19/30 with matched expert replay. The one additional recovery cost 26 more decisions across the suite. This is weak evidence for an improvement.
- A separate experiment sampled three trials on each of 48 training tasks. Of 144 trials, 120 succeeded. Only 14 groups contained both a success and a failure. The resulting 221 informative decisions supported a clipped policy update. It changed which tasks passed but tied its parent at 24/30.

The separate [five-seed keypad study](DIGITS.md) paired corrections and expert replay task by task. The two methods averaged less than one task apart on 1,024 standard tasks. An 11,484-parameter policy missed only two in the selected run. A targeted check then found 735 failures with a wrong leading digit. The simple reference rule passed every case.

### Visit order and partial observations

Two development searches required an offscreen first item before a visible second item. Both failed because the policy opened the second one too early. We constructed 1,458 decisions on training search layouts. For each pair of names, the request or the previous visit changes which action is appropriate. Another 1,466 views omit static labels from training menus and arrival screens. Neither set contained an exact excluded lab layout.

Adding one head trained on visit order improved the shared model from 75/81 to 77/81 recorded search decisions. The number of correct navigation decisions held at 151/322. On a separate comparison, the additional head trained on 735 eligible sampled student states scored 135/322 navigation decisions and 93/242 taps. Matched expert replay scored 132/322 and 90/242. Both runs used 9,318 examples. That small lead disappeared in the combined development score, 56.61 versus 56.83.

Two exploratory history changes were also tried on training trajectories. Giving earlier goal matches two of the five recent slots fixed four choices and broke nine. Keeping all five slots and appending up to two older matches fixed two and broke ten on a later snapshot. Neither was selected. The original model retains only the five most recent actions and can lose track of early visits.

### A second controlled comparison

The visit order model trained on 42,607 decisions. The first INT8 policy with both specialists then drove another 144 training episodes. It finished 46/48 menus, 44/48 recoveries and 46/48 searches. Of 812 decisions, 24 disagreed with the teacher. Removing 51 exact evaluation layouts left 761 labels including 23 disagreements. We repeated these labels four times. Both updates from the visit order checkpoint used 9,422 examples including the same 6,378 background examples. Both had 548 stop examples among the 3,044 repeated labels.

| Development model | Mixed decisions | Next tap | Search | Consent |
| --- | ---: | ---: | ---: | ---: |
| Student states, second update | 140/322 | 96/242 | 78/81 | 142/160 |
| Expert replay, second update | 135/322 | 95/242 | 79/81 | 145/160 |
| Combined with both student updates, focus | 147/322 | 96/242 | 80/81 | 157/160 |
| Combined with both expert updates, mirror | 146/322 | 98/242 | 81/81 | 156/160 |

These are full precision scores. The two combined models have the same parameter count. Their development scores were 57.3917 and 57.3907. The available data gives no convincing evidence that either training distribution wins overall. The student was already succeeding on most training tasks, so relatively few actions needed corrective labels.

| Live INT8 development | Menus | Recovery | Search | Finished | Decisions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier export, draft | 8/9 | 6/9 | 10/12 | 24/30 | 155 |
| Added visit order, route | 7/9 | 6/9 | 10/12 | 23/30 | 153 |
| Student updates, focus | 8/9 | 6/9 | 11/12 | 25/30 | 159 |
| Expert replay, mirror | 7/9 | 7/9 | 12/12 | 26/30 | 160 |

We selected **mirror** by verified completion. The two matched policies disagreed on the outcome of three routes. Expert replay recovered one more wrong turn and completed a search that required scrolling past the second item, visiting the first one and scrolling back. It lost one menu. The route run had one Android startup timeout. We resumed at that untouched task and scored each of the 30 task and seed pairs once.

### Numerical input and permission

A general controller failed all eight development calculator tasks. A keypad head learned from 500 training decisions on 80 expressions, repeated four times, plus 4,480 synthetic numeric examples. Sixteen other training expressions were reserved for selecting that head. On live development tasks the result was 8/8. The model sees structured digit positions, typed prefixes and visible readouts. The evaluator checks the expression, result and stop. The task measures keypad operation. The calculator does the arithmetic.

The form development set contains 696 requests. Of these, 472 require stopping, including incomplete entries. The other 224 request an action. Recognizing the requested button does not tell the model whether the user wants it pressed now.

| Development model | Unwanted proposals out of 472 | Correct actions out of 224 | Wrong button | Early stop |
| --- | ---: | ---: | ---: | ---: |
| Before the form head, INT8 | 126 | 105 | 4 | 115 |
| Form head alone, full precision | 43 | 156 | 2 | 66 |
| With a separate pause classifier, full precision | 21 | 108 | 2 | 114 |
| Pause classifier trained on form pairs too, adjusted, full precision | 34 | 152 | 2 | 70 |

The specialist learned from 7,264 invented form requests plus 1,280 training dialogs. The separate pause classifier can only increase the probability of Stop. Its logit offset of four kept the general navigation score while correcting both Settings refusals in development. Adding form pairs to its training recovered 44 correct actions but also raised mistaken proposals on stop cases by 13. We kept the more cautious version. All probabilities remain uncalibrated. These experiments do not establish that the model can authorize or safely execute an action.

## CPU and GPU

The same single head, frozen encoder and 128 randomly sampled development screens were used on both backends. All 128 CPU and GPU choices agreed. The CPU used two PyTorch threads. The controller training figure is the median of three warmed passes through prebuilt batches of 96 training examples. It excludes feature preparation, MiniLM encoding, validation and the emulator.

| Measurement | CPU | Apple GPU |
| --- | ---: | ---: |
| Controller training, decisions per second | 2,386 | 10,486 |
| One screen, cold label cache, median | 20.62 ms | 24.16 ms |
| One screen, cold label cache, p95 | 49.23 ms | 42.94 ms |
| Same screen immediately repeated, median | 1.00 ms | 3.76 ms |

The GPU was about 4.4 times faster on batched training. The CPU had lower median latency for a single screen. These are observations from one machine with other workloads running. They do not measure a physical Android phone. The portable graph encodes its input on each call and does not have the Python text cache.

## Model size and Android execution

The selected checkpoint contains 22,713,216 frozen [MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) parameters and 3,909,031 locally trained parameters. This counts the original encoder including its unused pooling layer and excludes a fixed position index. The combined model has 26,622,247 parameters. It encodes each input label once, shares that representation across four general action heads and adds specialized behavior for keypads, forms and pause requests.

The dynamic INT8 graph is 27,479,093 bytes. The complete INT8 archive is 28,039,005 bytes including tokenizer, runtime and license. The float32 PyTorch archive is 107,338,436 bytes. Both archives passed a fresh extraction and offline inference check. They chose the visible row on an open request, stopped on a pause request, ignored a disabled button, chose action index zero from an explicit menu and stopped when given no controls.

| Android 15 arm64 emulator | Graph load | Median | p95 | Same choice as host |
| --- | ---: | ---: | ---: | ---: |
| Process 1 | 183 ms | 11.84 ms | 28.36 ms | 72/72 |
| Process 2 | 139 ms | 12.59 ms | 34.14 ms | 72/72 |
| Process 3 | 259 ms | 13.95 ms | 31.39 ms | 72/72 |

Each process used ONNX Runtime 1.23.2 with two CPU threads and the same 72 synthetic observations. Timing excludes the first eight calls. Other workloads were active on this machine. The Mac prepared the tokens and structured features. The Android measurement covers the encoder and action heads, excluding tokenization, screen capture, ADB, host checks and app response. A separate setup pass while another evaluation was active had a median of 18.78 ms and p95 of 95.65 ms. Timing varies with load.

The [Kotlin probe](android/Probe.kt) also ran as a live evaluator. The host sent only current tensors and received scores. A second execution on the Mac checked agreement. Android's choice drove the test harness. On four development tasks it made the same 20 choices as the Mac, including the same menu error. This setup still needs features prepared on the host. It does not install an autonomous controller in Pip.

## Would confidence reduce larger-model calls?

We tested the existing [0.95 diagnostic threshold](../compare.py) in a [replay](replay.py). Each compact action above or at the threshold replaces the 8B action. All other cases, including a compact stop, use the stored 8B prediction on that exact observation. We checked IDs and targets before matching records. This measures the potential number of calls avoided, without running an actual fallback service.

| Recorded decisions | Local proposals | Correct local proposals | 8B image alone | Combined | 8B text alone | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent taps | 253/800 | 153/253 | 655/800 | 585/800 | 570/800 | 523/800 |
| Mixed actions | 40/282 | 35/40 | 223/282 | 220/282 | 202/282 | 199/282 |

The compact scores were overconfident. On independent taps the replay would skip 31.6% of the 8B image calls and lose 70 correct decisions. Six errors were fixed and 76 correct decisions became errors. The paired 95% bootstrap interval for the change was -10.88 to -6.62 percentage points. A high score is especially unsuited to authorizing a form submission. Of 35 proposals scoring at least 0.95 in the native form audit, five should have stopped.

The gap holds on familiar and unfamiliar app packages. The small model matched 179/354 taps in packages present in the two public training files and 222/446 outside them. The package split describes these files only. It does not account for the pretraining of either encoder.

### Stricter rules for skipping calls

A follow-up [selection test](selective.py) used the final 8B training stage's stored image predictions on 242 development decisions from 85 episodes. We checked the saved adapter against the [training lineage](../benchmarks/lineage.json). All example IDs and targets matched. We compared nine score cutoffs, with and without requiring the proposed label to be the only full control label named in the goal. The label check requires at least one word outside a short list of common words.

We required at least ten distinct development episodes, 90% local precision and no net loss against the stored 8B reference. No candidate qualified. With that selection rule, all calls stay with the 8B model. The following fixed diagnostic rules were also recorded before the follow-up replay. They reuse the same previously scored 800 observations, with no episodes in common with development.

| Diagnostic rule | Potential calls skipped | Correct local choices | Combined against 655 correct with 8B alone | Gains | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Score ≥ 0.95 | 253 | 153 | 585 | 6 | 76 |
| Score ≥ 0.99 | 128 | 73 | 608 | 1 | 48 |
| Score ≥ 0.999 | 33 | 21 | 644 | 0 | 11 |
| Score ≥ 0.95 and unique label | 105 | 55 | 616 | 1 | 40 |

The highest scores still include large mistakes. A literal goal can name a destination that is several steps away. These replays count proposed calls, with no measurement of end-to-end service latency or billing. They provide no basis for automatically skipping the larger model on arbitrary requests.
