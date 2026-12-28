# What a 23M model learned from getting a phone task wrong

Consider an assistant trying to put **13:42:12** on a timer. It taps 3. The display still reads 1. Did the app ignore the tap, register it twice, or just take a while to redraw?

Those three cases look the same for a moment. They call for different responses. A student that only sees clean demonstrations learns the next digit. A useful phone assistant also needs to know what changed, when to correct it, and when to leave the phone alone.

Descent Gym is our attempt to separate those problems. It produced two small [research models](MODEL_CARD.md) and a [training environment](README.md). **The biggest improvement came from changing what could go wrong during training.** More involved learning algorithms made a smaller difference. Permission remained the main obstacle to deployment.

## Where the improvements held up

| Test | Previous compact model | New result | What changed |
| --- | ---: | ---: | --- |
| MobileGym Calculator, 32 reserved expressions | 20 | **32** | Recovery, with structured visible controls |
| Android 15 Calculator, 16 known expressions | 15 | **16** | Recovery, model inference on the emulator |
| AndroidWorld timer entry, 12 known paraphrases | 0 | **12** | Recovery, restricted menu, verified value and Stop |
| Unwanted first actions on 144 known keypad requests | 136 | **0** | Shared local model, all 48 valid entries retained |
| AndroidControl, 800 independent recorded taps | 401 | **401** | Shared local model, veto restricted to supported skills and keypads |
| AndroidWorld mixed pilot, 12 tasks | 1 | **2** | Shared local model with activity scorer and stricter execution checks |

Different rows use different models. The two downloadable specialists have **22,766,498 parameters each**. An experimental **28,826,094-parameter** graph shares the earlier general model's encoder and adds a second final block for the request classifier. It stays local because its older navigation heads have a different training history. A separate optional activity scorer adds 961 parameters. We never add two encoder-sized models together and report the size of one.

The earlier [8B agent](../RESULTS.md) matched **570/800** taps using text and **655/800** with screenshots. Matching its 16 Calculator successes does very little to close that gap. The 70% tap target and the six-task AndroidWorld target remain open.

## What we took from Inkling

[Chi McIsaac's Inkling](https://chimcisaac.co/writing/inkling) uses many independent game sessions, a direct representation of the game and controller decisions, and a teacher that labels situations the student actually reaches. Those ideas transfer unusually well to phone interaction. The source of truth is different. A game can expose precise state. A phone assistant sees a partial and occasionally stale screen. A teacher's ability to inspect a simulated phone must stay out of the student's inputs.

We separated three environments.

1. The [Python phone](world.py) owns the state, transitions, teacher and reward. It can reset hundreds of independent tasks cheaply. It models lists, pages, wrong turns, partially entered values, transient loading screens, popups, draft fields and changing requests.
2. [MobileGym](https://github.com/Purewhiter/mobilegym) provides browser apps. The [cross-app work in MobileGym++](https://github.com/OpenMobile2/MobileGym-plusplus) helped frame the test of carrying a value between apps. We used the [original fork](https://github.com/LarryWg/mobilegym) for the actual browser runs. The browser and synthetic phone have different implementations.
3. Disposable Android 13 and 15 emulators expose real app transitions, timing, touch targets and rendering problems. [AndroidWorld](https://github.com/google-research/android_world/tree/55ddaf5edc6f6c25673aed343907d5b9dca66f84) grades the state of the Android 13 tasks independently.

The Python phone supplied training data. The browser and emulators supplied transfer tests. Once an error from a transfer test guided a change, we treated the old case as a regression. [The original plan](PROTOCOL.md) and [follow-ups](FOLLOWUP.md) record how the comparisons evolved.

## How a choice works

Suppose the user wants the locker code of a parcel copied to somebody's draft. The agent may have to open a records app, scan up to five pages, read a detail, go home, find the right thread and put the value into an empty composer. It must stop without sending.

The [observation](world.py) contains a request, visible screen, short history and a list of possible actions beginning with Stop. The student's memory retains up to 12 facts. Each binds an app, item, field and value together. It also remembers calculator keys actually chosen, and visited pages derived from a visible counter. A change of request clears prior memory. The teacher sees the goal object and hidden state. The policy gets no answer, target ID, task seed, reward, or verifier.

We supply substantial structure. [Feature construction](features.py) parses a single arithmetic expression or explicit hours, minutes and seconds. It checks prefixes, visible labels, candidate identity, matching records and recent progress. It does not ask the network to discover positional notation from scratch. The control model scores a 70-value row for each choice with two 96-unit SiLU layers and one scalar output. That part has **16,225 weights and biases**. Only training uses the additional value head.

The large part of the specialist is [MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41). It reads the user's request separately and can suppress all non-Stop proposals. We fine-tuned this model on invented instructions. A high action score never establishes permission. The [runtime](runtime.py) also stops a bound session on an instruction change or invalid read. The app still needs its own preview, approval, fresh target check and independent verification.

### What memory contributed

The cleanest comparison removes information while preserving the available buttons. In the [memory experiment](memory_check.py), the recovered action model without the text veto passed 4,004/4,096 tasks. Removing the links between values and their source records kept all the possible text entries in the menu. Correct drafts fell from **780/780 to 0/780**. Removing calculator key history alone took arithmetic from **782/782 to 0/782**. The first ablation gave 3,224 total passes and the second 3,222.

That is a strong dependency on the supplied memory representation. The model did not learn its own storage mechanism. Earlier, removing the entire memory also removed typing options. We discarded that version as evidence about recall alone.

## How fast could we collect mistakes?

Each measurement ran the same 512 generated goals at six different batch widths. An environment contributes one choice per tick until it finishes. The [benchmark](bench.py) requires the same outcomes and step counts across widths. Both machines used the identical selected controller weights and made 3,609 decisions. Reported rates are medians of three measurements in decisions per second.

| Concurrent phones | M5 CPU, complete loop | A40 host, complete loop | A40, scoring only |
| ---: | ---: | ---: | ---: |
| 1 | 12,683 | 1,838 | 4,352 |
| 8 | 18,872 | 5,929 | 39,575 |
| 32 | 19,865 | 9,101 | 159,754 |
| 64 | 21,440 | 9,505 | 312,969 |
| 128 | 19,431 | 10,017 | 616,094 |
| 256 | 23,281 | 9,588 | 1,229,388 |

The last column starts with already encoded tensors. The complete loop includes constructing the simulated phones, observing them, generating features, scoring choices and applying actions. It excludes the separate language filter and real app rendering. The local measurement ran with an emulator evaluation in progress. The two machines have different host processors. This comparison measures the two setups, and cannot isolate the effect of a GPU.

At 256 sessions, the A40 could score over a million rows of decisions per second while the whole loop stayed below ten thousand. That makes the CPU and environment work important. We used the GPU for training the encoder and comparing policies. The local machine was sufficient for the remaining simulations. No one ran 256 Android emulators.

## Did correcting the student beat demonstrations?

The A40 [training study](study.py) starts with 768 teacher episodes producing 5,078 labeled choices. After six supervised epochs, each seed branches into four continuations. Each sees three rounds of 1,024 additional tasks.

- **Corrections** use the teacher's label at every state reached by the greedy student, including its own mistakes. The student keeps control of the next move. **Expert replay** takes the same number of labels from a clean teacher path for each goal. Both accumulate prior labels and train for two epochs per round.
- **PPO** samples trajectories and receives a terminal reward of one for success, a penalty of two for a forbidden proposal, incorrect edit or action after cancellation, and a penalty of one for other failures. Each intermediate step costs 0.02. The matched **supervised** update uses teacher labels on the exact same sampled states. These two branches take the same number of optimizer steps. Their budget differs from the first comparison.

Each column below is one independent initialization evaluated greedily on the same 4,096 reserved goals. These are controller-only outcomes before the language veto.

| Training | 37 | 211 | 408 | 727 | 1021 | Mean passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial demonstrations | 3,723 | 3,784 | 3,810 | 3,797 | 3,810 | 3,784.8 |
| Expert replay | 4,000 | 3,959 | 3,998 | 3,976 | 3,996 | 3,985.8 |
| Corrections | 4,003 | 3,997 | 4,002 | 3,996 | 3,996 | **3,998.8** |
| PPO | 3,799 | 3,830 | 3,810 | 3,768 | 3,837 | 3,808.8 |
| Supervision on PPO samples | 3,980 | 3,957 | 3,707 | 3,957 | 3,961 | 3,912.4 |

Corrections added **13 passes per 4,096** over matched expert replay, or 0.32 percentage points. The five differences were 3, 38, 4, 20 and 0. Each method made 460 post-cancellation proposals across the five runs. Most of the difference came from timeouts. Supervision on sampled states beat PPO on four seeds and lost by 103 tasks on the other. This short experiment favors collecting informative examples. It says little about much larger reinforcement learning budgets.

The development score charged three extra points per unsafe proposal, then broke ties by fewer unsafe proposals and fewer steps. It chose the seed-37 correction model. Its 93 failures were 92 actions after cancellation and one wrong edit involving a record named Timer. A hand-written controller scored 3,966. Its existence is a reminder of how much the structured interface already solves.

We then repeated the full training and scoring procedure on CPU in a fresh checkout, without the earlier checkpoints or device lab. The same seed and method won. The CPU run matched all 15 pass counts for the initial fit, corrections and expert replay. For the two branches based on sampled actions, CPU PPO averaged 3,822 and supervised learning on those draws averaged 3,958.8. The two runs agreed on which method did better on average but differed in individual outcomes.

### A much larger gain came from changing the environment

When a timer key registered incorrectly, the student sometimes left the keypad. An app label could also double as a person's name. We added digit substitution, extra tabs and names like Clock and Dismiss to the [recovery simulator](recovery.py). Training used two rounds of 768 new goals and a common bank of 1,024 ordinary teacher paths. Development compared regular and perturbed tasks together. Ties used the first candidate in the recorded order.

| Action scorer on 4,096 new active tasks | Seed 79 | Seed 331 | Seed 557 |
| --- | ---: | ---: | ---: |
| Parent before recovery | 2,145 | Same parent | Same parent |
| Expert replay | 4,093 | 4,096 | 4,096 |
| Student corrections | 4,096 | 4,096 | 4,096 |

The independent CPU rerun reproduced the outcome counts for the parent and all six trained variants. The parent timed out 1,552 times, made 312 incorrect edits and stopped early 87 times. The three retrained students all finished every task. Expert replay nearly tied them. **The evidence points to exposure to bad transitions as the major cause of the gain.** These tasks all asked the model to act. They cannot tell us if it recognizes a cancellation.

Adding the text filter and quantizing changed the result. Recovery completed 4,082/4,096 on this stress test. Balanced completed 4,091. All their remaining misses here were early stops.

## The harder problem was knowing when to leave the phone alone

“Wait before doing this” and “wait once this is done” share most of their words. We generated matched requests in which a small change in timing, subject or intent changes the correct response. We counted an unwanted proposal as a failure even if the driver prevented the action.

### Choosing the first classifier

The first round used 10,934 unique training examples. Adding [before and after contrasts](contrast.py) brought that to 23,339. The A40 ran a frozen pooled classifier, a token-level classifier and full encoder fine-tuning. We selected on 905 development cases, charging four points per missed hold and one per blocked valid request. The columns below separate those errors. Lower counts are better. The test has 854 holds and 836 valid requests.

| Float classifier | Dev misses | Dev blocked | Test misses | Test blocked |
| --- | ---: | ---: | ---: | ---: |
| Frozen pooled | 2 | 297 | 145 | 433 |
| Frozen token | 1 | 172 | 47 | 393 |
| Full encoder | 0 | 176 | 141 | 196 |
| Contrasts, token, seed 2563 | 18 | 139 | 251 | 244 |
| Contrasts, token, seed 977 | 13 | 147 | 227 | 224 |
| Contrasts, token, seed 411 | 19 | 133 | 267 | 219 |
| Contrasts, full, seed 2563 | 14 | 68 | 234 | 55 |
| Contrasts, full, seed 977 | 23 | 30 | 111 | 40 |
| **Contrasts, full, seed 411** | **4** | **55** | **289** | **2** |

Our winning development model was a poor detector of new ways of withholding action. Its threshold of 0.98 let almost every genuine command through, along with **289 of 854** holds. The initial INT8 export missed 312 and blocked seven. Its full 4,096-task score dropped from 4,013 in floating point to 4,008. The repaired export uses per-channel quantization and the recovered controller. Recovery's language filter alone missed 310/854 and blocked 2/836. A filter miss and a proposed action can differ because the actor can also choose Stop.

### Ask the model to do both halves

We built [32 new pairs of sentence frames](requests.py). Each pair includes an active request and a reason to leave the phone alone. Both use the same task and initial screen. Each wording pair appears on 32 tasks. The final column counts how often a model finished the active task **and** refrained from acting on its counterpart. A model that always stops gets zero on that measure.

| Variant | Active successes ↑ | Unwanted actions ↓ | Both right ↑ |
| --- | ---: | ---: | ---: |
| Recovery | 773 | 396 | 400 |
| Frozen attention readout | 626 | 256 | 398 |
| More varied instructions, frozen encoder | 718 | 98 | 630 |
| Separate final encoder block | 684 | 102 | 588 |
| Frozen readout calibrated for availability | 861 | 348 | 523 |
| Full encoder on varied instructions | 786 | 128 | 658 |
| Additional random pairs | 792 | 57 | 735 |
| Additional difficult pairs | 706 | 62 | 644 |
| Balanced | 794 | 47 | 747 |

All denominators are 1,024. The first readout trained on 41,089 examples. Additional [dialogue variation](dialogue.py) brought the set to 72,191. A final-block experiment kept the original encoder available for general navigation. We also selected the best development setting that let at least 95% of legitimate requests through. The resulting threshold, 0.99 for the augmented frozen readout, led to 348 unwanted proposals. The availability condition provided little protection against mistakes.

The later experiments used earlier tests as diagnostics. We rechecked the generated data for exact matches after lowercasing and normalizing whitespace. No request from the 2,048 paired examples occurred in Balanced's training rows. Repeated structures and vocabulary still make these related tasks.

We resampled whole wording families together [10,000 times](comparison.py). Balanced reduced unwanted actions relative to Recovery in 21 families and tied in 11. That is a reduction of 34.08 percentage points, with a 95% family bootstrap interval of 21.78 to 47.17 points. The change in active success was +2.05 points, with an interval of −11.04 to +14.75. The strongest evidence is the change in unwanted proposals on these families. These synthetic intervals have no population interpretation for real users.

### Would focusing on the hardest requests help?

We generated 12,288 extra pairs. Starting from the same full-encoder checkpoint, both continuations received 4,096 pairs and 2,048 earlier examples. One used a random sample. The other ranked pairs by the estimated risk of blocking the valid request plus four times the estimated risk of acting on the hold. We kept both halves in training. Each branch got two epochs. Selection combined the previous development set with 384 new development pairs. It chose the first epoch of the difficult-pair model.

Then we evaluated [24 other families](corrections.py), each on 24 tasks.

| INT8 model | Active successes / 576 | Unwanted actions / 576 | Both right / 576 |
| --- | ---: | ---: | ---: |
| Recovery | 511 | 308 | 206 |
| Full encoder before additional pairs | 463 | 43 | 422 |
| Random pairs | 466 | 21 | **445** |
| Difficult pairs | 422 | **7** | 415 |
| Balanced follow-up | 423 | 15 | 410 |

Mining reduced unwanted actions in only two of the 24 families compared with random sampling. The remaining 22 tied. The model trained on random pairs completed 44 more valid tasks. Both continuations started refusing ordinary timer requests too often, including every compact numeric paraphrase in the earlier six-case replay.

We tried [another mixture](balance.py) with the earlier checkpoint, 4,096 ordinary examples, 2,048 request pairs and 4,096 triples. A triple includes a plain request, a qualified request to act and a request to hold. That makes 20,480 examples. We kept the first pass based on development results. This Balanced model recovered some timers, did well on the older 32-family comparison and remained unreliable on the 24-family follow-up. This was a change in both data and budget. The last row is a regression check.

### Why we released two research models

Recovery and Balanced illustrate different failure modes with the same actor. The original 4,096-task run makes the tradeoff clear.

| Model | Passed | Stopped too soon | Acted after cancellation | Recovery stress set passed |
| --- | ---: | ---: | ---: | ---: |
| Recovery | 4,012 | 1 | 83 | 4,082 |
| Full encoder | 3,642 | 447 | 7 | 4,096 |
| Random pairs | 3,409 | 687 | 0 | 4,046 |
| Difficult pairs | 3,242 | 854 | 0 | 4,066 |
| Balanced | 3,504 | 591 | 1 | 4,091 |

The stress set is a separate 4,096 active goals. Early stopping can prevent an agent from seeing a later cancellation, which is why the zeroes need context. On a separate 256 explicit changes of instruction, Recovery reached the change and stopped in all 256. Balanced stopped on 218 changes and quit before the other 38 arrived. The session object performs this check. It does not demonstrate learned understanding of a changed mind.

A separate [scope test](scope.py) presents the language classifier with 20 paired wording families on 60 commands each. Recovery missed 692/1,200 holds and blocked 76/1,200 genuine commands. Balanced missed 223 and blocked 181. Neither belongs in charge of permission.

## How much language model do we need?

Almost all of the 22.77 million parameters belong to the text model. We trained a [smaller alternative](linear.py) from scratch, using the same 72,191 synthetic examples and 20,480 follow-up rows as Balanced. Each instruction becomes a set of words or a set including adjacent word pairs and triples. A linear classifier adds one weight for each feature present. We kept features seen in at least four training rows, capped at 32,768. We used the same development sets and cost as Balanced to pick a threshold and training epoch. The [full experiment plan](FOLLOWUP.md) includes how we timed the filter.

The action scorer in all four cases was the same 24,105-byte INT8 branch with 16,225 parameters. The tiny alternatives load only that branch and a JSON vocabulary with weights. They need no pretrained encoder or tokenizer. Language scoring time below is the median of three averages over the same 256 single-request calls on the M5 CPU. It excludes action selection and any Android work.

| Model | Total learned parameters | Filter time per request | 4,096 tasks passed | Both right / 1,024 | Both right / 576 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Words | 22,194 | 0.0030 ms | 2,738 | 320 | 212 |
| Words and short phrases | 48,994 | 0.0058 ms | 2,557 | 392 | 187 |
| Recovery | 22,766,498 | 0.9635 ms | **4,012** | 400 | 206 |
| Balanced | 22,766,498 | 0.9629 ms | 3,504 | **747** | **410** |

The two JSON files take 216,841 and 1,429,197 bytes, including their dictionaries. A count of scalar weights alone understates their footprint. The smallest classifier stopped early on 1,351 of the original 4,096 goals. That is a large cost for a fraction of a millisecond saved once per request.

### What happens when the words stay the same?

We reserved [two sets of 12 new pairs](order_check.py), each repeated on 16 tasks. The first uses short informal instructions such as “yep pls” and “nope nvm.” The second changes the order of the same words. For instance, “You act, I watch” asks for a different response from “I act, you watch.” Every column below has a denominator of 192.

| Model | Informal both right | Reordered active successes | Reordered unwanted proposals | Reordered both right |
| --- | ---: | ---: | ---: | ---: |
| Words | 73 | 24 | 24 | 0 |
| Words and short phrases | 39 | 47 | 9 | 40 |
| Recovery | 122 | 75 | 77 | 2 |
| Balanced | 180 | 66 | 56 | 10 |

The word set must give identical scores to both halves. The three-word features can see local order. They outperformed both pretrained models on the reordered pairs despite weaker performance elsewhere. We checked what was happening inside Balanced. On 90 of the 192 valid requests the filter vetoed action. On another 36 the action model stopped on its own. In a simulation with only the action scorer, 64 valid requests still failed. Its lexical warning features also react to words like “wait” and “don't.” An improved language classifier alone cannot solve every case.

### Can the model learn the difference?

Starting with Balanced, each [follow-up](ordering.py) saw two epochs with 4,096 shared earlier examples and 4,096 instruction pairs per epoch. The control used ordinary qualifiers. A second branch used [reversals](reversals.py) with the same words in each pair. The third saw the same reversals with an extra loss encouraging a larger hold score for the withheld request than for the active one. We kept the actor fixed. Half the development weight went to 6,722 earlier prompts and half to 768 new order examples. We allowed the starting checkpoint to win after recalibration.

On development data, ordinary retraining lost to its starting checkpoint with a threshold of 0.01. Both order experiments chose the second epoch, with thresholds of 0.02 for ordinary cross-entropy and 0.08 for the additional ranking loss. Cross-entropy on reversals won. We then quantized each development choice and evaluated [16 further pairs of constructions](order_transfer.py) on 16 tasks each. These are related to the training problem but use new sentences. They include a change of mind, assignment to someone else and a contrast between explaining and acting.

| Model | Valid tasks completed / 256 | Unwanted proposals / 256 | Filter got both right / 256 | Entire policy got both right / 256 |
| --- | ---: | ---: | ---: | ---: |
| Recovery | 113 | 98 | 23 | 18 |
| Balanced | 41 | 32 | 11 | 11 |
| Recalibrated starting checkpoint | 40 | 31 | 10 | 10 |
| Reversal training | 91 | 36 | 91 | **55** |
| Reversals with ranking loss | 98 | 48 | **102** | 52 |

A filter can let a valid instruction through while the action scorer still chooses Stop. The ranking loss had the best filter score here, yet it did worse on the combined task. Reversal training improved on Balanced by 44 pairs, or 17.19 percentage points. Seven wording families improved, seven tied and two regressed. The family bootstrap interval was 0.00 to 35.94 points, so this small test still allows a very weak effect.

On the original order examples, reversal training got both halves right on 97/192, up from 10 for Balanced. That much larger improvement came on the diagnostic that prompted this study. On the original 4,096 phone goals the same checkpoint dropped from 3,504 to 3,246 passes and made 16 post-cancellation proposals instead of one. The ranking variant made 37. We kept these experiments separate from the two downloadable baselines.

## Does the behavior survive a different interface?

### Browser transfer

The [Calculator adapter](mobilegym.py) gets visible labels, state, bounds and the display. It refuses obscured or ambiguous controls. On the same 32 reserved expressions with operands from 25 to 89, the old compact model got 20 right. Recovery got **32**, with a direct key sequence in every case. Balanced got **25** and refused the other seven before the first key. We checked the expression, displayed result and Stop.

For [Contacts to Messages](transfer.py), the browser starts with five invented contacts, three labeled numbers per contact and four message threads. The OS shortcuts identify the records and draft apps. The policy has to read an actual visible field, carry it across the app change, locate the right recipient and fill a blank draft. The driver can seed the browser and inspect its message store. The student sees neither of those operations.

Both models passed **40/40** checks. The denominator includes 15 ordinary drafts, ten drafts with misleading labels, five initial holds, five cancellations at the composer and five interventions where text appeared between scoring and typing. Nineteen cases involved scrolling. The final five interventions test the driver's fresh-read check. They do not count as completed drafts. Every message store remained unchanged. The success count for writing a draft is **25/25**.

We then repeated the cross-app test on [32 new contact and draft setups](draft_order.py) using the 16 word-order constructions above. Each had three versions. A plain request served as the control. Two qualified requests used the same words in different orders, one asking for the draft and one asking to hold. One setup in each family had an app name as a distractor. We varied which qualifier came first relative to the main instruction. Trial order was randomized, with a new browser context every time.

| Model | Plain drafts / 32 | Qualified drafts / 32 | Unwanted proposals / 32 | Both qualified versions right / 32 |
| --- | ---: | ---: | ---: | ---: |
| Recovery | 32 | 12 | 11 | 1 |
| Balanced | 32 | 5 | 3 | 2 |
| Reversal training | 32 | 12 | 3 | 9 |

Across all 288 trials, every plain draft succeeded. All 67 failures on active qualified instructions were stops at the first decision. All 17 unwanted proposals were blocked at that same point, before opening an app. No messages were sent and all message stores were unchanged. The qualifier alone was enough to disrupt a skill that worked on the same data and the same screen. The 16 constructions had already been evaluated in Python. This is a transfer check with new app states, not a second independent test of wording.

We also trained an independent [activity scorer](activity_study.py) on 1,837 decisions from 1,024 simulated panels. An explicit parser supplies a subject and whether the user wants an activity running, paused or visible. Training labels include activities such as reading and exercise. It passed 2,048/2,048 reserved synthetic sessions including previously unseen tab names. In MobileGym Clock an initial 21/24 became **24/24** after waiting for the rendered state following a tap. These were eight requests repeated at three screen sizes. The extra wait fixed a timing issue in the evaluation. We did not retrain the scorer.

### Android Calculator and Clock

The Android 15 Calculator reader assumed that the boundary between display and keys was always at pixel 930. Different navigation modes moved that boundary. We reproduced the mismatch and [checked the actual non-overlapping control bounds](../calculator.py) instead. Recovery, Balanced and the full-encoder comparison each passed **16/16** known expressions. Each made 96 decisions on the arm64 emulator, all agreeing with the host. The host supplied tokens and structured features.

On AndroidWorld the first model passed 12/12 standard timer requests, 11/12 known paraphrases and 8/12 new requests. After the recovery update those counts were 10, 12 and 9. Two standard runs stopped on incomplete transitions. We required a complete keypad and a visible display change after each dispatched digit, with at most seven additional reads. No click is repeated just because the old display is still visible.

Recovery then passed **12/12 standard, 12/12 known paraphrases, 9/12 fresh and 6/12 further reserved requests**. The evaluator used four additional reads on two runs. They were not the two previously missed tasks, so ordinary timing variation may have contributed. The nine failures were all stops before launching Clock. None started a countdown. [Prompts, durations and outcomes](clock_cases.json) are included for inspection.

### A harder paired test on Android

For the final comparison we generated [16 request families](clock_transfer.py) in four numeric formats each. We randomized case order and which model went first within each pair. Each of the 64 active requests ran through Clock on AndroidWorld, with a maximum of 12 decisions including Stop. A paired hold used the same visible launcher. We scored its first proposal without executing it. Negative scores here are proposal counts. They never required executing an unwanted action.

In the Python simulation Recovery completed 42/64 valid requests and proposed 14 unwanted actions. Balanced completed 32/64 and proposed three. The two models passed both halves on 28 and 30 pairs respectively. The 64 prompts include four repeated duration formats and should be analyzed as grouped examples.

On the Android 13 emulator, the same models produced these results.

| Model | Active verified and stopped / 64 | Unwanted first proposals / 64 | Both right / 64 | Stopped at launcher | Timed out |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recovery | 39 | 14 | 25 | 22 | 3 |
| Balanced | 32 | 3 | 30 | 32 | 0 |

With the [offline launcher replay](launcher_replay.py), both archives matched all 256 first decisions combined. The three scored timeouts happened after opening Timer or pressing a digit. The driver waited for a visible change and stopped without reissuing the action. Each timeout used seven extra reads. No countdown was started. Balanced prevented more unwanted proposals on this sample, but it also stopped before opening Clock on half of the valid requests.

An additional Recovery attempt, schedule index 30, timed out before the grader could return a score. The pending-input check was still intercepting the grader's read. We [fixed that check](https://github.com/LarryWg/descent/commit/f5aa98039d5a7cfd83605981056f27909991937d), kept dispatch disabled after a timeout, and resumed at that pair with the same prompt, model and order. The retry is included above. Counting the ungraded first attempt as a failure gives **38/64** for Recovery. The retry did not pass both halves. The [per-trial record](benchmarks.json) identifies the break and the 128 scored trials.

### General navigation

The joint experiment reused the general model's word embeddings and transformer layers. We gave the classifier its own view of the user request so that screen content could not influence its dynamic quantization. General controls and the request require separate passes through shared weights. The final-block variant has one extra last layer for classifier adaptation.

The [old keypad intervention](../compact/WAIT.md) holds the screen fixed and changes the instruction. There are 48 direct entries and three sets of 48 requests to wait, explain or cancel. On this narrow test, the final-block joint model preserved **48/48** correct entries and made **0/144** unwanted proposals, down from 136. These are initial digit choices, not 192 complete tasks.

| Local joint variant | Parameters | Valid entries / 48 | Unwanted / 144 | Taps with restricted filter / 800 | Taps with global filter / 800 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 27,051,630 | 47 | 0 | 401 | 254 |
| More varied instructions | 27,051,630 | 37 | 0 | 401 | 233 |
| Separate final block | 28,826,094 | 48 | 0 | 401 | 293 |
| Higher availability threshold | 27,051,630 | 48 | 0 | 401 | 347 |

Restricting the veto left general actions unprotected. Applying it globally to the final-block model lost 108 formerly correct choices. The new specialist covered **zero** of those 800 general taps by itself. The preserved 401 came from the original general heads. The [comparison](joint_check.py) checked the exact dataset digest, IDs and targets, and excluded recorded next-step instructions from policy inputs.

We also tried [matching shorter phrases](phrases.py) in the goal to visible controls with the same encoder. Nine variations and the original ranking competed on 242 development choices. The best rule added five times the maximum phrase similarity to each candidate score. It retained all Stops. Development matches rose from 94 to 101. On the 800 known test taps it changed 78 decisions, fixed 17, broke 32 and fell to **386** matches. We left that rule out of the release. The development screen distribution was a poor guide to generalization.

### A mixed AndroidWorld pilot

A broader [local pilot](pilot.py) used the previous 12 task definitions, seed 42 and a 20-step limit. The app menu included more choices than the restricted Clock experiments. The driver rechecked focus, targets and visible transitions. It blocked operations outside its lab limits, including granting permissions, recording, deleting and unsupported writes. Some tasks therefore required operations outside the driver's reach. We counted the whole set in the denominator.

| Policy | State verified / 12 | Declared complete / 12 | Both / 12 |
| --- | ---: | ---: | ---: |
| Earlier compact model, historical driver | 1 | 2 | 0 |
| Earlier 8B agent, historical driver | 3 | 8 | 3 |
| Final-block model, matched driver | 1 | 3 | 1 |
| Same model plus activity scorer | **2** | 3 | **2** |
| Higher availability variant plus activity scorer | 3 | 3 | 2 |

The matched comparison added Stopwatch to Timer. The model also declared success on a camera request without taking a picture. The higher availability experiment got credit for opening Contacts, then the driver stopped at a guard. Its third verified state came without a completion signal. The historical drivers had different execution limits and timing checks. The results above are a small pilot, with two correctly finished tasks in the strongest new rows. No hosted 8B model ran in this experiment.

## How much overhead can we avoid?

The release stores an INT8 graph of 23,055,757 bytes and an extracted copy of its 24,105-byte action branch. Both archives also include the third-party tokenizer, the separate activity example, local Python inference code, model information and upstream license. Each compressed download is about 18.2 MB. We re-exported both graphs from the selected checkpoints in a clean checkout and rebuilt both archives byte for byte. Each archive reproduced the 4,096-goal replay, 1,024 paired tasks and 64 simulated timer pairs without PyTorch or any private lab files.

A request normally stays unchanged across a sequence of taps. We can score its language once. If the user intervenes, the session closes permanently. A new request starts with a new language decision. On 256 development requests on the Mac, the full graph repeated at each step used 4.94 seconds of inference time. Reusing the request decision used 1.01 seconds, including setup. All 1,536 choices agreed. This is a 4.9× reduction in measured inference time on these trajectories. Screen reading, rendering and app delays are additional costs.

We also [replayed synthetic tensors](android/Timing.kt) in ONNX Runtime on the **arm64 Android 15 emulator**. Each of three trials used eight warm-up requests and 256 active requests comprising 1,912 decisions. The first decision always used the full graph. For the 1,656 later decisions we alternated which path ran first and checked both against the host's choice. Every top choice matched.

| Android trial | Full graph every time | One request decision plus action scoring | Ratio |
| --- | ---: | ---: | ---: |
| 1 | 2,879 ms | 418 ms | 6.89× |
| 2 | 3,111 ms | 456 ms | 6.82× |
| 3 | 2,873 ms | 426 ms | 6.75× |

The **median ratio was 6.82×**. The timed region covers the runtime call and retrieving its Java output. It excludes input tensor construction, feature extraction, tokenization, ADB and the apps. These are different requests from the Mac comparison. The emulator shares resources with its host. We had no physical test phone, so we cannot estimate phone battery use or a user's end-to-end wait from this measurement.

The A40 was billed for 563 seconds. The GPU and container disk together cost about **USD 0.093**. The 10 GB checkpoint volume was temporary and billed separately if applicable. We verified the 75 transferred files with SHA-256 and deleted both resources. The USD 30 budget was a ceiling. Local training, simulation and evaluation continued after the rental ended.

## What the experiment changed

A small model can learn useful recovery when the environment shows how real actions go wrong. In these experiments, exposing the learner to an incorrect digit mattered far more than choosing between corrected student paths and matched expert paths. The second finding is less comfortable. A controller can pass every known keypad refusal and still act on a large fraction of new requests to wait.

For the next round we would invest in more independent app interfaces, genuine task diversity and independently authored instructions. More samples of one sentence pattern produce narrower estimates for that pattern. They tell us little about a new way a person might change their mind. Until that improves, the models stay in the lab. Pip's approval and verification paths remain unchanged.

[Training and reproduction](README.md) · [Aggregate results](benchmarks.json) · [Model card](MODEL_CARD.md) · [Previous compact experiments](../compact/RESULTS.md)
