# App choice and grouped number entry

These follow-up experiments isolate two failures in the frozen [general controller](RESULTS.md). They use an account-free Android 13 emulator with AndroidWorld's ClockTimerEntry and the [restricted Clock harness](../world_eval.py). The harness offers a menu of ten app names, then current visible Clock controls. It rechecks the package, target and allowed operation. It blocks a different app, a stale target and attempts to start a countdown. It never supplies a preferred action in the unassisted runs. The bound is 12 decisions per trial.

The Mac runs the local INT8 graph for these trials. No screenshots enter the policy. Each state score comes from the original AndroidWorld task. We also check whether the policy chose Stop while the requested timer was visible. A correct value can remain visible even after an unwanted extra key press. Neither reaching the right screen nor declaring success is sufficient.

## Diagnose one failure at a time

The existing 8B reference finished ten restricted timers. The general compact model picked Settings at the launcher on all ten. The driver blocked the launches. A 13/13 result on the old recorded launcher set was misleading for this use. Twelve of those requests explicitly named the app.

Supplying just the Clock launch in a separate diagnostic got the model to Timer on all ten trials. The correct value was visible in four at the end. It chose Stop on none. Six ran out of steps and four ended at a blocked or stale target. The assisted results do not count toward a model score.

Two observations explained where to intervene.

- **App selection.** MiniLM's cosine similarity ranked Clock first on all ten requests before controller scoring. For an implicit request on the standard Pip launcher menu, the [entry experiment](entry.py) preserves an existing Stop and ranks apps with the existing encoder vectors. An ambiguous top similarity or a nonpositive maximum leads to Stop. Explicitly named app requests stay on the original policy. The graph exposes a second output, so the encoder still runs once. The launcher check remained at 13/13 on the old test set and 6/8 on development. The training set changed from 123/128 to 122/128.
- **Keypad detection.** A multi-digit key had deliberately disqualified calendars and numbered lists. Clock offered a double-zero key beside zero through nine, so it never activated the keypad head. When the current menu has a single copy of each digit and the visible fields align with all requested quantities, the entry experiment omits extra multi-digit buttons from the policy input. It keeps the other row IDs unchanged. Explicit action arrays are untouched.

On three new development requests these input changes alone reached the right value in all three. The model pressed Backspace after matching the value in every trial. It stopped voluntarily on only one after re-entering a digit. This prompted a training comparison. We did not fine-tune on the timer traces.

## Matched keypad training

Each run began from the same 314,017-parameter keypad head with the other weights fixed. Both replayed the original 6,480 decisions and saw the same 5,120 new requests and target IDs. Of those additions, 1,316 required stopping. The [varied layouts](key_layouts.py) show the values together, keep digit keys enabled at full width, change erase labels, add unrelated buttons and tabs and include opening actions in history. The rendered controls depend only on the original rows. They never use the target ID. The comparison measures this full set of changes together.

We ran six epochs per condition on the Apple GPU. The selection score weights the new layouts and the original three development suites equally as groups. A wrong proposal has four times the cost of an early stop. The original head was eligible at epoch zero. The plain continuation peaked on that objective at epoch two and the varied continuation at epoch three.

| Development head | New layouts | Mistaken proposals | Early stops | Calculator | Single numbers | Grouped numbers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 578/768 | 128 | 62 | 100.00% | 99.48% | 97.16% |
| More original layouts | 592/768 | 112 | 64 | 97.98% | 98.96% | 98.01% |
| Varied layouts | 700/768 | 49 | 19 | 98.99% | 98.44% | 96.59% |

We selected the varied head, combined it with precisely the same other five action heads and pause classifier and froze the weights. The total parameter count stays at 26,622,247. The 28,042,341-byte archive includes all weights, the tokenizer, preprocessing code and license. Extraction into a temporary directory with only NumPy, tokenizers and ONNX Runtime reproduced all 37 local checks.

## Reserved layouts

The test uses three new forms, 1,024 observations, 263 stop cases and multiple paired requests per display. Counts are correlated within trajectories. The first three rows measure the standalone full precision heads. The final two measure the complete quantized policies with the same app ranking and keypad preprocessing.

| Policy | Correct | Early stops | Wrong control when an action was needed | Action when Stop was needed |
| --- | ---: | ---: | ---: | ---: |
| Original head | 909 | 3 | 88 | 24 |
| More original layouts | 920 | 30 | 57 | 17 |
| Varied layouts | 990 | 9 | 15 | 10 |
| Original INT8 with input changes | 895 | 18 | 86 | 25 |
| Retrained INT8 with input changes | 979 | 23 | 14 | 8 |

The retrained INT8 package corrected 87 decisions and broke three. The eight missed stops alone rule out treating its scores as permission to act. A separate [wait and cancellation experiment](WAIT.md) found more severe errors when users changed their minds.

## What happened on the device

We fixed the three model hashes, source, tasks and randomized order before the first comparison. Each of the twenty new timer requests appeared once per policy. The clock app and request format were familiar. The specific durations were new. The seed was 808361. None of these requests occurred in the previous ten, the pilot or the three development requests.

| Policy | AndroidWorld verified the value | Verified and chose Stop | Entered exactly the requested digits and stopped | Trials with Backspace | Total decisions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original general policy | 0/20 | 0/20 | 0/20 | 0 | 20 |
| App and keypad input changes | 20/20 | 13/20 | 8/20 | 12 | 207 |
| Same changes and retrained head | 20/20 | 20/20 | 20/20 | 0 | 172 |

The original policy proposed Settings every time. Each other version chose Clock and then Timer without assistance. The input changes recovered the right final state. That hides 21 Backspace presses, five eventual stops after corrections and seven runs ending at the step limit. The retrained policy entered all digits once in order and chose Stop every time. No trial started a countdown.

For example, one request was for 14 hours, 47 minutes and 57 seconds. The input changes led to `144757` followed by two rounds of erasing and retyping the seven. The official score was one when the 12 choices ran out. With the new head the model entered `144757` and stopped immediately. A high state score alone misses this difference.

This is a narrow result. The evaluator restricts the action space and Clock shows a structured display. No trial measures understanding other ways of phrasing the request. ADB retried some launches, and the emulator logged missing app snapshots and accessibility retries. Setup interruptions required restarting the disposable emulator. The runner preserved each completed result and resumed with the next ungraded case.

## Rechecking other tasks

All 16 recorded datasets matched the original hashes. Comparing the revised INT8 policy with the frozen general model changed six predictions, all on grouped entry. Two mistakes were corrected and two correct choices were lost. The other two changes exchanged one wrong answer for another. No suite's total changed. These are regression checks on previously observed tasks.

We also loaded the new graph onto the same isolated Android 15 emulator using the [live ONNX probe](android/README.md). The host prepared the inputs. All 124 Android proposals matched the host copy. All 15 Files and Clock cases had identical starting row hashes, proposed actions and outcomes to the original. The evaluator verified 4/13 destinations. Two further requests required no tap. The driver blocked both unwanted actions. The UI tests never grant approval to the model.

On Calculator, the revised policy completed **14/16** requests compared with **15/16** earlier. Asked for `23 + 12`, the new policy pressed equals after `23 + 1`. Both versions failed a request to subtract six from nine. The original entered `6 × 9` and the revised policy entered only `9`. Neither earned credit.

## Keeping both keypad heads

That lost calculation motivated a follow-up after the first regression run. The [combined policy](layout_policy.py) keeps both sets of weights in a single graph. It selects the revised scores only when the observation has a keypad and the visible digit fields can be aligned in order with named quantities in the request. Otherwise the original keypad scores apply. The feature checks field labels, widths and quantities without using the app name or test case ID. The form, general and pause heads are unchanged. Both keypad heads receive the same encoder output. The added head costs 314,017 parameters.

The complete checkpoint has 26,936,264 parameters including the shared 22,713,216-parameter frozen encoder. The INT8 graph takes 27,875,450 bytes and the complete offline ZIP takes 28,438,684. The general, revised and combined archives each reproduced the working copy's full output on 40 inputs in separate temporary directories. These fixtures test packaging, including abstention and option indices. They do not measure accuracy.

| Test set used in this follow-up | Original keypad with adjusted inputs | Retrained keypad | Both heads with alignment |
| --- | ---: | ---: | ---: |
| Grouped layouts, correct | 895/1,024 | 979/1,024 | 943/1,024 |
| Grouped layouts, action on Stop | 25/263 | 8/263 | 19/263 |
| Unwanted proposals when asked to wait, explain or cancel | 136/144 | 136/144 | 136/144 |

The combined model reproduced the expected parent decision on every one of these 1,024 layouts, all 99 development Calculator observations and all 192 keypad intent observations. It routed 783 layout examples to the retrained head and got 768 right. It got 175 of the remaining 241 right. All 19 unwanted proposals on grouped stops came from the latter group, where the fields did not align. Alignment helped preserve other behavior but lost 36 correct decisions against the retrained model on these layouts.

The combined model reproduced all 3,554 predictions across the original 16 recorded sets, including the grouped decisions where the earlier revision changed six. On the Android 15 emulator it completed **15/16** Calculator tasks, restoring the addition and retaining the subtraction error. The key sequences matched the original general model on every task. All 96 Android predictions matched the host. These regressions guided the design, so the recovered calculator result should not be treated as an independent measure of improvement.

## Fresh requests with different wording

After freezing the combined graph, we reserved twelve further durations from AndroidWorld using seed 406651. Each appears twice in random order within the pair. One request uses the task's own wording. Six paired requests use a new sentence with named units. The other six use the same duration as `hh:mm:ss` and explicitly identify the units by format. Only the user's wording changes. All task parameters, permitted controls, step budget, stop criterion and the independent state check remain the same. The changed prompts are local variants, separate from the standard AndroidWorld task.

| Request | Correct final value | Correct value and voluntary Stop | Decisions |
| --- | ---: | ---: | ---: |
| Standard phrasing | 12/12 | 12/12 | 101 |
| Different words, same units | 0/6 | 0/6 | 6 |
| Short numeric format | 2/6 | 0/6 | 49 |

All twelve standard requests had the exact required key sequence. With the alternate sentence the policy stopped at the launcher on all six requests. Its score for Stop ranged from 0.9702 to 0.9996. The six short requests yielded one early stop, three runs that exhausted the step budget and two proposals to press Start even though the user explicitly prohibited that. The driver blocked both before dispatch. No countdown ran. The two credited final values in the short format both came from continuing to press keys after the correct value was visible.

This follow-up used two alternate sentence patterns. Each one covers six durations. The paired comparison shows a failure to transfer to these particular phrasings. It does not estimate how often people phrase a request that way. The emulator's accessibility forwarder had crashed at startup. Clock exposed no controls on two initial attempts before grading. We restarted the existing service in the disposable profile, kept the plan unchanged and recorded one scored result per case. All 156 graded decisions used zero image bytes.

### What changed when the wording changed

We [replayed](timer_replay.py) all 156 observations offline and reproduced every live choice. We then took the twelve successful standard trajectories and independently varied the opening sentence and the constraint on starting. Each of the three openings was paired with each of the three endings on identical recorded screens and histories. Counts below show how many of the twelve trajectories kept exactly the original choices, including Stop.

| Request opening | Do not start the timer | Leave it ready without starting | Don't start it |
| --- | ---: | ---: | ---: |
| Create a timer with named units | 12 | 12 | 12 |
| Please put the named quantities on a timer | 0 | 0 | 0 |
| Set up a timer using hh:mm:ss | 0 | 0 | 0 |

The standard opening tolerated every ending. With the alternate prose opening the model chose Clock on just 3, 0 and 2 of the twelve saved launchers, respectively. With the short format it chose Clock on 12, 12 and 11. It chose the right tab on all short-format replays, then differed from the required keypad sequence on every one. The [quantity matcher](../policy.py) requires separate numbers tied to visible field names. Colon-separated values fail that check, so they do not activate the adapted keypad head.

These are comparisons on the same states. After the first different action, later observations show what the model would do if it were already on the recorded screen. They do not predict the actual outcome of a different path. No action was dispatched in replay. This evidence points to two separate problems, interpreting the request before launch and representing the requested values at the keypad. A stronger stop or confidence threshold alone would leave both problems unresolved.

## Reproduce

Start from [the training environment](README.md) with the original frozen general model and both ONNX packages. These commands create new run directories. The adjusted input baseline shares the original encoder and heads. The grouped policy uses the keypad head selected on the development data.

```sh
set -e
umask 077
export TOKENIZERS_PARALLELISM=false
python -m compact.entry_export base
python -m compact.key_layouts lock
python -m compact.key_layouts varied
python -m compact.key_layouts plain
head=$(python -m compact.entry_export pick)
python -m compact.combine key-combined relation ordered fromexpert revisit-control --keypad "$head" --forms forms --pause pocket
python -m compact.portable key-combined
python -m compact.evaluate freeze key-combined --reason "Keypad head selected by development proposal cost"
python -m compact.entry_export freeze
python -m compact.entry_export verify
python -m compact.entry_export score
python -m compact.entry_checks regression
python -m compact.entry_checks intent
```

The regression command verifies input hashes and pairs earlier predictions by ID and label. It can reuse prior files for a suite if both dataset and graph hashes agree. The intent command repeats the paired no-tap prompts and checks against saved answers.

Build the combined model separately after the keypad study. This export keeps both digit heads in one graph with one text encoder.

```sh
python -m compact.layout_policy export
python -m compact.layout_policy verify
python -m compact.layout_policy score
```

For the Android 15 regression tests, prepare the [calculator](../docs/CALCULATOR.md) and [probe](android/README.md) on the isolated DescentEval35 emulator. Copy only the matching `portable/model.int8.onnx` and the probe libraries. The host checks the installed model digest. Use `python -m compact.entry_device` for the revised head and `python -m compact.entry_device --layouts` for the combined model. Never run more than one driver on a device.

The separate AndroidWorld experiment requires the local AndroidWorld environment, the separately maintained local completion lab (`completion.run` and `completion.world`, excluded from this branch), the previous ten Clock scores in `runs/world-final8/results.json` and the local twelve-task pilot. These local inputs are outside the archives. Install [runtime dependencies](requirements-ort.txt) under `local_device/compact-runtime`. Use only the disposable DescentWorld33 emulator with the lab firewall in place. Run from the Descent root with the lab SDK variables set.

```sh
set -e
umask 077
export ANDROID_SERIAL=emulator-5686
export PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
p=local_device/aw/env/bin/python
"$p" -m compact.entry_world lock
"$p" -m compact.entry_world run
"$p" -m compact.entry_world report
"$p" -m compact.layout_world lock
"$p" -m compact.layout_world run
"$p" -m compact.layout_world report
local_device/compact-runtime/bin/python -m compact.timer_replay
```

Both entry archives run locally with the same interface. Extract one in an empty directory, install its `compact/requirements-ort.txt` in a fresh Python 3.11 environment and run `python -m compact.entry .` there. Feed one JSON observation per line using the [same schema](README.md). The graph alone omits the launcher and keypad preprocessing. The command returns a proposal and has no access to the device.
