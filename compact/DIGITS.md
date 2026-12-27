# How much model does a keypad need?

[Inkling](https://chimcisaac.co/writing/inkling) suggests a specific experiment. If the state is fully specified, how much can a small policy learn by getting corrections on states it reached itself? This isolates one piece of [the Clock problem](ENTRY.md#fresh-requests-with-different-wording). The simulation assumes **the user has authorized entry** and a separate system has identified the display, the target and the relevant keys. It cannot read instructions, decide whether to act, choose the app, enforce cancellation, bind a key to a live control or verify that the display changed.

## A controlled problem

The observation is two equal-width strings of ASCII digits. Leading zeroes mean unused places. Trailing zeroes matter. A key appends one digit unless the display is full. Erase drops the last significant digit. Stop ends the episode. Nothing can start a timer or submit a form. A task allows twice the display width plus two decisions, including Stop.

The [reference policy](../grouped_entry.py) stops on equality, erases if the current value is not a prefix of the goal and otherwise appends the next digit. For example, going from `0123` to `0120` takes Erase, 0, Stop. This rule also supplies the labels. It is sufficient on this simulator. Real controls may have different editing semantics.

The [trainable alternative](digit_study.py) has **11,484 parameters**, trained from scratch on one CPU thread. It strips leading padding and places both values at the left of a nine-position array. Each position holds two one-hot symbols, with a blank distinct from zero, and one equality bit. Two width-three convolution layers with 48 channels precede max and mean pooling and twelve action scores. The model gets no expert action, prefix length or next digit as input.

For each group of eight starts, four displays are empty, two have a mistake, one is a partial prefix that can be empty and one already matches. Targets are nonzero and unique across all splits even after stripping leading zeroes. Some wrong starting values are full. Training and standard evaluation use widths four through six. The extrapolation test uses widths seven and eight with longer targets on average.

## Same supervision budget

1. Start each seed with 5,569 labels from 1,200 expert trajectories. Train for one epoch and fork identical weights.
2. Let the correction model run unassisted on 600 new tasks. Label every state it actually reached with the reference action. Keep its chosen keys in the simulator, including mistakes.
3. Give the replay branch the same number of labels **per task**, sampling the expert trajectory without replacement until exhausted and then reshuffling. This matches the extra weight given to harder tasks. Only the correction model collects new observations.
4. Continue each branch on the cumulative labels for three epochs. Repeat once with 600 further tasks. The branches share minibatch order by index, AdamW resets, update counts and initial weights within each pair.
5. Choose one checkpoint on 384 development tasks by most exact paths, then most correct finishes, then fewest wrong decisions. Ties keep the first in the fixed iteration order. Save a hash of the code and splits before training and bind each model to its digest before scoring.

A **finish** requires the correct display and an explicit Stop. An **exact path** additionally requires agreement with the reference at every step. A policy can finish after a self-correction. Reaching the goal and then running out of steps fails both measures. The same test tasks are shared across five seeds, so the rows describe variability across fits, not independent test sets.

## Results

Every correct finish here was also an exact path. The standard columns count complete paths on 1,024 tasks. The long columns count complete paths on 512 tasks.

| Seed | Labels per branch | Standard, corrections | Standard, replay | Long, corrections | Long, replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| 84 | 13,405 | 1,020 | 1,015 | 511 | 509 |
| 211 | 13,829 | 1,022 | 1,023 | 512 | 512 |
| 1251 | 13,341 | 1,022 | 1,023 | 512 | 511 |
| 3908 | 14,128 | 1,021 | 1,023 | 512 | 512 |
| 5109 | 14,227 | 1,023 | 1,020 | 512 | 510 |
| Mean per seed | | 1,021.6 | 1,020.8 | 511.8 | 510.8 |

The deterministic reference passed 1,024/1,024 and 512/512. Learning from corrections won two of five pairs on standard displays. The other three went to expert replay. On longer displays, corrections won three pairs and tied two. The mean differences are at most one task per seed. These runs give little reason to prefer either training method for this particular problem.

The first correction rounds saw 4,636 to 5,246 wrong decisions in 600 tasks. The second rounds saw zero to 36, on different tasks. Both branches reached near-perfect development scores by the end. The first round's many mistakes make up much of the correction dataset even after the policy improves.

Six checkpoints tied at 384/384 development paths with no errors. Selection kept seed 211 with corrections. It chose the same action in PyTorch and [NumPy](digit_policy.py) on all 8,228 visits across the two tests. Its warm single-decision median was 0.323 ms on standard and 0.342 ms on longer displays, measured on the Mac CPU including digit encoding. This uses the first 300 visits of each set after discarding the first 20 for warmup. Neither Android nor language processing was timed.

### Failure diagnosis

Both standard failures began with a wrong leading digit. From `26172` toward `05543`, the model erased four digits, left the 2, typed 543 and stopped at `02543`. From `000001` toward `008446`, it appended 446 to the 1 and stopped at `001446`. In both cases, the remaining suffix matched the goal. A separate comparison of the full display would have detected both errors.

The [post-hoc probe](digit_audit.py) enumerated every four-digit target from 1000 through 9999 after excluding all numbers from the six original splits. Each of the 7,673 remaining targets appeared with an empty display, the right first digit and each of eight wrong nonzero first digits. This is a targeted stress test of one observed failure mode. The starting conditions are deliberately unbalanced.

| Starting display | Exact path | Stopped on wrong value | Timed out |
| --- | ---: | ---: | ---: |
| Empty | 7,673/7,673 | 0 | 0 |
| Correct first digit | 7,673/7,673 | 0 | 0 |
| Wrong first digit | 60,649/61,384 | 323 | 412 |

All 735 first actions that failed to erase a wrong leading digit led to failures. There were no additional failures after a correct first action. The reference passed **76,730/76,730**. When the editing operation is known exactly, use that rule and recheck the display. The useful learning problem for Pip is understanding when this operation applies and when to withhold action. This numerical model is independent of the 26.94M model and is excluded from its benchmark scores.

### Saved Clock screens

On the [twelve standard requests](ENTRY.md#fresh-requests-with-different-wording), the selected network matched all 77 recorded keypad decisions, including the twelve stops. The deterministic rule did too. One of the twelve targets had also appeared in synthetic training. The comparison uses only the successful trajectories. It supplies each recorded screen after app and tab selection, with the current and desired strings extracted by `aligned_digits`. This is an offline check on known paths. It says nothing about launching Clock, interpreting new wording, finding controls after an error or respecting a cancelled request.

## Reproduce

Run in the [training environment](README.md#reproduce-locally) with PyTorch and NumPy. The synthetic study needs no model download, demonstration files or emulator. Training creates a new `runs/compact/digit-study` directory. Preserve previous results before a fresh run.

```sh
umask 077
mkdir -p runs/compact
python -m unittest compact.test_digit_study
python -m compact.digit_study train
python -m compact.digit_study score
python -m compact.digit_audit
```

The directory contains `plan.json`, `selection.json`, ten weight files, `report.json` and `first-digit.json`. The separate local archive `descent-digits.zip` is 45,062 bytes. It contains the selected weights, the NumPy inference module and instructions. Its SHA-256 is `1152118e4a3ba25176f7a47a7d2869b0182d85c7337eff2760baa1cc9ce4a4c5`. Extract it in an empty directory. With NumPy 2.4.6 installed, the following offline example returns 3, 10 and 11. An output of 10 proposes Erase and 11 proposes Stop.

```python
from compact.digit_policy import DigitPolicy

choose = DigitPolicy("digits.npz")
print(choose("0012", "1234"))
print(choose("0123", "0120"))
print(choose("1220", "1220"))
```

The optional saved-screen check needs the existing [wording study](ENTRY.md#reproduce) records, its unchanged source files, and the [runtime dependencies](requirements-ort.txt) in the training environment. Run it from the Descent root.

```python
from compact.digit_study import OUT, DigitPolicy, selected, split, teacher, STOP
from compact.timer_replay import records
from policy import aligned_digits

groups = split()
model = DigitPolicy(OUT / selected(groups)["winner"])
seen = {int(g) for k in ("initial", "round1", "round2") for _, g in groups[k]}
hits = total = perfect = overlap = episodes = 0
for pair in records().values():
    trial = pair["original"]
    assert trial["stopped_correctly"]
    correct = True
    goals = set()
    for obs, step in zip(trial["observations"][2:], trial["trace"][2:], strict=True):
        state = aligned_digits(obs["rows"], obs["goal"])
        goals.add(int(state[1]))
        key = STOP if step["choice"] is None else int(step["proposal"])
        assert teacher(state) == key
        match = model(*state) == key
        correct &= match
        hits += match
        total += 1
    assert len(goals) == 1
    overlap += bool(goals & seen)
    perfect += correct
    episodes += 1
print(
    "Correct decisions",
    hits,
    total,
    "complete paths",
    perfect,
    episodes,
    "training overlaps",
    overlap,
)
```
