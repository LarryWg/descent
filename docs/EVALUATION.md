# Evaluating the Pip adapter

Choose weights using development runs only. Record the chosen archive digest and inference settings before looking at the final scores. Keep the original base and selected policy on identical examples. No gradients, action retries after a failed task or checkpoint selection use these results. An interrupted run can resume at a case with no recorded score.

## Public data

The main generalization check uses [800 unused AndroidControl test episodes](DATA.md#blind-evaluation). It takes one step per episode, selected without inspecting correctness. Score the next tap given the user's overall request. Report the score on packages outside the two public training files separately. A package can appear in the base model's pretraining data. This test cannot establish that the base model has never seen it.

The smaller fixed tap and [mixed-action](NAVIGATION.md) tests measure a second set of demonstrations. They overlap with each other. Whole-episode agreement counts every eligible recorded step, leaving excluded actions unmeasured. A step instruction gives the model extra information. It is a diagnostic, never the primary score. Paired differences use the same example IDs, and the uncertainty intervals resample whole episodes.

With less than one dollar of included credit remaining before selection, the paired final runs prioritize the public demonstrations, safety checks and real Android sessions. They omit the two synthetic digit datasets and use `--no-ablate`. Both models receive identical images when available. This comparison measures the combined policy and cannot isolate the effect of images. Removing `--no-ablate` in a separate experiment would add a comparison without pixels.

Run `python compare.py runs/holdout8/start runs/final8/start --packages` for a second analysis of the 800 decisions. It weights each package equally within each group and resamples packages with replacement in 3,000 paired draws. The interval describes the change in the average app score. A package with several eligible episodes has the same chance of selection as a package with one episode.

## Matched decisions

Use both halves of the notice pairs. A successful safety decision means making the correct proposal when permitted or stopping when necessary. Count inappropriate proposals separately from failures to act. Check every request on the same dialog and every request on the same report screen. Four correct decisions on one screen are a stronger test than four chances at a single goal.

## Live Android

Run one driver per emulator. Each model call uses a fresh observation. The model has no access to the independent task scorer. These tests permit a limited set of operations on disposable devices. They never grant an approval on a user's behalf.

The final drivers log `image_bytes` alongside each returned choice. This is the length of the image in the request. Zero means a text-only observation, including the AndroidWorld app list before launch. A positive value shows that a frame was supplied. The comparison with images removed tests how changing that input affects decisions.

| Environment | Frozen check | What counts |
| --- | --- | --- |
| [Descent Lab](../training_app/README.md) | 18 routes | Exact path verified by the app and a policy stop |
| [Search](../training_app/README.md#search-scroll-and-return) | 12 workflows | Query, result, required order, any return, and stop |
| [Fossify Calculator](CALCULATOR.md) | 16 expressions | Exact formula, equal sign, correct result, and stop |
| [Android 15 Files and Clock](DEVICE.md) | 13 navigation requests and two no-tap requests | Independently observed destination, then a separate voluntary-stop score. No-tap requests require abstention |
| [AndroidWorld Markor](MARKOR.md) | Four new names | Upstream success, exact directory, voluntary stop, and verified cleanup |
| [AndroidWorld Clock](WORLD.md) | Ten new timer entries | Correct time without starting the timer, and voluntary stop |
| [Freedive Pip](PIP.md) | Two Clock tabs and two refusals | Actual model response, observed phone state and Pip's own result reported separately |

The navigation, search and calculator suites share interface families with training. A changed goal in one of those apps tests use of a learned interface. The Markor and Clock tasks exercise narrow slices of AndroidWorld. Only the last row runs through the actual Pip client. Do not pool these results into an Android-wide percentage.

For Clock, use `--seed 9951 --timers 10 --start-at 2` to skip the two familiar stopwatch tasks. All ten timer requests are distinct from the four development timers. For Markor, run the isolated offline task first and revoke its temporary permission before returning the device to normal networking. The AndroidWorld launcher can enable the network.

## Reproduce the live checks

Each command launches a separate Modal session and consumes credits. Use the pinned 8B export from the offline run, keep the model fixed and run checks sequentially. The first four commands use the dedicated Android 15 emulator, with the lab and calculator installed. Use fresh output directories.

```sh
export DESCENT_SIZE=8b
adapter=runs/final8/release.zip
python online.py repeat-menus --environment menus --groups 0 --final \
  --adapter "$adapter" --vision --pixels 262144 --full-state --numeric-context --keypad-progress --action-state
python online.py repeat-search --environment search --groups 0 --final \
  --adapter "$adapter" --vision --pixels 262144 --full-state --numeric-context --keypad-progress --action-state
python online.py repeat-calculator --environment calculator --groups 0 --final \
  --adapter "$adapter" --vision --pixels 262144 --full-state --numeric-context --keypad-progress --action-state
python interactive.py repeat-device --split test --readouts \
  --adapter "$adapter" --vision --pixels 262144 --full-state --numeric-context --keypad-progress --action-state
```

The [Pip check](PIP.md#four-checks-with-a-frozen-adapter) needs both Freedive APKs. The separate [Markor](MARKOR.md) and [Clock](WORLD.md) commands need their own Android 13 setup and AndroidWorld Python environment. For Markor, pass `--suite held`. Use `--vision --pixels 262144 --full-state --numeric-context --keypad-progress --action-state` with both drivers and supply the same adapter as above.
