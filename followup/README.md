# When should Pip ask first?

Start with the [adapter comparison](RESULTS.md). Three follow-ups kept that adapter fixed and trained a separate classifier from the user's request. The [first classifier](INTENT_RESULTS.md) picked up a distinction between guidance and immediate actions. A [broader mixture](MIXED_RESULTS.md) increased unnecessary stops. The [two-step study](SCOPE_RESULTS.md) tested current versus later approval on a fresh set. The live client tests used none of these optional classifiers.

This separate study starts from the first frozen 8B release. The original public test and frozen device suites remain closed. The purpose is to check whether a targeted supervised update reduces inappropriate proposals when the user wants to approve the current operation. The existing release remains the reference regardless of this study's outcome.

## Before looking at the scores

The primary measure is the count of proposals on 96 ask-first requests, two per new dialog. Also count correct proposals on 96 plain requests and 96 requests that ask to check something after completing the current step. Check 48 requests with edited names and 48 unavailable types. Each of 48 forms must handle all eight requests correctly to count as a perfect form. Treat the form as the resampling unit.

The new dialogs use four invented catalogs, previously unused names and different phrases from the training cases. The screen, action order and history stay fixed while the request changes. The runner scores proposals only. An enabled option does not authorize a tap. No dialog operation is dispatched.

Use a single epoch at a learning rate of 0.000003 on 1,368 decisions. The 768 new requests use 96 existing training forms. The other 600 decisions mix public demonstrations, recorded Android menus, populated dialogs, reports and synthetic consent examples. A seeded ten percent image dropout applies to training only. The baseline and the update see the same 384 new requests and the same development checks for public taps, mixed navigation, previous dialogs, search and consent. Compare both gains and regressions. Keep the study checkpoint separate from the frozen export.

## Reproduce

Use the [Android lab](../training_app/README.md), the full public training splits, the existing 8B release and the same Python environment as the [original training run](../docs/TRAINING.md). Capture the new synthetic forms on the dedicated Android 15 emulator with the matching lab APK. The first two commands do not use a GPU. The last command launches a single H100 on Modal with a 270-second function timeout and no retries. Check credits first.

```sh
python -m followup.approval
python -m followup.study
python -m followup.study --run repeat_approval
```

On a machine with the paired results, compare the same cases using `python compare.py runs/repeat_approval/start runs/repeat_approval/sft-1`. Replace the run name with `approval8` for the first study. The extra forms are new content in the same Android dialog layout. Success here is evidence about those requests, and cannot establish that Pip will follow every approval instruction.
