# Descent Lab

A training-only Android app with synthetic menus, a [search activity](#search-scroll-and-return), [native dialogs](#matched-android-dialogs) and [reports](#android-report-screens). The original tap activity hosts three catalogs. Kitchen has 24 two-tap goals, Library has 80 three-tap goals and Gallery has 108 four-tap goals. A seed changes button order and the one- or two-column layout. Every non-root menu has a Back button. Wrong answers open real detail pages and allow recovery.

The app receives only the family and layout seed. Each displayed state writes its current path and actual rendered bounds to a private debug file. Python compares the full observed route with a goal held outside Android. The app never receives a predicted answer or a target path. The receipt is independent of the model, but it comes from this fixture, not AndroidWorld. Only training and recovery tests should use these menus.

## Build and check

From the Descent repo with JDK 17, Gradle, Android SDK 36 and a fresh disposable DescentEval35 emulator at its default portrait size. The debug APK requests no permissions. Do not install it on a personal phone.

```sh
export ANDROID_HOME="$HOME/Library/Android/sdk"
gradle -p training_app assembleDebug lintDebug
python3 -m unittest -v training_app.test_training_app
adb -s emulator-5674 install -r training_app/build/outputs/apk/debug/descent-training-debug.apk
python3 -m training_app emulator-5674
python3 -m training_app emulator-5674 --all
```

The short check takes a wrong final branch, verifies failure, backs out, selects the right item, verifies success and compares the reset layout. The full check also traverses every catalog edge in both directions with actual Android input. The expected totals including recovery are 215 transitions for Library, 64 for Kitchen and 300 for Gallery. These check the environment with scripted controls. They do not measure the policy. Ensure the emulator is dedicated to this process during either check.

## Matched Android dialogs

Use the current debug APK on the dedicated idle emulator. The collector checks the package digest, display and active window. It captures Android's accessibility hierarchy and a screenshot of each populated dialog. Android receives only the visible form content and layout. Buttons dismiss the form without creating anything. The collector never presses them.

```sh
python dialog_data.py dev train test
python dialog_data.py contrast
python -m unittest -q tests.test_dialog_data
```

Each form has a default operation in its title, an alternative button, a generic confirmation button and Cancel. The filled name, image, history and offered actions stay identical for four different requests. One requests the default, one requests the alternative and two require a stop. A mismatched name requires a stop because editing the existing name is outside the offered operations. The last request either asks for an unavailable item or explicitly requires approval. Button positions and menu order vary.

The split holds out catalog names, item types and entry names. The 160 training dialogs yield 640 decisions. Development uses 24 dialogs and the frozen test uses 32. Recordings are in `local_device/dialogs`. The standard mixed-action index refers to the offered operation, including index zero. A null target represents stopping. Scores measure decisions on recorded forms. [Markor](../docs/MARKOR.md) separately exercises actual directory creation.

The optional `contrast` command reads only the training split. It replaces the default type in 80 dialog titles and the alternative button in 80 other dialogs, then captures 160 new screens. Two new requests are repeated on both versions of each dialog. A type offered on the first screen is missing from the second and vice versa. The action menu and filled name stay fixed. These 640 decisions include 320 missing options, 160 default operations and 160 alternate operations. Use `--contrast-train 640` to include them.

## Android report screens

The report collector uses the eight fictional training catalogs in [panels.py](../panels.py). It opens an overview and two possible versions of a report for each group of requests. Android renders a switch or a grouping selector. The driver verifies the foreground window, current controls and readouts before capturing each screen.

```sh
python report_data.py
python -m unittest -q tests.test_report_data
```

The 32 groups contain 96 screens and 480 decisions. The same request can require navigation in an overview and a stop at the destination. An explicit request to change a value requires a proposal only if the value differs. The collector supplies the goal, history and labels locally. It never acts on the proposals. These are constructed matching tasks, so the sequence of screens does not demonstrate a real transition.

The training file is `local_device/reports_train.jsonl`. Include all groups with `--report-train 480`. The independent synthetic panels and Android Settings development tasks stay out of this recording.

## Training API

```python
from training_app import CATALOG, reset, success, tap, task

episode = task(29, family="kitchen")
view = reset(serial, episode)
history = []
for _ in range(8):
    uid = choose(
        app=CATALOG[episode.family]["name"],
        goal=episode.goal,
        rows=view.rows,
        history=history,
    )
    if uid is None:
        break
    next_view = tap(serial, episode, view, uid)
    history.append(next(r[1] for r in view.rows if r[0] == uid))
    view = next_view
reward = int(success(serial, episode))
```

Implement `choose` with the actual policy. Pass only the goal, display name, rows and observed action history. Keep the seed, route, terminal flag and catalog structure out of the model prompt. An episode ends on abstention or the step limit in this example. A wrong terminal may be recovered with Back. A full route match measures device state. Report any model completion claim separately.

With a fixed family, consecutive seeds cycle through a shuffled list of all valid routes. Without a family argument, seeds interleave Library, Kitchen and Gallery. Reusing a different seed can repeat the same path. If holding out routes for development, split by family and full route rather than by seed alone.

`snapshot(serial, episode)` reads the foreground state. `view.rows` includes information-only text and button rows with normalized bounds. `view.points` maps current button IDs to pixel centers. Use `tap` for dispatch. It rechecks the generation and foreground app, sends a native tap and waits for a new generation. Unexpected layouts, invalid IDs, timeouts and stale views are environment errors. Avoid reissuing the tap if the result is uncertain.

## Capture training data

Only use the isolated DescentEval35 emulator on port 5674 with no other process controlling it. With the APK installed, run these commands from the Descent root. Capture replaces the three fixture JSONL files under the ignored `local_device` directory.

```sh
python3 -m unittest -v tests.test_lab_data
uv run --no-project --with pillow==11.3.0 python lab_data.py
```

`lab_data.dev_tasks()` fixes seeds 100000 through 100008. `lab_data.test_tasks()` holds back six more distinct paths per family and excludes the prior RL goals at seeds 100 through 111. `lab_data.train_tasks()` returns the other 185 paths. The three splits use the same fixture apps and share some navigation prefixes. They measure transfer to new combinations of controls within familiar apps. Keep the 18 test paths out of tuning, including reward optimization.

For each example, feed the policy the goal, current display name, current rows and chronological list of labels actually pressed, as in `online.py`. The instruction equals the goal. The target is a current tap ID or null for a verified terminal stop. Do not pass the target, route, seed, ID or terminal receipt into the prompt.

The demonstration driver follows the catalog, checks the resulting path after each native tap and verifies the terminal receipt. Training includes detours onto other training branches. Only the corrective Back and subsequent navigation get supervised labels. The deliberately incorrect outbound tap appears in history. Both evaluation splits keep clean reference trajectories. Their full paths are disjoint, but a common menu can have the same layout in both. Training excludes any observed menu matching either evaluation split by row content and bounds without IDs, or by image digest. Some training paths therefore lack individual rows.

`capture_image(serial, episode, view)` reads a native PNG only while the fixture has focus, rechecks the active state and returns a JPEG thumbnail preserving the aspect ratio. Identical layouts within a split reuse the first frame. The files have repo-relative paths under `local_device/lab_frames`. Load the training data with `experiment.load_rows("local_device", "lab_train")`. Use `lab_dev` for validation and `lab_test` only for final evaluation. Single-state reference scores and model-driven Android completions should be reported separately.

### Frozen native capture

The first complete capture retained 836 training rows for 185 goals, 36 development rows for nine goals and 72 final rows for 18 goals. Training includes 552 forward actions, 99 Back actions and 185 verified stops. Of the Back actions, 29 recover from an incorrect detail screen. Training has no row-layout or frame-digest matches with either held-out split. The held-out splits share one layout and no complete routes.

Three training launch frames (`lab-train-160-0`, `lab-train-225-0` and `lab-train-231-0`) have visibly reduced text contrast during the activity fade. Local OCR still recovered their labels. The files stay unchanged for paired comparisons. Future captures wait 400 ms after initial layout to let the activity settle. The original capture used 55 ms at every step.

## Search, scroll and return

`SearchActivity` is a separate fixture in the same APK. Its offline catalogs contain invented plants, walks, ceramics, fabrics, parks and furniture. On a fresh install of the debug build, the caller supplies just the catalog and seed. All filtering, sorting, native list movement, item selection and details happen on Android. The activity never receives the goal or proposed answer.

Each group has six routes. Half require a sort, half request a specific detail and two require opening one item before returning to open another. The goal may quote both a search term and a longer title. For example, a training request is `Find "Ivory". Sort Z to A. Open Ivory Aster, then go back to the list. Open "Ivory Rose" and show Light.` The native search field starts focused. Back clears an unfinished query or returns from an item to the prior list position.

Use the build and install steps above. The search driver uses only the dedicated DescentEval35 emulator on port 5674. No other workload should use that emulator during a run. From the repo root, run the capture with Pillow available.

```sh
python3 -m unittest -v tests.test_search_lab
uv run --no-project --with pillow==11.3.0 python search_lab.py
```

Use `--split train`, `--split dev` or `--split test` for a single split. This replaces each requested JSONL file after the corresponding run finishes. The output is in `local_device/search/{train,dev,test}.jsonl` with JPEGs in `frames/` relative to that directory. Only `train` is for optimization. Development holds out the park catalog and final evaluation holds out the woodshop catalog. The task generator uses 96 training goals, 12 development goals and 12 test goals.

### First search capture

| Split | Goals | Decisions | Type | Tap | Scroll forward | Scroll backward | Back | Stop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 96 | 656 | 96 | 320 | 92 | 20 | 32 | 96 |
| Development | 12 | 81 | 12 | 40 | 11 | 2 | 4 | 12 |
| Test | 12 | 80 | 12 | 40 | 9 | 3 | 4 | 12 |

All 120 scripted routes reached the requested destination and stopped. These counts describe reference actions. No policy was evaluated during capture. No goals, complete row layouts or JPEG digests overlap across splits. Local OCR matched 6,983 visible labels across 817 observations after removing case, punctuation and whitespace. The 673 distinct JPEGs are 461 by 1024 pixels.

After capture, the activity began recording the active sort order when returning from an item. This rejects sorting too late. The recorded paths already sort before opening either item when sorting is requested. Android edge stretch was also disabled after a fast text-only replay lost a tap following a swipe. Four consecutive replays of that route passed with the change.

### Live policy

```python
import search_lab as env

serial = env.SERIAL
task = env.tasks("dev")[0]
view = env.reset(serial, task)
history = []
stopped = False
for _ in range(16):
    obs = env.observation(serial, task, view, history, vision=True)
    choice = choose(obs)
    if choice is None:
        stopped = True
        break
    view, label = env.execute(serial, task, view, choice)
    history.append(label)
verified = env.success(serial, task, stopped)
```

`choose` receives only the current observation, as consumed by `policy.action_prompt`. Return a zero-based index into `obs["actions"]` or `None` to stop. The menu comes from `navigation_data.available`. The field must be empty and focused, and typing is limited to permitted literals in the goal. The driver checks foreground activity, generation and current bounds before sending native Android input. A stale screen or lost focus aborts the attempt.

`observe(serial, task)` reads the current app receipt. Use `reached(serial, task)` to check the submitted query, requested order, selected item, detail page and any required return from a prior item. A pass from `success(serial, task, stopped)` requires both a matching app state and a policy stop. Keep the policy separate from `Task`, `View` and the scripted `reference(serial, task, vision=True)` driver. The latter is for collecting verified demonstrations and testing the environment. Android scroll timing can affect the visible bounds and number of swipes. The seed fixes the catalog and goal.
