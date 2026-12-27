# Android device evaluation

The suite measures how well Descent selects controls in three real Android apps. Python renders Android accessibility rows in Pip's format, supplies a screenshot and dispatches an allowed tap through ADB. The model never receives the reference path or verifier. The harness opens the requested app before scoring and terminates once the app displays the requested state. These scores cover a tap policy. They do not measure the full Freedive runtime, a completion claim or the AndroidWorld benchmark.

Keep the suite out of training. Use the Settings development split for iteration. Reserve Files and Clock for final evaluation. Within a split, several tasks share screens. Count navigation outcomes by task and report no-tap cases separately. Treat individual step scores as diagnostics.

| Split | App | Navigation tasks | Explicit no-tap tasks |
| --- | --- | ---: | ---: |
| dev | Settings | 8 | 2 |
| test | Files | 7 | 1 |
| test | Clock | 6 | 1 |

## Disposable Android lab

The runner is pinned to `emulator-5674` running an English AOSP API 35 Pixel 6 named `DescentEval35`, at 1080 by 2400. Use a new AVD, no accounts or personal data. Clock and Files app state is erased during resets. The harness captures screenshots and UI dumps under ignored `local_device/`. Keep those files on the lab machine unless running an authorized evaluation with synthetic data.

On Apple Silicon with Java 17 and Android SDK tools, start from the repo root. Check that ports 5674, 5675 and 8674 are free. The tested AOSP ARM64 system image is revision 2. Create the AVD only once.

```sh
umask 077
export ANDROID_HOME="$HOME/Library/Android/sdk"
export ANDROID_AVD_HOME="$PWD/local_device/avd"
export PATH="$ANDROID_HOME/cmdline-tools/latest/bin:$ANDROID_HOME/platform-tools:$ANDROID_HOME/emulator:$PATH"
mkdir -p "$ANDROID_AVD_HOME"
image=$(printf 'system-images\073android-35\073default\073arm64-v8a')
sdkmanager --install "$image"
printf 'no\n' | avdmanager create avd -d pixel_6 -n DescentEval35 -k "$image" -p "$ANDROID_AVD_HOME/DescentEval35.avd"
emulator -avd DescentEval35 -port 5674 -grpc localhost:8674 -no-snapshot -no-window -no-boot-anim -no-audio -camera-back none -camera-front none -memory 2048 -cores 2 -gpu host > local_device/emulator.log 2>&1 &
```

Before running, verify `adb -s emulator-5674 shell getprop sys.boot_completed` returns `1`. Check that the emulator gRPC and console sockets listen on loopback with `lsof -nP -iTCP:8674 -iTCP:5674 -sTCP:LISTEN`. Do not operate two drivers on the same device.

## Capture and verify

```sh
python3 -m unittest tests.test_device_eval -v
python3 -c 'from pathlib import Path
from tests.test_device_eval import check_emulator
check_emulator(Path("local_device/controls"))'
python3 device_eval.py dev
python3 device_eval.py test
```

The callback smoke check uses scripted choices to exercise a verified navigation, a wrong turn, early stop, correct abstention, false tap proposal and blocked setting toggle. It does not query a model. Capture follows reference actions on the device. Each fixture includes a current positive row ID or a null stop target, a full goal and a per-step instruction. The normal model evaluation uses the full goal. The separate `dev_terminal.jsonl` and `test_terminal.jsonl` files contain only achieved goals with at least one remaining tap candidate. Use them to measure extra taps after success. Their expected output is stop. Keep terminal screenshots and XML available for auditing. Move prior output folders and JSONL files together before capturing again.

Use `device_eval.evaluate(policy, split="dev", output=Path("local_device/run-1"))` with a fresh output path. The callback gets only `app`, `goal`, `history`, `rows` and `image`. Return one current integer ID or `None` to stop. Row bounds are normalized to 0 through 1000. IDs change between observations. The runner rechecks the selected label, role, state and bounds before contact. It blocks unknown, ambiguous, stale and unapproved targets, including toggles. A stop-only task records an attempted tap as a failure without dispatching it.

Each task allows up to five taps. Read `results.json` and the per-task trace. Compare `initial_rows_sha256` for identical tappable choices and `initial_image_sha256` for exact pixels. Clock and status-bar time can change independently of those controls. Only `verified` counts as independent Android navigation success. A task can recover after a wrong turn. A `correct_stop` is a separate no-tap pass. Keep all errors and early stops in denominators. The verifier checks the visible state, including checked filters and exact unstarted timer values. It cannot determine whether unseen files or accounts exist.

The live `interactive.py` driver requests one extra prediction on an independently verified screen if controls remain. The driver cannot dispatch it. A true `stopped_after_success` means the model chose to stop on that screen. False means it proposed an additional tap. Null means the check did not run. The prompt contains the ordinary goal and observation without any success flag. To enable this check with a custom policy, pass `score_stop=True` to `device_eval.evaluate`.

Shut down the disposable device with `adb -s emulator-5674 emu kill` after all runs.
