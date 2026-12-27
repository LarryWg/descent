# Fossify Calculator on Android

This exercise uses the real [Fossify Calculator 1.4.0 release](https://github.com/FossifyOrg/Calculator/releases/tag/1.4.0) on the disposable DescentEval35 emulator at port 5674. The tasks use invented positive integers from 2 to 24. No account, network, clipboard input or runtime permission is needed. Keep this emulator exclusive to one driver.

## APK and host requirements

Use JDK 17, the Gradle 8.11.1 distribution, ADB, Android platform 35, build tools 36.0.0 and Pillow. The driver uses the Kotlin compiler bundled with Gradle. It builds the small observer locally on first use. The APK and compiled observer stay in the ignored `local_device/calc` directory.

The official [release APK](https://github.com/FossifyOrg/Calculator/releases/download/1.4.0/calculator-10-foss-release.apk) has package `org.fossify.math`, version name `1.4.0` and version code 10. The APK SHA-256 is `7c5443c22d6d62c67dfe80df33ea9161ff0fa440f92590bcb45d7008b57613ed`. Android SDK verification found one v2 signer with certificate SHA-256 `affdb124d3f4720c2f98dbca9eacba0514fba4306e20a2786c861c3c0d6ff292`. The manifest requests the Fossify-specific `org.fossify.android.permission.WRITE_GLOBAL_SETTINGS` permission. It has no Internet permission. The test installation grants no additional permissions.

For a fresh disposable emulator, inspect the package, permissions and certificate first.

```sh
set -e
sdk="${ANDROID_HOME:-$HOME/Library/Android/sdk}/build-tools/36.0.0"
mkdir -p local_device/calc
apk=local_device/calc/calculator-10-foss-release.apk
curl -fLsS --proto '=https' --proto-redir '=https' -o "$apk" https://github.com/FossifyOrg/Calculator/releases/download/1.4.0/calculator-10-foss-release.apk
printf '7c5443c22d6d62c67dfe80df33ea9161ff0fa440f92590bcb45d7008b57613ed  %s\n' "$apk" | shasum -a 256 -c -
"$sdk/apksigner" verify --verbose --print-certs "$apk"
"$sdk/aapt2" dump badging "$apk" | grep -E '^package:|^uses-permission'
"$sdk/aapt2" dump xmltree --file AndroidManifest.xml "$apk" | head -35
```

Only install the matching APK on the verified, unused test AVD. The emulator must have no enabled accessibility services.

```sh
set -e
python3 - <<'PY'
import device_eval as d
d.check_device()
if d.shell("settings", "get", "secure", "enabled_accessibility_services") not in ("", "null"):
    raise RuntimeError("Accessibility service enabled")
if d.shell("settings", "get", "secure", "accessibility_enabled") not in ("", "null", "0"):
    raise RuntimeError("Another automation client may be active")
PY
adb -s emulator-5674 install local_device/calc/calculator-10-foss-release.apk
```

## Live policy

The driver verifies the installed APK digest. Open one `reader` context around all episodes. It starts the calculator and an SDK UI Automator test over ADB, with a temporary JAR under `/data/local/tmp`. The observer reads visible calculator display fields and keypad controls only. The runner temporarily sets the accessibility flag while configured and bound services remain empty. Closing the context ends the runner and removes the temporary JAR. This SDK test command is deprecated and was exercised specifically on the API 35 test image.

```python
import calculator as env
from device_eval import SERIAL

with env.reader(SERIAL):
    for task in env.tasks("dev"):
        screen = env.reset(SERIAL, task)
        history = []
        stopped = False
        for _ in range(11):
            obs = dict(
                app=env.NAME, goal=task.goal, history=history.copy(), rows=screen.rows
            )
            obs["pixels"] = env.capture_image(SERIAL, task, screen)
            uid = choose(obs)
            if uid is None:
                stopped = True
                break
            label = next(r[1] for r in screen.rows if r[0] == uid)
            screen = env.tap(SERIAL, task, screen, uid)
            history.append(label)
        reached = env.success(SERIAL, task, screen)
        reward = int(reached and stopped)
```

Supply the policy as `choose`. Omit the JPEG for text-only runs. Never include task internals, the reference sequence or the observation trace in policy input. The live readout includes the result only when the calculator displays it. An action uses the current row ID. The driver rejects stale snapshots, changed focus and controls outside the allowed keypad. It never opens history, menus or conversion tools.

A long press on C resets the two readouts. A normal tap on C deletes the last digit. The scorer checks each intermediate display against the observed keypad sequence, then checks the final formula and result after equals against the requested arithmetic. It accepts corrections before equals. Operand order must match even for addition and multiplication. Entering the answer directly or evaluating a different expression does not count. The caller must separately require a voluntary stop and report any timeout or device error.

## Splits and checks

The 96 training tasks include 32 per operation. Development has eight tasks and the final split has 16. Unordered operand pairs are disjoint across every task. `reference_labels(task)` supplies the exact key sequence including equals for training tasks only. A complete training capture would yield 575 decisions including 96 explicit stops. Use `python3 -m unittest -v tests.test_calculator` for host tests without ADB.

The device smoke check verified four training expressions with real Android input and 461 by 1024 JPEGs. A separate run rejected a typed answer and an obsolete screen, then verified a correction using C. These are environment checks and say nothing about model accuracy.

## Training and evaluation

Use one driver on the emulator at a time. A reset can hold Clear up to three times, rechecking the window, button and display before each hold. An unchanged result after a policy tap triggers a short wait without repeating the tap. The episode begins only with an empty formula and a zero result.

To capture supervised examples locally, run `python calculator_data.py 96`. Each expression must pass the app verifier before its observations are written. The file `local_device/calc_train.jsonl` is published after all requested tasks finish. Use `--calc-train 575` in a training experiment to include the full capture.

With `python calculator_data.py 96 --corrections`, one in four trials inserts a stray digit into an operand. The next target is Clear. The erroneous tap appears in the history only. The corrected expression must still pass the same verifier. This variant supplies 599 decisions including 24 corrections, so use `--calc-train 599`.

The capture completed on all 96 tasks. All 599 images were readable at 461 by 1,024 pixels. The labels include 96 stops, 96 equals presses, 32 uses of each operator and 24 corrections. The training file has SHA-256 `276992f56349c384a112046e363ddae850bb5658dfb0cb2f6205b0882841f235`. It was collected after freezing the public blind sample. A separate comparison using `blind_data.blind_keys` found no shared example IDs, goals, row lists or image bytes with those 800 cases.

The following command uses Modal credits and samples actions directly in the app. Use a compatible adapter and its original input options.

```sh
DESCENT_SIZE=8b python online.py my-calculator-run --environment calculator \
  --adapter runs/arrival8/sft-1.zip --groups 16 --samples 3 --temperature 1.75 \
  --lr 0.000003 --vision --pixels 262144 --full-state --numeric-context \
  --keypad-progress --seed 986
```

With `--groups 0`, the same command runs only a greedy development evaluation. Use a new run name and add `--final` to evaluate a frozen model on all 16 test tasks.
