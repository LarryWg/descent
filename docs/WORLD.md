# Independent AndroidWorld check

[world_eval.py](../world_eval.py) runs two stopwatch tasks and four seeded timer-entry tasks using Google's [AndroidWorld task code](https://github.com/google-research/android_world/blob/55ddaf5edc6f6c25673aed343907d5b9dca66f84/android_world/task_evals/single/clock.py). It is a small development probe. It does not run the full benchmark or the Freedive client. AndroidWorld supplies the user request, resets Clock, scores the resulting state and tears down each task. The policy never receives the expected result or a reward during evaluation.

The runner presents ten installed app names before the first screenshot. Only Clock may launch. The model chooses a current row on each new screen. The runner rejects foreign views, missing or changed controls, duplicate targets and operations outside the allowed set. It permits opening Clock tabs, editing a timer without starting it and using the resettable stopwatch. It caps each case at 12 decisions including the launch and stop.

The result records both AndroidWorld's score and whether the policy itself stopped at a passing state. An official score can pass even after an unnecessary action. Inspect the action trace. In particular, the upstream paused task begins with a reset stopwatch and only verifies the final visible state.

## Prepare a dedicated lab

The tested setup uses an Apple Silicon Mac, a Pixel 6 API 33 Google APIs AVD, Android SDK command-line tools, uv, and the adjacent Freedive checkout. This setup resets the disposable Clock profile, enables AndroidWorld accessibility forwarding and changes the emulator clock. Keep it separate from the Descent training emulator. Use a fresh device with no personal data or accounts.

```sh
umask 077
LAB="$PWD/local_device/aw"
export ANDROID_SERIAL=emulator-5686
export ANDROID_SDK_ROOT="$HOME/Library/Android/sdk"
export ANDROID_AVD_HOME="$LAB/avd"
mkdir -p "$LAB/home" "$LAB/tmp" "$ANDROID_AVD_HOME"
git clone https://github.com/google-research/android_world.git "$LAB/upstream"
git -C "$LAB/upstream" checkout --detach 55ddaf5edc6f6c25673aed343907d5b9dca66f84
uv venv --python 3.11.8 "$LAB/env"
PY="$LAB/env/bin/python"
PINS="$PWD/../freedive/eval/android_world/constraints.txt"
uv pip install --python "$PY" -c "$PINS" -r "$LAB/upstream/requirements.txt" setuptools wheel imageio-ffmpeg
uv pip install --python "$PY" -c "$PINS" --no-build-isolation "$LAB/upstream"
uv pip install --python "$PY" -c "$PINS" modal==1.7.1
uv pip check --python "$PY"
image=$(printf 'system-images\073android-33\073google_apis\073arm64-v8a')
sdkmanager --install "$image"
printf 'no\n' | avdmanager create avd -d pixel_6 -n DescentWorld33 -k "$image" -p "$ANDROID_AVD_HOME/DescentWorld33.avd"
emulator -avd DescentWorld33 -port 5686 -grpc localhost:8686 \
  -no-snapshot -no-window -no-boot-anim -no-audio -memory 2048 -cores 2 -gpu host > "$LAB/start.log" 2>&1 &
```

Verify the AVD name and wait for Android to finish booting. The runner uses Freedive's scoped ADB executable. The Python process sees only the variables below. The Modal SDK reads its own existing configuration file on the host. Running the next command consumes Modal credits.

```sh
adb -s "$ANDROID_SERIAL" wait-for-device
test "$(adb -s "$ANDROID_SERIAL" shell getprop ro.boot.qemu.avd_name)" = DescentWorld33 || exit 1
test "$(adb -s "$ANDROID_SERIAL" shell getprop sys.boot_completed)" = 1 || exit 1
adb -s "$ANDROID_SERIAL" root
adb -s "$ANDROID_SERIAL" wait-for-device
env -i HOME="$LAB/home" MODAL_CONFIG_PATH="$HOME/.modal.toml" \
  PATH="$LAB/env/bin:/usr/bin:/bin:/usr/sbin:/sbin" TMPDIR="$LAB/tmp" \
  ANDROID_SERIAL="$ANDROID_SERIAL" ANDROID_SDK_ROOT="$ANDROID_SDK_ROOT" \
  ANDROID_AVD_HOME="$ANDROID_AVD_HOME" LANG=en_US.UTF-8 DESCENT_SIZE=2b \
  "$PY" world_eval.py my-clock-run --seed 441 --timers 4 --pixels 262144
```

For an adapter, add `--adapter runs/<name>/<stage>.zip` and set the matching `DESCENT_SIZE`. Use the same seed for the base and tuned model. Scores and traces go to `runs/<name>/results.json`. Close only this disposable AVD when finished.

After a tab tap, the runner waits for a visible selected tab with that resource ID. This also applies when rechecking the next action. If it never appears, the task ends with `tab_timeout`. This check reads the result of an attempted action. It never chooses which tab to use, sends another tap or exposes the task evaluator to the model.

```sh
test "$(adb -s emulator-5686 shell getprop ro.boot.qemu.avd_name)" = DescentWorld33 || exit 1
adb -s emulator-5686 emu kill
```
