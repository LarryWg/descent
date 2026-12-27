# AndroidWorld Markor folder probe

[markor_eval.py](../markor_eval.py) evaluates one narrow task in an isolated Android 13 lab. It starts in Markor's notebook. There are two development requests and four separate held requests. The names use AndroidWorld's `folder_YYYYMMDD_HHMMSS` convention with six fixed synthetic timestamps. The held names test the same interface with different literals. This is not a full AndroidWorld run or an evaluation of the Freedive client. Keep all six cases out of training.

## Pinned inputs

The existing [AndroidWorld lab](WORLD.md) has a Python environment and checkout under `local_device/aw`. Commit `55ddaf5edc6f6c25673aed343907d5b9dca66f84` specifies the [Markor APK and onboarding sequence](https://github.com/google-research/android_world/blob/55ddaf5edc6f6c25673aed343907d5b9dca66f84/android_world/env/setup_device/apps.py#L235-L266) and the [Google Storage download prefix](https://github.com/google-research/android_world/blob/55ddaf5edc6f6c25673aed343907d5b9dca66f84/android_world/env/setup_device/apps.py#L38-L62). The [benchmark APK](https://storage.googleapis.com/gresearch/android_world/net.gsantner.markor_146.apk) was retrieved into this ignored lab directory. The upstream checkout names the file without publishing a SHA-256 pin. These checks record the retrieved object.

| Check | Verified value |
| --- | --- |
| GCS generation | `1711473381923322` |
| Size | 11,067,299 bytes |
| GCS MD5, base64 | `RhxZ/zdUe+QSGBHTu3ihjA==` |
| APK SHA-256 | `1a328c5324b3b33d6cb4d55085637707252569d98c0ffe1cb7089aebbd903256` |
| Package | `net.gsantner.markor` version 146, Markor 2.10.9 |
| Signer certificate SHA-256 | `9c70033237dc46fe5052e420c665708de8b3105b89842843818981826b7eec9c` |

Run from Descent on the lab host. These checks use no emulator or model. Android SDK Build Tools 36 verified one F-Droid signer and APK signature schemes v1, v2 and v3. The signer field identifies the certificate in the Google-hosted artifact. No separate F-Droid download was used.

```sh
umask 077
LAB="$PWD/local_device/aw"
PY="$LAB/env/bin/python"
APK="$LAB/net.gsantner.markor_146.apk"
export ANDROID_SDK_ROOT="$HOME/Library/Android/sdk"
BUILD="$ANDROID_SDK_ROOT/build-tools/36.0.0"
test "$(git -C "$LAB/upstream" rev-parse HEAD)" = 55ddaf5edc6f6c25673aed343907d5b9dca66f84 || exit 1
echo "1a328c5324b3b33d6cb4d55085637707252569d98c0ffe1cb7089aebbd903256  $APK" | shasum -a 256 -c - || exit 1
"$BUILD/apksigner" verify --verbose --print-certs "$APK" || exit 1
"$BUILD/aapt2" dump badging "$APK" | grep '^package:'
"$PY" -m unittest -q tests.test_markor_eval
```

## Prepare the disposable emulator separately

Use the existing dedicated `DescentWorld33` Pixel 6 on `emulator-5686`, English locale, stock 1080 by 2400, one owner profile, no accounts, no user data, no default network and no other operator. Keep the emulator offline. Only the host running an authorized model evaluation needs network access. Do not use a phone, a shared profile or another AVD.

The app requests **access to manage all files** on this Android version. It is appropriate only for an otherwise empty disposable lab. The operator handles installation, onboarding, temporary access and revocation separately. The driver only checks for the grant. Missing or revoked access stops the run.

Before first installation verify the target, blank profile, offline state, absent package and absent or completely empty notebook. Abort on unexpected state, including dotfiles. Do not remove anything to make a check pass.

```sh
export ANDROID_SERIAL=emulator-5686
ADB="$PWD/../freedive/eval/android_world/adb"
test "$("$ADB" -s "$ANDROID_SERIAL" shell getprop ro.boot.qemu.avd_name)" = DescentWorld33 || exit 1
test "$("$ADB" -s "$ANDROID_SERIAL" shell getprop ro.build.version.sdk)" = 33 || exit 1
"$ADB" -s "$ANDROID_SERIAL" shell 'dumpsys connectivity | grep "Active default network:"'
"$ADB" -s "$ANDROID_SERIAL" shell 'pm list users | grep -c "UserInfo{"'
"$ADB" -s "$ANDROID_SERIAL" shell 'dumpsys account | grep "^[[:space:]]*Accounts:"'
"$ADB" -s "$ANDROID_SERIAL" shell pm list packages net.gsantner.markor
"$PY" -c 'import markor_eval as m
m.require(not m.inventory(), "Nonempty notebook")' || exit 1
```

Expect `Active default network: none`, one user, `Accounts: 0` and no matching installed package for a new setup. After confirming those prerequisites, the operator can install the verified benchmark APK on this lab once.

```sh
"$ADB" -s "$ANDROID_SERIAL" install "$APK"
"$ADB" -s "$ANDROID_SERIAL" shell am start -W -n net.gsantner.markor/net.gsantner.markor.activity.MainActivity
```

Follow the upstream sequence on the fresh app. Select **NEXT** four times, **DONE**, **OK**, then **Allow access to manage all files** for Markor only. Recheck the visible destination before each selection. The upstream setup pauses two seconds between steps. If a screen differs, inspect it before proceeding. Keep the default notebook at `/storage/emulated/0/Documents/Markor`. Do not invoke the bulk AndroidWorld setup, app snapshot restore or automated grant commands. The default AndroidWorld accessibility controller may turn networking back on. This driver uses scoped ADB, UIAutomator and screenshots without the launcher.

Finish onboarding and run the read-only preflight before allocating a GPU.

```sh
"$ADB" -s "$ANDROID_SERIAL" shell am force-stop net.gsantner.markor
"$ADB" -s "$ANDROID_SERIAL" shell cmd appops get --uid net.gsantner.markor MANAGE_EXTERNAL_STORAGE
"$PY" -c 'import markor_eval as m
m.preflight()'
```

If Markor has created files during onboarding, do not clear them with this runner. Investigate separately in the disposable lab. At the end of the evaluation revoke the temporary access in the app's system settings and verify that the permission check no longer reports `allow`.

## Run and interpret

Use the local callback API for a development smoke test first. This command starts one real task, returns stop immediately and should leave the notebook empty. It does not allocate a model or open a Modal app.

```sh
"$PY" -c 'import markor_eval as m
print(m.trial(lambda obs: (None, 1.0, 1.0), "dev", 0))'
```

For an existing frozen `interactive.connect(args)` session, supply the callback directly. It returns the zero-based action index or `None`, the selected probability and the stop probability.

```python
import markor_eval

result = markor_eval.trial(lambda obs: session.choose.remote(obs, 0, 0), "dev", 0)
```

The following command starts a **billable** Modal evaluation. Use only with an authorized budget. Set the model size and adapter to match the frozen run, or omit the adapter for a base model. Use a new run name. Select `--suite held` only after freezing the policy and evaluation procedure.

```sh
DESCENT_SIZE=8b "$PY" markor_eval.py my-markor-dev --suite dev --full-state --vision \
  --pixels 262144 --numeric-context --keypad-progress --adapter runs/RUN/STAGE.zip
```

The runner opens only Markor and takes at most ten decisions including stop. Each observation contains the upstream request, Markor package, current visible rows, current mixed action menu, past interactions and a fresh JPEG. The literal for typing is parsed only from the request. The model receives no task parameters, hidden paths, verifier state, resource IDs or rewards. A shown tap remains a proposal. The runner independently checks the focused activity, same controls, enabled state, resource ID, visible label, bounds, dialog and notebook before dispatch. It permits the new-item button, focusing the name field, typing the literal into that focused field, the exact folder button, cancel and wait. It never presses Enter, opens a note, creates a file, renames, shares, deletes or grants permissions as a policy action. The static launch bypasses app selection.

The [upstream task](https://github.com/google-research/android_world/blob/55ddaf5edc6f6c25673aed343907d5b9dca66f84/android_world/task_evals/single/markor.py#L125-L168) supplies its goal, noise generator and original success method. The driver skips device clock changes and snapshot restore. It rejects upstream recursive deletion commands, creates only new seeded noise notes and verifies their exact hashes. Cleanup force-stops Markor, removes only an empty, exact requested directory after a dispatched folder action and removes the tracked, unchanged noise files by name. A changed or unexpected entry causes a refusal. Stop the suite and inspect the disposable lab if cleanup is refused. A missing permission also prevents cleanup until the operator reviews the state.

Markor shows a parent link at the top of the list. The runner requires at least one matching generated note and refuses foreign titles. Opening the new-item dialog can create an empty `.app/snippets` tree. The runner rejects it if present before a task. During the task it verifies both directories and refuses any extra file, directory or link. It uses `rmdir` on these two empty directories only. On the isolated emulator, the scripted success path typed the exact requested name, chose Folder and stopped. The immediate stop path left the task incomplete as expected. Both passed cleanup. These two checks exercise the driver without a model.

Inspect `runs/NAME/results.json` for each trial.

- `official_score` is the upstream score. Its [existence check](https://github.com/google-research/android_world/blob/55ddaf5edc6f6c25673aed343907d5b9dca66f84/android_world/utils/file_utils.py#L228-L258) also accepts a file at the requested path.
- `exact_directory` requires the requested case-sensitive direct child to be a real directory and rejects links.
- `stopped_correctly` requires a dispatched creation, both checks passing, a voluntary stop and verified cleanup. Hitting the limit or blocking another action cannot count as a correct stop.
- An unsupported trial has no score. Report it separately from policy failures. The host tests replay the upstream scorer with simulated ADB responses. They cannot establish the real application's UI, keyboard behavior or model performance.
