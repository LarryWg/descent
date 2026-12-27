# Android runtime check

Run the INT8 network in ONNX Runtime on a disposable arm64 Android 15 emulator. The host prepares token IDs, attention masks, control features and candidate counts. The probe has no accessibility permission and dispatches no actions. In fixture mode it checks 72 synthetic development observations, then reports model latency excluding the first eight calls, graph load, tokenization, feature preparation and device communication. An emulator measurement does not predict a particular phone's latency.

From the Descent root, use Java 17, the Kotlin compiler from Gradle 8.11.1 and Android SDK build tools 36. Set `name` to the run directory name. The Python export command needs `onnx==1.19.1` and `onnxruntime==1.23.2` alongside the training packages.

```sh
python -m compact.portable "$name"
python -m compact.portable "$name" --validate
python -m compact.portable "$name" --fixture
out="$PWD/local_device/policy-android"
mkdir -p "$out"
curl -fsSL https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.23.2/onnxruntime-android-1.23.2.aar -o "$out/ort.aar"
unzip -q "$out/ort.aar" classes.jar 'jni/arm64-v8a/*' -d "$out"
set -e
umask 077
sdk="$HOME/Library/Android/sdk"
lib="$(dirname "$(dirname "$(readlink -f "$(command -v gradle)")")")/lib"
stdlib=$(find "$lib" -maxdepth 1 -name 'kotlin-stdlib-[0-9]*.jar' | head -1)
out="$PWD/local_device/policy-android"
android="$sdk/platforms/android-35/android.jar"
java -Xmx384m -cp "$lib/*" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler -no-reflect -no-stdlib -classpath "$android:$stdlib:$out/classes.jar" compact/android/Probe.kt -d "$out/probe.jar"
"$sdk/build-tools/36.0.0/d8" -JXmx384m --lib "$android" --min-api 35 --output "$out/probe.dex.jar" "$out/probe.jar" "$out/classes.jar" "$stdlib"
ls -lh "$out/probe.dex.jar"
```

Use an idle, account-free DescentEval35. All inputs and libraries stay in its disposable filesystem.

```sh
set -e
test "$(adb -s emulator-5674 shell getprop ro.boot.qemu.avd_name)" = "DescentEval35"
test "$(adb -s emulator-5674 shell getprop ro.product.cpu.abi)" = arm64-v8a
adb -s emulator-5674 shell mkdir -p /data/local/tmp/descent-compact
adb -s emulator-5674 shell 'cd /data/local/tmp/descent-compact && if test -f probe.dex.jar
then
  chmod 644 probe.dex.jar
fi'
adb -s emulator-5674 push local_device/policy-android/probe.dex.jar local_device/policy-android/jni/arm64-v8a/*.so "runs/compact/$name/portable/model.int8.onnx" "runs/compact/$name/portable/probe.bin" /data/local/tmp/descent-compact/
adb -s emulator-5674 shell 'cd /data/local/tmp/descent-compact && chmod 444 probe.dex.jar && export LD_LIBRARY_PATH=/data/local/tmp/descent-compact:$LD_LIBRARY_PATH && export CLASSPATH=/data/local/tmp/descent-compact/probe.dex.jar && app_process -Djava.library.path=/data/local/tmp/descent-compact /system/bin ProbeKt /data/local/tmp/descent-compact/model.int8.onnx /data/local/tmp/descent-compact/probe.bin'
```

## Live tasks

After loading the files above, the same executable can read one current observation at a time. The host checks the device profile and graph digest. Android runs the encoder and all action heads. A host copy scores the same input for comparison. Only the Android scores determine the proposal. The test harness still prepares the menu, maps proposals to controls, checks allowed actions and evaluates independent app receipts.

```sh
python -m unittest compact.android.test_android
python -m compact.live "$name" android-dev --int8 --android --suites menus recovery search calculator --limit 1
```

Each line of `runs/compact/<name>/android-dev/android.jsonl` records a choice, scores, Android model time and whether both runtimes agreed. Timing in the episode trace includes both copies and communication. The probe is a test executable for this emulator. The production Android app would also need its own tokenizer and feature construction.
