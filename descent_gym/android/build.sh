#!/bin/sh
set -eu
umask 077
sdk="${ANDROID_SDK_ROOT:?Set ANDROID_SDK_ROOT}"
lib="$(dirname "$(dirname "$(readlink -f "$(command -v gradle)")")")/lib"
stdlib=$(find "$lib" -maxdepth 1 -name 'kotlin-stdlib-[0-9]*.jar' | head -1)
out="$PWD/local_device/policy-android"
android="$sdk/platforms/android-35/android.jar"
test -f "$out/classes.jar"
test -f "$stdlib"
java -Xmx384m -cp "$lib/*" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler \
  -no-reflect -no-stdlib -classpath "$android:$stdlib:$out/classes.jar" \
  descent_gym/android/Timing.kt -d "$out/timing.jar"
"$sdk/build-tools/36.0.0/d8" -JXmx384m --lib "$android" --min-api 35 \
  --output "$out/timing.dex.jar" "$out/timing.jar" "$out/classes.jar" "$stdlib"
