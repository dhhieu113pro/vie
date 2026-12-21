#!/usr/bin/env bash
set -euo pipefail

app=$(cd "$(dirname "$0")" && pwd)
platform=${1:?usage: smoke.sh android|ios OUTPUT.wav}
output=${2:?pass the WAV artifact path}
mkdir -p "$(dirname "$output")"

root=$(cd "$app/../.." && pwd)
# Build before polling so tool compilation cannot consume the device timeout.
cargo build --locked --manifest-path "$root/tools/vie-assets/Cargo.toml"
verify() {
  cargo run --quiet --locked --manifest-path "$root/tools/vie-assets/Cargo.toml" -- \
    verify-wav "$output" 24000
}

case "$platform" in
  android)
    bundle=io.vn.termux.vie_demo
    adb install -r "$app/build/app/outputs/flutter-apk/app-debug.apk"
    adb shell run-as "$bundle" rm -f cache/vie-demo.wav
    adb shell am start -S -W -n "$bundle/.MainActivity"
    for ((i = 0; i < 60; i++)); do
      if adb exec-out run-as "$bundle" cat cache/vie-demo.wav > "$output" 2>/dev/null &&
          verify 2>/dev/null; then
        exit 0
      fi
      sleep 2
    done
    adb logcat -d -s flutter AndroidRuntime
    ;;
  ios)
    bundle=io.vn.termux.vieDemo
    simulator=${VIE_SIMULATOR:-booted}
    xcrun simctl install "$simulator" "$app/build/ios/iphonesimulator/Runner.app"
    data=$(xcrun simctl get_app_container "$simulator" "$bundle" data)
    rm -f "$data/tmp/vie-demo.wav"
    xcrun simctl launch --terminate-running-process "$simulator" "$bundle"
    for ((i = 0; i < 60; i++)); do
      if cp "$data/tmp/vie-demo.wav" "$output" 2>/dev/null && verify 2>/dev/null; then
        exit 0
      fi
      sleep 2
    done
    xcrun simctl spawn "$simulator" log show --last 3m --predicate 'process == "Runner"' --style compact
    ;;
  *) echo "Unknown platform $platform" >&2; exit 2 ;;
esac
echo "Flutter example failed to produce a valid WAV" >&2
exit 1
