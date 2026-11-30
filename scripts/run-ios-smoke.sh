#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
simulator=$(xcrun simctl list devices available -j | python3 -c '
import json, sys
print(next(device["udid"]
           for runtime, devices in json.load(sys.stdin)["devices"].items()
           if ".iOS-" in runtime
           for device in devices if device["name"].startswith("iPhone")))
')
xcrun simctl boot "$simulator"
xcrun simctl bootstatus "$simulator" -b
binary="$root/target/aarch64-apple-ios-sim/release/examples/engine_smoke"
framework=$(find "$root/third_party/ios/onnxruntime.xcframework" \
  -path '*-simulator/onnxruntime.framework' -type d -print -quit)
test -n "$framework"
codesign --force --sign - "$binary"
SIMCTL_CHILD_DYLD_FRAMEWORK_PATH="$(dirname "$framework")" \
  xcrun simctl spawn "$simulator" "$binary" "$root/models" "$root/target/ios-smoke"
