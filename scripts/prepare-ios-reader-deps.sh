#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
frameworks=${1:-"$root/third_party/ios"}
staging=$(mktemp -d)
trap 'rm -rf "$staging"' EXIT
# Upstream is Microsoft ONNX Runtime 1.24.3; this pinned GitHub mirror preserves
# the upstream archive when download.onnxruntime.ai has invalid TLS on CI.
url=https://github.com/baijum/ukulele-companion/releases/download/vendor-onnxruntime-c-1.24.3/pod-archive-onnxruntime-c-1.24.3.zip
sha=b7eedc45932bac758ffd057cac0feb3f682269e47750b159e4c865145cbf0a8e
curl --fail --silent --show-error --location "$url" -o "$staging/onnxruntime.zip"
printf '%s  %s\n' "$sha" "$staging/onnxruntime.zip" | shasum -a 256 -c -
unzip -q "$staging/onnxruntime.zip" -d "$staging/extracted"
xcframework=$(find "$staging/extracted" -name onnxruntime.xcframework -type d -print -quit)
test -n "$xcframework"
rm -rf "$frameworks/onnxruntime.xcframework"
mkdir -p "$frameworks"
ditto "$xcframework" "$frameworks/onnxruntime.xcframework"
plutil -lint "$frameworks/onnxruntime.xcframework/Info.plist"
