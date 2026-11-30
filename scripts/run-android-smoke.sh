#!/usr/bin/env bash
set -euo pipefail

native=${1:?native artifact directory}
models=${2:?models directory}
out=${3:?output directory}
remote=$(adb shell mktemp -d /data/local/tmp/vie-smoke.XXXXXXXX)
trap 'adb shell rm -rf "$remote"' EXIT

test "$(adb shell getprop ro.product.cpu.abi)" = "${4:-arm64-v8a}"
adb push "$native/examples/engine_smoke" "$native/libonnxruntime.so" \
  "$native/libc++_shared.so" "$native/libsea_g2p_rs.so" "$remote/"
adb push "$models" "$remote/models"
adb shell chmod 755 "$remote/engine_smoke"
adb shell "LD_LIBRARY_PATH=$remote ORT_DYLIB_PATH=$remote/libonnxruntime.so SEA_G2P_LIB=$remote/libsea_g2p_rs.so \
  $remote/engine_smoke $remote/models $remote/wav"
mkdir -p "$out"
adb pull "$remote/wav/." "$out/"
