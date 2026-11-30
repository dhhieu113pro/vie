#!/usr/bin/env bash
set -euo pipefail

native=${1:?native artifact directory}
models=${2:?models directory}
out=${3:?output directory}
abi=${4:-arm64-v8a}
supported=$(adb shell getprop ro.product.cpu.abilist | tr -d '\r')
case ",$supported," in
  *",$abi,"*) ;;
  *) printf 'Android ABI %s unavailable (device supports %s)\n' "$abi" "$supported" >&2; exit 1 ;;
esac

remote=$(adb shell mktemp -d /data/local/tmp/vie-smoke.XXXXXXXX)
trap 'adb shell rm -rf "$remote"' EXIT

adb push "$native/examples/engine_smoke" "$native/libonnxruntime.so" \
  "$native/libc++_shared.so" "$native/libsea_g2p_rs.so" "$remote/"
adb push "$models" "$remote/models"
adb shell chmod 755 "$remote/engine_smoke"
adb shell "LD_LIBRARY_PATH=$remote ORT_DYLIB_PATH=$remote/libonnxruntime.so SEA_G2P_LIB=$remote/libsea_g2p_rs.so \
  $remote/engine_smoke $remote/models $remote/wav"
mkdir -p "$out"
adb pull "$remote/wav/." "$out/"
