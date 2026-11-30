#!/usr/bin/env bash
set -euo pipefail

app=$(cd "$(dirname "$0")" && pwd)
platform=${1:?usage: prepare.sh PLATFORM MODELS_DIR NATIVE_DIR}
models=${2:?pass the root containing kokoro/}
native=${3:?pass the matching Android build or iOS native directory}

case "$platform" in
  android-arm64|android-x64)
    if [[ "$platform" == android-arm64 ]]; then abi=arm64-v8a; else abi=x86_64; fi
    destination="$app/android/app/src/main/jniLibs/$abi"
    mkdir -p "$destination"
    for library in libvieneu_ffi.so libonnxruntime.so libsea_g2p_rs.so libc++_shared.so; do
      install -m 644 "$native/$library" "$destination/$library"
    done
    ;;
  ios-device|ios-simulator)
    if [[ "$platform" == ios-device ]]; then sdk=iphoneos; else sdk=iphonesimulator; fi
    destination="$app/ios/Native"
    mkdir -p "$destination/$sdk"
    archive="$native/libvieneu_ffi.a"
    symbols=$(xcrun nm -gU "$archive" | awk '{ print $NF }')
    for symbol in vieneu_reader_open vieneu_reader_synthesize vieneu_reader_close vieneu_free; do
      if ! grep -Fxq "_$symbol" <<< "$symbols"; then
        echo "$archive is missing _$symbol" >&2
        exit 1
      fi
    done
    install -m 644 "$archive" "$destination/$sdk/libvieneu_ffi.a"
    ditto "$native/onnxruntime.xcframework" "$destination/onnxruntime.xcframework"
    ;;
  *) echo "Unknown platform $platform" >&2; exit 2 ;;
esac

assets="$app/assets/models"
for path in kokoro/onnx/model.onnx kokoro/voices/af_heart.bin; do
  mkdir -p "$assets/$(dirname "$path")"
  install -m 644 "$models/$path" "$assets/$path"
done
if [[ -d "$models/licenses" ]]; then
  mkdir -p "$assets/licenses"
  cp -R "$models/licenses/." "$assets/licenses/"
fi
