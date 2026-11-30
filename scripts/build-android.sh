#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
target=${1:-aarch64-linux-android}
case "$target" in
  aarch64-linux-android) abi=arm64-v8a ;;
  x86_64-linux-android) abi=x86_64 ;;
  *) echo "unsupported Android target: $target" >&2; exit 2 ;;
esac
target_env=${target//-/_}
ndk=${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME}
toolchain="$ndk/toolchains/llvm/prebuilt/linux-x86_64"
compiler="$toolchain/bin/${target}24"
staging="$root/third_party/$target"
output="$root/target/$target/release"
mkdir -p "$staging" "$output"

curl -fsSL --retry 4 https://deb.debian.org/debian/pool/main/libs/libsoxr/libsoxr_0.1.3.orig.tar.xz \
  -o "$staging/soxr.tar.xz"
printf '%s  %s\n' b111c15fdc8c029989330ff559184198c161100a59312f5dc19ddeb9b5a15889 \
  "$staging/soxr.tar.xz" | sha256sum -c -
tar -xf "$staging/soxr.tar.xz" -C "$staging"
cat > "$staging/toolchain.cmake" <<TOOLCHAIN
set(ANDROID_ABI "$abi")
set(ANDROID_PLATFORM android-24)
include("$ndk/build/cmake/android.toolchain.cmake")
TOOLCHAIN
cmake -S "$staging/soxr-0.1.3-Source" -B "$staging/soxr-build" \
  -DCMAKE_TOOLCHAIN_FILE="$staging/toolchain.cmake" \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$staging/soxr" -DBUILD_SHARED_LIBS=OFF \
  -DBUILD_TESTS=OFF -DWITH_OPENMP=OFF -DWITH_LSR_BINDINGS=OFF
cmake --build "$staging/soxr-build" --target install --parallel

export PKG_CONFIG_ALLOW_CROSS=1 PKG_CONFIG_ALL_STATIC=1
export PKG_CONFIG_LIBDIR="$staging/soxr/lib/pkgconfig"
export "CARGO_TARGET_${target_env^^}_LINKER=$compiler-clang"
export "CC_$target_env=$compiler-clang"
export "CXX_$target_env=$compiler-clang++"
export "AR_$target_env=$toolchain/bin/llvm-ar"
export "CMAKE_TOOLCHAIN_FILE_$target_env=$staging/toolchain.cmake"
export BINDGEN_EXTRA_CLANG_ARGS="--target=${target}24 --sysroot=$toolchain/sysroot"

cargo build --locked --release --target "$target" -p vieneu-ffi --lib
# The ARM translator does not preserve the guest library search path.
cargo rustc --locked --release --target "$target" -p vieneu-ffi --example engine_smoke -- \
  -C 'link-arg=-Wl,-rpath,$ORIGIN:$ORIGIN/..'

sea_revision=e825173f235d08ea19315b2b279fb11153b44cea
git init -q "$staging/sea-g2p"
git -C "$staging/sea-g2p" fetch --quiet --depth 1 https://github.com/pnnbao97/sea-g2p.git "$sea_revision"
git -C "$staging/sea-g2p" checkout --quiet --detach FETCH_HEAD
cargo build --manifest-path "$staging/sea-g2p/Cargo.toml" --target-dir "$staging/sea-target" \
  --locked --release --target "$target" --no-default-features --features capi
cp "$staging/sea-target/$target/release/libsea_g2p_rs.so" "$output/"
cp "$toolchain/sysroot/usr/lib/$target/libc++_shared.so" "$output/"
ort=1.31.1
curl -fsSL --retry 4 "https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/$ort/onnxruntime-android-$ort.aar" \
  -o "$staging/onnxruntime.aar"
unzip -p "$staging/onnxruntime.aar" "jni/$abi/libonnxruntime.so" > "$output/libonnxruntime.so"
test -s "$output/libonnxruntime.so"
