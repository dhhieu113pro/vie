#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
target=${1:-aarch64-apple-ios}
frameworks=${2:-"$root/third_party/ios"}
cd "$root"
case "$target" in
  aarch64-apple-ios) sdk=iphoneos ;;
  aarch64-apple-ios-sim) sdk=iphonesimulator ;;
  *) echo "unsupported iOS target: $target" >&2; exit 2 ;;
esac
export IPHONEOS_DEPLOYMENT_TARGET=15.0
export LIBCLANG_PATH="$(xcode-select -p)/Toolchains/XcodeDefault.xctoolchain/usr/lib"
export CMAKE_POLICY_VERSION_MINIMUM=3.5
if [[ "$target" == aarch64-apple-ios-sim ]]; then
  simulator_sdk=$(xcrun --sdk iphonesimulator --show-sdk-path)
  export BINDGEN_EXTRA_CLANG_ARGS="--target=arm64-apple-ios15.0-simulator -isysroot $simulator_sdk"
fi
export ORT_IOS_XCFWK_PATH="$frameworks/onnxruntime.xcframework"
if [[ ! -d "$ORT_IOS_XCFWK_PATH" ]]; then
  "$root/scripts/prepare-ios-reader-deps.sh" "$frameworks"
fi

staging=$(mktemp -d)
trap 'rm -rf "$staging"' EXIT
soxr_url=https://deb.debian.org/debian/pool/main/libs/libsoxr/libsoxr_0.1.3.orig.tar.xz
soxr_sha=b111c15fdc8c029989330ff559184198c161100a59312f5dc19ddeb9b5a15889
curl --fail --silent --show-error --location "$soxr_url" -o "$staging/soxr.tar.xz"
printf '%s  %s\n' "$soxr_sha" "$staging/soxr.tar.xz" | shasum -a 256 -c -
tar -xf "$staging/soxr.tar.xz" -C "$staging"
cmake -S "$staging/soxr-0.1.3-Source" -B "$staging/soxr-build" \
  -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT="$sdk" \
  -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_OSX_DEPLOYMENT_TARGET="$IPHONEOS_DEPLOYMENT_TARGET" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$staging/soxr" \
  -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTS=OFF \
  -DWITH_OPENMP=OFF -DWITH_LSR_BINDINGS=OFF
cmake --build "$staging/soxr-build" --parallel
cmake --install "$staging/soxr-build"
export PKG_CONFIG_ALLOW_CROSS=1
export PKG_CONFIG_LIBDIR="$staging/soxr/lib/pkgconfig"
export PKG_CONFIG_ALL_STATIC=1
sea_revision=e825173f235d08ea19315b2b279fb11153b44cea
git init -q "$staging/sea-g2p"
git -C "$staging/sea-g2p" fetch --quiet --depth 1 https://github.com/pnnbao97/sea-g2p.git "$sea_revision"
git -C "$staging/sea-g2p" checkout --quiet --detach FETCH_HEAD
CARGO_TARGET_DIR="$staging/sea-target" cargo rustc --manifest-path "$staging/sea-g2p/Cargo.toml" \
  --release --target "$target" --no-default-features --features capi --lib --crate-type staticlib
export SEA_G2P_IOS_LIB_DIR="$staging/sea-target/$target/release"
test -s "$SEA_G2P_IOS_LIB_DIR/libsea_g2p_rs.a"

CARGO_PROFILE_RELEASE_LTO=false cargo rustc --locked --release --target "$target" \
  -p vieneu-ffi --lib --crate-type staticlib
archive="${CARGO_TARGET_DIR:-"$root/target"}/$target/release/libvieneu_ffi.a"
test -s "$archive"
cp "$archive" "$frameworks/libvieneu_ffi.a"
if [[ "${VIE_IOS_SMOKE:-0}" == 1 ]]; then
  CARGO_PROFILE_RELEASE_LTO=false cargo build --locked --release --target "$target" \
    -p vieneu-ffi --example engine_smoke
fi
