#!/usr/bin/env bash
set -euo pipefail

native=$(realpath "${1:?native artifact directory}")
models=$(realpath "${2:?models directory}")
out=$(realpath -m "${3:?output directory}")
test "$(uname -m)" = aarch64
mkdir -p "$out"

staging=$(mktemp -d)
trap 'rm -rf -- "$staging"' EXIT
root="$staging/root"
mkdir -p "$root"/{system/bin,proc,dev,native,models,wav}
touch "$root"/dev/{null,random,urandom}

# Use the Android 7 system libraries for the NDK build's minimum API level.
image=arm64-v8a-24_r07.zip
curl -fsSL --retry 4 "https://dl.google.com/android/repository/sys-img/android/$image" -o "$staging/$image"
printf '%s  %s\n' e8ab2e49e4efe4b064232b33b5eeaded61437d7f "$staging/$image" | sha1sum -c -
unzip -p "$staging/$image" arm64-v8a/system.img > "$staging/system.img"
debugfs -R "dump /bin/linker64 $root/system/bin/linker64" "$staging/system.img"
debugfs -R "rdump /lib64 $root/system" "$staging/system.img"
chmod +x "$root/system/bin/linker64"
test -s "$root/system/lib64/libc.so"

# Run Android's ELF interpreter and Bionic on the runner's ARM64 CPU.
sudo unshare --mount --propagation private bash -euc '
  root=$1
  mount -t proc -o ro,nosuid,nodev,noexec proc "$root/proc"
  for device in null random urandom; do
    mount --bind "/dev/$device" "$root/dev/$device"
  done
  mount --bind "$2" "$root/native"
  mount --bind "$3" "$root/models"
  mount --bind "$4" "$root/wav"
  exec env ANDROID_ROOT=/system TMPDIR=/wav LD_LIBRARY_PATH=/native:/system/lib64 \
    ORT_DYLIB_PATH=/native/libonnxruntime.so SEA_G2P_LIB=/native/libsea_g2p_rs.so \
    chroot --userspec="$5:$6" "$root" /native/examples/engine_smoke /models /wav
' _ "$root" "$native" "$models" "$out" "$(id -u)" "$(id -g)"
