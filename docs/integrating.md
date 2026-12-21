# Integrate Vie into a project

Use `vie-core` to select Rust engines with Cargo features. Use the reader's C ABI
if you need to switch engines at runtime or call Vie from Python, Dart, Swift,
Kotlin, or another language with native bindings.

| Engine | Cargo package | Rust import | Reader model ID | Voice in the smoke models | Rate |
| --- | --- | --- | --- | --- | --- |
| VieNeu Turbo | `vie-vieneu-turbo` | `vie_vieneu_turbo` | `vieneu-turbo` | `ngoc_huyen` | 48 kHz |
| VieNeu Nano | `vie-vieneu-turbo` | `vie_vieneu_turbo` | `vieneu-nano` | `ngoc_huyen` | 24 kHz |
| Kokoro | `vie-kokoro` | `vie_kokoro` | `kokoro` | `af_heart` | 24 kHz |
| Supertonic 3 | `vie-supertonic` | `vie_supertonic` | `supertonic-3` | `F1` | 44.1 kHz |

The Rust engines return mono `f32` PCM and the reader writes mono 16-bit PCM
WAVs. Reuse a loaded engine or reader for subsequent utterances. A reader
loads its model on first use and releases it when the engine changes.

## Quickstart from a clean checkout

This Linux x64 walkthrough uses Rust, Python 3, Git, and curl. Install the
native build dependencies first. The example installs one engine and its
voices from the [Vie hosted manifest](https://termux.io.vn/tts-engine/v1.json).

```sh
sudo apt-get update
sudo apt-get install -y build-essential cmake pkg-config libclang-dev libsoxr-dev curl git
git clone https://github.com/dhhieu113pro/vie.git
cd vie

demo="$(mktemp -d)"
models="$demo/models"
cargo run --locked --manifest-path tools/vie-assets/Cargo.toml -- fetch-hosted-pack kokoro "$models"

GITHUB_ENV="$demo/native.env" cargo run --locked --manifest-path tools/vie-assets/Cargo.toml -- prepare-desktop manylinux_2_28_x86_64
while IFS= read -r entry; do export "$entry"; done < "$demo/native.env"
cargo build --locked --release -p vieffi

reader="$PWD/target/release/libvieffi.so"
cargo run --locked --release -p vieffi --example reader_cli -- "$reader" "$models" kokoro --list-voices
cargo run --locked --release -p vieffi --example reader_cli -- "$reader" "$models" kokoro "$demo/reader.wav" \
  --voice af_heart --text "Hello from Vie."
cargo run --locked --release --manifest-path examples/rust-kokoro/Cargo.toml -- \
  "$models" "$demo/rust.wav" "Hello from Vie."
```

The list includes `af_heart`. The reader command checks for non-silent mono
PCM16 at 24 kHz and prints the file path. Run this command to check both files.

```sh
for name in reader rust; do
  cargo run --locked --release -p vieffi --example reader_cli -- \
    --verify-wav "$demo/$name.wav" 24000
done
```

### Run the Rust reader on ARM64 Termux

From the Vie checkout, install Rust and the native build prerequisites, plus `curl` and `gh` with `pkg`. Sign in
to GitHub CLI with `gh auth login` if needed so it can download Actions
artifacts. These commands use the latest successful main-branch Android
build.

```sh
demo="$(mktemp -d)"
models="$demo/models"
run="$(gh run list -R dhhieu113pro/vie --workflow core.yml --branch main --status success \
  --limit 1 --json databaseId --jq '.[0].databaseId')"
gh run download "$run" -R dhhieu113pro/vie -n vie-aarch64-linux-android -D "$demo/native"
cargo run --locked --manifest-path tools/vie-assets/Cargo.toml -- fetch-hosted-pack kokoro "$models"

export LD_LIBRARY_PATH="$demo/native:${LD_LIBRARY_PATH:-$PREFIX/lib}"
export ORT_DYLIB_PATH="$demo/native/libonnxruntime.so"
export SEA_G2P_LIB="$demo/native/libsea_g2p_rs.so"
reader="$demo/native/libvieffi.so"
cargo run --locked --release -p vieffi --example reader_cli -- "$reader" "$models" kokoro --list-voices
cargo run --locked --release -p vieffi --example reader_cli -- "$reader" "$models" kokoro "$demo/reader.wav" --voice af_heart
```

### Use another hosted voice pack

The v1 manifest provides separate engine and voice ZIPs for `kokoro`,
`vieneu-turbo`, and `supertonic-3`. The installer checks each ZIP's length
and SHA-256, retains its notices, and sets up a new model directory. A voice
ID is the first column printed by `--list-voices`.

Reuse the runtime and reader from the quickstart for Turbo or Supertonic 3.

```sh
cargo run --locked --manifest-path tools/vie-assets/Cargo.toml -- fetch-hosted-pack vieneu-turbo "$demo/turbo-models"
export SEA_G2P_BIN="$demo/turbo-models/sea_g2p.bin"
cargo run --locked --release -p vieffi --example reader_cli -- "$reader" "$demo/turbo-models" vieneu-turbo --list-voices
cargo run --locked --release -p vieffi --example reader_cli -- "$reader" "$demo/turbo-models" vieneu-turbo "$demo/turbo.wav" \
  --voice ngoc_huyen --text "Xin chào các bạn."

cargo run --locked --manifest-path tools/vie-assets/Cargo.toml -- fetch-hosted-pack supertonic-3 "$demo/supertonic-models"
cargo run --locked --release -p vieffi --example reader_cli -- "$reader" "$demo/supertonic-models" supertonic-3 --list-voices
cargo run --locked --release -p vieffi --example reader_cli -- "$reader" "$demo/supertonic-models" supertonic-3 "$demo/supertonic.wav" \
  --voice F1 --text "Hello from Vie."
```

For VieNeu Nano, stage the pinned smoke models below and use the
`vieneu-nano` model ID with `ngoc_huyen`. Point `SEA_G2P_BIN` at the
`sea_g2p.bin` in that model directory before synthesizing.

## Stage the runtime and models

From a clone of Vie, fetch the pinned smoke-test model set. It includes the
voices in the table and uses about 1.8 GB of disk space.

```sh
cargo run --locked --manifest-path tools/vie-assets/Cargo.toml -- fetch-smoke-models models
```

Keep the model layout intact. Pass the `models` directory to the VieNeu engines
and the C reader. Pass `models/kokoro` or `models/supertonic` to those Rust
engines' load methods.

On desktop and Android, set `ORT_DYLIB_PATH` to the absolute path of the
ONNX Runtime library for the target OS and architecture. Use 1.31.1,
or 1.23.2 on Intel macOS. VieNeu also
uses `SEA_G2P_LIB` and `SEA_G2P_BIN` for the sea-g2p library and its model
file. Set these before initializing Vie.

| Desktop target | Argument to `vie-assets prepare-desktop` |
| --- | --- |
| Linux x64 | `manylinux_2_28_x86_64` |
| Linux ARM64 | `manylinux_2_28_aarch64` |
| macOS Apple Silicon | `macosx_14_0_arm64` |
| macOS Intel | `macosx_13_0_x86_64` |
| Windows x64 | `win_amd64` |
| Windows ARM64 | `win_arm64` |

The desktop preparation script writes paths in GitHub Actions environment
file format. Here is a Linux x64 example. Install the [build prerequisites](../README.md#build-and-verify)
before running it. Use the table to substitute the platform argument on
other systems. On Windows, import each `NAME=value` line into the process
environment and make the adjacent runtime DLLs available to the loader.

```sh
vie_env="$(mktemp)"
GITHUB_ENV="$vie_env" cargo run --locked --manifest-path tools/vie-assets/Cargo.toml -- prepare-desktop manylinux_2_28_x86_64
while IFS= read -r entry; do export "$entry"; done < "$vie_env"
rm -- "$vie_env"
export SEA_G2P_BIN="$PWD/models/sea_g2p.bin"
```

For Android, run [the NDK build script](../scripts/build-android.sh) on Linux x64
or download the matching native artifact from [GitHub Actions](https://github.com/dhhieu113pro/vie/actions).
Bundle the shared libraries for the target ABI and stage models in a directory
your app can read. On iOS, [the iOS build script](../scripts/build-ios-reader.sh)
produces the static reader archive `libvieffi.a`. Link it with the ONNX Runtime
framework for the device or simulator.

The core workflow publishes `vie-ios-device-runtime` and
`vie-ios-simulator-runtime`. Each artifact contains a tarball with
`libvieffi.a` and `onnxruntime.xcframework` for linking from Xcode. Choose the
artifact that matches the Rust target and the Vie revision used by your app.

## Use a Rust engine directly

Install [`vie-core` from crates.io](https://crates.io/crates/vie-core/0.2.0) and select the engines you need.

```sh
cargo add vie-core@0.2.0 --features kokoro
```

Cargo adds this dependency to your project.

```toml
[dependencies]
vie-core = { version = "0.2.0", features = ["kokoro"] }
```

Enable `vieneu`, `kokoro`, or `supertonic`. The modules have the same names
as their features. You can also depend directly on the packages in the table.
Cargo turns each hyphen in a package name into an underscore in Rust imports.

For example, add Kokoro directly and import it under the same name.

```sh
cargo add vie-kokoro@0.2.0
```

```rust
use vie_kokoro::{KokoroEngine, OrtEnv};
```

For an application that enables `vieneu`, install the native build
dependencies in the README. On Windows, add the workspace's
[`libsoxr-sys` patch](../Cargo.toml) to your application's root manifest
so the binding can find the native SoXR installation.

```toml
[patch.crates-io]
libsoxr-sys = { git = "https://github.com/dhhieu113pro/vie", rev = "6285bfbf50d978261fd5d9a7c9b44243f2b3ef75" }
```

### Kokoro

```rust
use std::path::Path;
use vie_core::{kokoro::KokoroEngine, OrtEnv};

let ort = OrtEnv::from_env()?;
let mut engine = KokoroEngine::load(Path::new("models/kokoro"), &ort)?;
let pcm = engine.synthesize("Hello from Vie.", Some("af_heart"), None, 1.0)?;
let sample_rate = engine.sample_rate();
```

Run the complete [Rust Kokoro CLI](../examples/rust-kokoro) from the Vie repo.

```sh
cargo run --locked --release --manifest-path examples/rust-kokoro/Cargo.toml -- \
  models kokoro.wav "Hello from Vie."
```

### VieNeu Turbo and Nano

```rust
use std::path::Path;
use vie_core::vieneu::audio::wav_bytes;
use vie_core::vieneu::engine::{Engine, NanoEngine};

let models = Path::new("models");
let mut turbo = Engine::load(models)?;
let (pcm, _) = turbo.synthesize("Xin chào các bạn.", "ngoc_huyen", models)?;
std::fs::write("turbo.wav", wav_bytes(&pcm, 48_000))?;
drop(turbo);

let mut nano = NanoEngine::load(models)?;
let (pcm, _) = nano.synthesize("Xin chào các bạn.", "ngoc_huyen", models)?;
std::fs::write("nano.wav", wav_bytes(&pcm, nano.sample_rate()))?;
```

### Supertonic

```rust
use std::path::Path;
use vie_core::{supertonic::SupertonicEngine, OrtEnv};

let ort = OrtEnv::from_env()?;
let mut engine = SupertonicEngine::load(Path::new("models/supertonic"), &ort)?;
let pcm = engine.synthesize("Hello from Vie.", Some("F1"), Some("en"), 1.0, 42)?;
let sample_rate = engine.sample_rate();
```

Supertonic accepts speed multipliers from 0.7 through 2.0. The final argument
is the noise seed. Stage all ten Supertonic voice style files even when you
only use one voice.

## Use the reader ABI from another language

Build the reader with `cargo build --locked --release -p vieffi`. The
dynamic library is `libvieffi.so` on Linux and Android,
`libvieffi.dylib` on macOS, or `vieffi.dll` on Windows. On Termux,
the ABI can load the Android libraries with the same environment variables.
If the Android build supplies `libc++_shared.so`, add its directory to
`LD_LIBRARY_PATH` before running a Termux program that loads the reader.

1. Call `vieneu_reader_open(models_root, &error)` and keep its opaque handle.
2. Call `vieneu_reader_synthesize` with a model ID, text, voice, language, speed,
   output WAV path, and optional duration pointer. Use a null pointer for the
   default voice or inferred language. The function returns zero on success.
3. Pass an initialized error pointer by reference. On failure, read the UTF-8
   message and release it with `vieneu_free`. Close the reader with
   `vieneu_reader_close` after all calls and callbacks have completed.

See [the exported signatures](../crates/vieffi/src/reader.rs) for exact
types and for Turbo streaming, cancellation, voice listing, and enrollment.
Synthesis is synchronous, so call it from a worker when integrating with a UI.

The [Rust reader CLI](../crates/vieffi/examples/reader_cli.rs) is a runnable example with
dynamic library loading and explicit reader ownership.

```sh
cargo run --locked --release -p vieffi --example reader_cli -- \
  target/release/libvieffi.so models supertonic-3 supertonic.wav
```

Replace `supertonic-3` with any model ID in the table. Use the native library
filename for your platform. To verify an integration, generate a WAV with
each engine you use and check the sample rate against the table. The
[Actions workflow](../.github/workflows/core.yml) runs that check and uploads
the files as `speech-*` artifacts.

## Run the Flutter example

The [Flutter reader project](../examples/flutter-reader) generates a Kokoro
WAV on Android and iOS. Its guide covers downloading the model and voice,
staging the native runtime, running the app, and extracting the WAV. The
Android and iOS simulator jobs launch the app and upload the WAVs it produces.

## Run Kokoro in the browser

The [WebAssembly example](../examples/web-kokoro) uses Vie's Rust text and voice
preprocessing with ONNX Runtime Web for inference. Follow the guide to stage the
Kokoro model, generate a WAV, and check the result in Chromium.
