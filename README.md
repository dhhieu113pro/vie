<p align="center">
  <img src="docs/assets/vie-logo.png" width="112" height="112" alt="Vie logo">
</p>

# Vie

Vie is the Rust speech synthesis runtime used by the Vie reader, its Dart
bindings, and the HTTP service in vie app.
It runs VieNeu Turbo and Nano for Vietnamese, Kokoro for English, and
Supertonic 3 for multilingual speech. Rust imports use the Cargo package name with underscores. The reader
C ABI exports `vieneu_reader_*` functions.

- `vie-vieneu-turbo` implements VieNeu inference, model loading, streaming and audio.
- `vie-kokoro` and `vie-supertonic` implement their respective engines.
- `vieffi` exposes the shared reader ABI. `vieneu-cli` retains the original
  Turbo CLI and reference tests.
- [`vie-core::replay`](docs/replay-identity.md) provides stable document replay
  keys without loading an engine. The reader C ABI exposes the same v1 key.
- `vieneu-g2p` and `vieneu-platform` provide phonemization and platform support.

Use a single engine package with `cargo build -p vie-vieneu-turbo`,
`cargo build -p vie-kokoro`, or `cargo build -p vie-supertonic`. The packages
share ONNX Runtime initialization via `vie-runtime`. Each engine package
can be used without pulling in the other engines.

## Integration examples

Add [`vie-core` from crates.io](https://crates.io/crates/vie-core/0.2.0) in
your Rust project. Enable `vieneu`, `kokoro`, or `supertonic` for the engines
you use.

```sh
cargo add vie-core@0.2.0 --features kokoro
```

The [integration guide](docs/integrating.md) covers engine selection, model
setup, Rust dependencies, and the reader ABI. Try the
[Rust Kokoro CLI](examples/rust-kokoro) or the
[Rust reader CLI](crates/vieffi/examples/reader_cli.rs) to generate a WAV.
The [Flutter example](examples/flutter-reader) runs on Android and iOS.
The [WebAssembly example](examples/web-kokoro) runs Kokoro in a browser.

## Build and verify

Build the Rust workspace with `cargo build --locked --workspace`. Desktop
builds need a C/C++ compiler, CMake, libclang and libsoxr development files.
On Debian or Ubuntu use `libclang-dev` and `libsoxr-dev`. On macOS use
`brew install libsoxr` and Xcode. On Windows use the MSVC toolchain and the
libsoxr install produced by `vie-assets prepare-desktop` (set `GITHUB_ENV`
to an output file and load its runtime paths in your shell).

For desktop and Android, set `ORT_DYLIB_PATH` to ONNX Runtime 1.31.1
(1.23.2 on Intel macOS) and `SEA_G2P_LIB` to the sea-g2p C library. The CI scripts pin both versions.
The iOS build uses the 1.24.3 framework and static sea-g2p. Models may be
staged separately from the code. To synthesize one sentence with each engine:

```sh
cargo run --locked --manifest-path tools/vie-assets/Cargo.toml -- fetch-smoke-models models
cargo run --locked --release -p vieffi --example engine_smoke -- models target/smoke
```

GitHub Actions builds and synthesizes speech on Windows x64, Windows ARM64,
Linux x86-64, Linux ARM64, macOS Apple Silicon, macOS Intel, and the
ARM64 iOS Simulator.
Android x86-64 runs synthesis in the Android 15 emulator. The hosted ARM64
test runs the Android executable on an ARM64 runner with Android's Bionic
runtime and publishes the resulting WAVs.
For physical-device coverage, dispatch the workflow with `termux_device` on
a Linux self-hosted runner labeled `vie-android` with `adb`, one authorized
ARM64 device, Rust/Cargo and curl.

For local Termux builds, install Rust, clang, cmake, pkg-config and libsoxr,
or point `PKG_CONFIG_PATH` at your existing static libsoxr prefix and set
`PKG_CONFIG_ALL_STATIC=1`. Preserve `LD_LIBRARY_PATH` if your C++ runtime
is outside the standard Termux library directory. Reference parity tests may
require the WAV/array fixtures described in [INVENTORY.md](INVENTORY.md).

The repository tools build and run with Cargo. GitHub Actions checks the
[LiveReader benchmark](docs/live-reader-bench.md) and asset tooling on Linux.
The Colab notebook remains an independent reference for regenerating golden
fixtures; it uses the upstream Python SDK in Colab, outside the Rust build
and CI. See [the fixture inventory](INVENTORY.md) for its Cargo exporter.

Model weights and voices retain their upstream licenses. The smoke workflow
downloads the models from their pinned upstream revisions at run time.

## License and credits

Vie-authored code uses [Apache-2.0](LICENSE). The [third-party credits](NOTICE.md)
thank the upstream teams and record model sources and library terms.
