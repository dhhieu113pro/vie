# Python reader CLI

This example uses Python's standard-library `ctypes` module. The
[clean-checkout quickstart](../../docs/integrating.md#quickstart-from-a-clean-checkout)
shows how to download an engine and voices, build the library, and verify
the first WAV. The [hosted pack commands](../../docs/integrating.md#use-another-hosted-voice-pack)
show how to run Turbo and Supertonic 3 as well.

Pass `--list-voices` instead of an output path to print installed voice IDs.
Synthesis verifies the output format and non-silent PCM before reporting
success.

After staging the [pinned smoke models and runtime](../../docs/integrating.md#stage-the-runtime-and-models),
run these commands from the Vie repo root on Linux or Termux.

```sh
cargo build --locked --release -p vieffi
for engine in vieneu-turbo vieneu-nano kokoro supertonic-3; do
  python3 examples/python-reader/synthesize.py \
    target/release/libvieffi.so models "$engine" "$engine.wav"
done
```

Use `libvieffi.dylib` on macOS or `vieffi.dll` on Windows. Use
`--text` and `--voice` to override the example values.
