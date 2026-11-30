# Python reader CLI

This example uses Python's standard-library `ctypes` module. Prepare the
native libraries and model files using the [integration guide](../../docs/integrating.md).

From the Vie repo root on Linux or Termux, build the shared library and
generate four WAVs.

```sh
cargo build --locked --release -p vieneu-ffi
for engine in vieneu-turbo vieneu-nano kokoro supertonic-3; do
  python3 examples/python-reader/synthesize.py \
    target/release/libvieneu_ffi.so models "$engine" "$engine.wav"
done
```

Use `libvieneu_ffi.dylib` on macOS or `vieneu_ffi.dll` on Windows. Use
`--text` and `--voice` to override the example values.
