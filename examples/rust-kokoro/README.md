# Rust Kokoro CLI

This example uses the crates.io release of `vie-core` with only Kokoro enabled. Follow the
[clean-checkout quickstart](../../docs/integrating.md#quickstart-from-a-clean-checkout)
for the full model download, runtime setup, and WAV check.
Run this command from the Vie repo root.

```sh
cargo run --locked --release --manifest-path examples/rust-kokoro/Cargo.toml -- \
  models kokoro.wav "Hello from Vie."
```

The program writes a mono 24 kHz PCM16 WAV. Copy this directory to run the
example as a standalone Cargo project.
