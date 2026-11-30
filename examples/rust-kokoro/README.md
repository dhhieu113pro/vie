# Rust Kokoro CLI

This example links only the Kokoro engine. Follow the
[clean-checkout quickstart](../../docs/integrating.md#quickstart-from-a-clean-checkout)
for the full model download, runtime setup, and WAV check.
Run this command from the Vie repo root.

```sh
cargo run --locked -p vie-example-kokoro -- models kokoro.wav "Hello from Vie."
```

The program writes a mono 24 kHz PCM16 WAV. To use the code in another
workspace, replace the local `vie-core` dependency path with the Git dependency
in the guide.
