# Vie runtime extraction

Vie owns inference, phonemization, the existing Rust CLI and the native
reader ABI. The Flutter and web UIs, HTTP application, and tooling remain in
vieneu-rs. Its consumers build against a pinned checkout of the public core.
Keep Turbo, Nano, Kokoro and Supertonic selectable through the same ABI.

Desktop runners execute one utterance per variant with real model files.
Build both Android ABIs with the NDK and run their smoke executables on the
Android 15 emulator. Run the ARM64 executable on a connected phone for physical
device verification. Link the iOS simulator against the same framework as the app.
