# Vie runtime extraction

Vie owns inference, phonemization, the existing Rust CLI and the native
reader ABI. The Flutter and web UIs, HTTP application, and tooling remain in
vieneu-rs. Its consumers build against a pinned checkout of the private core.
Keep Turbo, Nano, Kokoro and Supertonic selectable through the same ABI.

Desktop runners execute one utterance per variant with real model files.
Build Android ARM64 with the NDK and run the smoke executable on a connected
Android device. Link the iOS simulator against the same framework as the app.
