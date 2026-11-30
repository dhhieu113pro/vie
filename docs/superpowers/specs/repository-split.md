# Vie runtime extraction

Vie owns inference, phonemization, the existing Rust CLI and the native
reader ABI. The Flutter and web UIs, HTTP application, and tooling remain in
vieneu-rs. Its consumers build against a pinned checkout of the public core.
Keep Turbo, Nano, Kokoro and Supertonic selectable through the same ABI.

Desktop runners execute one utterance per variant with real model files.
Build both Android ABIs with the NDK. Run the x86-64 smoke executable in
the Android 15 emulator and the ARM64 executable with Bionic on a native ARM64
runner. Run the ARM64 executable on a connected phone for device verification.
Link the iOS simulator against the same framework as the app.
