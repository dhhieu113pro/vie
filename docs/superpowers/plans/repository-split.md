# Vie runtime extraction

1. Extract the inference workspace, preserve Rust library names and keep assets
   outside Git. Fix the native library names for desktop platforms.
2. Build the reader ABI independently. Run a real synthesis smoke test
   that validates PCM WAV output for each engine and variant on the hosted
   desktop, Android and iOS simulator jobs.
3. Pin the core commit in vieneu-rs and redirect build scripts and dependent
   Rust crates. Verify the Flutter Android APK with the rebuilt native library.
