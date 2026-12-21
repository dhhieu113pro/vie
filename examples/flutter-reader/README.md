# Flutter speech example

Run Kokoro with Vie's C ABI on Android or iOS. Enter text and tap **Generate
Kokoro WAV**. The app synthesizes offline on a worker isolate and displays
the path to its mono 24 kHz PCM16 WAV.

Use Flutter 3.50.1 with the Android SDK and an API 24+ device or emulator,
or an Apple Silicon Mac with Xcode and an iOS 15+ simulator or device. Run
`flutter doctor` to check your toolchain. The commands below start at the
root of a clone of the [Vie repository](https://github.com/dhhieu113pro/vie).

## Get the model and voice

Download the hosted Kokoro engine and voices into a new directory. The
preparation script bundles the ONNX file, the `af_heart` voice, and their
notices. Allow about 350 MB for the download and additional space for the
app and the Android copy of the model.

```sh
demo="$(mktemp -d)"
cargo run --locked --manifest-path tools/vie-assets/Cargo.toml -- fetch-hosted-pack kokoro "$demo/models"
```

## Android

Connect an ARM64 Android device with USB debugging or start an x86-64
emulator. Run `flutter devices` to get its ID. Sign in to the GitHub CLI with
`gh auth login` if needed to fetch the matching native build.

```sh
# For an x86-64 emulator, use android-x64 and x86_64-linux-android.
platform=android-arm64
target=aarch64-linux-android
run="$(gh run list -R dhhieu113pro/vie --workflow core.yml --branch main --status success \
  --limit 1 --json databaseId --jq '.[0].databaseId')"
gh run download "$run" -R dhhieu113pro/vie -n "vie-$target" -D "$demo/android-native"
examples/flutter-reader/prepare.sh "$platform" "$demo/models" "$demo/android-native"
cd examples/flutter-reader
flutter pub get --enforce-lockfile
flutter run -d '<android-device-id>'
```

Tap **Generate Kokoro WAV**. In another terminal, use your device ID to
copy the file out of the debug app.

```sh
adb -s '<android-device-id>' exec-out run-as io.vn.termux.vie_demo cat cache/vie-demo.wav > android.wav
```

## iOS simulator on Apple Silicon

From the repository root, install Rust and CMake, open an iPhone simulator,
and build the matching reader archive and ONNX Runtime framework.

```sh
rustup target add aarch64-apple-ios-sim
scripts/build-ios-reader.sh aarch64-apple-ios-sim
examples/flutter-reader/prepare.sh ios-simulator "$demo/models" third_party/ios
open -a Simulator
cd examples/flutter-reader
flutter pub get --enforce-lockfile
flutter run -d '<simulator-id>'
```

Find the simulator ID with `flutter devices`. After generating speech, copy
the WAV from the simulator's data container.

```sh
container="$(xcrun simctl get_app_container '<simulator-id>' io.vn.termux.vieDemo data)"
cp "$container/tmp/vie-demo.wav" ios.wav
```

### iPhone or iPad

Use the device archive with the same model. Set your development team in the
Runner target's **Signing & Capabilities** in Xcode. Enable Developer Mode on
the device and use its ID from `flutter devices`.

```sh
rustup target add aarch64-apple-ios
scripts/build-ios-reader.sh aarch64-apple-ios
examples/flutter-reader/prepare.sh ios-device "$demo/models" third_party/ios
cd examples/flutter-reader
open ios/Runner.xcworkspace
flutter pub get --enforce-lockfile
flutter run -d '<ios-device-id>'
```

## Repeat the CI smoke test

With the example prepared, run from `examples/flutter-reader`. The smoke
flag makes the app generate audio on launch. The script installs the app
and extracts and verifies its WAV. Use an Android x86-64 emulator for the
first pair of commands or one booted Apple Silicon simulator for the second.

```sh
flutter build apk --debug --target-platform android-x64 --dart-define=VIE_SMOKE=true
./smoke.sh android android.wav

flutter build ios --simulator --debug --dart-define=VIE_SMOKE=true
./smoke.sh ios ios.wav
```

The bindings live in [lib/reader.dart](lib/reader.dart). A Rust or Flutter
app that needs to synthesize repeatedly can keep its reader handle open on
a worker and close it when the worker stops. See the
[integration guide](../../docs/integrating.md) for the other engine IDs and
Rust, Python, and C ABI examples.
