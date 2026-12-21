# Vie LiveReader: headless baseline (LR-01)

This tool calls the existing release-build VieNeu Turbo reader ABI. It does not
enable LiveReader in the app or require a new ABI.

## Run

Build `vieffi` at the app's pinned core revision. Check the pin with
`bash scripts/prepare-vie.sh --revision` in the app checkout. Follow this repo's
desktop build instructions for the native runtime libraries and install the Turbo
model pack and selected voice. Use the appropriate `libvieffi.so`,
`libvieffi.dylib` or `vieffi.dll` path from your build.

```sh
cargo build --locked --release -p vieffi
cargo test --locked -p vieffi --example live_reader_bench
cargo run --locked --release -p vieffi --example live_reader_bench -- \
  target/release/libvieffi.so \
  /path/to/installed/models \
  --voice minh_quan_pro \
  --core-revision "$(git rev-parse HEAD)" \
  --model-revision '<model pack revision or manifest hash>' \
  --ort-version '<runtime version used>' \
  --repeat 5 > live-reader-baseline.jsonl
```

Set the native runtime paths before running (`ORT_DYLIB_PATH` and
`SEA_G2P_LIB` on desktop; see README). Record CPU, affinity, runtime,
asset revision/hash, and background load separately when comparing machines.
For a release gate, use at least 30 warm repeats, vary the mode order between
processes, and make separate fresh-process runs. The first run on each handle
here is **not** a fresh process restart. Use the CLI's repeatable `--mode` to isolate one
mode. Only use model packs you already have permission to use.

## Interpret the JSONL

- `full-wav`: hold all text until EOF and call the existing WAV export. Report
  the completed WAV's availability; this is not the mobile app's section player.
- `full-pcm`: hold all text until EOF and stream native PCM for the whole turn.
- `sentence-pcm`: release complete sentences on an explicit synthetic arrival
  schedule and consume the native callback. It uses the identical final text.
- `first_non_silent_available_ms` measures buffer availability at a fixed
  amplitude threshold. It is **not** device output, proof of speech onset, or
  time-to-first-word at the speaker. EOF is on the fixture clock. A backend can
  finish after EOF; no real upstream request is made.
- In PCM modes, `first_job_complete_ms` is when the first native call returns.
  The gap from first non-silent PCM to this event approximates how much
  synthesis the current file-based route still waits for, before app overhead.
- `active_rtf` excludes fixture input waits and excludes playback and device
  scheduling. It includes FFI call and callback overhead. No p95 is reported
  for fewer than 20 warm trials.

The app's current Turbo document path streams PCM from the native reader into
a temporary WAV, awaits that WAV, then adds the section to a playlist. That
means the core callback can be early even when the app still waits. In the
next slice, instrument the app route separately (first received PCM, WAV ready,
and first presentation or a labeled device proxy). Route the same PCM into one
continuous player for the live path, gated behind an opt-in flag. Leave document
replay/export intact until the new route is tested on a physical device.
