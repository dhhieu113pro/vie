# vie-shared

Platform-neutral Rust application logic for [Vie mobile](https://github.com/dhhieu113pro/vie-app)
and [Vie Voices desktop](https://github.com/dhhieu113pro/vie-desktop).
This crate does not load models, open files or sockets, or depend on Flutter,
GPUI, ONNX Runtime, or the speech engines. It is an internal workspace crate,
not a published package. Neither client consumes it yet.

## First slice: document replay identity

`replay_key` makes a stable, versioned key from the **effective** synthesis
text, canonical engine and voice IDs, the verified model and voice revisions,
the synthesis recipe revision, resolved language, and exact synthesis speed.
It uses SHA-256, length-prefixed UTF-8, an explicit optional-language marker,
and little-endian float encoding. Treat the returned string as opaque and
local, not anonymous data or a History ID. Do not use engine labels, filenames,
or installed-path equality as evidence of content revision. Skip persistent
lookup when the adapter cannot establish the actual asset or recipe identity.

This is not a cache store. The adapters own the audio and its lifetime. On
desktop, a hit should reuse a readable take without creating another History
entry; a removed or corrupt take is a miss. Explicit Generate still produces
a new take. Keep the raw script distinct from the text passed to synthesis,
so a replay hit cannot change which text the user sees or restores.

## What to maintain once

The speech engines and underlying Turbo enrollment algorithm already live in
Vie. Keep inference in the existing engine crates; do not move it here.

| Area | One shared owner | Client-specific boundary |
| --- | --- | --- |
| Speech, streaming PCM, Turbo enrollment | Existing engine crates; prefer shared runtime validation and selectors where both callers agree | Desktop calls Rust; mobile uses `vieffi`. Recording, consent UI and local voice-store migrations stay in the apps. |
| Replay and regeneration | **In this crate now:** key derivation. Next: cache hit/miss and invalidation contract, shared fixture vectors | Desktop keeps History and WAVs; mobile keeps its audio cache. Adapters resolve verified assets and check file existence/decodability. |
| Documents and saved edits | Next: section IDs, revision and edit/reset rules, reusable normalization and limits; assess sharing PDF/TXT extraction separately | Mobile's saved UTF-16 ranges and desktop's per-section copies are different. Bridge with section ID + text; preserve existing stores, import formats, and file pickers. |
| Playback jobs | Next: pure transitions for section order, skip blanks, cancellation, stale results, buffer readiness and resume | Native audio player, prefetch execution, system media controls and background scheduling stay platform-specific. |
| Engine/voice catalog and language | Share stable IDs, language compatibility, voice metadata/search and generation constraints where catalog data agrees | Localized labels, portraits, platform availability and UI are client-specific. Keep independent packaging and voice-storage formats until compatibility is tested. |
| Engine install and recovery | Share manifest/schema validation, allowlists, checksums, safe archive layout and install-state rules | Keep HTTP, native background download, progress notifications and local directory ownership/removal in adapters. |
| Audio formats and exports | Share small format/header or timeline helpers only where both clients need matching output | Output destinations, share sheets and desktop FFmpeg Studio/Lecture/Dubbing features remain native or desktop-only. |
| UI, library persistence and OS integration | Share behavior contracts and acceptance fixtures, not screens or live storage | Flutter/GPUI rendering, OS permissions, local library schema, installers and store submission stay separate. |

The main reference points are mobile
[playback](https://github.com/dhhieu113pro/vie-app/blob/main/lib/services/playback.dart),
[document import](https://github.com/dhhieu113pro/vie-app/blob/main/lib/services/document_import.dart),
and [native bindings](https://github.com/dhhieu113pro/vie-app/blob/main/lib/services/native_reader.dart);
and desktop
[reader](https://github.com/dhhieu113pro/vie-desktop/blob/main/src/documents_view.rs),
[document storage](https://github.com/dhhieu113pro/vie-desktop/blob/main/src/documents.rs),
and [model setup](https://github.com/dhhieu113pro/vie-desktop/blob/main/src/models.rs).
Sharing code does not imply syncing documents, settings, or audio across devices.

## Adoption order

1. Use the key in the desktop reader worker only. Verify replay, one-section
   invalidation, model replacement, deleted audio, and cancellation without
   duplicate history. Keep Generate and existing data unchanged.
2. Add an additive, versioned `vieffi` entry point and a Flutter adapter.
   Run the same conformance vectors through Rust and FFI. Start with
   compatibility reads or a separate key namespace rather than dropping
   existing mobile audio on upgrade.
3. Move section and queue rules one at a time, keeping native players and
   storage adapters. Add accented Vietnamese, emoji, blank sections,
   interrupted playback and old-library fixtures. Then evaluate catalog and
   installer validation with pinned manifests and negative fixtures.

`cargo test --locked -p vie-shared` tests the crate without models or native
speech libraries.
