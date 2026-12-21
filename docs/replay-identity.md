# Document replay identity

Rust clients use `vie_core::replay::{replay_key, ReplayInput}`. Native clients
can call `vieneu_reader_replay_key_v1` via `vieffi`. Neither call loads a model.
The v1 key format, including its historical domain tag, is unchanged by moving
the implementation into `vie-core`. Existing audio cache entries stay valid.

Derive the key from the effective synthesis text, canonical engine and voice
IDs, verified model and voice revisions, the synthesis recipe revision,
resolved language, and exact synthesis speed. Pass `None` for automatic
language selection. Use verified content identities, not paths or labels.
Skip persistent lookup when the adapter cannot verify the asset or recipe
identity.

The key is local, opaque, and not a document ID or an anonymized identifier.
Each client still owns its audio cache, files, and playback. A missing or corrupt
file is a cache miss. This interface does not synchronize document or audio
state between apps.

```sh
cargo test --locked -p vie-core -p vieffi --lib replay
```
