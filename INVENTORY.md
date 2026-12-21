# Vieneu-rs inventory — single source of truth for engine ground truth later tasks quote.

## Pinning

- ONNX Runtime version `V` = **1.31.1**
  - Source (latest release on Maven at fetch time, 2026-10-30): `onnxruntime-android` maven-metadata
    `https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/maven-metadata.xml`
  - AAR: `third_party/onnxruntime-android/` (git-ignored), dylib at `third_party/onnxruntime-android/jni/arm64-v8a/libonnxruntime.so`, verified `ELF64 / AArch64` (bionic-compatible).
  - Fetch tool: `tools/get_ort.sh` (curl `--retry 8 --retry-delay 3`; unzip in place).
- `ort` crate: **`ort = { version = "=2.0.0-rc.15", features = ["load-dynamic", "api-31"] }`** in `crates/vie-vieneu-turbo/Cargo.toml`. Its release notes bind ORT **1.31.0** (same minor as `V` = 1.31.1); API level pinned to 31.
- `ORT_DYLIB_PATH` env var: every process points it at the `libonnxruntime.so` path above. `vie_vieneu_turbo::OrtEnv::from_env()` reads it, loads dylib, inits the environment, and caches per process (ORT allows exactly one `Environment` per process; repeat calls clone the cached one).

## Perf

- `graph_load_mem_available_fit` in `crates/vie-vieneu-turbo/tests/ort_smoke.rs` runs when `VIENEU_PREFILL_ONNX` is set and prints MemAvailable before/after committing `vieneu_prefill.onnx` from `/proc/meminfo`. Phase-0 fit check: run with the graph on-device, record the delta here.

  - 2026-10-30 fit check (`VIENEU_PREFILL_ONNX=$HOME/VieNeu-rs/models/vieneu_turbo/vieneu_prefill.onnx`): MemAvailable before **2 066 792 KiB**, after **1 654 484 KiB**, delta **−412 308 KiB** (~402 MiB: prefill + decode_step + acoustic → the test session builds all three under `models/vieneu_turbo/`). Fits the ≤ ~1.5 GB session budget against ≥ ~1 GB free floor.

## Colab

- Canonical notebook: `tools/fixtures_colab.ipynb`. Run `cargo run --locked -p vie-fixture-oracle -- check` to check its structure and version pins. To export an uploadable copy without Python, run `cargo run --locked -p vie-fixture-oracle -- export /path/to/fixtures_colab.ipynb`. The export refuses to replace an existing file.
- Cell order: pinned header → install ORT and SDK → fixture battery → SHA-256 manifest and fixture archive. Only Colab fixture regeneration runs Python: the expected outputs must come from the independent upstream `vieneu==3.7.1` SDK, not the Rust runtime under test. The Rust command validates and exports the notebook without running it.
- ORT and SDK are pinned. Existing upstream download and NumPy behavior is unchanged; these two version pins alone do not make remote assets immutable.
- User flow: open <https://colab.research.google.com/> — File ▸ Upload notebook ▸ `tools/fixtures_colab.ipynb`; Runtime ▸ Run all; download `fixtures.zip` to the phone's Downloads.
- Import: `tools/import_fixtures.sh [zip]` (default `~/storage/downloads/fixtures.zip`) — checks `fixtures.sha256` inside the archive before unpacking anything into `crates/vie-vieneu-turbo/tests/`, refuses a missing `fixtures.sha256`, a sha mismatch, missing battery dirs/artifacts, or a missing `battery-01.wav`.

## Sea-g2p

- Repo cloned at `third_party/sea-g2p/` (git-ignored); rev recorded in `third_party/sea-g2p/.git-rev`.
- Library built with `cargo build --release --no-default-features --features capi` → `target/release/libsea_g2p_rs.so` (aarch64).
- `SEA_G2P_LIB` env var points `vieneu-g2p`'s libloading wrapper at that path.

## Python engine ground truth

Source of truth: `third_party/vieneu-sdk-src/vieneu-3.7.1-src/` (vieneu PyPI sdist 3.7.1). All paths below are relative to `src/`. §Graphs I/O was verified on-device by loading each graph natively with ORT `V` (throwaway Rust inspector, no Python).

### §Graphs

All fp32, CPU EP (`onnx_runtime_lite.py:141-163` — one `SessionOptions`, `ORT_ENABLE_ALL`, `inter_op=1`, `intra_op = clamp(cores//2,1,8)`, `session.intra_op.allow_spinning=0`).

- `vieneu_prefill.onnx` (`models/vieneu_turbo/`, external weights `vieneu_backbone_shared.data`)
  - in: `inputs_embeds` float32 `[1, T, 768]`
  - out: `hidden` float32 `[1, T, 768]`, then `present_k_0..11` float32 `[1,4,T+0..,64]`, then `present_v_0..11` float32 `[1,4,T+0..,64]` — output order is exactly hidden, 12×k, 12×v (`onnx_runtime_lite.py:407-409` relies on it).
  - 12 layers (`config.json: num_hidden_layers`), 12 Q-heads / 4 KV-heads (`num_attention_heads`/`num_key_value_heads`), head_dim 64.
- `vieneu_decode_step.onnx`
  - in: `inputs_embeds` float32 `[1,1,768]`, `position_ids` int64 `[1,1]`, `past_k_0..11` float32 `[1,4,P,64]`, `past_v_0..11` f32 `[1,4,P,64]`
  - out: `hidden` float32 `[1,1,768]`, `present_k_0..11`, `present_v_0..11` f32 `[1,4,P+1,64]`
- `vieneu_acoustic_cached.onnx` (the per-frame local decoder, 1 layer, 8 heads, hd 96)
  - in: `token_emb` float32 `[1,S,768]` (S=2 first call, 1 after), `position_ids` int64 `[1,S]`, `past_k_0`/`past_v_0` float32 `[1,8,P,96]`
  - out: `hidden` f32 `[1,S,768]`, `present_k_0`/`present_v_0` f32 `[1,8,P+1,96]`
- `vieneu_v3_heads.npz` — numpy, loaded once into memory (`onnx_runtime_lite.py:124-133`); verified by native npy-header parse:
  - `text_emb` f32 `[419,768]` (tied text embedding + text LM head), `audio_emb` f32 `[16,1024,768]` (per-codebook code embeddings), `xvec_w` f32 `[768,192]`, `xvec_b` f32 `[768]`, `xvec_ln_w` f32 `[768]`, `xvec_ln_b` f32 `[768]`, `xvec_ln_eps` f32 scalar.
- MOSS codec (`models/moss_onnx/`, `onnx_runtime_lite.py:47-51`):
  - `moss_audio_tokenizer_decode_full.onnx`: in `audio_codes` int32 `[B,T,16]`, `audio_code_lengths` int32 `[B]`; out `audio` f32 `[B,C,N]`, `audio_lengths` i32 `[B]`. The engine feeds `(1,T,16)` int32 and averages channel → mono (`onnx_runtime_lite.py:588-592`).
  - `moss_audio_tokenizer_encode.onnx`: in `waveform` f32 `[B,2,N]`, `input_lengths` i32 `[B]`; out `audio_codes` i32 `[B,T,16]`, `audio_code_lengths` i32 `[B]` (`onnx_runtime_lite.py:594-607`; stereo = mono duplicated).
  - `moss_audio_tokenizer_decode_step.onnx` (streaming; cached sizes 500/500/800/800/1200/1200/1600/1600 in/out slots, positions init = -1, `onnx_runtime_lite.py:457-485`) — out of Phase 0+1 scope.
- Codec rate: 12.5 frames/s ("Codec chạy 12.5 frame/giây", `vieneu_utils/core_utils.py:98`); rep window comment says 25 frame/s for the window rationale (`rep_history.py:17`) — the normative figure is the 12.5 in core_utils; frame cap math never converts to seconds on this path.

### §Prompt

Assembly (`prompt_v3_turbo.py:5-27` torch mirror; normative numpy version `onnx_runtime_lite.py:290-302 _build_rows`):

1. `phone_ids = tokenizer.encode(phonemes, add_special_tokens=False).ids` (`onnx_runtime_lite.py:291`; tokenizer = `models/vieneu_turbo/tokenizer.json` via the `tokenizers` lib, `onnx_runtime_lite.py:138-139`). Emotion cues `[cười]` → `<|emotion_1|>` markup must ALREADY be inside the phoneme string (`phonemize_text.py:31-54,122-153`); the tokenizer has `<|emotion_0..7|>`, `<|TEXT_PROMPT_START|>`, `<|TEXT_PROMPT_END|>`, `<|audio_ref_slot|>`, `<|SPEECH_GENERATION_*|>` as added special tokens.
2. `text_ids = [style_id, tps] + phone_ids + [tpe]` (`onnx_runtime_lite.py:292`).
3. rows `(T_text, n_vq+1=17)` int64, all channels init `audio_pad=1024`, channel 0 = `text_ids` (`onnx_runtime_lite.py:294-295`).
4. ref rows `(T_ref, 17)`: channel 0 = `audio_ref_slot=7`, channels 1..16 = ref codes frame i (`onnx_runtime_lite.py:298-302`; torch mirror `prompt_v3_turbo.py:23-27`). Empty ref (no use_ref_codes) → no ref rows.
5. Embed the rows (`_embed_rows`, `onnx_runtime_lite.py:240-250`): `emb = text_emb[rows[:,0]]` then add `audio_emb[ch][id]` for each channel ch∈0..15 where `id != audio_pad`; then add the speaker anchor to EVERY row.
6. Anchor (`_speaker_anchor`, `onnx_runtime_lite.py:225-238`): `v = speaker_emb @ xvec_w.T + xvec_b` → LayerNorm (mean/var over all 768, eps `xvec_ln_eps`) → `v * xvec_ln_w + xvec_ln_b`. Runs on prompt rows + each generated slot row; never on the acoustic local decoder (its `h` is post-embedding).
7. Token ids from `config.json` (`models/vieneu_turbo/config.json`): `text_prompt_start=3`, `text_prompt_end=4`, `audio_ref_slot=7`, `emotion_1=9`, `speech_generation_start=5`, `speech_generation_end(eos)=6`, `audio_pad=1024`, `default_style_token_id=16` ("tu_nhien"; style deprecated/ignored, `onnx_runtime_lite.py:282-288`), `n_vq=16`, `audio_vocab_size=1024`, `text_vocab_size=419`, `hidden=768`, `num_hidden_layers=12`, `local_num_hidden_layers=1`, `local_num_attention_heads=8`, `speaker_embedding_dim=192`, `use_speaker_embedding=true`. Reserved ids 13..42 (config `_reserved_tokens_note`); unk=43.

### §Loop

Normative: `OnnxV3LiteEngine.infer._gen_once` (`onnx_runtime_lite.py:405-431`). Defaults from `inference_v3_turbo.py:160` + spec §defaults: temp 0.8, top_k 25, top_p 0.95, rep 1.2, window 64 (`rep_history.py:19 DEFAULT_REP_WINDOW`), `max_new_frames=300`, frame_cap on.

State between steps:
- prefill: `out = sess_pre.run(None, {"inputs_embeds": prompt_embeds})`; `past_k[i] = out[1+i]`, `past_v[i] = out[1+12+i]` for i∈0..11, `h = out[0][:, -1]` (last row), `Tprompt = prompt_embeds.shape[1]` (`onnx_runtime_lite.py:406-411`).
- per frame (t from 0): `_acoustic_frame(h, ...)` (`onnx_runtime_lite.py:327-359`):
  1. `token_emb = stack([h, text_emb[sgs=5]])` shape (1,2,768), `position_ids=[[0,1]]`, empty past `(1,8,0,96)` → `sess_ac`; `codes[0] = sample(logits = hidden[0,1] @ audio_emb[0].T, hist[0])`.
  2. channels 1..15: `token_emb = audio_emb[ch-1][codes[ch-1]]` (1,1,768), `position_ids=[[ch+1]]`, past from previous acoustic call → `sess_ac`; `codes[ch] = sample(logits = hidden[0,0] @ audio_emb[ch].T, hist[ch])`.
  3. EOS: `slot0 = hidden[0,0]` of the FIRST acoustic call stacked row (the (1,2) call) → `text_logits = slot0 @ text_emb.T`; argmax == 6 → stop, frame still appended (`onnx_runtime_lite.py:346,357-358`).
- after the frame (not at EOS): slot row (1,1,17): ch0 = `sgs=5`, ch1..16 = the frame's 16 codes, rest `audio_pad`; embed via `_embed_rows(slot[0], anchor)` → (1,1,768); `feed = {"inputs_embeds": se, "position_ids": [[Tprompt + t]]}` + the 12+12 `past_k_i`/`past_v_i`; `sess_dec.run`; `h = out[0][:, 0]`; `past = out[1..13]/out[13..25]` (`onnx_runtime_lite.py:419-430`).
- Output collect: `frames.append(codes)` BEFORE the EOS break (`onnx_runtime_lite.py:414-418`) — the final frame's 16 codes belong to the sequence even though generation stops.

Sampler `_sample` (`onnx_runtime_lite.py:252-279`), applied per channel on logits (Va=1024):
1. repetition penalty first: for codes in the sliding window `hist[ch]` (`_ChannelWindow`, `rep_history.py:22-51`, FIFO over exactly 64 frames; Counter of codes) — `logits[idx] = where(sel < 0, sel * pen, sel / pen)` (positive divided, negative multiplied, `onnx_runtime_lite.py:254-258`).
2. greedy (`temperature` falsy or ≤ 0): plain `int(logits.argmax())` — NO top-k/top-p, no tie-break beyond argmax order (`onnx_runtime_lite.py:259-260`). The parity gate calls `infer(..., temperature=0.0)`.
3. sampled path (out of gate): divide by temp → `np.argpartition(logits, -k)[-k:]` (top-k FIRST, `:263-271`) → `np.argsort(cs)[::-1]` on the k candidates → softmax → nucleus `(cumsum(p) - p) < top_p`, renormalize → `np.random.choice`.
- tie-breaks: `argpartition+argsort` only reachable when temperature > 0, so greedy parity needs NO port of them (`Ruling: greedy argmax (step 2) is the whole gate-reachable path; the partition/sort exists only in the sampled branch`).

Determinism for fixtures: greedy disables the only `np.random.choice` touchpoint, but the engine's babble guard re-runs `_gen_once` up to `babble_retries` (`BABBLE_MAX_RETRIES = 2`, `vieneu_utils/core_utils.py:741`; hook `onnx_runtime_lite.py:437-453`). The battery must clear it (`engine.babble_retries = 0`) so one generation == one fixture.

Frame cap: `max_new_frames = min(300, max_expected_frames(phonemes))` (`onnx_runtime_lite.py:393-397`; `core_utils.py:118-134`): strip `<|emotion_k|>` and `</?en>` markup (`:96`), `cap = 24 + ceil(2.0 * len)`; cue-only chunks (`is_cue_only`, `:112-115`) → `min(cap, 13)`; no-emotion chunks with ≤ 4 syllables (`syllable_count`, `:752-788`) and `len <= 24*syl` → `min(cap, 13 + 5*(syl-1))`.

### §Heads

`vieneu_v3_heads.npz` (verified shapes above):
- `text_emb [419,768]` — text channel-0 embedding AND text LM head (used for EOS logits, `onnx_runtime_lite.py:357`).
- `audio_emb [16,1024,768]` — codebook ch embeddings and acoustic logits matmul (`:347-356`).
- `xvec_w/b/ln_w/ln_b + xvec_ln_eps` — the 192→768 `xvec_proj` (Linear+LayerNorm) compressed out of `vieneu_decode_step.onnx` (§Pinning: heads.npz carries `xvec_proj`). Pure numpy; no ONNX graph involved (`onnx_runtime_lite.py:225-238`).

### §Fixture recipe

Notebook runs the torch-free engine (`onnx_runtime_lite.py`). Phonemization DOES run in Colab via sea-g2p Python: `vieneu_utils.phonemize_text.phonemize_text_with_emotions(text)` (`phonemize_text.py:122-153`; internally `SEAPipeline.run(text, punc_norm=True)`, `:105-113`). Exact calls per battery dir:

- (a) phonemes: `phonemize_text_with_emotions(text)` → write `phonemes.txt`. (Write `text.txt` first.)
- (b) prompt ids: with `eng = OnnxV3LiteEngine(onnx_dir=<graphs dir>, codec_dir=<moss dir>)`:
  `phone_ids = eng.tokenizer.encode(ph, add_special_tokens=False).ids`; `rows = eng._build_rows(ph, ref_codes, 16)`; `prompt_ids = rows[:,0].tolist()` — ref rows' ch0 is the constant 7 so the id array is text rows + 7s; write `prompt_ids.txt` (the fixture needs the ch0 column; channels are re-derivable from ref_codes/emb).
- (c) greedy codes: replicate `_gen_once` verbatim (quotes `onnx_runtime_lite.py:405-431`) with `temperature=0.0`, `repetition_penalty=1.2`, `repetition_window=64`, `frame_cap` formula applied to `ph` — catch `frames` per frame; `greedy_codes.txt` = `len(frames)` lines of 16 ints. Determinism guard: `eng.babble_retries = 0` before the run.
- (d) audio: `wav = eng._decode_codes(np.stack(frames)).astype(np.float32)` (48 kHz, `onnx_runtime_lite.py:588-592`) → `out.wav` (only artifact), `out.sample_rate` = 48000.
- (e) custom voice injection: `speaker_emb` = the 192 floats of the voice's `speaker.emb.txt`, `ref_codes` = the (T,16) int64 array of `ref_codes.txt`, both embedded verbatim into the battery cell from `models/voices/minh_quan_pro/` at notebook-generation time (Task 7). Passed straight to `_build_rows` / `_embed_rows` — byte-exact inputs beat re-encoding in Colab.
- `embed_rows` parity (Task 10 ruling): the machine-recorded `prefill_hidden_sha256` is an x86 artifact (OpenBLAS anchor matmul + numpy pairwise reductions + x86 MLAS kernels) — NOT reproducible on arm64; the device asserts value-level parity instead: for `battery-01`, the cell now also writes `prefill_hidden.npy` (`np.save`, `<f4` C-order) and the native test checks `max|Δ| ≤ 1e-3·scale` against it. The byte sha stays in `meta.json` as x86-side reference only.
- `meta.json`: codec graph name (`moss_audio_tokenizer_decode_full.onnx`), voice pack path + sha256 of the two txt files, prefill `hidden` checksum (fingerprint of `out[0]`), ort version (`onnxruntime.__version__` == V).

### §Voice equality

Sources compared natively (serde JSON + text parse + f64 diff): SDK presets `src/vieneu/assets/voices_v3_turbo.json` (23 named presets, `default_voice = "Minh Quân"`) vs the downloaded `models/voices/<slug>/` packs (gguf/voices/, `tools/download_assets.sh:22`).

| preset | pack | speaker_emb max|Δ| |
|---|---|---|
| Minh Quân | minh_quan_pro | 0.0 |
| Mai Anh | mai_anh | 0.0 |
| Thùy Dung | thuy_dung | 0.0 |
| Quang Sơn | quang_son | 0.0 |
| Ngọc Trân | ngoc_tran | 0.0 |
| Ngọc Huyền | ngoc_huyen | 0.0 |
| Anh Khôi | anh_khoi | 0.0 |
| Trúc Ly | truc_ly | 2.33 |
| Adam | adam_bua | 3.57 |

- `Minh Quân.speaker_emb` is byte-identical to `minh_quan_pro/speaker.emb.txt` (192 f32 round-trips). The JSON also carries `codes` (69×16) — `minh_quan_pro/ref_codes.txt` (68 frames) is exactly its first 68 frames.
- **Choice, recorded before Task 7:** the normative parity voice is `models/voices/minh_quan_pro/` as downloaded. No canonical regeneration needed: emb identical, codes a matching prefix, and it is the CLI default voice (Task 5 ruling). If `truc_ly`/`adam_bua` are ever used for parity audio in later phases, the `voices_v3_turbo.json` `speaker_emb`/`codes` are the canon and can be regenerated natively from the JSON (no torch).

### §Enrollment

Normative order — `prepare_reference` (`onnx_runtime_lite.py:366-378`, verbatim):

```python
wav, sr = self._load_mono(ref_audio, sr)                    # (n,) float32
if wav.shape[-1] > int(max_seconds * sr): wav = wav[: int(max_seconds * sr)]
if denoise and self.denoiser is not None:
    wav = self.denoiser.denoise(wav, sr); sr = 44100
speaker_emb = self._ensure_speaker_encoder().embed(wav, sr) if self.use_speaker_embedding else None
ref_codes = self._encode_ref_wav(wav, sr) if use_ref_codes else None
```

Rulings the quotes pin:
- trim = **HEAD 8 s** at the *source* rate (`wav[: int(max_seconds*sr)]`, `:369-371`, `_MAX_REF_SECONDS = 8.0` `onnx_runtime_lite.py:52`) — the phase-2 plan's Global-Constraints wording "trim to **last** 8 s" does NOT match the source; fixture notebook + engine both cut the FIRST 8 s. Recorded per the cell's citation ruling.
- speaker embed runs on the denoised 44.1 kHz wav; ref codes also encode that same denoised 44.1 kHz wav (soxr resample to 48 kHz happens inside `_encode_ref_wav`).

§Denoise constants (`onnx_denoiser.py:27-48,59,68,125-136`): N_FFT 1680, HOP 420, WAV_RATE 44100; STFT = `torch.stft(center=True)` mirror — reflect-pad `N_FFT//2` (`:38`), hann-periodic window, last STFT frame dropped; iSTFT = replicate-pad last frame (`:48`), WOLA with window² over `max(wsum, 1e-11)` (`:59`); input normalized `x/(abs_max + 1e-7)` (`:68` then `:132-133`), `npad=441` zero-pad tail (`:134`), output `o[:length] * abs_max` (`:136`).

§Fbank config (`speaker/fbank.py:6-9,15-32` + `speaker/audio_utils.py:26-79`): resample `high_quality_resample` (soxr defaults, `audio_utils.py:17-25`) to `sr=16000`; knf `FbankOptions`: frame_shift 10.0 ms, frame_length 25.0 ms, dither 0.0, `snip_edges=True`, window "povey", `remove_dc_offset=True`, `preemph_coeff=0.97`, mel `num_bins=80` (`audio_utils.py:47-57`); then mean-norm per bin `features - features.mean(axis=0, keepdims=True)` (`audio_utils.py:82`, `_SPEAKER_FBANK_MEAN_NORM=True` `fbank.py:9`). Too short → `ValueError("Audio too short for fbank (N samples @ Hz < one 25 ms frame)")` (`audio_utils.py:62-65`). Speaker encoder: graph in `"input"` f32 (1,T,80) → out (1,192); cap 30 s (`onnx_extractor.py:35,50,100-101`); `embed_fbank` (`:109`) takes a PRE-computed fbank — the fixture notebook and `SpeakerSession` both go through it.

§Codec encode (`_encode_ref_wav` `onnx_runtime_lite.py:594-610`): f32 1-D → `soxr.resample(wav, sr, 48000)` when sr ≠ 48000 → stereo = `np.stack([wav, wav])[None]` (1,2,n) → `{"waveform", "input_lengths"=[n] int32}` → out[0][0] → int64 (T,16). **Zero-pad deviation (#198)**: the plain engine call returns ONE constant artifact frame (same codes regardless of input) unless padded to whole codec frames; notebook cell + `vieneu-core/src/codec.rs:51-59` both pad with zeros to the next multiple of 3840 (48 kHz / 12.5 fps = 3840 samples/frame, `core_utils.py` frame rate) and cut the padded count. Torch sibling `_moss_codes_to_Tnq` (`inference_v3_turbo.py:321-328`): (1,T,16) → T×16 by cutting the batch/first channel member.

§Enroll cascade ruling (Phase-2 gate run, iso evidence `tests/iso_enroll.rs`, file
deleted after recording; numbers preserved here): our resample+codec-encode is byte-faithful to the fixture
when fed the fixture's own `denoised.wav` (26/26, 47/47 frames exact, all channels)
and the speaker graph reproduces the fixture emb to ~5e-5 — every stage but the
denoiser is exact. The denoiser's cross-build fp32 drift (numpy-math arm64 port vs
x86 numpy kernels; max|Δ| ≈ 1e-4 of peak, SNR 83–85 dB) is the sole divergence
generator: it flips scattered VQ centroid boundaries (~8% of code slots; ref codes
exact-frames 23/26 and 42/47) and widens the fbank→emb spread (max|Δ| 9.2e-3 /
5.0e-3, cosine 1−3.9e-6 / 1−1.7e-6). Same mechanism family as Phase-1 Task 12
(hidden-loop argmax flips at sub-noise argmax gaps) — cross-build fp32, not a port
bug. Gate per the phase-1 cascade protocol: (a) SNR ≥ 45 dB and (c) cosine ≥
1−1e-4 bind; ref-codes verdict = agreement table + ≥ 50% exact-frames garbage
guard; audible verdict = enrolled-voice synthesis + HUMAN LISTEN (Phase-1 02/03
instrument). Emb max|Δ| pinned at 1.2e-2 (first-run max + margin; the emb only
influxes through the xvec anchor, LN-scaled in `_speaker_anchor`).

§Enroll fixture recipe (`tools/fixtures_colab.ipynb`, Phase-2 block; battery = `enroll-01` ← `battery-01/out.wav`, `enroll-02` ← `battery-05/out.wav`), each artifact dumped at its own boundary:
- boundary 0: `_load_mono(clip, None)` + head-trim 8 s (quotes above) → `meta.json` records `src_sample_rate`/`src_samples`.
- boundary 1: `OnnxDenoiser(denoiser.onnx).denoise(wav, sr)` → `denoised.wav` (44100 f32).
- boundary 2: `high_quality_resample(clean, 44100, 16000)` → `extract_fbank(..., n_mels=80, dither=0.0, mean_norm=False)` → `fbank.npy`; `fbank_norm.npy` = raw minus column mean (the ONLY subtraction; dumped separately so the Rust side can pin both ends).
- boundary 3: `OnnxSpeakerEncoder.embed_fbank(fbank_norm)` → 192 floats → `speaker_emb.txt` (comma sep).
- boundary 4: codec-encode per §Codec encode + #198 pad → `ref_codes.txt` (T lines × 16 ints, same format as preset packs).
- boundary 5 (the gate): `greedy_codes_and_prompt(eng, phonemes, speaker_emb=emb, ref_codes=codes)` with battery-01 text — `synth_codes.txt` + `synth_out.wav`; proves enrollment feeding synthesis, not just each stage in isolation.

## §Rust types

Task 8 (`vieneu-core`). `Inventory` = §Prompt content a prompt builder needs: the loaded
`tokenizers::Tokenizer` (`models/vieneu_turbo/tokenizer.json`, `onnx_runtime_lite.py:138-139`)
plus iota ids read from the SAME dir's `config.json` (`Inventory::from_models_dir`):
`style_id = default_style_token_id` (16), `text_prompt_start` (3), `text_prompt_end` (4),
`audio_ref_slot` (7), `audio_pad` (1024). Task 9: `VoicePack` = `{codes: Vec<[i64; 16]>,
emb: [f32; 192], dir: PathBuf}` — `load_voice_pack(dir)` parses `ref_codes.txt`
(one frame per line, 16 integers; errors name `path: line N`) and `speaker.emb.txt`
(one line, 192 comma floats), rejecting malformed files without panic.
Task 8/10: `Prompt = {ids, rows, spk_emb}` (`build_prompt(phonemes, voice, inv)`) —
`rows` is the full (T,17) int64 grid `_build_rows` produces (ch1..16 carry the ref
codes; Task 10's prefill embeds them), `spk_emb` the voice's 192-d anchor input.
Task 10: `BackboneSession::from_env(inv, ort)` loads `vieneu_v3_heads.npz` (npz/npy
f32 reader; text_emb/audio_emb/xvec_*) + prefill/decode_step sessions, refusing under
1 GiB available (`MemInfo` trait; `/proc/meminfo` MemAvailable KiB, fail-closed).
`prefill(prompt)` → `LoopState {tp, hidden [T,768], past_k/v [12]·[1,4,T,64] flattened,
anchor 768}`: anchor = Linear+LayerNorm port of `_speaker_anchor`, rows embedded
per `_embed_rows` (audio_emb[ch][id] for valid ids, mask-skip at audio_pad, anchor last).
Task 11: `decode_greedy(session, state, inv, max_frames)` (§Loop greedy path):
per frame `_acoustic_frame` — 8 cached acoustic pass (1 stacked `[h, text_emb[sgs]]`
row then one row per channel, positions [0,1] / [ch+1], L_loc past [1,8,P,96]) —
with `sample_greedy` = rep-penalty (window 64 FIFO, `sel<0 ? sel*pen : sel/pen`)
+ first-max-index argmax over the 1024 audio logits (`vec @ audio_emb[ch].T`);
EOS = argmax(slot0 @ text_emb.T) == speech_generation_end(6); frames append
BEFORE the EOS break; ceiling `FRAME_CEILING=300` — `max_frames` capped at it.

- `vieneu_g2p::phonemize(text, dict, punc_norm)` now exposes the C ABI's trailing
  `int punc_norm` flag: the Vieneu chain always passes `true` (Python
  `SEAPipeline.run(..., punc_norm=True)`), except the emotion fragments which pass
  `false` (`phonemize_text.py:143`).
- `vie_vieneu_turbo::tokenize::phonemize_with_emotions(text, dict)` ports
  `phonemize_text.py:122-153` verbatim: `_EMOTION_SPLIT_RE` walk (bracketed tag OR
  `<|emotion_\d+|>` capture), odd parts mapped by `_emotion_tag_token` (keys at :31-35),
  attaching punctuation set :38-40, chunk-final `punc_norm()` :153.
- `vie_vieneu_turbo::tokenize::build_prompt(phonemes, voice, inv)` = §Prompt 1-2 + 4,
  flattened `rows[:, 0]`: `[style_id, tps] + encode(phonemes, add_special_tokens=False) +
  [tpe]` + one `audio_ref_slot` per voice frame. Channels 1..16 and `_embed_rows` are
  prefill-side (Task 10, `onnx_runtime_lite.py:240-302`).

## §FFI

Phase 3 chunk 1 (plan `2026-10-30-vieneu-phase3-ffi.md`, spec
`2026-10-30-vieffi-design.md`): the whole engine surface as a plain C ABI
in `crates/vieffi` (`crate-type = ["cdylib", "rlib"]`), re-composing
`vieneu-core` exactly the way `vieneu-cli/src/main.rs` does. Five symbols,
each panic-isolated under `catch_unwind` (`lib.rs:29-38`) with owned
`CString` outputs freed only by `vieneu_free`:

- `vieneu_load` (`src/lib.rs:113`) — `app_root` dirs `vieneu_turbo/`,
  `moss_onnx/`, `voices/` + file `sea_g2p.bin` validated;
  constructs `OrtEnv` + `Inventory` + `Opts`, opens NO graph session.
- `vieneu_synthesize` (`src/lib.rs:191`) — greedy per call;
  result `"frames=N samples=M secs=S.SSS cap=0|1"`, `cap=1` at
  `codes.len() >= 300`; optional trailing `codes_out` dump identical to the
  CLI's `--codes-out`.
- `vieneu_enroll` (`src/lib.rs:284`) — CLI name rules (trim / non-empty /
  ≤ 40 chars / no em dash — duplicated from `vieneu-cli main.rs:68-85`,
  `lib.rs:227-242`) + non-empty-pack-dir refusal without `force` run before
  any audio work; result `"frames=N denoise=bool secs=S.SS"`.
- `vieneu_free` (`src/lib.rs:315`) / `vieneu_free_handle`
  (`src/lib.rs:324`) — `NULL` no-ops, single-owner frees.

**Env-var self-configuration** (`lib.rs:64-82`): `vieneu_load` sets
`ORT_DYLIB_PATH` / `SEA_G2P_LIB` to `app_root/lib/libonnxruntime.so` /
`libsea_g2p_rs.so` ONLY when absent (single-shot `env::set_var` init before
anything reads them); a failed `OrtEnv` is cached process-lifetime
(OnceLock) — retry is a process restart, matching one-env-per-process in ORT.

**Per-call session ruling** (spec Memory): the handle holds `app_root`,
`OrtEnv`, `Inventory`, `Opts`, and one `lib.rs:24` `Mutex` that serializes
synthesize/enroll body so concurrent calls cannot stack ~1.5 GB sessions;
each call loads its graph sessions and drops them on return.

**Asset layout** (pinned by the spec): `app_root/{vieneu_turbo/, moss_onnx/,
voices/<slug>/, sea_g2p.bin, lib/libonnxruntime.so, lib/libsea_g2p_rs.so}` —
preset + enrolled packs in ONE namespace `voices/`.

**The dart:ffi call pattern, proven**: `crates/vieffi/src/bin/ffi_host.rs`
dlopens `libvieffi.so`, resolves the five symbols by NAME
(`libloading`), and drives load → synth → enroll → synth-with-enrolled →
free; gate `crates/vieffi/tests/ffi_gate.rs` byte-compares `.so` vs
release-CLI outputs (codes + wav, preset + enrolled) — see the phase-3 gate
report. Dart glue maps 1:1 onto the five symbols.

**§FFI/Dart glue** (Phase 4 chunk 1, plan `2026-10-30-vieneu-phase4-dart-ffi.md`,
spec `2026-10-30-vieneu-phase4-dart-ffi-design.md`): package
`dart/vieneu/` (plain Dart, no Flutter), binding `lib/vieneu.dart`:

- Symbol→name lookups (`lib/vieneu.dart:66-84`): `vieneu_load` :68,
  `vieneu_free_handle` :71/:76 (also the `NativeFinalizer` fn :125),
  `vieneu_free` :73, `vieneu_synthesize` :79, `vieneu_enroll` :82 — the same
  by-name resolution `ffi_host.rs:70-74` proves. Handle = `Pointer<Void>`.
- `Vieneu.load` (`lib/vieneu.dart:102`): so-path resolution order — explicit
  `soPath`, then `VIENEU_FFI_LIB`, then bare `libvieffi.so`; NULL
  handle → read + `vieneu_free` the err string, throw `VieneuError(message)`
  (:120). Calls after `dispose()` throw `VieneuError('disposed')` (:157).
- **Ownership discipline** (`lib/vieneu.dart:145-153`): `_freePtr` /
  `_readAndFreeResult` are the ONLY places a C-ABI-returned string
  (results AND `err_out` messages) is read or freed — always via
  `vieneu_free`, never Dart-side `malloc.free`. `synthesize` :183 /
  `enroll` :217 parse result strings verbatim (`"frames=N samples=M
  secs=S.SSS cap=0|1"` / `"frames=N denoise=true secs=S.SS"`); strings with
  an interior `\x00` are rejected before the C call, naming the parameter
  (:161).
- **Manifest contract** (`lib/src/manifest.dart`): `<root>/manifest.sha256`,
  `sha256sum` format (`<64-hex lowercase> <relpath>`); MISSING manifest,
  missing file, hash mismatch, malformed line, or incomplete coverage
  (≥1 entry under each of `vieneu_turbo/`, `moss_onnx/`, `lib/`, `voices/`
  + `sea_g2p.bin`) → `VieneuError` naming the offending path. The verify
  runs BEFORE `DynamicLibrary.open` in `Vieneu.load` (pinned by test
  `manifest_before_lib_open`) — a corrupt download fails in Dart with a
  filename, never mid-synthesis. The manifest travels with app_root.
- Gate: `dart/vieneu/test/host_gate_test.dart` — Dart host
  (`bin/vieneu_host.dart`, the `ffi_host.drive` from Dart, pack
  `dart-host-battery-01`) byte-compared vs the Rust host (pack
  `ffi-host-battery-01`): `host_synth.{codes,wav}`, enrolled
  `ref_codes.txt`, `host_enroll_synth.{codes,wav}`; reportable result
  fields (`frames/samples/cap`, enroll `frames`) equal on the printed
  lines (`secs` is timing, excluded).

**§Fetcher** (Phase 5, plan `2026-10-31-vieneu-asset-fetcher.md`, spec
`2026-10-31-vieneu-asset-fetcher-design.md`): first-launch asset
downloader in `dart/vieneu/lib/src/{fetch,assets}.dart`. Fills an
app_root to a `Manifest.verify`-passing state — the same layout the
plugin assembles: `lib/` supplied, model/data trees downloaded.

- Sources + pins (`lib/src/assets.dart:16-33`): turbo
  `dhhieu114/vieneu-v3-turbo-enhanced` (public mirror of the gated
  `blaze-voice-ai/vienue-v3-turbo-enhanced` "Trộn 0.7" checkpoint; resolve +
  API bases :16-19), MOSS
  `OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX` (:20-23), sea-g2p
  `sea_g2p.bin` pinned to commit `e825173`, sha
  `4346e690d0711ebc5231e7a42c5c88aaf6e40377e894b4617c018fd81c6f4096`,
  size 62829820 (:24-27); `_turboRows` = 9 `name|upstream` pairs ported
  verbatim from `tools/download_assets.sh` (7 under `onnx_update/`, 2 at
  the repo root; no codec entry — codec lives in `moss_onnx/`) :32-51.
  Every row's size/sha256 comes from the HF tree API at fetch time —
  "publish never breaks the manifest here". Test overrides: the
  `sourceOverride` map (bases + `seaG2pSha/seaG2pSize`, :60-70).
- Pipeline — `VieneuAssets.fetch` (`assets.dart:59-131`), six steps:
  1. **Preflight, ZERO HTTP** (:72-80): `lib/libonnxruntime.so` +
     `lib/libsea_g2p_rs.so` must exist (dynlibs are supplied, not
     fetched) → otherwise `VieneuError` naming the missing lib; a root
     that can never load must never eat 540 MB first.
  2. **Tree rows** (:84-91): turbo root + `onnx_update/` sub-tree +
     `gguf/voices?recursive=true` + MOSS root; bad HTTP/shape →
     `VieneuError('tree rows unavailable/unexpected shape…')` (:142-150).
  3. **Free space** (:93-110): needed = Σ row expected sizes;
     `dfHook(appRoot)` returns free KB or `null` (null ⇒ gate skipped —
     the degrade path); insufficient → `VieneuError` with needed/free.
  4. **Serial fetch** (:112-123): sea_g2p.bin → turbo → moss → voices,
     each through `fetchFile` (`fetch.dart:58-156`): `.tmp` sidecar +
     atomic rename (:48-49, :83, :139 — same discipline as
     `Manifest.bake :30`); resume = GET `Range: bytes=<prefix>-` (:97),
     206 appends (prefix folded into the hash unsent, :115), plain 200
     restarts from 0 (:104-105); EOF gate = sha row when present, else
     pinned size (:131-142) — hash mismatch/size mismatch →
     `VieneuError(relPath: expected/got)` (:127-137). Skip rule (spec):
     present iff size matches AND, when a hash row exists, sha matches
     → phase `'skip'`, zero GETs; present-but-mismatched → drop and
     refetch (fetch.dart:74-85). Any server status ≠ 200/206 keeps the
     resume sidecar (throttle must not cost bytes) (:100-108); a
     transport failure (connect, mid-stream reset) is a named
     `VieneuError('$relPath: fetch from $url failed …')`, and a
     mid-stream throw never leaks the open sidecar fd (:110-160).
     `FetchEvent` phases `'skip'|'download'|'resume'` (:12-27).
  5. **Bake** (:126) → 6. **Verify** (:127) — the landed
     §FFI/Dart-glue manifest gate, unmodified.
- Refusal contract: every hard failure is a thrown `VieneuError`
  naming the path/cause BEFORE or AT the offending row — missing supplied
  lib (:76-78), tree rows (unavailable :145, undecodable :153, unexpected
  shape :156, row-type drift :164), free space (:107-109), hash/EOF
  (:127-142), transport (':fetch from $url failed', fetch.dart:147);
  the CLI (`bin/vieneu_fetch.dart:29-31`) prints it to stderr,
  exit 1; bad usage/missing root is exit 2 (:10-20). `on` streams
  `phase relPath done/total` lines (:22-25).
- Voice enumeration contract (:211-218): from the recursive voices tree,
  keep ONLY `ref_codes.txt` + `speaker.emb.txt` under `gguf/voices/<id>/`
  → app-root rows `voices/<id>/<file>` — every engine-needed pack row,
  no repo-full download.
- Gate: `fetch_gate_test.dart` — device-gated all-skips run against the
  REAL root (every event `'skip'`, bytes already on disk, zero network
  transfer), baked manifest line-set-equal to `sha256sum` tooling
  output, then `Vieneu.load` succeeds (fetch-meets-load contract);
  `fetch_test.dart` = fake-HTTP harness suite (resume/range/skip/EOF
  hash hard errors); `hf_smoke_test.dart` = one real-CDN ranged fetch
  (xet redirect + `Range` through HF) + one voice pair.
