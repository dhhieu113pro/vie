//! `synthesize` — the full greedy pipeline (plan Task 12): phonemize →
//! prompt → prefill → decode → render → codec → samples; plus `save_wav`
//! (hound, float32 PCM mono — the fixture writer's format).

use std::path::Path;

use crate::acoustic::{self, AcousticSession};
use crate::backbone::BackboneSession;
use crate::codec::{CodecSession, codec_decode};
use crate::decode::decode_greedy;
use crate::tokenize::{build_prompt, phonemize_with_emotions};
use crate::types::{Inventory, VoicePack};
use crate::OrtEnv;

/// One synthesis call: greedy gate defaults + the two paths the CLI owns.
/// (Ruling, ledger Task 12: the plan's `opts: &Opts` carries the g2p dict and
/// MOSS dir — its fixed `synthesize` signature has nowhere else for them.)
#[derive(Debug, Clone)]
pub struct Opts {
    /// `sea_g2p.bin` — Task 2's phonemization dictionary.
    pub dict_path: std::path::PathBuf,
    /// `models/moss_onnx` — the MOSS codec graph dir (§Graphs).
    pub codec_dir: std::path::PathBuf,
    /// `max_new_frames` — engine default 300; 0 clamps to `FRAME_CEILING`.
    pub max_frames: u32,
}

impl Default for Opts {
    fn default() -> Self {
        Self {
            dict_path: std::path::PathBuf::from("sea_g2p.bin"),
            codec_dir: std::path::PathBuf::from("models/moss_onnx"),
            max_frames: 300,
        }
    }
}

/// Codes-only variant — the parity gate compares sequences directly.
pub fn synthesize_codes(
    text: &str,
    voice_pack: VoicePack,
    opts: &Opts,
    ort: &OrtEnv,
    inv: &Inventory,
) -> Result<Vec<[i64; 16]>, String> {
    if text.trim().is_empty() {
        return Err("empty text".into());
    }
    let phonemes = phonemize_with_emotions(text, &opts.dict_path)?;
    // Task 12b CLI consequence: this phase is single-chunk (the parity
    // battery is); multi-chunk playback plugs in in Phase 4.
    if crate::chunk::chunk_phonemes(&phonemes).len() > 1 {
        return Err("multi-chunk synthesis arrives in Phase 4".into());
    }
    let prompt = build_prompt(&phonemes, &voice_pack, inv)?;
    let mut session = BackboneSession::from_env(inv, ort)?;
    let state = session.prefill(&prompt)?;
    decode_greedy(&mut session, state, inv, opts.max_frames)
}

/// `V3_GAP_SILENCE` (core_utils.py:77) — minimum TOTAL pause (seconds) between
/// chunks per boundary kind, measured on 23 preset v3 Turbo voices (09/2026).
pub fn gap_silence_seconds(gap: crate::chunk::GapKind) -> f64 {
    use crate::chunk::GapKind::{Minor, Para, Sentence};
    match gap {
        Para => 0.70,
        Sentence => 0.50,
        Minor => 0.30,
    }
}

/// `edge_silence` (core_utils.py:176-190): `(lead, tail)` samples of silence at
/// each end, from the mean|x| envelope over `win_s` windows; below `thresh_db`
/// (−45 dB) counts as silence. A fully-silent wav returns `(len, 0)`.
pub fn edge_silence(wav: &[f32], sr: u32) -> (usize, usize) {
    const THRESH_DB: f32 = -45.0;
    const WIN_S: f32 = 0.01;
    let thresh = 10f32.powf(THRESH_DB / 20.0);
    let win = ((WIN_S * sr as f32) as usize).max(1);
    let n_win = wav.len() / win;
    if n_win == 0 {
        return (wav.len(), 0);
    }
    let above = |i: usize| -> bool {
        let window = &wav[i * win..(i + 1) * win];
        let mean_abs = window.iter().map(|s| s.abs()).sum::<f32>() / win as f32;
        mean_abs > thresh
    };
    let Some(first) = (0..n_win).find(|&i| above(i)) else {
        return (wav.len(), 0);
    };
    let last = (0..n_win).rev().find(|&i| above(i)).unwrap();
    (first * win, wav.len() - (last + 1) * win)
}

/// `pause_pad_samples` (core_utils.py:218-227): zeros needed between `prev`
/// and `next` so the REAL silence (previous tail + zeros + next lead) reaches
/// `pause_s`; 0 when it already does. Chunk audio is never trimmed or faded —
/// only the shortfall is inserted (v3 Turbo join, 09/2026).
pub fn pause_pad_samples(prev: &[f32], next: &[f32], sr: u32, pause_s: f64) -> usize {
    let (lead_prev, mut tail) = edge_silence(prev, sr);
    if lead_prev == prev.len() {
        // prev is entirely silent — count all of it as tail.
        tail = prev.len();
    }
    let (lead, _) = edge_silence(next, sr);
    let wanted = (pause_s * sr as f64) as usize;
    wanted.saturating_sub(tail + lead)
}

/// `join_audio_chunks(..., silence_ps=gaps_to_silence(gaps))` (core_utils.py:253-261):
/// concatenate chunk audios, inserting only the missing silence before each
/// chunk to reach its boundary-kind minimum pause. `pauses[i-1]` precedes
/// `chunks[i]` and `pause` seconds map through `gap_silence_seconds`.
pub fn join_chunks_with_pauses(chunks: &[Vec<f32>], pauses: &[f64], sr: u32) -> Vec<f32> {
    let mut total = chunks.iter().map(Vec::len).sum();
    for &pause in pauses {
        total += (pause * sr as f64) as usize;
    }
    let mut out: Vec<f32> = Vec::with_capacity(total);
    for (i, chunk) in chunks.iter().enumerate() {
        if i > 0 {
            let pad = pause_pad_samples(&chunks[i - 1], chunk, sr, pauses[i - 1]);
            out.resize(out.len() + pad, 0.0);
        }
        out.extend_from_slice(chunk);
    }
    out
}

/// Full pipeline (plan order: phonemize → prompt → prefill → decode →
/// render → codec). 48 kHz f32 mono out; no resampling anywhere.
pub fn synthesize(
    text: &str,
    voice_pack: VoicePack,
    opts: &Opts,
    ort: &OrtEnv,
    inv: &Inventory,
) -> Result<Vec<f32>, String> {
    let codes = synthesize_codes(text, voice_pack, opts, ort, inv)?;
    let mut acoustic_session = AcousticSession {};
    let frames = acoustic::render(&codes, &mut acoustic_session)?;
    let mut codec = CodecSession::from_env(&opts.codec_dir, ort)?;
    codec_decode(&frames, &mut codec)
}

/// Minimal float32 PCM WAV writer — same container the fixture generator
/// writes (`tools/fixtures_colab.ipynb` `write_wav_f32`: 1 ch, tag 3, mono).
pub fn save_wav(samples: &[f32], sr: u32, path: &Path) -> Result<(), String> {
    let spec = hound::WavSpec {
        sample_format: hound::SampleFormat::Float,
        sample_rate: sr,
        channels: 1,
        bits_per_sample: 32,
    };
    let mut w = hound::WavWriter::create(path, spec).map_err(|e| format!("{}: {e}", path.display()))?;
    for &s in samples {
        w.write_sample(s).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    w.finalize().map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(())
}
