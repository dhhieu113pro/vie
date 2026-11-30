//! Enrollment — normative `prepare_reference` port
//! (`inference_v3_turbo.py:135-152`): load mono → head-trim to the first
//! `_MAX_REF_SECONDS = 8.0` s at the SOURCE rate (:141-142) → optional
//! denoise (@44.1 kHz) → speaker embed → codec encode @48 kHz → pack.
//!
//! The plan's "last 8 s" contradicts the cited source, which head-trims
//! (`wav[..., :int(max_seconds*sr)]`); the source wins (parity plan).

use std::path::PathBuf;

use crate::audio::resample;
use crate::codec::{CodecEncodeSession, codec_encode};
use crate::denoise::DenoiserSession;
use crate::speaker::SpeakerSession;
use crate::types::{Inventory, VoicePack};
use crate::OrtEnv;

const MAX_REF_SECONDS: f64 = 8.0;

pub struct EnrollAssets {
    denoiser: DenoiserSession,
    speaker: SpeakerSession,
    codec: CodecEncodeSession,
}

/// Load the three enrollment graphs: denoiser + speaker sit next to the
/// vieneu_turbo tokenizer; the codec-encode graph lives in the sibling
/// `moss_onnx/` dir (same layout the CLI's `--models` root uses).
pub fn load_assets(inv: &Inventory, ort: &OrtEnv) -> Result<EnrollAssets, String> {
    let moss = inv
        .models_dir
        .parent()
        .ok_or_else(|| format!("{}: no parent dir", inv.models_dir.display()))?
        .join("moss_onnx");
    Ok(EnrollAssets {
        denoiser: DenoiserSession::load(&inv.models_dir.join("denoiser.onnx"), ort)?,
        speaker: SpeakerSession::load(&inv.models_dir.join("speaker_encoder.onnx"), ort)?,
        codec: CodecEncodeSession::from_env(&moss, ort)?,
    })
}

/// Mono f32 @`sr` → `VoicePack` (codes + emb); write it with
/// [`save_voice_pack`](crate::save_voice_pack). `denoise` off = the clip is
/// used as-is (still resampled to 48 kHz for the codec).
pub fn enroll_clip(
    _inv: &Inventory,
    assets: &mut EnrollAssets,
    wav: &[f32],
    sr: u32,
    denoise: bool,
) -> Result<VoicePack, String> {
    // first `int(8.0*sr)` samples at the SOURCE rate (:141-142)
    let keep = (MAX_REF_SECONDS * sr as f64) as usize;
    let clip: &[f32] = if wav.len() > keep { &wav[..keep] } else { wav };
    // silence poisons the pack BEFORE any model runs: the denoiser graph turns
    // all-zero input into a nonzero emb, so the :124 emb check can't see it
    if clip.iter().all(|&x| x.abs() <= 1e-10) {
        return Err("clip is all-zero — not a valid speaker anchor".into());
    }

    let wave = if denoise {
        assets.denoiser.denoise(clip, sr)? // → float32 mono @44100
    } else {
        clip.to_vec()
    };
    let sr = if denoise { 44_100 } else { sr };

    let emb = assets.speaker.embed(&wave, sr)?;
    // engine rejects an all-zero anchor at the same boundary
    // (inference_v3_turbo.py:124; enrolling it would poison every synthesis)
    if emb.iter().all(|&x| x.abs() <= 1e-10) {
        return Err("speaker_emb is all-zero — not a valid speaker anchor (silent/empty clip?)".into());
    }

    // codec encode: resample to 48 kHz, zero-pad, stereo-dup, cut (#198)
    let wav48 = resample(&wave, sr, 48_000)?;
    let codes = codec_encode(&wav48, &mut assets.codec)?;
    if codes.is_empty() {
        return Err("clip too short: zero codec frames after resample".into());
    }
    // dir is filled by the writer (CLI) — a produced pack has no source dir yet
    Ok(VoicePack { codes, emb, dir: PathBuf::new() })
}
