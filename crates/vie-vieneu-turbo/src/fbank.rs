//! 80-mel Kaldi fbank for the speaker encoder (Phase 2).
//! Mirrors `speaker/audio_utils.py` + `speaker/fbank.py`: resample to 16 kHz
//! (soxr), knf fbank (16 kHz, 80 bins, 25/10 ms, povey, preemph 0.97, dither 0,
//! snip_edges, remove_dc_offset — knf defaults + the options _kaldi_fbank sets),
//! then per-bin mean-norm across time (`fbank.py:9,30-31`, `audio_utils.py:91`).
//! The mean-norm IS applied by `knf_rs::compute_fbank` itself
//! (knf-rs-0.3.2/src/lib.rs:41-42 subtracts Axis(0) means) — we only reshaped it.

use crate::audio;

const SPEAKER_FBANK_SR: u32 = 16_000;
const FRAME_LENGTH_MS: f32 = 25.0;

pub fn speaker_fbank(mono: &[f32], sample_rate: u32) -> Result<Vec<Vec<f32>>, String> {
    let resampled = audio::resample(mono, sample_rate, SPEAKER_FBANK_SR)?;
    // error text mirrors audio_utils.py:84-87 (quotes the resampled rate's count)
    if (resampled.len() as f32) < FRAME_LENGTH_MS / 1000.0 * SPEAKER_FBANK_SR as f32 {
        return Err(format!(
            "Audio too short for fbank ({} samples @ {} Hz < one {} ms frame).",
            resampled.len(),
            SPEAKER_FBANK_SR,
            FRAME_LENGTH_MS as u32
        ));
    }
    let feats = knf_rs::compute_fbank(&resampled).map_err(|e| e.to_string())?;
    Ok(feats.rows().into_iter().map(|row| row.to_vec()).collect())
}
