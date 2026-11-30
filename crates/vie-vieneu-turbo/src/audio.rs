//! Audio I/O glue for enrollment (Phase 2): WAV → mono f32, soxr resample, head-trim.
//! Ground truth: Python `_load_mono` (channel mean), `soxr.resample` (HQ default),
//! `prepare_reference` head-trims to the first `max_seconds`.

use std::path::Path;

use soxr::{format::Mono, Soxr};

/// Read any hound-supported WAV → mono f32 in [-1, 1] (`_load_mono` semantics:
/// >1 channel → channel mean; int formats normalized by full scale).
pub fn read_wav_mono(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let reader = hound::WavReader::open(path)
        .map_err(|e| format!("cannot read wav `{}`: {e} (Android .m4a clips: `ffmpeg -i clip.m4a clip.wav`)", path.display()))?;
    let spec = reader.spec();
    let sr = spec.sample_rate;

    // interleaved reader samples → mono mean over channels
    let flat: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, 32) => reader
            .into_samples::<f32>()
            .map(|s| s.map_err(|e| e.to_string()))
            .collect::<Result<Vec<f32>, String>>()?,
        (hound::SampleFormat::Int, 16) => reader
            .into_samples::<i16>()
            .map(|s| s.map_err(|e| e.to_string()).map(|v| v as f32 / 32768.0))
            .collect::<Result<Vec<f32>, String>>()?,
        (hound::SampleFormat::Int, 24) => reader
            .into_samples::<i32>()
            .map(|s| s.map_err(|e| e.to_string()).map(|v| v as f32 / 8_388_608.0))
            .collect::<Result<Vec<f32>, String>>()?,
        (hound::SampleFormat::Int, 32) => reader
            .into_samples::<i32>()
            .map(|s| s.map_err(|e| e.to_string()).map(|v| v as f32 / 2147483648.0))
            .collect::<Result<Vec<f32>, String>>()?,
        (_, bits) => {
            return Err(format!(
                "`{}`: unsupported wav layout (int {bits}-bit; supported: f32, i16, i24, i32 — convert via ffmpeg)",
                path.display()
            ))
        }
    };
    let ch = spec.channels as usize;
    let mut out = Vec::with_capacity(flat.len() / ch.max(1));
    if ch <= 1 {
        out.extend_from_slice(&flat);
    } else {
        for frame in flat.chunks(ch) {
            out.push(frame.iter().sum::<f32>() / ch as f32);
        }
    }
    Ok((out, sr as u32))
}

/// Resample via libsoxr (the same library the Python engine's `soxr` wheel wraps),
/// default HQ quality — mirrors `soxr.resample`/`high_quality_resample`.
pub fn resample(wav: &[f32], orig_sr: u32, target_sr: u32) -> Result<Vec<f32>, String> {
    if wav.is_empty() {
        return Ok(Vec::new());
    }
    if orig_sr == target_sr {
        return Ok(wav.to_vec());
    }
    let ratio = target_sr as f64 / orig_sr as f64;
    let mut res = Soxr::<Mono<f32>>::new(orig_sr as f64, target_sr as f64)
        .map_err(|e| format!("soxr init {orig_sr}→{target_sr}: {e}"))?;
    let mut out = Vec::with_capacity((wav.len() as f64 * ratio) as usize + 64);
    let mut pos = 0usize;
    while pos < wav.len() {
        let input = &wav[pos..];
        // output cap for this input plus room for the filter's internal backlog
        let cap = (input.len() as f64 * ratio) as usize + 4096;
        let mut buf = vec![0f32; cap];
        let p = res.process(input, &mut buf).map_err(|e| format!("soxr resample: {e}"))?;
        out.extend_from_slice(&buf[..p.output_frames]);
        pos += p.input_frames;
        if p.input_frames == 0 && p.output_frames == 0 {
            return Err(format!("soxr stalled at input frame {pos} of {}", wav.len()));
        }
    }
    loop {
        let mut buf = vec![0f32; 4096];
        let n = res.drain(&mut buf).map_err(|e| format!("soxr drain: {e}"))?;
        out.extend_from_slice(&buf[..n]);
        if n == 0 {
            break;
        }
    }
    Ok(out)
}

/// Keep the first `seconds` seconds (`prepare_reference`: `wav[..., :int(max_seconds*sr)]`,
/// applied at the SOURCE sample rate before denoising).
pub fn trim_to_seconds(wav: &[f32], sr: u32, seconds: f32) -> Vec<f32> {
    let keep = (seconds * sr as f32) as usize;
    if wav.len() <= keep {
        return wav.to_vec();
    }
    wav[..keep].to_vec()
}

/// 44-byte WAV header followed by mono PCM16 samples.
pub fn wav_bytes(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_len = samples.len() * 2;
    let mut bytes = Vec::with_capacity(44 + data_len);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36u32 + data_len as u32).to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(data_len as u32).to_le_bytes());
    for sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        bytes.extend_from_slice(&((clamped * 32767.0) as i16).to_le_bytes());
    }
    bytes
}
