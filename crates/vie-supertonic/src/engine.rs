//! Supertonic 3 inference: text encoding, seeded noise and the 4-graph diffusion loop.
//!
//! Ported from cit-voice-studio `apps/supertonic_engine.py` (Supertone sample code).

use std::collections::BTreeMap;
use std::path::Path;

use ort::session::Session;
use ort::value::Tensor;
use vie_runtime::OrtEnv;

use crate::assets::{self, SupertonicConfig, VoiceStyle, VOICES};
use crate::text;

/// Map preprocessed text through the Unicode indexer; unknown chars are dropped.
pub fn encode(indexer: &[i64], text: &str, lang: &str) -> (Vec<i64>, Vec<f32>) {
    let mut ids = Vec::new();
    for c in text::preprocess(text, lang).chars() {
        let cp = c as u32 as usize;
        if cp >= indexer.len() {
            continue;
        }
        let id = indexer[cp];
        if id >= 0 {
            ids.push(id);
        }
    }
    let mask = vec![1.0f32; ids.len()];
    (ids, mask)
}

/// PCG64 output: XSH-RR permutation of the LCG state.
fn pcg_next(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let xorshifted = (((*state >> 18) ^ *state) >> 27) as u32;
    let rot = (*state >> 59) as u32;
    xorshifted.rotate_right(rot) as u64
}

/// PCG64 XSH-RR returns a 32-bit value, so map to (0,1) with a 2^32 divisor.
fn uniform(state: &mut u64) -> f64 {
    (pcg_next(state) as f64 + 0.5) / (u32::MAX as f64 + 1.0)
}

/// Standard normal samples (Box–Muller), multiplied by `mask`.
pub fn sample_noise(seed: u64, rows: usize, cols: usize, latent_dim: usize, mask: &[f32]) -> Vec<f32> {
    let total = rows * cols * latent_dim;
    debug_assert_eq!(mask.len(), total);
    let mut state = seed;
    let mut out = Vec::with_capacity(total);
    while out.len() < total {
        let u1 = uniform(&mut state);
        let u2 = uniform(&mut state);
        let mag = (-2.0 * u1.ln()).sqrt();
        let angle = std::f64::consts::TAU * u2;
        let i = out.len();
        let m0 = mask.get(i).copied().unwrap_or(0.0);
        out.push((mag * angle.cos() * m0 as f64) as f32);
        if out.len() < total {
            let m1 = mask.get(i + 1).copied().unwrap_or(0.0);
            out.push((mag * angle.sin() * m1 as f64) as f32);
        }
    }
    out
}

/// Native Supertonic 3 engine. Build with [`SupertonicEngine::load`].
pub struct SupertonicEngine {
    config: SupertonicConfig,
    indexer: Vec<i64>,
    styles: BTreeMap<String, VoiceStyle>,
    dp: Option<Session>,
    enc: Option<Session>,
    est: Option<Session>,
    voc: Option<Session>,
    steps: usize,
}

fn tensor_f32(dims: [usize; 3], data: Vec<f32>) -> Result<Tensor<f32>, String> {
    Tensor::from_array((dims, data)).map_err(|e| format!("tensor {dims:?}: {e}"))
}

impl SupertonicEngine {
    /// Load the four Supertonic 3 ONNX graphs and all assets from `model_dir`.
    pub fn load(model_dir: &Path, ort: &OrtEnv) -> Result<Self, String> {
        let config = assets::load_config(model_dir)?;
        let indexer = assets::load_indexer(model_dir)?;
        let styles = assets::load_styles(model_dir)?;
        let onnx = model_dir.join("onnx");
        let load_graph = |name: &str| -> Result<Session, String> {
            ort.session_builder()
                .map_err(|e| format!("session builder for {name}: {e}"))?
                .commit_from_file(onnx.join(format!("{name}.onnx")))
                .map_err(|e| format!("load {name}: {e}"))
        };
        let dp = Some(load_graph("duration_predictor")?);
        let enc = Some(load_graph("text_encoder")?);
        let est = Some(load_graph("vector_estimator")?);
        let voc = Some(load_graph("vocoder")?);
        Ok(Self { config, indexer, styles, dp, enc, est, voc, steps: text::DEFAULT_STEPS })
    }

    fn session_mut(&mut self, which: &str) -> Result<&mut Session, String> {
        let s = match which {
            "dp" => &mut self.dp,
            "enc" => &mut self.enc,
            "est" => &mut self.est,
            _ => &mut self.voc,
        };
        s.as_mut().ok_or_else(|| format!("{which} session not loaded"))
    }

    /// Synthesize one chunk with the given style and seed.
    pub fn synth_chunk(
        &mut self,
        text: &str,
        lang: &str,
        voice: &str,
        speed: f32,
        seed: u64,
    ) -> Result<Vec<f32>, String> {
        if !(0.7..=2.0).contains(&speed) {
            return Err(format!("Supertonic speed must be between 0.7 and 2.0, got {speed}"));
        }
        let (ids, _) = encode(&self.indexer, text, lang);
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let t = ids.len();
        let style = self.styles.get(voice).ok_or_else(|| format!("voice '{voice}' not loaded"))?;
        let ttl_dims = style.ttl_dims;
        let dp_dims = style.dp_dims;
        let ttl = style.ttl.clone();
        let dp = style.dp.clone();
        let (ttl_dims, dp_dims) = ([ttl_dims[0], ttl_dims[1], ttl_dims[2]], [dp_dims[0], dp_dims[1], dp_dims[2]]);

        let text_ids = Tensor::from_array(([1usize, t], ids)).map_err(|e| format!("text_ids: {e}"))?;
        let text_mask = tensor_f32([1, 1, t], vec![1.0f32; t])?;
        let style_ttl = tensor_f32(ttl_dims, ttl)?;
        let style_dp = tensor_f32(dp_dims, dp)?;

        let dur_out = self.session_mut("dp")?.run(ort::inputs![
            "text_ids" => &text_ids,
            "style_dp" => &style_dp,
            "text_mask" => &text_mask
        ]).map_err(|e| format!("duration_predictor: {e}"))?;
        let (dur_shape, dur_data) = dur_out[0].try_extract_tensor::<f32>()
            .map_err(|e| format!("extract duration: {e}"))?;
        let _ = dur_shape;
        let dur: Vec<f32> = dur_data.iter().copied().map(|d| d / speed).collect();
        drop(dur_out);

        let emb_out = self.session_mut("enc")?.run(ort::inputs![
            "text_ids" => &text_ids,
            "style_ttl" => &style_ttl,
            "text_mask" => &text_mask
        ]).map_err(|e| format!("text_encoder: {e}"))?;
        let (emb_shape, emb_flat) = emb_out[0].try_extract_tensor::<f32>()
            .map_err(|e| format!("extract text_emb: {e}"))?;
        let emb_shape: Vec<usize> = emb_shape.iter().map(|d| *d as usize).collect();
        let emb = emb_flat.to_vec();
        drop(emb_out);

        let cfg = &self.config;
        let chunk = cfg.base_chunk * cfg.compress;
        let wav_len: Vec<i64> = dur.iter().map(|d| (*d * cfg.sample_rate as f32) as i64).collect();
        if wav_len.iter().all(|w| *w <= 0) {
            return Ok(Vec::new());
        }
        let latent_len: Vec<i64> = wav_len.iter().map(|w| (w + chunk as i64 - 1) / chunk as i64).collect();
        let max_latent = *latent_len.iter().max().unwrap_or(&0) as usize;
        let latent_rows = cfg.latent_dim * cfg.compress;
        let mut latent_mask = vec![0.0f32; max_latent];
        for len in latent_len.iter() {
            for j in 0..(*len as usize).min(max_latent) {
                latent_mask[j] = 1.0;
            }
        }
        // NumPy broadcasts the 1-D latent mask over all channel rows.
        let noise_mask: Vec<f32> = latent_mask.repeat(latent_rows);
        let mut xt = sample_noise(seed, 1, latent_rows, max_latent, &noise_mask);

        let total = vec![self.steps as f32];
        for step in 0..self.steps {
            let xt_tensor = tensor_f32([1, latent_rows, max_latent], xt.clone())?;
            let emb_tensor = Tensor::from_array((emb_shape.clone(), emb.clone()))
                .map_err(|e| format!("text_emb tensor: {e}"))?;
            let mask_tensor = tensor_f32([1, 1, max_latent], latent_mask.clone())?;
            let step_tensor = Tensor::from_array(([1usize], vec![step as f32]))
                .map_err(|e| format!("current_step tensor: {e}"))?;
            let total_tensor = Tensor::from_array(([1usize], total.clone()))
                .map_err(|e| format!("total_step tensor: {e}"))?;
            let out = self.session_mut("est")?.run(ort::inputs![
                "noisy_latent" => &xt_tensor,
                "text_emb" => &emb_tensor,
                "style_ttl" => &style_ttl,
                "text_mask" => &text_mask,
                "latent_mask" => &mask_tensor,
                "current_step" => &step_tensor,
                "total_step" => &total_tensor
            ]).map_err(|e| format!("vector_estimator step {step}: {e}"))?;
            let (shape, data) = out[0].try_extract_tensor::<f32>()
                .map_err(|e| format!("extract latent: {e}"))?;
            xt = data.to_vec();
            if shape.iter().map(|d| *d as usize).product::<usize>() != xt.len() {
                return Err("vector_estimator returned unexpected latent shape".to_owned());
            }
            drop(out);
        }

        let voc_in = tensor_f32([1, latent_rows, max_latent], xt)?;
        let wav_out = self.session_mut("voc")?.run(ort::inputs!["latent" => &voc_in])
            .map_err(|e| format!("vocoder: {e}"))?;
        let (_, wav_data) = wav_out[0].try_extract_tensor::<f32>()
            .map_err(|e| format!("extract wav: {e}"))?;
        let take = wav_len.first().copied().unwrap_or(0).max(0) as usize;
        Ok(wav_data.iter().copied().take(take).collect())
    }

    /// Synthesize full text, inserting 0.3 s silence between chunks.
    pub fn synthesize(
        &mut self,
        text: &str,
        voice: Option<&str>,
        lang: Option<&str>,
        speed: f32,
        seed: u64,
    ) -> Result<Vec<f32>, String> {
        let name = voice.unwrap_or("F1").trim().to_uppercase();
        if !VOICES.contains(&name.as_str()) {
            return Err(format!("voice '{name}' not found"));
        }
        let converted = text::convert_tags(text);
        let lang = lang.filter(|l| text::LANGUAGES.contains(l))
            .unwrap_or_else(|| text::detect_language(&converted));
        let max_len = if lang == "ja" || lang == "ko" { 120 } else { 300 };
        let silence_len = (self.config.sample_rate as f32 * text::CHUNK_SILENCE_S) as usize;
        let silence = vec![0.0f32; silence_len];
        let mut out = Vec::new();
        for (i, chunk) in text::chunk_text(&converted, max_len).into_iter().enumerate() {
            let wav = self.synth_chunk(&chunk, lang, &name, speed, seed.wrapping_add(i as u64))?;
            if wav.is_empty() {
                continue;
            }
            if !out.is_empty() {
                out.extend_from_slice(&silence);
            }
            out.extend_from_slice(&wav);
        }
        Ok(out)
    }

    pub fn sample_rate(&self) -> u32 {
        self.config.sample_rate
    }
}
