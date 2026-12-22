use std::path::{Path, PathBuf};

use ort::value::Tensor;
use serde_json;

use crate::OrtEnv;
use crate::tokenize::phonemize_with_emotions;

/// The synthesis backends that Huhi and Studio can select.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EngineKind {
    #[default]
    Supertonic,
    Turbo,
    Nano,
    Kokoro,
}

impl EngineKind {
    pub fn model_id(self) -> &'static str {
        match self {
            Self::Supertonic => "supertonic-3",
            Self::Turbo => "vieneu-turbo",
            Self::Nano => "vieneu-nano",
            Self::Kokoro => "kokoro",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Supertonic => "Supertonic 3 (Rust)",
            Self::Turbo => "VieNeu Turbo fp32 · 48 kHz",
            Self::Nano => "VieNeu Nano fp32 · 24 kHz",
            Self::Kokoro => "Kokoro-82M fp32 · 24 kHz",
        }
    }

    pub fn sample_rate(self) -> u32 {
        match self {
            Self::Supertonic => 44100,
            Self::Turbo => 48000,
            Self::Nano => 24000,
            Self::Kokoro => 24000,
        }
    }

    pub fn assets_present(self, models_root: &std::path::Path) -> bool {
        match self {
            Self::Supertonic => models_root.join("supertonic/onnx/tts.json").exists(),
            Self::Turbo => models_root.join("vieneu_turbo/config.json").exists(),
            Self::Nano => models_root.join("vieneu_nano/config.json").exists(),
            Self::Kokoro => models_root.join("kokoro/onnx/model.onnx").exists(),
        }
    }

    pub fn from_model_id(id: &str) -> Option<Self> {
        match id {
            "supertonic-3" => Some(Self::Supertonic),
            "vieneu-turbo" => Some(Self::Turbo),
            "vieneu-nano" => Some(Self::Nano),
            "kokoro" => Some(Self::Kokoro),
            _ => None,
        }
    }
}

fn dictionary_path(models_root: &Path) -> PathBuf {
    std::env::var_os("SEA_G2P_BIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| models_root.join("sea_g2p.bin"))
}

pub struct Engine {
    ort: crate::OrtEnv,
    inventory: crate::Inventory,
    opts: crate::Opts,
    backbone: crate::BackboneSession,
    codec: crate::CodecSession,
    stream_codec: Option<crate::TurboStreamCodec>,
}

impl Engine {
    pub fn load(models_root: &Path) -> Result<Self, String> {
        Self::load_with_ort(models_root, crate::OrtEnv::from_env()?)
    }

    pub fn load_with_ort(models_root: &Path, ort: OrtEnv) -> Result<Self, String> {
        let inventory = crate::Inventory::from_models_dir(&models_root.join("vieneu_turbo"))?;
        let dict_path = dictionary_path(models_root);
        let codec_dir = models_root.join("moss_onnx");
        let opts = crate::Opts {
            dict_path,
            codec_dir: codec_dir.clone(),
            max_frames: 300,
        };
        // Load the smaller decoder before the backbone takes its share of RAM.
        let codec = crate::CodecSession::from_env(&codec_dir, &ort)?;
        let backbone = crate::BackboneSession::from_env(&inventory, &ort)?;
        Ok(Self {
            ort,
            inventory,
            opts,
            backbone,
            codec,
            stream_codec: None,
        })
    }

    pub fn synthesize(
        &mut self,
        text: &str,
        voice_name: &str,
        models_root: &Path,
    ) -> Result<(Vec<f32>, usize), String> {
        let pack = crate::load_voice_pack(&models_root.join("voices").join(voice_name))?;
        self.synthesize_pack(text, pack)
    }

    pub fn stream(
        &mut self,
        text: &str,
        voice: &str,
        models: &Path,
        emit: impl FnMut(&[f32]) -> Result<(), String>,
    ) -> Result<(), String> {
        let pack = crate::load_voice_pack(&models.join("voices").join(voice))?;
        if self.stream_codec.is_none() {
            self.stream_codec = Some(crate::TurboStreamCodec::load(
                &self.opts.codec_dir,
                &self.ort,
            )?);
        }
        self.stream_codec.as_mut().unwrap().synthesize(
            &mut self.backbone,
            &self.inventory,
            &self.opts,
            text,
            &pack,
            emit,
        )
    }

    pub fn synthesize_pack(
        &mut self,
        text: &str,
        pack: crate::VoicePack,
    ) -> Result<(Vec<f32>, usize), String> {
        if text.trim().is_empty() {
            return Err("empty text".into());
        }
        // Python v3 Turbo `infer` (fast.py:134-152): phonemize once, split into
        // ≤200-phoneme chunks at sentence boundaries, synthesize each chunk,
        // join keeping chunk audio intact and inserting only the missing
        // silence per boundary kind (para 0.70 / sentence 0.50 / minor 0.30 s).
        let phonemes = crate::tokenize::phonemize_with_emotions(text, &self.opts.dict_path)?;
        let (chunks, gaps) = crate::chunk_phonemes_with_gaps(&phonemes);
        if chunks.is_empty() {
            return Err("empty text".into());
        }
        let mut parts: Vec<Vec<f32>> = Vec::with_capacity(chunks.len());
        let mut frames_total = 0usize;
        for chunk in &chunks {
            let (part, frames) = self.synthesize_phonemes(chunk, &pack)?;
            frames_total += frames;
            parts.push(part);
        }
        let pauses: Vec<f64> = gaps
            .iter()
            .map(|&gap| crate::gap_silence_seconds(gap))
            .collect();
        let samples = crate::join_chunks_with_pauses(&parts, &pauses, 48_000);
        Ok((samples, frames_total))
    }

    /// One phoneme chunk through the greedy pipeline (prompt → prefill →
    /// decode → render → codec), reusing the session pair; ≤ `max_frames`.
    fn synthesize_phonemes(
        &mut self,
        phonemes: &str,
        pack: &crate::VoicePack,
    ) -> Result<(Vec<f32>, usize), String> {
        let prompt = crate::build_prompt(phonemes, pack, &self.inventory)?;
        let state = self.backbone.prefill(&prompt)?;
        let codes = crate::decode_greedy(
            &mut self.backbone,
            state,
            &self.inventory,
            self.opts.max_frames,
        )?;
        let mut acoustic = crate::AcousticSession {};
        let frames = crate::render(&codes, &mut acoustic)?;
        let samples = crate::codec_decode(&frames, &mut self.codec)?;
        let frame_count = frames.len();
        Ok((samples, frame_count))
    }

    pub fn enroll(
        &self,
        wav: &[f32],
        sample_rate: u32,
        denoise: bool,
    ) -> Result<crate::VoicePack, String> {
        let mut assets = crate::enroll::load_assets(&self.inventory, &self.ort)?;
        crate::enroll::enroll_clip(&self.inventory, &mut assets, wav, sample_rate, denoise)
    }
}

/// v3 Nano engine — flow-matching model, 24 kHz, ONNX/CPU only.
/// Uses: text_encoder, duration_predictor, vector_estimator, codec_decoder,
/// and for cloning: codec_encoder, speaker_encoder, reference_encoder.
pub struct NanoEngine {
    ort: crate::OrtEnv,
    dict_path: PathBuf,
    config: serde_json::Value,
    text_encoder: ort::session::Session,
    duration_predictor: ort::session::Session,
    vector_estimator: ort::session::Session,
    codec_decoder: ort::session::Session,
    // Cloning support (optional, loaded lazily)
    codec_encoder: std::sync::Mutex<Option<ort::session::Session>>,
    speaker_encoder: std::sync::Mutex<Option<ort::session::Session>>,
    reference_encoder: std::sync::Mutex<Option<ort::session::Session>>,
    // Cached unconditional context for CFG
    null_ctx: Tensor<f32>,
    null_mask: Tensor<bool>,
    // Config values
    vocab: std::collections::HashMap<String, i64>,
    bos_id: i64,
    eos_id: i64,
    null_spk: Vec<f32>,       // [192]
    pub null_style: Vec<f32>,     // [50, 256] flattened
    flow_fps: f32,
    group: usize,
}

impl NanoEngine {
    pub fn load(models_root: &Path) -> Result<Self, String> {
        let ort = crate::OrtEnv::from_env()?;
        let nano_dir = models_root.join("vieneu_nano");

        // Load config.json
        let config_path = nano_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("read config.json: {e}"))?;
        let config: serde_json::Value = serde_json::from_str(&config_str)
            .map_err(|e| format!("parse config.json: {e}"))?;

        // Extract config values
        let vocab: std::collections::HashMap<String, i64> = serde_json::from_value(config["vocab"].clone())
            .map_err(|e| format!("parse vocab: {e}"))?;
        let bos_id = config["bos_id"].as_i64().unwrap_or(1);
        let eos_id = config["eos_id"].as_i64().unwrap_or(2);
        let flow_fps = config["flow_fps"].as_f64().unwrap_or(15.625) as f32;
        let group = config["group"].as_u64().unwrap_or(6) as usize;

        // Load constants.npz
        let constants_path = nano_dir.join("constants.npz");
        let constants_data = std::fs::read(&constants_path)
            .map_err(|e| format!("read constants.npz: {e}"))?;
        let constants = load_npz(&constants_data)?;

        // Extract constants
        let null_spk = constants.get("null_spk").cloned().unwrap_or_else(|| vec![0.0; 192]);
        let null_style = constants.get("null_style").cloned().unwrap_or_else(|| vec![0.0; 50 * 256]);

        // Load ONNX sessions
        let mut text_encoder = load_session(&ort, &nano_dir.join("text_encoder.onnx"))?;
        let duration_predictor = load_session(&ort, &nano_dir.join("duration_predictor.onnx"))?;
        let vector_estimator = load_session(&ort, &nano_dir.join("vector_estimator.onnx"))?;
        let codec_decoder = load_session(&ort, &nano_dir.join("codec_decoder.onnx"))?;

        // Build unconditional context (null text + null style)
        let null_ids = Tensor::from_array(([1usize, 2usize], vec![bos_id, eos_id]))
            .map_err(|e| format!("null_ids tensor: {e}"))?;
        let null_style_arr = Tensor::from_array(([1usize, 50usize, 256usize], null_style.clone()))
            .map_err(|e| format!("null_style tensor: {e}"))?;
        let outputs = text_encoder.run(ort::inputs![
            "ids" => &null_ids,
            "style" => &null_style_arr
        ]).map_err(|e| format!("text_encoder run: {e}"))?;
        let null_ctx = outputs["ctx"].try_extract_tensor::<f32>()
            .map_err(|e| format!("extract null_ctx: {e}"))?;
        let null_ctx = Tensor::from_array((null_ctx.0.to_vec(), null_ctx.1.to_vec()))
            .map_err(|e| format!("null_ctx tensor: {e}"))?;
        drop(outputs); // Release borrow on text_encoder

        let null_mask = Tensor::from_array(([1usize, 2usize], vec![true, true]))
            .map_err(|e| format!("null_mask tensor: {e}"))?;

        Ok(Self {
            ort,
            dict_path: dictionary_path(models_root),
            config,
            text_encoder,
            duration_predictor,
            vector_estimator,
            codec_decoder,
            codec_encoder: std::sync::Mutex::new(None),
            speaker_encoder: std::sync::Mutex::new(None),
            reference_encoder: std::sync::Mutex::new(None),
            null_ctx,
            null_mask,
            vocab,
            bos_id,
            eos_id,
            null_spk,
            null_style,
            flow_fps,
            group,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        24_000
    }

    /// Synthesize text to audio using v3 Nano flow-matching.
    #[allow(dead_code)]
    pub fn synthesize(
        &mut self,
        text: &str,
        voice_name: &str,
        models_root: &Path,
    ) -> Result<(Vec<f32>, usize), String> {
        let pack = load_nano_voice_pack(&models_root.join("voices").join(voice_name), &self.null_style)?;
        self.synthesize_pack(text, pack)
    }

    pub fn synthesize_pack(
        &mut self,
        text: &str,
        pack: NanoVoicePack,
    ) -> Result<(Vec<f32>, usize), String> {
        if text.trim().is_empty() {
            return Err("empty text".into());
        }

        // 1. Phonemize + sentence-boundary chunks — the single-shot nano
        //    pipeline tops out around 15 s of audio, so long paragraphs are
        //    synthesized per chunk and joined with the boundary pauses
        //    (same discipline as the Turbo engine above).
        let phonemes = phonemize_with_emotions(text, &self.dict_path)?;
        let (chunks, gaps) = crate::chunk_phonemes_with_gaps(&phonemes);
        if chunks.is_empty() {
            return Err("empty text".into());
        }
        let mut parts: Vec<Vec<f32>> = Vec::with_capacity(chunks.len());
        for chunk in &chunks {
            parts.push(self.synthesize_chunk(chunk, &pack)?);
        }
        let pauses: Vec<f64> = gaps
            .iter()
            .map(|&gap| crate::gap_silence_seconds(gap))
            .collect();
        let joined = crate::join_chunks_with_pauses(&parts, &pauses, self.sample_rate());
        let frame_count = joined.len();
        Ok((joined, frame_count))
    }

    /// One chunk through the nano single-shot pipeline:
    /// encode → text_encoder → duration → flow-match → codec → trim/fade.
    fn synthesize_chunk(
        &mut self,
        phonemes: &str,
        pack: &NanoVoicePack,
    ) -> Result<Vec<f32>, String> {
        // 2. Encode phonemes to ids
        let (ids, mask) = self.encode_phones(phonemes)?;

        // 3. Prepare speaker and style
        let style_tokens = pack.style_tokens.clone();
        if style_tokens.len() != 50 * 256 {
            return Err(format!("invalid style tokens length: expected 12800, got {}", style_tokens.len()));
        }

        // 4. Run text_encoder: ids + style → ctx [1, L, C]
        let style_arr = Tensor::from_array(([1usize, 50usize, 256usize], style_tokens.clone()))
            .map_err(|e| format!("style tensor: {e}"))?;
        let outputs = self.text_encoder.run(ort::inputs![
            "ids" => &ids,
            "style" => &style_arr
        ]).map_err(|e| format!("text_encoder run: {e}"))?;
        let ctx = outputs["ctx"].try_extract_tensor::<f32>()
            .map_err(|e| format!("extract ctx: {e}"))?;
        let ctx = Tensor::from_array((ctx.0.to_vec(), ctx.1.to_vec()))
            .map_err(|e| format!("ctx tensor: {e}"))?;
        drop(outputs); // Release mutable borrow

        // 5. Run duration_predictor: ctx + mask + spk → log_duration
        let spk_emb = pack.speaker_emb.unwrap_or_else(|| [0.0f32; 192]);
        let spk_arr = Tensor::from_array(([1usize, 192usize], spk_emb.to_vec()))
            .map_err(|e| format!("spk tensor: {e}"))?;
        let outputs = self.duration_predictor.run(ort::inputs![
            "ctx" => &ctx,
            "ctx_mask" => &mask,
            "spk" => &spk_arr
        ]).map_err(|e| format!("duration_predictor run: {e}"))?;
        let log_dur = outputs["log_seconds"].try_extract_tensor::<f32>()
            .map_err(|e| format!("extract log_seconds: {e}"))?;
        let log_s = log_dur.1[0];
        let secs = (log_s.exp() / 1.0_f32).min(15.0); // speed=1.0, max 15s
        let t = (secs * self.flow_fps).round() as usize;
        let t = t.max(2);
        drop(outputs); // Release mutable borrow

        // 6. Flow-matching sampling (Euler steps)
        let x = self.run_flow_matching(&ctx, &mask, &spk_emb, &style_tokens, t)?;

        // 7. Run codec_decoder: x → audio
        let outputs = self.codec_decoder.run(ort::inputs![
            "x" => &x
        ]).map_err(|e| format!("codec_decoder run: {e}"))?;
        let wav = outputs["wav"].try_extract_tensor::<f32>()
            .map_err(|e| format!("extract wav: {e}"))?;
        let samples: Vec<f32> = wav.1.to_vec();
        drop(outputs); // Release mutable borrow on self

        // 8. Trim and fade (simple version)
        let samples = trim_and_fade(samples, self.sample_rate());
        Ok(samples)
    }

    /// Encode phonemes to token ids using vocab
    fn encode_phones(&self, phones: &str) -> Result<(Tensor<i64>, Tensor<bool>), String> {
        // Split phonemes by space
        let phone_list: Vec<&str> = phones.split_whitespace().collect();

        // Convert to ids
        let mut ids: Vec<i64> = Vec::with_capacity(phone_list.len() + 2);
        ids.push(self.bos_id);
        for p in phone_list {
            if let Some(&id) = self.vocab.get(p) {
                ids.push(id);
            } else {
                // Unknown phoneme - skip
                continue;
            }
        }
        ids.push(self.eos_id);

        let len = ids.len();
        let ids_tensor = Tensor::from_array(([1usize, len], ids))
            .map_err(|e| format!("ids tensor: {e}"))?;

        // Mask: true for all tokens
        let mask_tensor = Tensor::from_array(([1usize, len], vec![true; len]))
            .map_err(|e| format!("mask tensor: {e}"))?;

        Ok((ids_tensor, mask_tensor))
    }

    /// Run flow-matching sampling (Euler steps) using vector_estimator
    fn run_flow_matching(
        &mut self,
        ctx: &Tensor<f32>,
        mask: &Tensor<bool>,
        spk_emb: &[f32; 192],
        style_tokens: &[f32],
        frames: usize,
    ) -> Result<Tensor<f32>, String> {
        // Flow matching operates in latent space: latent_dim * group = 24 * 6 = 144
        let latent_dim = self.config["latent_dim"].as_u64().unwrap_or(24) as usize;
        let flow_dim = latent_dim * self.group; // 24 * 6 = 144

        // Initialize x ~ N(0, 1) [1, flow_dim, frames]; each frame already packs `group` codec frames.
        // ONNX expects [batch, channels=flow_dim, time]
        let x_data: Vec<f32> = (0..flow_dim * frames).map(|_| standard_normal()).collect();
        let mut x_tensor = Tensor::from_array(([1usize, flow_dim, frames], x_data))
            .map_err(|e| format!("x tensor: {e}"))?;

        // Prepare speaker embedding
        let spk_arr = Tensor::from_array(([1usize, 192usize], spk_emb.to_vec()))
            .map_err(|e| format!("spk tensor: {e}"))?;

        // Prepare style tokens
        let style_arr = Tensor::from_array(([1usize, 50usize, 256usize], style_tokens.to_vec()))
            .map_err(|e| format!("style tensor: {e}"))?;

        // Prepare null_spk
        let null_spk_arr = Tensor::from_array(([1usize, 192usize], self.null_spk.clone()))
            .map_err(|e| format!("null_spk tensor: {e}"))?;

        // Euler steps: x_{k+1} = x_k + v_k * dt
        for step in 0..EULER_STEPS {
            let t_val = step as f32 / EULER_STEPS as f32;
            let t_arr = Tensor::from_array(([1usize], vec![t_val]))
                .map_err(|e| format!("t tensor: {e}"))?;

            // CFG: conditional and unconditional
            // cond: ctx + mask + x + t + spk + style
            let outputs = self.vector_estimator.run(ort::inputs![
                "x" => &x_tensor,
                "t" => &t_arr,
                "ctx" => ctx,
                "ctx_mask" => mask,
                "spk" => &spk_arr,
                "style" => &style_arr
            ]).map_err(|e| format!("vector_estimator cond run: {e}"))?;
            let v_cond = outputs["v"].try_extract_tensor::<f32>()
                .map_err(|e| format!("extract v_cond: {e}"))?;
            let v_cond_data: Vec<f32> = v_cond.1.to_vec();
            drop(outputs); // Release borrow

            // uncond: null_ctx + null_mask + x + t + null_spk + null_style
            let outputs = self.vector_estimator.run(ort::inputs![
                "x" => &x_tensor,
                "t" => &t_arr,
                "ctx" => &self.null_ctx,
                "ctx_mask" => &self.null_mask,
                "spk" => &null_spk_arr,
                "style" => &style_arr
            ]).map_err(|e| format!("vector_estimator uncond run: {e}"))?;
            let v_uncond = outputs["v"].try_extract_tensor::<f32>()
                .map_err(|e| format!("extract v_uncond: {e}"))?;
            let v_uncond_data: Vec<f32> = v_uncond.1.to_vec();
            drop(outputs); // Release borrow

            // CFG guidance: v = v_uncond + cfg_scale * (v_cond - v_uncond)
            let mut v_combined = vec![0.0f32; v_cond_data.len()];
            for i in 0..v_combined.len() {
                v_combined[i] = v_uncond_data[i] + CFG_SCALE * (v_cond_data[i] - v_uncond_data[i]);
            }

            // x = x + v * dt
            let dt = 1.0 / EULER_STEPS as f32;
            let (_, x_data) = x_tensor.try_extract_tensor_mut::<f32>()
                .map_err(|e| format!("extract x_tensor mut: {e}"))?;
            for i in 0..v_combined.len() {
                x_data[i] += v_combined[i] * dt;
            }
        }

        Ok(x_tensor)
    }

    /// Load cloning models lazily.
    pub fn ensure_cloning_models(&self, nano_dir: &Path) -> Result<(), String> {
        let mut codec_enc = self.codec_encoder.lock().map_err(|e| format!("codec_encoder lock: {e}"))?;
        if codec_enc.is_none() {
            *codec_enc = Some(load_session(&self.ort, &nano_dir.join("codec_encoder.onnx"))?);
        }
        let mut spk_enc = self.speaker_encoder.lock().map_err(|e| format!("speaker_encoder lock: {e}"))?;
        if spk_enc.is_none() {
            *spk_enc = Some(load_session(&self.ort, &nano_dir.join("speaker_encoder.onnx"))?);
        }
        let mut ref_enc = self.reference_encoder.lock().map_err(|e| format!("reference_encoder lock: {e}"))?;
        if ref_enc.is_none() {
            *ref_enc = Some(load_session(&self.ort, &nano_dir.join("reference_encoder.onnx"))?);
        }
        Ok(())
    }

    /// Enroll a voice clip for cloning using v3 Nano models.
    /// Generates speaker embedding and saves it as speaker.emb.txt in voices/{name}/.
    pub fn enroll(
        &self,
        wav: &[f32],
        sample_rate: u32,
        denoise: bool,
        models_root: &Path,
        name: &str,
    ) -> Result<(), String> {
        // Ensure cloning models are loaded
        self.ensure_cloning_models(&models_root.join("vieneu_nano"))?;

        // For now, skip denoising since Nano denoiser has different interface
        // TODO: Implement Nano-specific denoising if needed
        let _ = denoise;

        // Get speaker encoder session
        let mut spk_enc_guard = self.speaker_encoder.lock().map_err(|e| format!("speaker_encoder lock: {e}"))?;
        let spk_enc_session = spk_enc_guard.as_mut().ok_or("speaker_encoder not loaded")?;

        // Compute speaker embedding using fbank (same as Turbo)
        // Resample to 16kHz for fbank (speaker_fbank expects 16kHz)
        let wav_16k = if sample_rate != 16_000 {
            crate::audio::resample(wav, sample_rate, 16_000)?
        } else {
            wav.to_vec()
        };

        // Compute fbank features
        let feat = crate::fbank::speaker_fbank(&wav_16k, 16_000)?;
        let t = feat.len();
        let flat: Vec<f32> = feat.into_iter().flatten().collect();
        let input = ort::value::Tensor::from_array(([1usize, t, 80], flat))
            .map_err(|e| format!("fbank tensor: {e}"))?;

        // Run speaker encoder
        let outputs = spk_enc_session.run(ort::inputs!["input" => input])
            .map_err(|e| format!("speaker_encoder run: {e}"))?;
        let (dims, out) = outputs["output"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("speaker_encoder output: {e}"))?;
        let dims: Vec<usize> = dims.iter().map(|d| *d as usize).collect();
        if dims != [1, 192] {
            return Err(format!("speaker_encoder output shape {dims:?} != [1,192]"));
        }
        let mut emb = [0.0_f32; 192];
        emb.copy_from_slice(&out[..192]);

        // Save speaker embedding as speaker.emb.txt in voices/{name}/
        let voice_dir = models_root.join("voices").join(name);
        std::fs::create_dir_all(&voice_dir).map_err(|e| format!("create voice dir: {e}"))?;
        let emb_path = voice_dir.join("speaker.emb.txt");
        let emb_s: Vec<String> = emb.iter().map(|v| v.to_string()).collect();
        std::fs::write(&emb_path, emb_s.join(",")).map_err(|e| format!("write speaker.emb.txt: {e}"))?;

        Ok(())
    }
}

// Upstream VieNeu v3nano.py defaults.
const EULER_STEPS: usize = 16;
const CFG_SCALE: f32 = 3.0;

/// One N(0, 1) sample (Box-Muller).
fn standard_normal() -> f32 {
    let radius = (-2.0 * (1.0 - rand::random::<f32>()).ln()).sqrt();
    radius * (std::f32::consts::TAU * rand::random::<f32>()).cos()
}

/// Simple trim and fade helper
fn trim_and_fade(samples: Vec<f32>, sample_rate: u32) -> Vec<f32> {
    if samples.is_empty() {
        return samples;
    }

    // Find first and last non-silent samples (threshold ~0.01)
    let threshold = 0.01;
    let first = samples.iter().position(|&s| s.abs() > threshold).unwrap_or(0);
    let last = samples.iter().rposition(|&s| s.abs() > threshold).unwrap_or(samples.len() - 1);

    if first >= last {
        return vec![0.0; 100]; // fallback
    }

    let mut trimmed = samples[first..=last].to_vec();

    // Apply short fade in/out (10ms)
    let fade_len = (sample_rate as f32 * 0.01) as usize;
    let fade_len = fade_len.min(trimmed.len() / 2);

    for i in 0..fade_len {
        let gain = i as f32 / fade_len as f32;
        trimmed[i] *= gain;
        let rev_i = trimmed.len() - 1 - i;
        trimmed[rev_i] *= gain;
    }

    trimmed
}

/// Nano voice pack (style tokens instead of ref_codes)
#[derive(Clone)]
pub struct NanoVoicePack {
    pub style_tokens: Vec<f32>,  // [50, 256] flattened
    pub speaker_emb: Option<[f32; 192]>,
}

/// Load .npz file into HashMap (keys without the `.npy` suffix, f32 only).
/// Same approach as vieneu-core's `Heads::from_npz`; replaced npyz, whose
/// old-zip >= time 0.1 chain is vulnerable (audit finding #1).
fn load_npz(data: &[u8]) -> Result<std::collections::HashMap<String, Vec<f32>>, String> {
    let mut z = zip::ZipArchive::new(std::io::Cursor::new(data))
        .map_err(|e| format!("npz reader: {e}"))?;
    let mut map = std::collections::HashMap::new();
    for i in 0..z.len() {
        let mut m = z.by_index(i).map_err(|e| format!("npz entry {i}: {e}"))?;
        if m.is_dir() {
            continue;
        }
        let name = m.name().to_string();
        let mut bytes = Vec::with_capacity(m.size() as usize);
        std::io::Read::read_to_end(&mut m, &mut bytes)
            .map_err(|e| format!("npz {name} read: {e}"))?;
        let vec = crate::backbone::parse_npy_f32(&bytes)
            .map_err(|e| format!("npz {name}: {e}"))?;
        map.insert(name.strip_suffix(".npy").unwrap_or(&name).to_string(), vec);
    }
    Ok(map)
}

/// Load ONNX session from file
fn load_session(ort: &OrtEnv, path: &Path) -> Result<ort::session::Session, String> {
    ort.session_builder()
        .map_err(|e| format!("session builder: {e}"))?
        .commit_from_file(path)
        .map_err(|e| format!("load model {}: {e}", path.display()))
}

/// Load nano voice pack (style_tokens from constants.npz null_style, speaker_emb from speaker.emb.txt)
pub fn load_nano_voice_pack(voice_dir: &Path, default_style_tokens: &[f32]) -> Result<NanoVoicePack, String> {
    // Use default style tokens from constants.npz (null_style)
    let style_tokens = default_style_tokens.to_vec();
    if style_tokens.len() != 50 * 256 {
        return Err(format!("invalid default style tokens length: expected 12800, got {}", style_tokens.len()));
    }

    // Read speaker embedding if available
    let speaker_emb = if voice_dir.join("speaker.emb.txt").exists() {
        let emb_path = voice_dir.join("speaker.emb.txt");
        let emb_str = std::fs::read_to_string(&emb_path)
            .map_err(|e| format!("read speaker.emb.txt: {e}"))?;
        let vals: Vec<f32> = emb_str
            .split(',')
            .filter_map(|s| s.trim().parse().ok())
            .collect();
        if vals.len() == 192 {
            let mut arr = [0.0f32; 192];
            arr.copy_from_slice(&vals);
            Some(arr)
        } else {
            None
        }
    } else {
        None
    };

    Ok(NanoVoicePack { style_tokens, speaker_emb })
}

#[cfg(test)]
mod npz_tests {
    use super::*;
    use std::io::Write as _;

    /// Minimal numpy v1 npy frame: little-endian `<f4` payload (np.savez default).
    fn npy_f32(vals: &[f32]) -> Vec<u8> {
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        let mut hdr = format!(
            "{{'descr': '<f4', 'fortran_order': False, 'shape': ({},), }}",
            vals.len()
        );
        while (10 + hdr.len() + 1) % 8 != 0 {
            hdr.push(' ');
        }
        hdr.push('\n');
        out.extend((hdr.len() as u16).to_le_bytes());
        out.extend(hdr.as_bytes());
        out.extend(vals.iter().flat_map(|v| v.to_le_bytes()));
        out
    }

    #[test]
    fn flow_noise_is_standard_normal() {
        let v: Vec<f32> = (0..100_000).map(|_| standard_normal()).collect();
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / v.len() as f32;
        assert!(mean.abs() < 0.02 && (var - 1.0).abs() < 0.05, "mean {mean}, var {var}");
    }

    #[test]
    fn load_npz_maps_members_and_skips_dirs() {
        let mut buf = std::io::Cursor::new(Vec::new());
        {
            use std::io::Write as _;
            let mut zw = zip::ZipWriter::new(&mut buf);
            let opts = zip::write::SimpleFileOptions::default();
            zw.add_directory("d", opts.clone()).unwrap();
            zw.start_file("null_spk.npy", opts).unwrap();
            zw.write_all(&npy_f32(&[1.0, 2.5])).unwrap();
            zw.finish().unwrap();
        }
        let map = load_npz(&buf.into_inner()).unwrap();
        assert_eq!(map.get("null_spk"), Some(&vec![1.0, 2.5]));
        assert_eq!(map.len(), 1);
    }

    #[test]
    fn load_npz_rejects_bad_members() {
        let mut buf = std::io::Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut buf);
            zw.start_file("broken.npy", zip::write::SimpleFileOptions::default()).unwrap();
            zw.write_all(b"not-npy").unwrap();
            zw.finish().unwrap();
        }
        assert!(load_npz(&buf.into_inner()).is_err());
    }
}
