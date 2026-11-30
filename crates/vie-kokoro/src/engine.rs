//! Kokoro-82M ONNX inference. Graph I/O follows the pinned HF repo's README:
//! `input_ids` `[1, N+2]` int64 with `$` pad ids at both ends, `style`
//! `[1, 256]` f32, `speed` `[1]` f32 → output 0 is mono f32 audio.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use ort::session::builder::SessionBuilder;
use ort::session::Session;
use ort::value::Tensor;
use vie_runtime::OrtEnv;

use crate::assets;
use crate::text;

pub const DEFAULT_VOICE: &str = "af_heart";
pub const DEFAULT_LANG: &str = "en-us";
pub const DEFAULT_SPEED: f32 = 1.0;
pub const MIN_SPEED: f32 = 0.5;
pub const MAX_SPEED: f32 = 2.0;
/// Silence between chunks, in seconds (0.1 s = 2400 samples at 24 kHz).
pub const SILENCE_BETWEEN_CHUNKS_S: f32 = 0.1;
/// Samples below this amplitude at the edges count as generated padding.
const EDGE_EPS: f32 = 1e-3;

/// Every Kokoro voice is single-language. When the caller supplies no
/// language, infer it from the voice prefix so Spanish voices read Spanish.
/// Unknown prefixes keep the engine default instead of failing.
pub fn inferred_lang(voice: Option<&str>) -> Option<&'static str> {
    match voice?.split('_').next()? {
        "af" | "am" => Some("en-us"),
        "bf" | "bm" => Some("en-gb"),
        "ef" | "em" => Some("es"),
        _ => None,
    }
}

/// Native Kokoro engine. Build with [`KokoroEngine::load`].
pub struct KokoroEngine {
    session: Option<Session>,
    voices: BTreeMap<String, Vec<f32>>,
    vocab: HashMap<char, i64>,
    tokens_input: String,
}

/// Trim near-silence at both ends, always keeping at least one sample.
pub fn trim_silence(wav: &[f32]) -> Vec<f32> {
    if wav.is_empty() {
        return Vec::new();
    }
    let first = wav.iter().position(|s| s.abs() > EDGE_EPS).unwrap_or(0);
    let last = wav
        .iter()
        .rposition(|s| s.abs() > EDGE_EPS)
        .unwrap_or(first);
    wav[first..=last].to_vec()
}

/// Build the three graph inputs for one chunk. Public for fixture tests.
pub fn build_inputs(
    voices: &BTreeMap<String, Vec<f32>>,
    voice: &str,
    ids: &[i64],
    speed: f32,
) -> Result<(Vec<i64>, Vec<f32>, f32), String> {
    let style = assets::voice_style(voices, voice, ids.len())?;
    let mut tokens = Vec::with_capacity(ids.len() + 2);
    tokens.push(0);
    tokens.extend_from_slice(ids);
    tokens.push(0);
    Ok((tokens, style, speed))
}

impl KokoroEngine {
    /// Construct an unloaded engine for validation-path tests (no ORT needed).
    pub fn new_for_tests() -> Self {
        Self {
            session: None,
            voices: BTreeMap::new(),
            vocab: assets::load_vocab(),
            tokens_input: "input_ids".to_string(),
        }
    }

    /// Load the ONNX graph and all available voice style files from `model_dir`.
    pub fn load(model_dir: &Path, ort: &OrtEnv) -> Result<Self, String> {
        let voices = assets::load_voices(model_dir)?;
        let session = SessionBuilder::new(ort.environment())
            .map_err(|e| format!("kokoro session builder: {e}"))?
            .commit_from_file(model_dir.join("onnx/model.onnx"))
            .map_err(|e| format!("load kokoro model: {e}"))?;
        let tokens_input = session
            .inputs()
            .iter()
            .find(|i| i.name() == "input_ids" || i.name() == "tokens")
            .map(|i| i.name().to_owned())
            .ok_or_else(|| {
                format!(
                    "kokoro graph has no `input_ids`/`tokens` input; found: {}",
                    session
                        .inputs()
                        .iter()
                        .map(|i| i.name())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })?;
        Ok(Self {
            session: Some(session),
            voices,
            vocab: assets::load_vocab(),
            tokens_input,
        })
    }

    /// Synthesize `text` into 24 kHz mono f32 samples.
    pub fn synthesize(
        &mut self,
        text: &str,
        voice: Option<&str>,
        lang: Option<&str>,
        speed: f32,
    ) -> Result<Vec<f32>, String> {
        if !speed.is_finite() || speed < MIN_SPEED || speed > MAX_SPEED {
            return Err(format!(
                "speed must be between {MIN_SPEED} and {MAX_SPEED}, got {speed}"
            ));
        }
        let voice = voice.unwrap_or(DEFAULT_VOICE);
        let lang = lang
            .or_else(|| inferred_lang(Some(voice)))
            .unwrap_or(DEFAULT_LANG);
        let phonemes = text::phonemize(text, lang)?;
        if phonemes.is_empty() {
            return Ok(Vec::new());
        }
        if !self.voices.contains_key(voice) {
            return Err(format!(
                "voice `{voice}` is not loaded; {} voices available",
                self.voices.len()
            ));
        }
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| "kokoro model is not loaded".to_string())?;
        let chunks = text::chunks_for_engine(&phonemes);
        let silence = (SILENCE_BETWEEN_CHUNKS_S * assets::SAMPLE_RATE as f32) as usize;
        let mut out = Vec::new();
        for (i, chunk) in chunks.iter().enumerate() {
            let ids = text::tokenize(chunk, &self.vocab);
            if ids.is_empty() {
                continue;
            }
            let (tokens, style, speed_value) = build_inputs(&self.voices, voice, &ids, speed)?;
            let ids_tensor = Tensor::from_array(([1usize, tokens.len()], tokens))
                .map_err(|e| format!("input_ids tensor: {e}"))?;
            let style_tensor = Tensor::from_array(([1usize, assets::STYLE_DIM], style))
                .map_err(|e| format!("style tensor: {e}"))?;
            let speed_tensor = Tensor::from_array(([1usize], vec![speed_value]))
                .map_err(|e| format!("speed tensor: {e}"))?;
            let outputs = session
                .run(ort::inputs![
                    self.tokens_input.as_str() => &ids_tensor,
                    "style" => &style_tensor,
                    "speed" => &speed_tensor
                ])
                .map_err(|e| format!("kokoro inference: {e}"))?;
            let (_, audio) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("extract kokoro audio: {e}"))?;
            if i > 0 {
                out.resize(out.len() + silence, 0.0);
            }
            out.extend_from_slice(&trim_silence(audio));
        }
        Ok(out)
    }

    /// Kokoro-82M output rate.
    pub fn sample_rate(&self) -> u32 {
        assets::SAMPLE_RATE
    }

    /// Voices whose style files were present at load time.
    pub fn voices(&self) -> Vec<String> {
        self.voices.keys().cloned().collect()
    }
}
