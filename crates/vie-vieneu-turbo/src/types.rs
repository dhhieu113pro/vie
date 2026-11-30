//! Shared engine types (`INVENTORY.md` §Rust types). Values are pinned to
//! `models/vieneu_turbo/config.json` (§Prompt item 7).

use std::path::{Path, PathBuf};

use tokenizers::Tokenizer;

/// Parsed voice pack from a gguf/voices dir (§Voice equality; `models/voices/`).
#[derive(Debug)]
pub struct VoicePack {
    /// Reference-audio frames — one per line of `ref_codes.txt`, 16 codes each.
    pub codes: Vec<[i64; 16]>,
    /// 192-d speaker embedding (`speaker.emb.txt`).
    pub emb: [f32; 192],
    /// Source dir recorded for debugging/meta display (§Rust types, Task 9).
    pub dir: PathBuf,
}

/// §Prompt content a builder needs: the tokenizer plus the config ids.
pub struct Inventory {
    /// Directory the tokenizer/config came from — the heads npz lives here too.
    pub models_dir: PathBuf,
    /// `models/vieneu_turbo/tokenizer.json` (`onnx_runtime_lite.py:138-139`).
    pub tokenizer: Tokenizer,
    /// `default_style_token_id` = 16 ("tu_nhien"; style deprecated/ignored).
    pub style_id: i64,
    /// `speech_generation_start_token_id` = 5 (`sgs`; §Prompt item 7).
    pub speech_generation_start: i64,
    /// `speech_generation_end_token_id` = 6 — the EOS the loop stops on.
    pub speech_generation_end: i64,
    pub text_prompt_start: i64,
    pub text_prompt_end: i64,
    pub audio_ref_slot: i64,
    pub audio_pad: i64,
}

impl Inventory {
    /// Loads tokenizer + prompt ids from a `vieneu_turbo`-style models dir.
    pub fn from_models_dir(dir: &Path) -> Result<Self, String> {
        let cfg: serde_json::Value = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("{}: {e}", dir.join("config.json").display()))?
            .parse()
            .map_err(|e| format!("{}: {e}", dir.join("config.json").display()))?;
        let need = |key: &str| {
            cfg.get(key)
                .and_then(serde_json::Value::as_i64)
                .ok_or_else(|| format!("{} missing `{key}` (§Prompt)", dir.join("config.json").display()))
        };
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| format!("{}: {e}", dir.join("tokenizer.json").display()))?;
        Ok(Self {
            models_dir: dir.to_path_buf(),
            tokenizer,
            style_id: need("default_style_token_id")?,
            speech_generation_start: need("speech_generation_start_token_id")?,
            speech_generation_end: need("speech_generation_end_token_id")?,
            text_prompt_start: need("text_prompt_start_token_id")?,
            text_prompt_end: need("text_prompt_end_token_id")?,
            audio_ref_slot: need("audio_ref_slot_token_id")?,
            audio_pad: need("audio_pad_token_id")?,
        })
    }
}
