//! Rust text and voice preprocessing for Kokoro in the browser.
#![cfg(target_arch = "wasm32")]

use js_sys::{Array, BigInt64Array};
use vieneu_kokoro::{assets, text};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn kokoro_tokens(value: &str, language: &str) -> Result<Array, JsError> {
    let phonemes = text::phonemize(value, language).map_err(|error| JsError::new(&error))?;
    let vocab = assets::load_vocab();
    let chunks = Array::new();
    for chunk in text::chunks_for_engine(&phonemes) {
        let mut tokens = text::tokenize(&chunk, &vocab);
        if !tokens.is_empty() {
            tokens.insert(0, 0);
            tokens.push(0);
            chunks.push(&BigInt64Array::from(tokens.as_slice()));
        }
    }
    if chunks.length() == 0 {
        return Err(JsError::new("No speakable text"));
    }
    Ok(chunks)
}

#[wasm_bindgen]
pub struct KokoroVoice(Vec<f32>);

#[wasm_bindgen]
impl KokoroVoice {
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: &[u8]) -> Result<KokoroVoice, JsError> {
        let style = assets::decode_voice(bytes).map_err(|error| JsError::new(&error))?;
        Ok(Self(style))
    }

    pub fn style(&self, phoneme_count: usize) -> Vec<f32> {
        // The constructor requires at least one complete style row.
        assets::style_for_length(&self.0, phoneme_count)
            .expect("validated voice")
            .to_vec()
    }
}
