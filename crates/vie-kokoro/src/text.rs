//! Grapheme-to-phoneme and phoneme chunking for Kokoro.
//!
//! Upstream `cit-voice-studio` phonemizes with espeak-ng (via `phonemizer`) in
//! Python. This port uses `misaki-rs`, the pure-Rust port of the misaki G2P
//! Kokoro was trained with, with its espeak fallback feature off — so no GPL
//! add-on and no C dependency. Words misaki does not know come back as its
//! `❓` marker, which is not in the vocab and is therefore dropped.

use std::collections::HashMap;
use std::sync::OnceLock;

use misaki_rs::{Language, G2P};

use crate::assets::MAX_PHONEME_LENGTH;

/// Languages this slice can read. Each voice is single-language, so a missing
/// `lang` is inferred from the voice prefix; an explicit one selects the
/// phonemizer (and, for English, the accent rules).
pub const LANGUAGES: [&str; 4] = ["en", "en-us", "en-gb", "es"];

fn g2p_for(lang: &str) -> Result<&'static G2P, String> {
    static US: OnceLock<G2P> = OnceLock::new();
    static GB: OnceLock<G2P> = OnceLock::new();
    match lang {
        // `G2P::new` builds the lexicon (~2 s), so each language is built once.
        "en" | "en-us" => Ok(US.get_or_init(|| G2P::new(Language::EnglishUS))),
        "en-gb" => Ok(GB.get_or_init(|| G2P::new(Language::EnglishGB))),
        other => Err(format!(
            "unsupported language `{other}`; supported: {}",
            LANGUAGES.join(", ")
        )),
    }
}

/// Phonemize `text` for `lang`, with all whitespace runs collapsed to one space.
pub fn phonemize(text: &str, lang: &str) -> Result<String, String> {
    if lang == "es" {
        return Ok(crate::es::phonemize(text));
    }
    let (raw, _) = g2p_for(lang)?
        .g2p(text)
        .map_err(|e| format!("phonemize: {e}"))?;
    Ok(raw.split_whitespace().collect::<Vec<_>>().join(" "))
}

/// Map phonemes to token ids, dropping anything not in the vocab (including
/// the OOV marker). No padding — the engine adds the boundary ids.
pub fn tokenize(phonemes: &str, vocab: &HashMap<char, i64>) -> Vec<i64> {
    phonemes
        .chars()
        .filter_map(|c| vocab.get(&c).copied())
        .collect()
}

/// Split phonemes into runs of at most `max` chars, preferring a sentence end
/// then a space in the second half of the window; hard-splits only when neither
/// exists. Chunks are trimmed and empty chunks are dropped.
pub fn chunk_phonemes(phonemes: &str, max: usize) -> Vec<String> {
    let max = max.max(1);
    let chars: Vec<char> = phonemes.chars().collect();
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < chars.len() {
        let end = if chars.len() - start <= max {
            chars.len()
        } else {
            start + max
        };
        let cut = if end == chars.len() {
            end
        } else {
            let halfway = start + max / 2;
            let sentence = (halfway..end)
                .rev()
                .find(|&i| matches!(chars[i], '.' | '!' | '?'));
            match sentence {
                Some(i) => i + 1,
                None => (halfway..end)
                    .rev()
                    .find(|&i| chars[i] == ' ')
                    .unwrap_or(end),
            }
        };
        let chunk: String = chars[start..cut].iter().collect();
        let chunk = chunk.trim();
        if !chunk.is_empty() {
            chunks.push(chunk.to_owned());
        }
        start = cut;
    }
    chunks
}

/// The chunker the engine uses: [`chunk_phonemes`] at Kokoro's graph limit.
pub fn chunks_for_engine(phonemes: &str) -> Vec<String> {
    chunk_phonemes(phonemes, MAX_PHONEME_LENGTH)
}
