//! Tokenizer + prompt assembly — `INVENTORY.md` §Prompt, ported from the
//! pinned SDK (`onnx_runtime_lite.py:282-302`, `prompt_v3_turbo.py:5-27`) and
//! `vieneu_utils/phonemize_text.py:122-153` for the emotion-cue wrapper.

use std::path::Path;

use vieneu_g2p::{phonemize, punc_norm};

use crate::types::{Inventory, VoicePack};

/// Prompt token layout, §Prompt: flattened `rows[:, 0]` — text ids over the
/// phonemes, then one `audio_ref_slot` id per reference frame.
pub struct Prompt {
    pub ids: Vec<i64>,
    /// The full (T, 17) int64 grid (`_build_rows`, §Prompt 2-4): ch0 ids +
    /// channels 1..16 (audio_pad for text rows, ref codes for ref rows).
    /// `prefill` embeds these rows into `inputs_embeds` (Task 10, §Prompt 5).
    pub rows: Vec<[i64; 17]>,
    /// The 192-d speaker embedding the rows' anchor embeds with (`§Prompt 6`).
    pub spk_emb: [f32; 192],
}

/// `phonemize_text_with_emotions` (`phonemize_text.py:122-153`): bracketed
/// non-verbal cues become `<|emotion_k|>` tokens instead of spoken words.
pub fn phonemize_with_emotions(text: &str, dict_path: &Path) -> Result<String, String> {
    if !text.contains('[') && !text.contains("<|emotion_") {
        return phonemize(text, dict_path, true);
    }
    let mut out = String::new();
    for (is_tag, part) in split_emotion_parts(text) {
        if is_tag {
            if let Some(tok) = emotion_tag_token(&part) {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(&tok);
                continue;
            }
        }
        // Fragment between cues: punc_norm OFF so no "." is forced mid-sentence
        // (`phonemize_text.py:140-143`; the chunk gets it once at the end).
        if part.trim().is_empty() {
            continue;
        }
        let ph = phonemize(&part, dict_path, false)?;
        if ph.is_empty() {
            continue;
        }
        if out.is_empty() {
            out = ph;
        } else if is_attaching_punct(ph.chars().next().unwrap()) {
            out.push_str(&ph);
        } else {
            out.push(' ');
            out.push_str(&ph);
        }
    }
    punc_norm(&out)
}

/// §Prompt 3-4 via `onnx_runtime_lite.py:290-302`: `[style_id, tps]` + tokenizer
/// ids over `phonemes` (`add_special_tokens=False`) + `[tpe]`, then one
/// `audio_ref_slot` id per reference-code frame. Channels 1..16 (the ref codes
/// proper) are assembled with embeddings at prefill (Task 10), not here.
pub fn build_prompt(phonemes: &str, voice: &VoicePack, inv: &Inventory) -> Result<Prompt, String> {
    let enc = inv
        .tokenizer
        .encode(phonemes, false)
        .map_err(|e| format!("tokenizer encode: {e}"))?;
    let mut ids = Vec::with_capacity(2 + enc.get_ids().len() + 1 + voice.codes.len());
    ids.push(inv.style_id);
    ids.push(inv.text_prompt_start);
    ids.extend(enc.get_ids().iter().map(|&id| id as i64));
    ids.push(inv.text_prompt_end);
    let t_text = ids.len();
    ids.extend(std::iter::repeat_n(inv.audio_ref_slot, voice.codes.len()));
    // `_build_rows` (`onnx_runtime_lite.py:280-302`): all audio channels init
    // `audio_pad`; ch0 carries the text ids; ref rows carry the codes in ch1..16.
    let mut rows = Vec::with_capacity(ids.len());
    for &id in &ids[..t_text] {
        let mut r = [inv.audio_pad; 17];
        r[0] = id;
        rows.push(r);
    }
    for frame in &voice.codes {
        let mut r = [inv.audio_pad; 17];
        r[0] = inv.audio_ref_slot;
        r[1..17].copy_from_slice(frame);
        rows.push(r);
    }
    Ok(Prompt { ids, rows, spk_emb: voice.emb })
}

// ---------------------------------------------------------------------------
// Emotion-cue machinery (phonemize_text.py:31-54, split = :37)
// ---------------------------------------------------------------------------

// Punctuation that stays attached to the previous cue token
// (`phonemize_text.py:38-40 _ATTACHING_PUNCT`).
fn is_attaching_punct(c: char) -> bool {
    matches!(
        c,
        '.' | ',' | '!' | '?' | ';' | ':' | '…' | ')' | ']' | '}' | '"' | '\'' | '’' | '”'
    )
}

// Log-lowercased cue keys that map to `<|emotion_k|>` (`phonemize_text.py:31-35`).
fn emotion_k(inner: &str) -> Option<u8> {
    match inner {
        "chuckle" | "cười" | "cuoi" => Some(1),
        "sigh" | "thở dài" | "tho dai" => Some(2),
        "clear throat" | "hắng giọng" | "hang giong" => Some(3),
        _ => None,
    }
}

// `_emotion_tag_token` (`phonemize_text.py:43-54`).
fn emotion_tag_token(tag: &str) -> Option<String> {
    let t = tag.trim();
    if t.starts_with("<|") {
        return Some(t.to_owned()); // already an explicit emotion token
    }
    // Drop the surrounding `[ ]`.
    let inner = t.strip_suffix(']')?.strip_prefix('[')?.trim().to_lowercase();
    emotion_k(&inner).map(|k| format!("<|emotion_{k}|>"))
}

// The `_EMOTION_SPLIT_RE` capture walk (`phonemize_text.py:37`), tag-first:
// parts alternate text/tag like `re.split`'s output; text parts may be empty.
fn split_emotion_parts(text: &str) -> Vec<(bool, String)> {
    let cs: Vec<char> = text.chars().collect();
    let mut parts: Vec<(bool, String)> = Vec::new();
    let mut cur = String::new();
    let mut i = 0;
    while i < cs.len() {
        let end = if cs[i] == '<' {
            emotion_token_end(&cs, i)
        } else {
            None
        };
        if let Some(end) = end {
            parts.push((false, std::mem::take(&mut cur)));
            parts.push((true, cs[i..end].iter().collect()));
            i = end;
        } else if cs[i] == '[' {
            if let Some(close) = cs[i + 1..].iter().position(|&c| c == ']').map(|p| i + 1 + p) {
                parts.push((false, std::mem::take(&mut cur)));
                parts.push((true, cs[i..=close].iter().collect()));
                i = close + 1;
            } else {
                cur.push(cs[i]);
                i += 1;
            }
        } else {
            cur.push(cs[i]);
            i += 1;
        }
    }
    parts.push((false, cur));
    parts
}

// Matches `<|emotion_<digits>|>` at `i`; returns the end index (exclusive).
fn emotion_token_end(cs: &[char], i: usize) -> Option<usize> {
    let open: &[char] = &['<', '|', 'e', 'm', 'o', 't', 'i', 'o', 'n', '_'];
    if i + open.len() > cs.len() || cs[i..i + open.len()] != *open {
        return None;
    }
    let mut j = i + open.len();
    let digits_start = j;
    while j < cs.len() && cs[j].is_ascii_digit() {
        j += 1;
    }
    if j == digits_start || !cs[j..].starts_with(&['|', '>']) {
        return None;
    }
    Some(j + 2)
}
