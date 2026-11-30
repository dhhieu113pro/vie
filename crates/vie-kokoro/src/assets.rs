//! Raw voice styles and the phoneme vocabulary for Kokoro-82M v1.0.
//!
//! Voices ship as one raw little-endian f32 file per voice
//! (`voices/<id>.bin`, 510 rows × 256 floats), the same layout upstream
//! `Cuongyd196/cit-voice-studio` downloads. No zip, no NPY parsing.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

/// Kokoro-82M output rate.
pub const SAMPLE_RATE: u32 = 24_000;
/// Hard limit on phonemes per graph run (`input_ids` width minus the two pads).
pub const MAX_PHONEME_LENGTH: usize = 510;
/// Width of one style row, and of the `style` graph input.
pub const STYLE_DIM: usize = 256;

/// Voices in the base pack: every v1.0 voice whose id does not start with `j`
/// (Japanese) or `z` (Chinese), which need the misaki ja/zh dictionaries.
/// The first letter is the language, the second the gender.
pub const VOICES: [&str; 41] = [
    "af_alloy",
    "af_aoede",
    "af_bella",
    "af_heart",
    "af_jessica",
    "af_kore",
    "af_nicole",
    "af_nova",
    "af_river",
    "af_sarah",
    "af_sky",
    "am_adam",
    "am_echo",
    "am_eric",
    "am_fenrir",
    "am_liam",
    "am_michael",
    "am_onyx",
    "am_puck",
    "am_santa",
    "bf_alice",
    "bf_emma",
    "bf_isabella",
    "bf_lily",
    "bm_daniel",
    "bm_fable",
    "bm_george",
    "bm_lewis",
    "ef_dora",
    "em_alex",
    "em_santa",
    "ff_siwis",
    "hf_alpha",
    "hf_beta",
    "hm_omega",
    "hm_psi",
    "if_sara",
    "im_nicola",
    "pf_dora",
    "pm_alex",
    "pm_santa",
];

/// Reads every `voices/<name>.bin` under `dir` into row-major f32.
///
/// Unknown files are skipped; a `.bin` whose length is not a whole number of
/// style rows is an error (a truncated download must not silently degrade).
pub fn load_voices(dir: &Path) -> Result<BTreeMap<String, Vec<f32>>, String> {
    let voices_dir = dir.join("voices");
    let entries = match fs::read_dir(&voices_dir) {
        Ok(entries) => entries,
        Err(_) => return Ok(BTreeMap::new()),
    };
    let mut out = BTreeMap::new();
    for entry in entries {
        let path = entry
            .map_err(|e| format!("read {}: {e}", voices_dir.display()))?
            .path();
        if path.extension().and_then(|e| e.to_str()) != Some("bin") {
            continue;
        }
        let name = match path.file_stem().and_then(|s| s.to_str()) {
            Some(name) => name.to_owned(),
            None => continue,
        };
        let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let floats = decode_voice(&bytes).map_err(|error| format!("{}: {error}", path.display()))?;
        out.insert(name, floats);
    }
    Ok(out)
}

/// Decode the little-endian f32 rows in a voice file.
pub fn decode_voice(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let row_bytes = STYLE_DIM * 4;
    if bytes.is_empty() || !bytes.len().is_multiple_of(row_bytes) {
        return Err(format!(
            "{} bytes is not a whole number of {STYLE_DIM}-float style rows",
            bytes.len()
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// Select the style row for a phoneme count.
pub fn style_for_length(data: &[f32], n: usize) -> Option<&[f32]> {
    let rows = data.len() / STYLE_DIM;
    if rows == 0 {
        return None;
    }
    let row = n.max(1).min(rows) - 1;
    Some(&data[row * STYLE_DIM..(row + 1) * STYLE_DIM])
}

/// Style row for `voice` at `n` phonemes: `min(n, rows) - 1`, as Kokoro does.
pub fn voice_style(
    voices: &BTreeMap<String, Vec<f32>>,
    voice: &str,
    n: usize,
) -> Result<Vec<f32>, String> {
    let data = voices.get(voice).ok_or_else(|| {
        format!(
            "unknown voice `{voice}`; available: {}",
            voices.keys().cloned().collect::<Vec<_>>().join(", ")
        )
    })?;
    style_for_length(data, n)
        .map(<[f32]>::to_vec)
        .ok_or_else(|| format!("voice `{voice}` has no style rows"))
}

/// Phoneme character → token id, vendored from the pinned HF repo's
/// `tokenizer.json` (`model.vocab`). `$` is the pad/boundary id 0.
pub fn load_vocab() -> HashMap<char, i64> {
    let raw: serde_json::Value = serde_json::from_str(include_str!("../assets/vocab.json"))
        .expect("vendored vocab.json parses");
    let mut vocab = HashMap::new();
    if let Some(map) = raw["vocab"].as_object() {
        for (k, v) in map {
            let mut chars = k.chars();
            if let (Some(c), None) = (chars.next(), chars.next()) {
                if let Some(id) = v.as_i64() {
                    vocab.insert(c, id);
                }
            }
        }
    }
    vocab
}
