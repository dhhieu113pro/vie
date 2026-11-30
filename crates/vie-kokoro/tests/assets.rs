use std::fs;
use std::path::PathBuf;

use vieneu_kokoro::assets::{
    load_vocab, load_voices, voice_style, MAX_PHONEME_LENGTH, SAMPLE_RATE, STYLE_DIM,
};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("kokoro-assets-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("voices")).unwrap();
    dir
}

/// Write a raw little-endian f32 voice file: `rows` rows of `STYLE_DIM` floats.
fn write_voice(dir: &PathBuf, name: &str, rows: usize, start: f32) {
    let mut bytes = Vec::with_capacity(rows * STYLE_DIM * 4);
    for r in 0..rows {
        for c in 0..STYLE_DIM {
            bytes.extend_from_slice(&(start + r as f32 * 1000.0 + c as f32).to_le_bytes());
        }
    }
    fs::write(dir.join("voices").join(format!("{name}.bin")), bytes).unwrap();
}

#[test]
fn loads_every_bin_voice_and_skips_other_files() {
    let dir = temp_dir("voices");
    write_voice(&dir, "v1", 2, 0.0);
    write_voice(&dir, "v2", 2, 5000.0);
    fs::write(dir.join("voices/notes.txt"), "not a voice").unwrap();

    let voices = load_voices(&dir).unwrap();
    assert_eq!(
        voices.keys().cloned().collect::<Vec<_>>(),
        vec!["v1".to_string(), "v2".to_string()]
    );
    assert_eq!(voices["v1"].len(), 2 * STYLE_DIM);
    assert_eq!(voices["v1"][0], 0.0);
    assert_eq!(voices["v1"][1], 1.0);
    assert_eq!(voices["v1"][STYLE_DIM], 1000.0);
    assert_eq!(voices["v2"][0], 5000.0);

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn rejects_voice_file_with_bad_length_and_empty_dir() {
    let dir = temp_dir("badlen");
    fs::write(dir.join("voices/short.bin"), vec![0u8; STYLE_DIM * 4 - 4]).unwrap();
    let err = load_voices(&dir).unwrap_err();
    assert!(err.contains("short"), "error should name the file: {err}");
    fs::remove_dir_all(dir).unwrap();

    let dir = temp_dir("empty");
    assert!(load_voices(&dir).unwrap().is_empty());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn vocab_has_pad_zero_and_phoneme_ids() {
    let vocab = load_vocab();
    assert_eq!(vocab.len(), 115);
    assert_eq!(vocab[&'$'], 0);
    assert_eq!(vocab[&'a'], 43);
    assert!(vocab.values().all(|&id| id >= 0));
    assert!(!vocab.contains_key(&'❓'));
}

#[test]
fn voice_style_clamps_row_and_rejects_unknown_voice() {
    let dir = temp_dir("style");
    write_voice(&dir, "v1", 2, 0.0);
    let voices = load_voices(&dir).unwrap();

    let first = voice_style(&voices, "v1", 1).unwrap();
    assert_eq!(first.len(), STYLE_DIM);
    assert_eq!(first[0], 0.0);
    assert_eq!(first[1], 1.0);

    let second = voice_style(&voices, "v1", 2).unwrap();
    assert_eq!(second[0], 1000.0);

    let clamped = voice_style(&voices, "v1", 3).unwrap();
    assert_eq!(clamped, second);

    assert!(voice_style(&voices, "nope", 1).is_err());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn constants_match_kokoro_v1() {
    assert_eq!(SAMPLE_RATE, 24_000);
    assert_eq!(MAX_PHONEME_LENGTH, 510);
    assert_eq!(STYLE_DIM, 256);
}
