//! Pure engine helpers (no ONNX session, no model weights).

use std::collections::BTreeMap;

use vieneu_kokoro::engine::{
    build_inputs, trim_silence, DEFAULT_SPEED, DEFAULT_VOICE, SILENCE_BETWEEN_CHUNKS_S,
};
use vieneu_kokoro::{assets, text};

#[test]
fn rejects_invalid_speed_before_anything_else() {
    let mut engine = vieneu_kokoro::KokoroEngine::new_for_tests();
    for speed in [0.4, 2.1, 0.0, f32::NAN] {
        let err = engine
            .synthesize("Hello", Some(DEFAULT_VOICE), None, speed)
            .unwrap_err();
        assert!(err.contains("speed"), "speed {speed}: {err}");
    }
    assert!(engine
        .synthesize("Hello", Some(DEFAULT_VOICE), None, DEFAULT_SPEED)
        .is_err());
}

#[test]
fn rejects_unknown_voice() {
    let mut engine = vieneu_kokoro::KokoroEngine::new_for_tests();
    let err = engine
        .synthesize("Hello", Some("nope"), None, DEFAULT_SPEED)
        .unwrap_err();
    assert!(err.contains("voice"), "error: {err}");
}

#[test]
fn empty_or_oov_text_short_circuits_without_session() {
    let mut engine = vieneu_kokoro::KokoroEngine::new_for_tests();
    assert!(engine
        .synthesize("", Some(DEFAULT_VOICE), None, DEFAULT_SPEED)
        .unwrap()
        .is_empty());
    assert!(engine
        .synthesize("   ", Some(DEFAULT_VOICE), None, DEFAULT_SPEED)
        .unwrap()
        .is_empty());
}

#[test]
fn trims_only_the_edges_and_keeps_at_least_one_sample() {
    let wave = vec![0.0, 0.0, 0.1, -0.2, 0.3, 0.0, 0.0];
    assert_eq!(trim_silence(&wave), vec![0.1, -0.2, 0.3]);
    assert_eq!(trim_silence(&[0.0, 0.0]), vec![0.0]);
    assert_eq!(trim_silence(&[]).len(), 0);
}

#[test]
fn graph_inputs_are_padded_and_style_is_selected_by_length() {
    let mut voices = BTreeMap::new();
    voices.insert("v".to_string(), vec![7.0; assets::STYLE_DIM * 2]);
    let ids = vec![1i64, 2, 3];
    let (tokens, style, speed) = build_inputs(&voices, "v", &ids, 1.25).unwrap();
    assert_eq!(tokens.len(), ids.len() + 2);
    assert_eq!(tokens[0], 0);
    assert_eq!(&tokens[1..4], &ids[..]);
    assert_eq!(tokens[4], 0);
    assert_eq!(style, vec![7.0; assets::STYLE_DIM]); // row min(3,2)-1 = 1
    assert_eq!(speed, 1.25);
    assert!(build_inputs(&voices, "missing", &ids, 1.0).is_err());
}

#[test]
fn spanish_voice_selects_spanish_without_explicit_language() {
    let mut engine = vieneu_kokoro::KokoroEngine::new_for_tests();
    // Spanish G2P discards punctuation-only text; the English G2P does not.
    // Reaching the empty-output path proves the voice prefix picked `es`.
    let out = engine
        .synthesize("¿?", Some("ef_dora"), None, DEFAULT_SPEED)
        .unwrap();
    assert!(out.is_empty());
    // An explicit language still wins over the voice default.
    assert!(engine
        .synthesize("Buenos días", Some("ef_dora"), Some("vi"), DEFAULT_SPEED)
        .is_err());
}

#[test]
fn validation_uses_real_g2p_but_no_session() {
    let mut engine = vieneu_kokoro::KokoroEngine::new_for_tests();
    // Phonemization succeeds, then loading voice/style fails — no session needed.
    let err = engine
        .synthesize("Hello world", Some(DEFAULT_VOICE), None, DEFAULT_SPEED)
        .unwrap_err();
    assert!(
        err.contains("voice") || err.contains("model"),
        "error: {err}"
    );
    let err = engine
        .synthesize("Hello", Some(DEFAULT_VOICE), Some("vi"), DEFAULT_SPEED)
        .unwrap_err();
    assert!(err.contains("language"), "error: {err}");
    assert_eq!(assets::SAMPLE_RATE, 24_000);
    assert_eq!(SILENCE_BETWEEN_CHUNKS_S, 0.1);
    assert_eq!(text::chunks_for_engine("hi").len(), 1);
}
