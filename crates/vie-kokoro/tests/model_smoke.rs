//! Real-model smoke test. Runs only when a Kokoro model dir and the ORT dylib
//! are provided; CI and normal `cargo test` skip it.

use std::path::Path;

use vieneu_kokoro::KokoroEngine;

#[test]
fn synthesizes_english_with_real_model() {
    let Ok(dir) = std::env::var("KOKORO_MODEL_DIR") else {
        println!("skip: KOKORO_MODEL_DIR not set");
        return;
    };
    let dir = Path::new(&dir);
    if !dir.join("onnx/model.onnx").exists() || !dir.join("voices/af_heart.bin").exists() {
        println!("skip: model files incomplete at {}", dir.display());
        return;
    }
    if std::env::var("ORT_DYLIB_PATH").is_err() {
        println!("skip: ORT_DYLIB_PATH not set");
        return;
    }
    let ort = vie_runtime::OrtEnv::from_env().expect("ORT init");
    let mut engine = KokoroEngine::load(dir, &ort).expect("load");
    let wav = engine
        .synthesize("Hello world.", Some("af_heart"), None, 1.0)
        .expect("synth");
    assert!(!wav.is_empty());
    assert!(wav.iter().all(|s| s.is_finite()));
    assert_eq!(engine.sample_rate(), 24_000);
}
