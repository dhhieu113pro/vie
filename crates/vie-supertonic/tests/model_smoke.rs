//! Smoke test with the real Supertonic 3 ONNX graphs. Skips when weights or dylib absent.

use std::path::Path;

use vieneu_supertonic::SupertonicEngine;

#[test]
fn synthesizes_vietnamese_with_real_models() {
    let models = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("manifest dir above crate root")
        .join("models/supertonic");
    let mut required: Vec<_> = ["duration_predictor", "text_encoder", "vector_estimator", "vocoder"]
        .iter()
        .map(|n| format!("onnx/{n}.onnx"))
        .collect();
    required.extend(["onnx/tts.json", "onnx/unicode_indexer.json"].iter().map(|s| s.to_string()));
    required.extend(
        ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"]
            .iter()
            .map(|v| format!("voice_styles/{v}.json")),
    );
    if required.iter().any(|f| !models.join(f).exists()) {
        println!("skip: models/supertonic incomplete");
        return;
    }
    if std::env::var("ORT_DYLIB_PATH").is_err() {
        println!("skip: ORT_DYLIB_PATH not set");
        return;
    }
    let ort = vie_runtime::OrtEnv::from_env().expect("ORT init");
    let mut engine = SupertonicEngine::load(&models, &ort).expect("load");
    for speed in [f32::MIN_POSITIVE, 2.01, f32::NAN] {
        let error = engine
            .synthesize("Xin chào.", Some("F1"), Some("vi"), speed, 42)
            .expect_err("invalid speed");
        assert!(error.contains("speed must be between 0.7 and 2.0"), "{error}");
    }
    let wav = engine
        .synthesize("Xin chào.", Some("F1"), Some("vi"), 1.05, 42)
        .expect("synth");
    assert!(!wav.is_empty());
    assert!(wav.iter().all(|s| s.is_finite()));
    assert_eq!(engine.sample_rate(), 44100);
}
