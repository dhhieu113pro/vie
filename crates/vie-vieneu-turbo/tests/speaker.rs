//! Task 5: speaker.rs — xvector ONNX session (`onnx_extractor.py` port):
//! mono (≤ 30 s cap @ source sr) → speaker_fbank (mean-normed 16 kHz fbank)
//! → graph "input" (1,T,80) → "output" (1,192).

use vie_vieneu_turbo::speaker::SpeakerSession;

fn repo_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn embed_battery01() {
    if std::env::var_os("ORT_DYLIB_PATH").is_none() {
        // SAFETY: single-threaded test binary; ort reads this var once at init.
        std::env::set_var(
            "ORT_DYLIB_PATH",
            vieneu_platform::ort_dylib_path(&repo_root()),
        );
    }
    let ort = vie_vieneu_turbo::OrtEnv::from_env().unwrap();
    let path = repo_root().join("models/vieneu_turbo/speaker_encoder.onnx");
    let sess = SpeakerSession::load(&path, &ort).expect("speaker load");
    let (wav, sr) = vie_vieneu_turbo::audio::read_wav_mono(
        &repo_root().join("crates/vie-vieneu-turbo/tests/fixtures/battery-01/out.wav"),
    )
    .unwrap();
    let mut sess = sess; let emb = sess.embed(&wav, sr).expect("embed");
    assert_eq!(emb.len(), 192);
    assert!(emb.iter().all(|x| x.is_finite()));
    // emb.any() semantics (inference_v3_turbo.py:156-158): at least one |x| > 1e-10
    assert!(emb.iter().any(|x| x.abs() > 1e-10));
}
