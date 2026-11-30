//! Task 6: enroll.rs — normative `prepare_reference` order
//! (inference_v3_turbo.py:136-152 + §Phase-2 Global Constraints):
//! load mono → head-trim FIRST 8 s at source sr (source wins over the plan's
//! "last 8 s" wording; ruling in INVENTORY.md §Enrollment) →
//! denoise (→ 44.1 kHz) → speaker embed @denoiser rate →
//! codec encode (resample 48k, zero-pad, stereo dup, cut n_frames) → pack writer.

use std::path::{Path, PathBuf};

use vie_vieneu_turbo::enroll::{enroll_clip, load_assets};
use vie_vieneu_turbo::{load_voice_pack, save_voice_pack, OrtEnv};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn ensure_ort_dylib_path() {
    if std::env::var_os("ORT_DYLIB_PATH").is_none() {
        // SAFETY: single-threaded test binary; ort reads this var once at init.
        std::env::set_var(
            "ORT_DYLIB_PATH",
            vieneu_platform::ort_dylib_path(&repo_root()),
        );
    }
}

fn assets() -> (vie_vieneu_turbo::Inventory, vie_vieneu_turbo::enroll::EnrollAssets) {
    ensure_ort_dylib_path();
    let ort = OrtEnv::from_env().unwrap();
    let inv = vie_vieneu_turbo::Inventory::from_models_dir(&repo_root().join("models/vieneu_turbo"))
        .unwrap();
    let a = load_assets(&inv, &ort).unwrap();
    (inv, a)
}

#[test]
fn enroll_clip_trims_to_8s() {
    let (inv, mut assets) = assets();
    // 10 s mono 48 kHz sine — the pipe head-trims to the FIRST 8 s (source ruling)
    let sr = 48_000u32;
    let n = sr as usize * 10;
    let wav: Vec<f32> = (0..n)
        .map(|i| 0.4 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / sr as f32).sin())
        .collect();
    let pack = enroll_clip(&inv, &mut assets, &wav, sr, true).expect("enroll");
    // 8 s @ 48 kHz / 3840 samples-per-codec-frame = 100 frames exactly
    // (resampler passthrough at 48k, whole-frame length already; padded tail cut)
    assert_eq!(pack.codes.len(), 100, "codes from exactly the last 8 s");
    assert!(pack.codes.len() <= 8 * 12 + 6);
    assert_eq!(pack.emb.len(), 192);
}

#[test]
fn enroll_all_zero_refuses() {
    let (inv, mut assets) = assets();
    let sr = 48_000u32;
    let wav = vec![0.0_f32; sr as usize * 3];
    let err = enroll_clip(&inv, &mut assets, &wav, sr, true).unwrap_err();
    assert!(err.contains("zero"), "got: {err}");
}

#[test]
fn save_load_roundtrip_is_identity() {
    // synthetic VoicePack — identity through the text format, offline
    let dir = repo_root().join("target/enroll-rt/voices/synth-1");
    let pack = vie_vieneu_turbo::VoicePack {
        codes: vec![
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
            [455, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        ],
        emb: (0..192).map(|i| (i as f64 - 96.0) * 0.037).map(|v| v as f32).collect::<Vec<_>>().try_into().unwrap(),
        dir: dir.clone(),
    };
    save_voice_pack(&dir, &pack).unwrap();
    let back = load_voice_pack(&dir).unwrap();
    assert_eq!(back.codes, pack.codes, "codes identity");
    assert_eq!(back.emb, pack.emb, "emb identity (text format round-trips f32)");
    // shape rules line-for-line vs models/voices/minh_quan_pro:
    let canonical_codes = std::fs::read_to_string(repo_root().join("models/voices/minh_quan_pro/ref_codes.txt")).unwrap();
    let canonical_emb = std::fs::read_to_string(repo_root().join("models/voices/minh_quan_pro/speaker.emb.txt")).unwrap();
    let ours_codes = std::fs::read_to_string(dir.join("ref_codes.txt")).unwrap();
    let ours_emb = std::fs::read_to_string(dir.join("speaker.emb.txt")).unwrap();
    for ln in canonical_codes.lines().take(1) {
        let canon_terms: Vec<&str> = ln.split(' ').collect();
        assert_eq!(canon_terms.len(), 16, "canonical: 16 ints per frame");
        assert_eq!(ours_codes.lines().next().unwrap().split(' ').count(), 16, "ours: same token count");
        assert_eq!(ours_codes.lines().next().unwrap().split(' ').count(), canon_terms.len());
    }
    // canonical emb: comma-separated on a single line (no trailing comma)
    assert_eq!(canonical_emb.trim_end().matches(',').count() + 1, 192);
    let lines = ours_emb.split('\n').count();
    assert_eq!(ours_emb.trim_end_matches('\n').matches(',').count() + 1, 192);
    assert!(lines == 1 || lines == 1 + ours_emb.ends_with('\n') as usize, "emb is single-line");
    // cleanup so reruns don't collide
    std::fs::remove_dir_all(dir).ok();
}

/// Review Important 4: pin the normative ORDER + DIRECTION — the head 8 s
/// cut at the SOURCE rate happens BEFORE any graph runs
/// (inference_v3_turbo.py:141-142; plan Task-6 ruling). enroll(full) must
/// equal enroll(full[..first 8 s]): under a tail-trim (or a trim after
/// denoise) the two packs diverge, because the first 8 s (noise head + sine
/// tail) and the last 8 s (sine only) are different audio. The 10.08 s
/// input is deliberately > 8 s so every stale direction is observable.
#[test]
fn enroll_trims_head_before_denoise() {
    let (inv, mut assets) = assets();
    let sr = 48_000u32;
    // 2.08 s deterministic noise (LCG) — speaker-distinct content, non-repeating
    let noise_len = (sr as f64 * 2.08) as usize;
    let mut lcg = 0x1234_5678_u32;
    let noise: Vec<f32> = (0..noise_len)
        .map(|_| {
            lcg = lcg.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (lcg as f64 / u32::MAX as f64) as f32 * 0.6 - 0.3
        })
        .collect();
    // 8 s sine tail — everything the head-trim must throw away
    let sine_len = sr as usize * 8;
    let sine: Vec<f32> = (0..sine_len)
        .map(|i| 0.4 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / sr as f32).sin())
        .collect();
    let full: Vec<f32> = noise.iter().chain(sine.iter()).copied().collect();
    let head = vie_vieneu_turbo::audio::trim_to_seconds(&full, sr, 8.0).to_vec();

    let packed = enroll_clip(&inv, &mut assets, &full, sr, true).expect("enroll full clip");
    let packed_head = enroll_clip(&inv, &mut assets, &head, sr, true).expect("enroll head clip");
    assert_eq!(packed.codes.len(), packed_head.codes.len(), "both inputs are 8 s of audio");
    assert_eq!(packed.codes, packed_head.codes, "enrollment used the HEAD 8 s (trim-first order)");
}
