//! Task 4: denoise.rs — numpy-math port of `onnx_denoiser.py` (_stft/_istft/
//! _forward/denoise) + the denoiser.onnx session.
//! Constants (N_FFT 1680, HOP 420, WAV_RATE 44100, hann-periodic, npad 441)
//! come from `onnx_denoiser.py:28-32,134`.

use std::path::Path;

use vie_vieneu_turbo::audio::{read_wav_mono, resample};
use vie_vieneu_turbo::denoise::DenoiserSession;

fn repo_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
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

#[test]
fn istft_inverts_stft_interior() {
    let n = 44_100; // 1 s @44.1 kHz
    let x: Vec<f32> = (0..n)
        .map(|i| 0.4 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 44_100.0).sin())
        .collect();
    let spec = vie_vieneu_turbo::denoise::stft(&x);
    let back = vie_vieneu_turbo::denoise::istft(&spec, n);
    // interior only: the reflect-pad / WOLA edges are approximations (numpy
    // `reflect` repeats the pattern, so the very first samples still match in
    // float math; a 1/8-s guard covers both ends)
    let guard = n / 8;
    let err = (guard..n - guard)
        .map(|i| (x[i] - back[i]).abs())
        .fold(0.0_f32, f32::max);
    assert!(err < 1e-4, "round-trip interior max err {err}");
}

#[test]
fn stft_shape_id() {
    // onnx_denoiser.py:37-43: rows = 1 + (len+2*840-1680)/420, columns = rows-1
    let n = 44_100;
    let x: Vec<f32> = vec![0.1; n];
    let spec = vie_vieneu_turbo::denoise::stft(&x);
    let pad = 1680 / 2;
    let rows = 1 + (n + 2 * pad - 1680) / 420;
    let cols = rows - 1;
    // time-major layout (doc: `spec[t]` = frame t's 841-bin spectrum)
    assert_eq!(spec.len(), cols, "T = nrows-1 (last frame dropped)");
    assert!(spec.iter().all(|f| f.len() == 841), "f bins (N_FFT/2+1)");
}

/// On-device happy path: denoiser.onnx + battery-01/out.wav (48 kHz in).
#[test]
fn denoise_battery01() {
    ensure_ort_dylib_path();
    let ort = vie_vieneu_turbo::OrtEnv::from_env().expect("ort env");
    let path = repo_root().join("models/vieneu_turbo/denoiser.onnx");
    if !Path::new(&path).exists() {
        panic!("denoiser.onnx missing — run tools/download_assets.sh first");
    }
    let sess = DenoiserSession::load(&path, &ort).expect("denoiser load");
    let (wav, sr) = read_wav_mono(
        &repo_root().join("crates/vie-vieneu-turbo/tests/fixtures/battery-01/out.wav"),
    )
    .unwrap();
    let mut sess = sess;
    let out = sess.denoise(&wav, sr).expect("denoise run");
    assert_eq!(out.len(), resample(&wav, sr, 44_100).unwrap().len());
    assert!(out.iter().all(|v| v.is_finite()));
    let peak = out.iter().fold(0.0_f32, |a, &v| a.max(v.abs()));
    assert!(peak > 0.0, "non-silent, peak {peak}");
}
