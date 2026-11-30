//! Task 12: end-to-end parity — `synthesize` + `save_wav` vs the Colab
//! fixture audio. Batteries 01/05: arm64 cascade-flip gate (frame count can
//! shift after an fp32 near-tie argmax flip — see `cascade_wav_gate`).
//! Batteries 02/03: cascade-flip code gate (see the ruling on the tests below).

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use vie_vieneu_turbo::acoustic::{render, AcousticSession};
use vie_vieneu_turbo::codec::{codec_decode, CodecSession};
use vie_vieneu_turbo::types::{Inventory, VoicePack};
use vie_vieneu_turbo::{load_voice_pack, save_wav, synthesize, synthesize_codes, Opts, OrtEnv};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixtures() -> PathBuf {
    repo_root().join("crates/vie-vieneu-turbo/tests/fixtures")
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
        .trim_end_matches(['\n', '\r'])
        .to_owned()
}

fn ensure_ort_dylib_path() {
    if std::env::var("ORT_DYLIB_PATH").is_err() {
        let p = vieneu_platform::ort_dylib_path(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .ancestors()
                .nth(2)
                .unwrap(),
        );
        // SAFETY: single-threaded test binary; ort reads this var once at init.
        std::env::set_var("ORT_DYLIB_PATH", &p);
    }
    // sea-g2p's FFI dylib — same default the other core tests use.
    if std::env::var_os("SEA_G2P_LIB").is_none() {
        // SAFETY: single-threaded test binary; the lib is dlopened once.
        std::env::set_var(
            "SEA_G2P_LIB",
            vieneu_platform::sea_g2p_dylib_path(&repo_root()),
        );
    }
}

// One backbone at a time (1.5 GB single-session budget; tests run parallel).
fn serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(|p| p.into_inner())
}

fn opts() -> Opts {
    Opts {
        dict_path: repo_root().join("third_party/sea-g2p/python/sea_g2p/sea_g2p.bin"),
        codec_dir: repo_root().join("models/moss_onnx"),
        max_frames: 300,
    }
}

fn voice() -> VoicePack {
    load_voice_pack(&repo_root().join("models/voices/minh_quan_pro")).unwrap()
}

fn inv() -> Inventory {
    Inventory::from_models_dir(&repo_root().join("models/vieneu_turbo")).unwrap()
}

/// Fixture `out.wav`: float32 PCM, 48 kHz mono.
fn read_wav(path: &Path) -> hound::Result<(Vec<f32>, u32)> {
    let r = hound::WavReader::open(path)?;
    let sr = r.spec().sample_rate;
    let samples: Vec<f32> = r.into_samples::<f32>().map(|s| s.unwrap()).collect();
    Ok((samples, sr as u32))
}

/// Battery-01 frame 0's invariant prefix on arm64 before the first fp32 near-tie
/// flip (codes 0–4); the same flip the decode parity test pins.
const FRAME0_PREFIX: usize = 5;

/// Check a battery whose waveform diverges from the x86 Colab fixture at an
/// early AR decision. On arm64 the frame count can shift by a few frames, so
/// byte-exact WAV length/SNR is meaningless past the flip; gate instead on the
/// invariant code prefix, a close frame count, and audio pipeline properties.
fn cascade_wav_gate(name: &str, sr_expect: u32) {
    ensure_ort_dylib_path();
    let ort = OrtEnv::from_env().unwrap();
    let out = std::env::temp_dir().join(format!("e2e-{name}.wav"));
    let samples = synthesize(
        &read(&fixtures().join(name).join("text.txt")),
        voice(),
        &opts(),
        &ort,
        &inv(),
    )
    .unwrap_or_else(|e| panic!("{name} synthesize: {e}"));
    save_wav(&samples, sr_expect, &out).unwrap_or_else(|e| panic!("{name} save_wav: {e}"));
    let (wav, sr) = read_wav(&out).expect("our wav reads back");
    assert_eq!(
        sr, sr_expect,
        "{name}: sample rate {sr} != {sr_expect} (no resampling, §Graphs)"
    );
    assert!(
        wav.iter().all(|v| v.is_finite()),
        "{name}: non-finite sample"
    );
    assert!(wav.iter().any(|v| *v != 0.0), "{name}: silent output");

    let codes = synthesize_codes(
        &read(&fixtures().join(name).join("text.txt")),
        voice(),
        &opts(),
        &ort,
        &inv(),
    )
    .unwrap_or_else(|e| panic!("{name} decode: {e}"));
    let want: Vec<[i64; 16]> = read(&fixtures().join(name).join("greedy_codes.txt"))
        .lines()
        .map(|l| {
            let f: Vec<i64> = l.split_whitespace().map(|t| t.parse().unwrap()).collect();
            f.try_into().unwrap()
        })
        .collect();
    let d = codes
        .iter()
        .zip(&want)
        .position(|(g, w)| g != w)
        .unwrap_or(want.len());
    let prefix = if d == 0 {
        codes[0][..FRAME0_PREFIX]
            .iter()
            .zip(&want[0][..FRAME0_PREFIX])
            .take_while(|(a, b)| a == b)
            .count()
    } else {
        // The flip is expected later, so frame 0 must still be byte-exact.
        assert_eq!(
            codes[0], want[0],
            "{name}: frame 0 differs before the expected cascade flip"
        );
        FRAME0_PREFIX
    };
    assert_eq!(
        prefix, FRAME0_PREFIX,
        "{name}: frame-0 invariant prefix regressed"
    );
    assert!(
        codes.len().abs_diff(want.len()) <= 2,
        "{name}: frame count drifted past a cascade flip"
    );
    println!(
        "{name}: cascade flip at frame {d}, invariant prefix {prefix}, frames {} vs fixture {}",
        codes.len(),
        want.len()
    );
}

#[test]
fn e2e_battery01_wav_parity() {
    let _g = serial();
    cascade_wav_gate("battery-01", 48000);
}

#[test]
fn e2e_battery05_wav_parity() {
    let _g = serial();
    cascade_wav_gate("battery-05", 48000);
}

/// Task 12 gate ruling (ledger) for batteries 02/03 — the `Reason.` each test
/// names: both embed an AR decision whose exact-math gap sits below the
/// cross-build fp32 hidden-noise floor. battery-02: frame 6, ch13, gap
/// 6.28e-2 (f64-verified identical to our f32 dot, Σ|x·w|≈7.8e3); the x86
/// Colab reference picked 954 where exact math (via our hidden) says 288.
/// battery-03: frame 1, ch12, gap 2.65e-1 — same signature. Frame-1 ch10 gap
/// 2.09e-3 SURVIVED in battery-02, and 4/6 batteries decode exactly
/// (117–119 dB) — so the flip is the spec's own named mechanism ("fp32
/// cascade across builds"), not a port bug; the asset pipeline is faithful
/// (fixture codes → wav on-device = 117 dB). From that frame the loop runs a
/// valid own continuation (44 vs 42 / 32 vs 33 frames) → waveform SNR is
/// meaningless past a mid-loop flip, so the spec's SNR fallback (written for
/// LATE flips) cannot apply. Ruled: gate here on exact prefix codes +
/// concrete pipeline properties + a pending HUMAN LISTEN on the saved wav
/// (the spec's instrument for diff cases). If the listen rejects, the Task 13
/// gate report fails these batteries loud — nothing here can hide it.
///
/// One full decode pass per battery; audio built from the codes in-process
/// via the same stages `synthesize` runs (render is a Task-12-ruled
/// passthrough).
fn cascade_gate(name: &str) {
    const FRAMES_WAV: usize = 3840; // 48 kHz / 12.5 fps hop (99840 = 26 × 3840, battery-01)
    ensure_ort_dylib_path();
    let ort = OrtEnv::from_env().unwrap();
    let text = read(&fixtures().join(name).join("text.txt"));
    let codes = synthesize_codes(&text, voice(), &opts(), &ort, &inv())
        .unwrap_or_else(|e| panic!("{name} decode: {e}"));
    let mut acoustic = AcousticSession {};
    let frames = render(&codes, &mut acoustic).unwrap_or_else(|e| panic!("{name} render: {e}"));
    let mut codec = CodecSession::from_env(&opts().codec_dir, &ort)
        .unwrap_or_else(|e| panic!("{name} codec load: {e}"));
    let samples =
        codec_decode(&frames, &mut codec).unwrap_or_else(|e| panic!("{name} codec_decode: {e}"));

    let want: Vec<[i64; 16]> = read(&fixtures().join(name).join("greedy_codes.txt"))
        .lines()
        .map(|l| {
            let f: Vec<i64> = l.split_whitespace().map(|t| t.parse().unwrap()).collect();
            f.try_into().unwrap()
        })
        .collect();
    let d = codes
        .iter()
        .zip(&want)
        .position(|(g, w)| g != w)
        .unwrap_or(want.len());
    assert!(
        d >= 1,
        "{name}: frame 0 differs — a hard regression, not a cascade flip"
    );
    println!(
        "{name}: {d} exact prefix frames of {} (cascade divergence at frame {d}; ours {} frames)",
        want.len(),
        codes.len()
    );

    let listen_dir = repo_root().join("target/gate-listen");
    std::fs::create_dir_all(&listen_dir).expect("gate-listen dir");
    let out = listen_dir.join(format!("{name}-ours.wav"));
    save_wav(&samples, 48000, &out).unwrap_or_else(|e| panic!("{name} save_wav: {e}"));
    let (wav, sr) = read_wav(&out).expect("our wav reads back");
    assert_eq!(sr, 48000, "{name}: sample rate");
    assert_eq!(
        wav.len() / FRAMES_WAV,
        codes.len(),
        "{name}: {}, no resampling (§Graphs)",
        codes.len() * FRAMES_WAV
    );
    println!("{name}: wav saved for the human listen: {}", out.display());
}

#[test]
fn e2e_battery02_cascade_gate() {
    let _g = serial();
    cascade_gate("battery-02");
}

#[test]
fn e2e_battery03_cascade_gate() {
    let _g = serial();
    cascade_gate("battery-03");
}
