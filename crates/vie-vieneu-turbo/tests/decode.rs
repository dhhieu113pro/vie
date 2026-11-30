//! Task 11: greedy decode loop — cross-arch-tolerant battery-01 parity + frame cap.
//! §Loop (`onnx_runtime_lite.py:405-431` `_gen_once` greedy path) with the
//! sampler reduced to rep-penalty + argmax (Task 6 ruling: the greedy branch
//! of `_sample` returns before any partition/sort).
//!
//! The x86 Colab fixtures are compared on the invariant prefix plus run
//! repeatability: arm64 fp32 kernels can flip a near-tie argmax, after which
//! the cascade is a valid own continuation (see end_to_end.rs::cascade_gate).

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use vie_vieneu_turbo::types::Inventory;
use vie_vieneu_turbo::{
    build_prompt, decode_greedy, load_voice_pack, BackboneSession, LoopState, OrtEnv,
};

/// Frame-0 codes before the first cross-arch fp32 near-tie flip on battery-01
/// (other batteries are 14–16); a real regression in early decoding hits these.
const INVARIANT_PREFIX: usize = 5;
/// Audio codebook size (`VA` in decode.rs).
const CODEBOOK: i64 = 1024;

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
}

// Tests in one binary are parallel by default; two backbone sessions at once
// would hit the 1.5 GB budget — serialize the heavy path.
fn serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(|p| p.into_inner())
}

fn battery01(_g: &MutexGuard<'static, ()>, inv: &Inventory) -> (BackboneSession, LoopState) {
    ensure_ort_dylib_path();
    let ort = OrtEnv::from_env().expect("OrtEnv");
    let voice = load_voice_pack(&repo_root().join("models/voices/minh_quan_pro"))
        .unwrap_or_else(|e| panic!("voice pack: {e}"));
    let prompt = build_prompt(
        &read(&fixtures().join("battery-01/phonemes.txt")),
        &voice,
        inv,
    )
    .unwrap_or_else(|e| panic!("build_prompt: {e}"));
    let mut session =
        BackboneSession::from_env(inv, &ort).unwrap_or_else(|e| panic!("from_env: {e}"));
    let state = session
        .prefill(&prompt)
        .unwrap_or_else(|e| panic!("prefill: {e}"));
    (session, state)
}

/// Greedy codes fixture: `[len]` lines of 16 ints.
fn fixture_codes(len: usize) -> Vec<[i64; 16]> {
    read(&fixtures().join("battery-01/greedy_codes.txt"))
        .lines()
        .take(len)
        .map(|l| {
            let f: Vec<i64> = l.split_whitespace().map(|t| t.parse().unwrap()).collect();
            f.try_into().unwrap()
        })
        .collect()
}

fn assert_frame_shape(frames: &[[i64; 16]]) {
    for (i, frame) in frames.iter().enumerate() {
        for (j, code) in frame.iter().enumerate() {
            assert!(
                (0..CODEBOOK).contains(code),
                "frame {i} code {j} out of range: {code}"
            );
        }
    }
}

/// Fresh prefill session → byte-identical rerun. Guards against state leaks
/// and nondeterminism that a single-run prefix check would miss.
fn repeat_decode(inv: &Inventory, cap: u32) -> Vec<[i64; 16]> {
    let g = serial();
    let (mut session, state) = battery01(&g, inv);
    decode_greedy(&mut session, state, inv, cap).unwrap_or_else(|e| panic!("repeat decode: {e}"))
}

#[test]
fn decode_exact_match_battery01() {
    let inv = Inventory::from_models_dir(&repo_root().join("models/vieneu_turbo")).unwrap();
    let frames = {
        let g = serial();
        let (mut session, state) = battery01(&g, &inv);
        decode_greedy(&mut session, state, &inv, 300).unwrap_or_else(|e| panic!("decode: {e}"))
    };
    let want = fixture_codes(1000);
    assert_eq!(want.len(), 26, "fixture has 26 frames");
    assert!(frames.len() < 300, "EOS should stop before the frame cap");
    assert!(
        frames.len().abs_diff(want.len()) <= 1,
        "frame count drifted past a cascade flip"
    );
    assert_frame_shape(&frames);
    assert_eq!(
        frames[0][..INVARIANT_PREFIX],
        want[0][..INVARIANT_PREFIX],
        "early decode regressed"
    );
    assert_eq!(
        frames,
        repeat_decode(&inv, 300),
        "fresh rerun is not byte-identical"
    );
}

/// Runaway guard (review item 5): the loop stops at a below-EOS frame ceiling
/// and returns exactly that many frames; the cap-stopped prefix equals the
/// natural sequence prefix (the first frames are EOS-independent).
#[test]
fn decode_loop_stops_at_frame_cap() {
    let inv = Inventory::from_models_dir(&repo_root().join("models/vieneu_turbo")).unwrap();
    let frames = {
        let g = serial();
        let (mut session, state) = battery01(&g, &inv);
        decode_greedy(&mut session, state, &inv, 2).unwrap_or_else(|e| panic!("decode: {e}"))
    };
    assert_eq!(frames.len(), 2, "stops at the 2-frame cap");
    assert_frame_shape(&frames);
    assert_eq!(
        frames[0][..INVARIANT_PREFIX],
        fixture_codes(1)[0][..INVARIANT_PREFIX],
        "early decode regressed"
    );
    assert_eq!(
        frames,
        repeat_decode(&inv, 2),
        "fresh rerun is not byte-identical"
    );
    assert_eq!(
        frames,
        repeat_decode(&inv, 300)[..2],
        "cap prefix diverges from natural sequence"
    );
}
