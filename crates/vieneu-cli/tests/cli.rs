//! Task 13: CLI contract — validation order and the greedy-only pin.
//! Task 6 (Phase 2): `enroll` subcommand — non-WAV refusal and pack-collision
//! refusal, both BEFORE any model load (the assertions prove the load order).
//!
//! The empty-text test points `--voice/--models` at nonexistent paths: if any
//! model were loaded before text validation the error would name those paths,
//! not "empty text" — the assertions prove the load order the brief pins.

use std::path::PathBuf;
use std::process::Command;

fn scratch() -> PathBuf {
    std::env::temp_dir()
}

fn vieneu() -> &'static str {
    env!("CARGO_BIN_EXE_vieneu")
}

#[test]
fn empty_text_errors_before_any_model_load() {
    let out = Command::new(vieneu())
        .args([
            "--text",
            "   ",
            "--voice",
            "/nonexistent/voice",
            "--models",
            "/nonexistent/models",
            "--out",
            std::env::temp_dir().join("cli-empty.wav").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let e = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "exit code {:?}", out.status.code());
    assert!(e.contains("empty text"), "stderr: {e}");
    assert!(!e.contains("nonexistent"), "a model load ran first: {e}");
}

/// Ruling, Task 13 ledger: `--greedy` is a valueless flag — it must not
/// consume the following argument pair (regression test: the next flag's
/// value used to be skipped and surfaced as `unknown flag "xin chào"`).
#[test]
fn greedy_flag_stops_before_the_next_arg() {
    let out = Command::new(vieneu())
        .args([
            "--greedy",
            "--text",
            "xin chào",
            "--voice",
            "/nonexistent/voice",
            "--models",
            "/nonexistent/models",
            "--out",
            std::env::temp_dir().join("cli-greedy.wav").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let e = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "exit code {:?}", out.status.code());
    assert!(
        !e.contains("unknown flag"),
        "--greedy ate the next argument: {e}"
    );
    // Whether the next error is "empty text" or ORT env depends on the run
    // env — both are test-env-legal; the contract is only that parsing got
    // past --greedy to a real validation error.
}

/// Ruling, Task 13 ledger: the engine implements only the greedy branch
/// (§Loop step 2 — argmax after rep-penalty; INVENTORY Ruling line), so any
/// sampler argument asking for the sampled path is rejected before load.
#[test]
fn sampled_decode_args_rejected_greedy_only() {
    let out = Command::new(vieneu())
        .args([
            "--text",
            "xin chào",
            "--temperature",
            "0.8",
            "--voice",
            "/nonexistent/voice",
            "--models",
            "/nonexistent/models",
            "--out",
            std::env::temp_dir().join("cli-sampler.wav").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let e = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "exit code {:?}", out.status.code());
    assert!(e.contains("greedy") || e.contains("Phase 4"), "stderr: {e}");
    assert!(!e.contains("nonexistent"), "a model load ran first: {e}");
}

/// Task 6: an Android-recorder `.m4a` must die with the ffmpeg conversion hint
/// before ANY model load — the brief pins this by pointing `--models` at a
/// nonexistent dir and asserting the error is the format one.
#[test]
fn cli_rejects_non_wav() {
    let m4a = scratch().join("cli-e2e-m4a-clip.m4a");
    std::fs::write(&m4a, b"not a wav").unwrap();
    let out = Command::new(vieneu())
        .args([
            "enroll",
            "--ref-audio",
            m4a.to_str().unwrap(),
            "--models",
            "/nonexistent/models-dir",
        ])
        .output()
        .unwrap();
    let e = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "exit code {:?}", out.status.code());
    assert!(e.contains("ffmpeg"), "no ffmpeg hint: {e}");
    assert!(
        !e.contains("nonexistent/models-dir"),
        "a model load ran before the format check: {e}"
    );
}

/// Task 6 + Review Focus 4: an existing non-empty pack dir is never
/// overwritten without --force — checked before any model load, so the test
/// needs no models and no audio (name defaults to the filename stem, so the
/// fake pack dir is keyed off `clip.wav` → `voices/clip`).
#[test]
fn cli_refuses_existing_pack() {
    let models = scratch().join("cli-e2e-pack-models");
    let pack = models.join("voices/clip");
    std::fs::create_dir_all(&pack).unwrap();
    std::fs::write(pack.join("ref_codes.txt"), "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16\n").unwrap();
    let out = Command::new(vieneu())
        .args([
            "enroll",
            "--ref-audio",
            "/nonexistent/clip.wav",
            "--models",
            models.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let e = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "exit code {:?}", out.status.code());
    assert!(e.contains("--force"), "no --force mention: {e}");
    assert!(
        !e.contains("nonexistent"),
        "wav read or a model load ran before the pack-collision check: {e}"
    );
    std::fs::remove_dir_all(&models).unwrap();
}
