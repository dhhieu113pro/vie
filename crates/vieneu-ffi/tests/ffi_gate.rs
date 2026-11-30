//! Task 5 parity gate: the `.so` (driven through `ffi_host`, the dart:ffi
//! call pattern) vs the release `vieneu` CLI — greedy deterministic parity,
//! so ANY divergence is a real bug. Byte-compares:
//!   1. preset synth codes + wav vs `vieneu --text-file .. --codes-out`;
//!   2. FFI enroll pack codes vs `vieneu enroll` pack codes;
//!   3. enrolled-voice synth codes + wav vs the CLI over the CLI-enrolled pack.
//! Device-gated: models/, third_party dynlibs and the battery-01 clip wav
//! must be present; without them this prints a skip and passes (fresh clone).

use std::path::{Path, PathBuf};
use std::process::Command;
// Serialized: ONE test fn — inherently serial; no Mutex needed (graph
// sessions run in child processes spawned strictly sequentially).

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).unwrap().to_path_buf()
}

fn fixtures() -> PathBuf {
    repo_root().join("crates/vie-vieneu-turbo/tests/fixtures")
}

fn assert_bytes_equal(a: &Path, b: &Path) {
    let ea = std::fs::read(a).unwrap_or_else(|e| panic!("read {}: {e}", a.display()));
    let eb = std::fs::read(b).unwrap_or_else(|e| panic!("read {}: {e}", b.display()));
    let n = ea.len().min(eb.len());
    let i = (0..n).find(|&i| ea[i] != eb[i]);
    assert!(
        i.is_none() && ea.len() == eb.len(),
        "DIVERGING pair: {} ({} bytes) vs {} ({} bytes), first differing byte {}",
        a.display(),
        ea.len(),
        b.display(),
        eb.len(),
        match i {
            Some(i) => format!("{i} ({:#04x} vs {:#04x})", ea[i], eb[i]),
            None => format!("len only: {ea_len} vs {eb_len}", ea_len = ea.len(), eb_len = eb.len()),
        }
    );
}

fn run_cmd(mut c: Command, what: &str) {
    let out = c.output().unwrap_or_else(|e| panic!("{what}: spawn: {e}"));
    if !out.status.success() {
        panic!(
            "{what}: exit {}\n--- stdout ---\n{}\n--- stderr ---\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn ffi_gate_cli_parity() {
    let root = repo_root();
    let text = fixtures().join("battery-01/text.txt");
    let clip = fixtures().join("battery-01/out.wav");
    let need = [
        (root.join("models/vieneu_turbo"), "models/vieneu_turbo"),
        (vieneu_platform::ort_dylib_path(&root), "ORT dylib"),
        (vieneu_platform::sea_g2p_dylib_path(&root), "sea-g2p dylib"),
        (clip.clone(), "battery-01 out.wav"),
    ];
    if let Some((_, what)) = need.iter().find(|(p, _)| !p.exists()) {
        println!("skip: device artifact absent: {what} — fresh-clone path, gate not active");
        return;
    }

    // Build/reuse all three released artifacts (cdylib, host, CLI).
    let out = Command::new("cargo")
        .args(["build", "--release", "-p", "vieneu-ffi", "-p", "vieneu-cli"])
        .current_dir(&root)
        .output()
        .expect("cargo build");
    assert!(
        out.status.success(),
        "release build failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let so = root.join("target/release").join(vieneu_platform::ffi_dylib_name());
    let host = root.join("target/release").join(vieneu_platform::host_bin_name("ffi_host"));
    let cli = root.join("target/release").join(vieneu_platform::host_bin_name("vieneu"));

    // Fresh app_root (enroll writes into its voices/), assembled as host_smoke.
    let dir = std::env::temp_dir().join(format!("vieneu-ffi-gate-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let app = dir.join("app_root");
    std::fs::create_dir_all(app.join("lib")).unwrap();
    std::fs::create_dir_all(app.join("voices")).unwrap();
    let pairs: Vec<(String, String)> = vec![
        ("models/vieneu_turbo".to_string(), "vieneu_turbo".into()),
        ("models/moss_onnx".to_string(), "moss_onnx".into()),
        ("models/voices/minh_quan_pro".to_string(), "voices/minh_quan_pro".into()),
        (
            "third_party/sea-g2p/python/sea_g2p/sea_g2p.bin".to_string(),
            "sea_g2p.bin".into(),
        ),
        (
            vieneu_platform::ort_dylib_relpath(),
            format!("lib/{}", vieneu_platform::ort_dylib_name()),
        ),
        (
            format!("third_party/sea-g2p/target/release/{}", vieneu_platform::sea_g2p_dylib_name()),
            format!("lib/{}", vieneu_platform::sea_g2p_dylib_name()),
        ),
    ];
    for (src, dst) in pairs {
        vieneu_platform::link_or_copy(&root.join(&src), &app.join(&dst)).unwrap();
    }
    let gate = dir.join("gate");
    std::fs::create_dir_all(&gate).unwrap();

    // ort env for the CLI children (the host self-configures from app_root/lib).
    let ort_env = [
        ("ORT_DYLIB_PATH", vieneu_platform::ort_dylib_path(&root)),
        ("SEA_G2P_LIB", vieneu_platform::sea_g2p_dylib_path(&root)),
        ("SEA_G2P_BIN", root.join("third_party/sea-g2p/python/sea_g2p/sea_g2p.bin")),
    ];

    // The host: preset synth + enroll + enrolled synth, all via dlopen.
    let host_out = gate.join("host");
    run_cmd(
        {
            let mut c = Command::new(&host);
            c.args([
                so.to_str().unwrap(),
                app.to_str().unwrap(),
                host_out.to_str().unwrap(),
                text.to_str().unwrap(),
                clip.to_str().unwrap(),
            ])
            .env_remove("ORT_DYLIB_PATH")
            .env_remove("SEA_G2P_LIB")
            .env_remove("SEA_G2P_BIN");
            c
        },
        "ffi_host",
    );

    // (1) CLI preset synth vs host_synth.
    run_cmd(
        {
            let mut c = Command::new(&cli);
            c.args([
                "--text-file", text.to_str().unwrap(),
                "--voice", root.join("models/voices/minh_quan_pro").to_str().unwrap(),
                "--out", gate.join("cli_preset.wav").to_str().unwrap(),
                "--codes-out", gate.join("cli_preset.codes").to_str().unwrap(),
                "--models", root.join("models").to_str().unwrap(),
            ])
            .envs(ort_env.iter().map(|(k, v)| (*k, v)));
            c
        },
        "cli preset synth",
    );
    assert_bytes_equal(&gate.join("cli_preset.codes"), &host_out.join("host_synth.codes"));
    assert_bytes_equal(&gate.join("cli_preset.wav"), &host_out.join("host_synth.wav"));

    // (2) CLI enroll pack vs the FFI enroll pack (same name rules + denoise).
    run_cmd(
        {
            let mut c = Command::new(&cli);
            c.args([
                "enroll",
                "--ref-audio", clip.to_str().unwrap(),
                "--name", "cli-ffi-battery-01",
                "--force",
                "--models", root.join("models").to_str().unwrap(),
            ])
            .envs(ort_env.iter().map(|(k, v)| (*k, v)));
            c
        },
        "cli enroll",
    );
    assert_bytes_equal(
        &root.join("models/voices/cli-ffi-battery-01/ref_codes.txt"),
        &app.join("voices/ffi-host-battery-01/ref_codes.txt"),
    );

    // (3) CLI synth over the CLI-enrolled pack vs host enrolled synth.
    run_cmd(
        {
            let mut c = Command::new(&cli);
            c.args([
                "--text-file", text.to_str().unwrap(),
                "--voice", root.join("models/voices/cli-ffi-battery-01").to_str().unwrap(),
                "--out", gate.join("cli_enrolled.wav").to_str().unwrap(),
                "--codes-out", gate.join("cli_enrolled.codes").to_str().unwrap(),
                "--models", root.join("models").to_str().unwrap(),
            ])
            .envs(ort_env.iter().map(|(k, v)| (*k, v)));
            c
        },
        "cli enrolled synth",
    );
    assert_bytes_equal(
        &gate.join("cli_enrolled.codes"),
        &host_out.join("host_enroll_wavs/host_enroll_synth.codes"),
    );
    assert_bytes_equal(
        &gate.join("cli_enrolled.wav"),
        &host_out.join("host_enroll_wavs/host_enroll_synth.wav"),
    );

    println!("ffi_gate: all three parity comparisons byte-identical (.so vs CLI)");
    std::fs::remove_dir_all(&dir).unwrap();
}
