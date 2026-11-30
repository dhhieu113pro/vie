//! Task 4 host smoke: `ffi_host` is the `dart:ffi` call pattern — a binary
//! that dlopens the built `libvieneu_ffi.so`, resolves the five symbols by
//! NAME, and drives load → synthesize → enroll → synthesize → free. The test
//! builds/reuses the release artifacts, then runs the host as a child process.
//! Device-gated: model graphs + fixtures + ORT dylib must be present.

use std::path::Path;
use std::path::PathBuf;
use std::process::Command;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).unwrap().to_path_buf()
}

fn native_dylibs_present() -> bool {
    vieneu_platform::ort_dylib_path(&repo_root()).exists()
        && vieneu_platform::sea_g2p_dylib_path(&repo_root()).exists()
}

#[test]
fn host_smoke_load_synth_enroll_synth() {
    if !native_dylibs_present()
        || !repo_root().join("models/vieneu_turbo").exists()
        || !repo_root().join("crates/vie-vieneu-turbo/tests/fixtures/battery-01/out.wav").exists()
    {
        eprintln!("skip host_smoke: device artifacts absent");
        return;
    }
    // Build/reuse the released cdylib + host binary.
    let root = repo_root();
    let out = Command::new("cargo")
        .args(["build", "-p", "vieneu-ffi", "--release"])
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
    assert!(so.exists(), "cdylib missing after build");

    // Assemble the app_root the host will load from (fresh — enroll writes here).
    let dir = std::env::temp_dir()
        .join(format!("vieneu-ffihost-{}", std::process::id()));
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

    let out_dir = dir.join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let text = root.join("crates/vie-vieneu-turbo/tests/fixtures/battery-01/text.txt");
    let ref_wav = root.join("crates/vie-vieneu-turbo/tests/fixtures/battery-01/out.wav");

    // The host self-configures ORT_DYLIB_PATH/SEA_G2P_LIB from app_root/lib;
    // strip inherited values so load's set-if-absent rule gets exercised.
    let run = Command::new(&host)
        .args([
            so.to_str().unwrap(),
            app.to_str().unwrap(),
            out_dir.to_str().unwrap(),
            text.to_str().unwrap(),
            ref_wav.to_str().unwrap(),
        ])
        .env_remove("ORT_DYLIB_PATH")
        .env_remove("SEA_G2P_LIB")
        .env_remove("SEA_G2P_BIN")
        .output()
        .expect("spawn ffi_host");
    eprintln!("--- ffi_host stdout ---\n{}\n--- stderr ---\n{}", String::from_utf8_lossy(&run.stdout), String::from_utf8_lossy(&run.stderr));
    assert!(run.status.success(), "ffi_host exit {}", run.status);
    for f in ["host_synth.wav", "host_synth.codes", "host_enroll_wavs/host_enroll_synth.codes"] {
        assert!(
            out_dir.join(f).exists(),
            "host must write {f} (dir listing: {:?})",
            std::fs::read_dir(&out_dir).map(|d| d.flatten().map(|e| e.file_name()).collect::<Vec<_>>())
        );
    }
    let codes = std::fs::read_to_string(out_dir.join("host_synth.codes")).unwrap();
    assert!(codes.lines().count() > 0, "codes dump must be non-empty");
    assert!(out_dir.join("host_synth.wav").metadata().unwrap().len() > 44);
    // Gate-report instrumentation (Task 6): the host reads its own VmHWM from
    // /proc/self/status, like the CLI's RESULT line does.
    assert!(
        stdout_contains(&run, "VmHWM="),
        "ffi_host stdout must carry VmHWM= for the gate report"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

fn stdout_contains(run: &std::process::Output, needle: &str) -> bool {
    String::from_utf8_lossy(&run.stdout).contains(needle)
}
