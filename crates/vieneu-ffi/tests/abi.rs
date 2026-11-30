//! Task 1 ABI tests (`vieneu_load` / free contract). Device-independent
//! by construction — a wrong env config surfaces as the returned `Err`
//! string, never a panic. The `load_ok` test needs the two native dylibs
//! the repo checks out on-device (`third_party/…`), so it skip-guards like
//! `prefill.rs` does when they are absent (fresh clone / CI without them).

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use vieneu_ffi::{
    vieneu_enroll, vieneu_free, vieneu_free_handle, vieneu_load, vieneu_synthesize,
};
use vieneu_ffi::vieneu_core;

const ORT_VAR: &str = "ORT_DYLIB_PATH";
const G2P_VAR: &str = "SEA_G2P_LIB";

// Every test below mutates process env vars; the harness runs tests on
// separate threads, so they serialize on this lock around load/clear.
static ENV_LOCK: Mutex<()> = Mutex::new(());

fn env_guard() -> MutexGuard<'static, ()> {
    ENV_LOCK.lock().unwrap()
}

type NullPath0 = unsafe extern "C" fn() -> c_int; // arity probe placeholder (unused)

#[allow(dead_code)]
fn _arity_probe(_f: NullPath0) {}

/// Reads `\*err_out` as an owned string and frees it.
fn take_err(err: *mut c_char) -> String {
    assert!(!err.is_null(), "err_out must be set on failure (spec rule)");
    let msg = unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned();
    unsafe { vieneu_free(err) };
    msg
}

fn cstring(s: &str) -> CString {
    CString::new(s).unwrap()
}

/// A C string built from raw bytes, preserving invalid UTF-8 (what Dart can send).
fn bytes_cstring(bytes: &[u8]) -> CString {
    let mut v = bytes.to_vec();
    v.push(0);
    unsafe { CString::from_vec_unchecked(v) }
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn ort_so() -> PathBuf {
    vieneu_platform::ort_dylib_path(&repo_root())
}

fn g2p_so() -> PathBuf {
    vieneu_platform::sea_g2p_dylib_path(&repo_root())
}

fn native_dylibs_present() -> bool {
    ort_so().exists() && g2p_so().exists()
}

/// Assembles app_root/ with everything `vieneu_load` validates: symlinked
/// vieneu_turbo (real graphs from models/), empty moss_onnx + voices,
/// sea_g2p.bin file, lib/{libonnxruntime.so, libsea_g2p_rs.so} symlinks.
/// Returns the dir and a cleanup guard.
fn assemble_app_root(tag: &str) -> (PathBuf, String) {
    let dir = std::env::temp_dir().join(format!("vieneu-ffitest-{tag}-{}", std::process::id()));
    let cleanup = dir.display().to_string();
    let app = dir.join("app_root");
    std::fs::create_dir_all(app.join("moss_onnx")).unwrap();
    std::fs::create_dir_all(app.join("voices")).unwrap();
    std::fs::create_dir_all(app.join("lib")).unwrap();
    vieneu_platform::link_or_copy(&repo_root().join("models/vieneu_turbo"), &app.join("vieneu_turbo"))
        .unwrap();
    std::fs::write(app.join("sea_g2p.bin"), b"placeholder").unwrap();
    vieneu_platform::link_or_copy(&ort_so(), &app.join("lib").join(vieneu_platform::ort_dylib_name()))
        .unwrap();
    vieneu_platform::link_or_copy(
        &g2p_so(),
        &app.join("lib").join(vieneu_platform::sea_g2p_dylib_name()),
    )
    .unwrap();
    (app, cleanup)
}

fn clear_env() {
    // SAFETY: single-threaded test binary; core reads these vars once at init.
    std::env::remove_var(ORT_VAR);
    std::env::remove_var(G2P_VAR);
}

// ---- tests ----

#[test]
fn load_missing_app_root() {
    let _g = env_guard();
    clear_env();
    let mut err = new_err_out();
    let path = cstring("/nonexistent/vieneu/app-root");
    let h = unsafe { vieneu_load(path.as_ptr(), &mut *err) };
    assert!(h.is_null(), "load must return NULL for a missing app_root");
    let msg = take_err(*err);
    assert!(
        msg.contains("vieneu_turbo"),
        "error must name the missing subdir, got: {msg}"
    );
}

#[test]
fn ffi_rejects_null_and_non_utf8_args() {
    let _g = env_guard();
    clear_env();
    // NULL app_root
    let mut err = new_err_out();
    let h = unsafe { vieneu_load(std::ptr::null(), &mut *err) };
    assert!(h.is_null());
    let msg = take_err(*err);
    assert!(
        msg.contains("app_root"),
        "NULL path errors must name the parameter, got: {msg}"
    );
    // Non-UTF-8 bytes (Dart can send any bytes)
    let mut err = new_err_out();
    let bad = bytes_cstring(b"inva\xFFid/app/x");
    let h = unsafe { vieneu_load(bad.as_ptr(), &mut *err) };
    assert!(h.is_null(), "non-UTF-8 input must not panic the process");
    let msg = take_err(*err);
    assert!(
        msg.contains("app_root") || msg.contains("utf") || msg.contains("UTF"),
        "error must name the parameter or the encoding problem, got: {msg}"
    );
}

#[test]
fn load_ok_sets_env_vars_from_lib() {
    if !native_dylibs_present() {
        eprintln!("skip load_ok: third_party native dylibs not present");
        return;
    }
    let _g = env_guard();
    clear_env();
    let (app, cleanup) = assemble_app_root("load_ok");
    let mut err = new_err_out();
    let p = cstring(app.to_str().unwrap());
    let h = unsafe { vieneu_load(p.as_ptr(), &mut *err) };
    assert!(!h.is_null(), "load failed: {}", take_err(*err));
    // vieneu_load points env at app_root/lib when the caller did not configure it.
    let got = std::env::var(ORT_VAR).unwrap_or_else(|_| "UNSET".to_owned());
    assert!(
        got.contains("app_root-") == false
            && got.ends_with(
                Path::new("lib").join(vieneu_platform::ort_dylib_name()).to_str().unwrap()
            ),
        "ORT_DYLIB_PATH must point into app_root/lib, got: {got}"
    );
    let got2 = std::env::var(G2P_VAR).unwrap_or_else(|_| "UNSET".to_owned());
    assert!(
        got2.ends_with(
            Path::new("lib").join(vieneu_platform::sea_g2p_dylib_name()).to_str().unwrap()
        ),
        "SEA_G2P_LIB must point into app_root/lib, got: {got2}"
    );
    unsafe { vieneu_free_handle(h) };
    let _ = std::fs::remove_dir_all(&cleanup);
    clear_env();
}

#[test]
fn load_retryable() {
    if !native_dylibs_present() {
        eprintln!("skip load_retryable: third_party native dylibs not present");
        return;
    }
    let _g = env_guard();
    clear_env();
    let (app, cleanup) = assemble_app_root("retry");
    let p = cstring(app.to_str().unwrap());
    for i in 0..2 {
        let mut err = new_err_out();
        let h = unsafe { vieneu_load(p.as_ptr(), &mut *err) };
        assert!(
            !h.is_null(),
            "load #{i} must succeed (failed-load poison breaks app restarts only, not retries): {}",
            take_err(*err)
        );
        unsafe { vieneu_free_handle(h) };
    }
    let _ = std::fs::remove_dir_all(&cleanup);
    clear_env();
}

#[test]
fn ffi_free_contract() {
    let _g = env_guard();
    // free(NULL) is a documented no-op.
    unsafe { vieneu_free(std::ptr::null_mut()) };
    unsafe { vieneu_free_handle(std::ptr::null_mut()) };
    // Two owned error strings freed in either order.
    let mut e1 = new_err_out();
    let mut e2 = new_err_out();
    let path = cstring("/missing/root");
    let h = unsafe { vieneu_load(path.as_ptr(), &mut *e1) };
    assert!(h.is_null());
    let h2 = unsafe { vieneu_load(path.as_ptr(), &mut *e2) };
    assert!(h2.is_null());
    let s2 = unsafe { CStr::from_ptr(*e2) }.to_owned();
    unsafe { vieneu_free(*e1) };
    unsafe { vieneu_free(*e2) };
    let s1 = String::from_utf8_lossy(s2.to_bytes()).into_owned(); // reads a copy, not the freed ptr
    assert!(!s1.contains("panic"), "free must not clobber the process");
}

/// Success NULLs the caller's err slot (device-gated: a full app_root load).
#[test]
fn ffi_err_out_cleared_on_success() {
    if !native_dylibs_present() {
        eprintln!("skip ffi_err_out_cleared_on_success: third_party native dylibs not present");
        return;
    }
    let _g = env_guard();
    clear_env();
    let (app, cleanup) = assemble_app_root("err_clear");
    let mut err = new_err_out();
    let p = cstring(app.to_str().unwrap());
    let h = unsafe { vieneu_load(p.as_ptr(), &mut *err) };
    assert!(!h.is_null(), "load failed: {}", take_err(*err));
    assert!(
        (*err).is_null(),
        "success must NULL the caller's err slot (plan Global Constraints)"
    );
    unsafe { vieneu_free_handle(h) };
    let _ = std::fs::remove_dir_all(&cleanup);
    clear_env();
}

/// `vieneu_load` SYNCHRONOUS contract, plan Global Constraints: success
/// must clear the caller's slot (`*err_out = NULL`) so the Dart glue's
/// "check the return value" has a defined slot per call, even on a reused
/// slot variable. Tested against the poison value: it must be NULLed.
fn new_err_out() -> Box<*mut c_char> {
    Box::new(0x1 as *mut c_char)
}

// ---- Task 2: synthesize ----

/// Device-independent: the resolver is the only piece of `vieneu_synthesize`
/// that runs before any graph or env work, so it is tested on its own.
#[test]
fn ffi_unknown_voice_slug() {
    let voices = std::env::temp_dir().join(format!("ffi-slug-{}", std::process::id()));
    std::fs::create_dir_all(&voices).unwrap();
    let e = vieneu_ffi::resolve_voice_dir(&voices, "no_such_pack").unwrap_err();
    assert!(
        e.contains("voice pack") && e.contains("no_such_pack"),
        "unknown slug must name pack+slug, got: {e}"
    );
    // Path traversal (`../x`) must fail out of the voices dir resolution.
    let e = vieneu_ffi::resolve_voice_dir(&voices, "../escape").unwrap_err();
    assert!(
        e.contains("voice pack"),
        "traversal slug must be a pack-resolution error, got: {e}"
    );
    // Relative components (`.` / `..`) carry no separator, so the separator
    // check alone misses them: join(".") = the voices dir, join("..") =
    // app_root — both must fail HERE, before any graph work (Review Focus 3).
    for slug in [".", ".."] {
        let e = vieneu_ffi::resolve_voice_dir(&voices, slug).unwrap_err();
        assert!(
            e.contains("voice pack"),
            "`{slug}` slug must not escape the voices dir, got: {e}"
        );
    }
}

/// Device-gated parity-path synthesis through the ABI with the preset pack.
/// Codes dump format matches the CLI's `--codes-out` (frame-level here;
/// byte-compare vs CLI is Task 5's gate).
#[test]
fn ffi_synthesize_battery01() {
    if !native_dylibs_present() || !repo_root().join("models/vieneu_turbo").exists() {
        eprintln!("skip ffi_synthesize_battery01: device artifacts absent");
        return;
    }
    let _g = env_guard();
    clear_env();
    let dir = std::env::temp_dir().join(format!("vieneu-ffitest-synth-{}", std::process::id()));
    let cleanup = dir.display().to_string();
    let app = dir.join("app_root");
    std::fs::create_dir_all(app.join("lib")).unwrap();
    std::fs::create_dir_all(app.join("voices")).unwrap();
    vieneu_platform::link_or_copy(&repo_root().join("models/vieneu_turbo"), &app.join("vieneu_turbo")).unwrap();
    vieneu_platform::link_or_copy(&repo_root().join("models/moss_onnx"), &app.join("moss_onnx")).unwrap();
    vieneu_platform::link_or_copy(
        &repo_root().join("models/voices/minh_quan_pro"),
        &app.join("voices/minh_quan_pro"),
    )
    .unwrap();
    vieneu_platform::link_or_copy(
        &repo_root().join("third_party/sea-g2p/python/sea_g2p/sea_g2p.bin"),
        &app.join("sea_g2p.bin"),
    )
    .unwrap();
    vieneu_platform::link_or_copy(&ort_so(), &app.join("lib").join(vieneu_platform::ort_dylib_name())).unwrap();
    vieneu_platform::link_or_copy(
        &g2p_so(),
        &app.join("lib").join(vieneu_platform::sea_g2p_dylib_name()),
    )
    .unwrap();

    let mut err = new_err_out();
    let p = cstring(app.to_str().unwrap());
    let h = unsafe { vieneu_load(p.as_ptr(), &mut *err) };
    assert!(!h.is_null(), "load failed: {}", take_err(*err));

    let text = std::fs::read_to_string(repo_root().join("crates/vie-vieneu-turbo/tests/fixtures/battery-01/text.txt"))
        .unwrap();
    let out = dir.join("out.wav");
    let codes_file = dir.join("out.codes");
    let result = unsafe {
        take_synth(
            vieneu_synthesize(
                h,
                cstring(&text).as_ptr(),
                cstring("minh_quan_pro").as_ptr(),
                cstring(out.to_str().unwrap()).as_ptr(),
                cstring(codes_file.to_str().unwrap()).as_ptr(),
                &mut *err,
            ),
            *err,
        )
    };
    unsafe { vieneu_free_handle(h) };
    let fields: Vec<&str> = result.split_whitespace().collect();
    let val = |k: &str| -> Option<u64> {
        fields
            .iter()
            .find(|f| f.starts_with(k))
            .and_then(|f| f[k.len()..].parse().ok())
    };
    assert_eq!(fields.len(), 4, "result string fields: {result}");
    assert!(val("frames=").is_some(), "result must start with frames=N: {result}");
    assert!(val("samples=").is_some(), "result must carry samples=M: {result}");
    assert!(
        fields.iter().any(|f| f.starts_with("secs=")
            && f["secs=".len()..].parse::<f64>().map(|s| s >= 0.0).unwrap_or(false)),
        "result must carry secs=S.SSS: {result}"
    );
    assert!(
        result.ends_with("cap=0") || result.ends_with("cap=1"),
        "result must end with cap=0|1: {result}"
    );
    let samples = val("samples=").unwrap() as u64;
    let meta = std::fs::metadata(&out).unwrap_or_else(|e| panic!("out.wav metadata: {e}"));
    assert!(meta.len() > 44, "out.wav must carry payload > 44 bytes");
    let meta_codes = std::fs::metadata(&codes_file).unwrap_or_else(|e| panic!("codes metadata: {e}"));
    assert!(meta_codes.len() > 0, "codes dump must exist");
    let frames_in_codes = std::fs::read_to_string(&codes_file)
        .unwrap()
        .lines()
        .count() as u64;
    assert_eq!(
        frames_in_codes,
        val("frames=").unwrap(),
        "codes dump must have one line per frame"
    );
    // sanity: one frame == 3840 samples @ 48 kHz (§Graphs)
    assert_eq!(samples % 3840, 0, "samples must be a multiple of 3840");
    let _ = std::fs::remove_dir_all(&cleanup);
    clear_env();
}

/// Consumes the owned result string (or takes the error) and drops the slot.
fn take_synth(s: *mut c_char, err: *mut c_char) -> String {
    if !s.is_null() {
        let owned = unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned();
        unsafe { vieneu_free(s) };
        return owned;
    }
    panic!("synthesize failed: {}", take_err(err));
}

// ---- Task 3: enroll ----

/// Device-independent: name rules run before any audio/graph work, and the
/// refusals live in pure helpers.
#[test]
fn ffi_enroll_name_rules() {
    let e = vieneu_ffi::validate_enroll_name("").unwrap_err();
    assert!(e.contains("empty"), "empty name: {e}");
    let e = vieneu_ffi::validate_enroll_name("a".repeat(41).as_str()).unwrap_err();
    assert!(e.contains("40"), "41-char name must name the 40 limit: {e}");
    let e = vieneu_ffi::validate_enroll_name("bad—name").unwrap_err();
    assert!(e.contains("em dash"), "em-dash name: {e}");
    // A voice name IS a voice pack slug: `.' / `..' would write the pack
    // outside voices/<name>/ — rejected with the name rules. Names carrying
    // separators are the same escape in path form (`create_dir_all` would
    // build the pack outside voices/, and resolve_voice_dir could never
    // find it again).
    for name in [".", "..", "../x", "a/b", "x\\y"] {
        let e = vieneu_ffi::validate_enroll_name(name).unwrap_err();
        assert!(e.contains(name), "name {name:?} must be rejected: {e}");
    }
    vieneu_ffi::validate_enroll_name("ok-name").expect("valid name rejected");
    // pack-dir refusal wording (mirror of the CLI's --force gate)
    let dir = std::env::temp_dir().join(format!("ffi-pack-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("full")).unwrap();
    std::fs::write(dir.join("full/foo"), b"x").unwrap();
    let e = vieneu_ffi::check_pack_dir(&dir.join("full"), false).unwrap_err();
    assert!(e.contains("force"), "non-empty dir refusal must mention force: {e}");
    vieneu_ffi::check_pack_dir(&dir.join("full"), true).expect("force must allow overwrite");
    vieneu_ffi::check_pack_dir(&dir.join("absent"), false).expect("fresh dir allowed");
}

/// Loads a handle over an app_root assembled for enroll+synthesize; used by
/// both device-gated enroll tests. Skips (returns None) when artifacts absent.
fn enroll_app_root(tag: &str) -> Option<(PathBuf, /*cleanup*/ PathBuf)> {
    let need = [
        repo_root().join("models/vieneu_turbo"),
        repo_root().join("models/moss_onnx"),
        repo_root().join("crates/vie-vieneu-turbo/tests/fixtures/battery-01/out.wav"),
    ];
    if !native_dylibs_present() || need.iter().any(|p| !p.exists()) {
        eprintln!("skip enroll test {tag}: device artifacts absent");
        return None;
    }
    let dir = std::env::temp_dir().join(format!("vieneu-ffitest-enroll-{tag}-{}", std::process::id()));
    let app = dir.join("app_root");
    std::fs::create_dir_all(app.join("lib")).unwrap();
    std::fs::create_dir_all(app.join("voices")).unwrap();
    vieneu_platform::link_or_copy(&repo_root().join("models/vieneu_turbo"), &app.join("vieneu_turbo")).unwrap();
    vieneu_platform::link_or_copy(&repo_root().join("models/moss_onnx"), &app.join("moss_onnx")).unwrap();
    vieneu_platform::link_or_copy(
        &repo_root().join("third_party/sea-g2p/python/sea_g2p/sea_g2p.bin"),
        &app.join("sea_g2p.bin"),
    )
    .unwrap();
    vieneu_platform::link_or_copy(&ort_so(), &app.join("lib").join(vieneu_platform::ort_dylib_name())).unwrap();
    vieneu_platform::link_or_copy(
        &g2p_so(),
        &app.join("lib").join(vieneu_platform::sea_g2p_dylib_name()),
    )
    .unwrap();
    Some((app, dir))
}

/// Device-gated: all-zero clip dies at the core's pre-model guard; the
/// message ("zero") propagates through the ABI.
#[test]
fn ffi_enroll_zero_clip() {
    let Some((app, dir)) = enroll_app_root("zero") else { return };
    let _g = env_guard();
    clear_env();
    let mut err = new_err_out();
    let p = cstring(app.to_str().unwrap());
    let h = unsafe { vieneu_load(p.as_ptr(), &mut *err) };
    assert!(!h.is_null(), "load failed: {}", take_err(*err));
    let zero = dir.join("zero.wav");
    vieneu_core::save_wav(&[0.0; 96_000], 48_000, &zero).unwrap();
    let res = unsafe {
        vieneu_enroll(h, cstring(zero.to_str().unwrap()).as_ptr(), cstring("ffi-zero").as_ptr(), 0, &mut *err)
    };
    assert!(res.is_null(), "zero clip must fail");
    let msg = take_err(*err);
    unsafe { vieneu_free_handle(h) };
    assert!(msg.contains("zero"), "all-zero clip must say so: {msg}");
    let _ = std::fs::remove_dir_all(&dir);
    clear_env();
}

/// Device-gated: real clip'enroll → pack lands in app_root/voices/
/// ffi-enroll-01 → the SAME handle synthesizes with that slug.
#[test]
fn ffi_enroll_battery01_roundtrip() {
    let Some((app, dir)) = enroll_app_root("rt") else { return };
    let _g = env_guard();
    clear_env();
    let mut err = new_err_out();
    let p = cstring(app.to_str().unwrap());
    let h = unsafe { vieneu_load(p.as_ptr(), &mut *err) };
    assert!(!h.is_null(), "load failed: {}", take_err(*err));
    let wav = repo_root().join("crates/vie-vieneu-turbo/tests/fixtures/battery-01/out.wav");
    let res = unsafe {
        vieneu_enroll(h, cstring(wav.to_str().unwrap()).as_ptr(), cstring("ffi-enroll-01").as_ptr(), 0, &mut *err)
    };
    assert!(!res.is_null(), "enroll failed: {}", take_err(*err));
    let owned = unsafe { CStr::from_ptr(res) }.to_string_lossy().into_owned();
    unsafe { vieneu_free(res) };
    assert!(
        owned.starts_with("frames=") && owned.contains("denoise=true"),
        "enroll result string: {owned}"
    );
    assert!(app.join("voices/ffi-enroll-01").is_dir(), "pack must land in voices/");
    // Roundtrip: the enrolled pack must be synthesizable through the same ABI.
    let text = std::fs::read_to_string(repo_root().join("crates/vie-vieneu-turbo/tests/fixtures/battery-01/text.txt")).unwrap();
    let out = dir.join("rt.wav");
    let res2 = unsafe {
        vieneu_synthesize(h, cstring(&text).as_ptr(), cstring("ffi-enroll-01").as_ptr(), cstring(out.to_str().unwrap()).as_ptr(), std::ptr::null(), &mut *err)
    };
    assert!(!res2.is_null(), "synth-with-enrolled failed: {}", take_err(*err));
    let owned2 = unsafe { CStr::from_ptr(res2) }.to_string_lossy().into_owned();
    unsafe { vieneu_free(res2) };
    let fields: Vec<&str> = owned2.split_whitespace().collect();
    assert_eq!(fields.len(), 4, "result fields: {owned2}");
    assert!(owned2.starts_with("frames=") && owned2.ends_with("cap=0") || owned2.ends_with("cap=1"), "result: {owned2}");
    assert!(std::fs::metadata(&out).map(|m| m.len() > 44).unwrap_or(false), "rt.wav must exist with payload");
    unsafe { vieneu_free_handle(h) };
    let _ = std::fs::remove_dir_all(&dir);
    clear_env();
}
