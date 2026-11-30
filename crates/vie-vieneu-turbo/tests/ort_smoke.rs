//! Smoke test: ORT dylib loads at the pinned version on-device (INVENTORY.md §Pinning).

use std::path::{Path, PathBuf};

// Pinned V = 1.31.1; the `ort` crate 2.0.0-rc.15 binds ORT 1.31.0, same minor.
const ORT_V_MAJOR: u32 = 1;
const ORT_V_MINOR: u32 = 31;

fn repo_third_party_dylib() -> PathBuf {
    vieneu_platform::ort_dylib_path(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .expect("manifest dir above crate root"),
    )
}

/// Set ORT_DYLIB_PATH (the env var every later task relies on), honoring an override.
fn ensure_ort_dylib_path() -> PathBuf {
    match std::env::var("ORT_DYLIB_PATH") {
        Ok(p) => PathBuf::from(p),
        Err(_) => {
            let p = repo_third_party_dylib();
            // SAFETY: single-threaded test binary; ort reads this var once at init.
            std::env::set_var("ORT_DYLIB_PATH", &p);
            p
        }
    }
}

/// Read the runtime version string straight from the dylib (`OrtGetApiBase().GetVersionString()`).
fn read_dylib_version(lib_path: &Path) -> Result<String, String> {
    unsafe {
        let lib = libloading::Library::new(lib_path).map_err(|e| format!("dlopen {}: {e}", lib_path.display()))?;
        let get_base: libloading::Symbol<unsafe extern "C" fn() -> *const ()> =
            lib.get(b"OrtGetApiBase").map_err(|e| format!("OrtGetApiBase: {e}"))?;
        let base = get_base() as *const ort_sys_shim::OrtApiBase;
        assert!(!base.is_null(), "OrtApiBase is null");
        let version = ((*base).get_version_string)();
        std::ffi::CStr::from_ptr(version)
            .to_str()
            .map(str::to_owned)
            .map_err(|_| "version string is not UTF-8".to_owned())
    }
}

// Minimal OrtApiBase mirror so the test can read the version without libloading internals.
mod ort_sys_shim {
    use std::ffi::c_char;

    #[allow(dead_code)] // structural mirror; only get_version_string is called here
    pub struct OrtApiBase {
        pub get_api: unsafe extern "C" fn(u32) -> *const (),
        pub get_version_string: unsafe extern "C" fn() -> *const c_char,
    }
}

fn parse_major_minor(v: &str) -> Result<(u32, u32), String> {
    let mut parts = v.split('.');
    let major = parts.next().ok_or("missing major")?.parse::<u32>().map_err(|e| format!("major: {e}"))?;
    let minor = parts.next().ok_or("missing minor")?.parse::<u32>().map_err(|e| format!("minor: {e}"))?;
    Ok((major, minor))
}

#[test]
fn ort_env_initializes_at_pinned_version() {
    let dylib = ensure_ort_dylib_path();
    assert!(dylib.exists(), "dylib missing at {}", dylib.display());

    let version = read_dylib_version(&dylib).expect("read runtime version string");
    let (major, minor) = parse_major_minor(&version).expect("runtime version parses");
    assert!(
        (major, minor) == (ORT_V_MAJOR, ORT_V_MINOR),
        "runtime version {version} != pinned V {ORT_V_MAJOR}.{ORT_V_MINOR}.x"
    );

    let env = vie_vieneu_turbo::OrtEnv::from_env().expect("OrtEnv::from_env");
    assert_eq!(env.dylib_path(), dylib);
}

#[test]
fn second_session_init_in_same_process_succeeds() {
    ensure_ort_dylib_path();
    // ORT permits exactly one Environment per process, so allocator safety is
    // re-checked by creating a second session builder under the shared env.
    let first = vie_vieneu_turbo::OrtEnv::from_env().expect("first OrtEnv::from_env");
    let second = vie_vieneu_turbo::OrtEnv::from_env().expect("second OrtEnv::from_env");
    assert_eq!(first.dylib_path(), second.dylib_path());
    let _b1 = ort::session::builder::SessionBuilder::new(first.environment()).expect("first session builder");
    let _b2 = ort::session::builder::SessionBuilder::new(second.environment()).expect("second session builder");
}

/// Phase-0 fit check (INVENTORY.md §Perf): MemAvailable around loading the biggest graph.
/// Gated on VIENEU_PREFILL_ONNX so plain `cargo test` stays model-free.
#[test]
fn graph_load_mem_available_fit() {
    let graph = match std::env::var("VIENEU_PREFILL_ONNX") {
        Ok(p) => PathBuf::from(p),
        Err(_) => {
            println!("skip: VIENEU_PREFILL_ONNX not set; Phase-0 fit check runs when the graph is on-device");
            return;
        }
    };
    assert!(graph.exists(), "graph missing at {}", graph.display());

    let mem_available_kb = || {
        std::fs::read_to_string("/proc/meminfo")
            .expect("read /proc/meminfo")
            .lines()
            .find(|l| l.starts_with("MemAvailable:"))
            .and_then(|l| l.split_whitespace().nth(1).and_then(|n| n.parse::<u64>().ok()))
            .expect("MemAvailable in /proc/meminfo")
    };

    ensure_ort_dylib_path();
    let before = mem_available_kb();
    let ort_env = vie_vieneu_turbo::OrtEnv::from_env().expect("OrtEnv::from_env");
    let session = ort::session::builder::SessionBuilder::new(ort_env.environment())
        .and_then(|mut b| b.commit_from_file(&graph))
        .expect("load graph");
    let after = mem_available_kb();
    println!(
        "graph {} (file {} bytes): MemAvailable before {} KiB, after {} KiB, delta {} KiB",
        graph.display(),
        std::fs::metadata(&graph).map(|m| m.len()).unwrap_or(0),
        before,
        after,
        after as i64 - before as i64
    );
    drop(session);
}
