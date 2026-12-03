//! `vieffi` — the whole public surface of the Rust TTS engine as a
//! plain C ABI over `vieneu-core` (spec: `docs/specs/2026-10-30-vieffi-design.md`).
//! Re-composes core exactly the way `vieneu-cli/src/main.rs` does; the handle
//! holds `OrtEnv` + `Inventory` + `Opts` only, while graph sessions open per
//! call and drop on return (spec Memory ruling).

use std::ffi::{c_char, c_int, CStr, CString};
use std::path::{Path, PathBuf};
use std::time::Instant;
use std::sync::Mutex;

mod reader;
mod replay;
pub use replay::vieneu_reader_replay_key_v1;

pub use vie_vieneu_turbo;
pub use reader::{vieneu_reader_close, vieneu_reader_open, vieneu_reader_synthesize};

/// Opaque outside the crate: the Dart side only ever sees the pointer.
/// (fields read from Task 2 on; dead_code transient until then)
#[allow(dead_code)]
pub struct Handle {
    app_root: PathBuf,
    ort: vie_vieneu_turbo::OrtEnv,
    inv: vie_vieneu_turbo::Inventory,
    opts: vie_vieneu_turbo::Opts,
    /// Builder call 4 ruling: one Mutex serializes synthesize/enroll so two
    /// concurrent calls cannot stack ~1.5 GB sessions on the phone floor.
    lock: Mutex<()>,
}

/// Panic-free ABI: every entry runs under `catch_unwind`; a panic becomes the
/// documented error string instead of an unwinding across the C boundary.
fn isolated<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|payload| {
        let detail = payload
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "unknown panic payload".to_owned());
        Err(format!("internal panic: {detail}"))
    })
}

/// Writes an owned error string through `err_out` (never NULL-on-failure);
/// `err_out == NULL` silently drops the message — the ABI cannot report.
fn set_err(err_out: *mut *mut c_char, msg: String) {
    if err_out.is_null() {
        return;
    }
    let c = CString::new(msg)
        .unwrap_or_else(|_| CString::new("internal error: path contains NUL".to_owned()).unwrap());
    unsafe { *err_out = c.into_raw() };
}

/// Success half of the err-out contract (plan Global Constraints): the
/// caller's slot is NULLed on success, so a reused slot variable across
/// calls always matches Dart's "check the return value" pattern.
fn clear_err(err_out: *mut *mut c_char) {
    if !err_out.is_null() {
        unsafe { *err_out = std::ptr::null_mut() };
    }
}

fn take_utf8<'a>(p: *const c_char, param: &str) -> Result<&'a str, String> {
    if p.is_null() {
        return Err(format!("{param}: NULL pointer"));
    }
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|_| format!("{param}: C string is not valid UTF-8"))
}

/// Builder call 1: point the two core dynlibs at `app_root/lib` only when the
/// caller did not configure them. Single-shot app init: env::set_var before ORT
/// or anything reads the vars; the failed-`OrtEnv` OnceLock cache stays
/// process-lifetime, matching one-env-per-process in ORT itself.
/// Contract for the Dart glue: call `vieneu_load` ONCE per process, from ONE
/// thread, with ONE app root — concurrent loads race the set-if-absent env
/// writes, and a second load with a different app_root silently keeps the
/// first root's dynlibs (the env vars, once set, are read as-is by core).
fn resolve_libs(app_root: &std::path::Path) -> Result<(), String> {
    for (var, file) in [
        ("ORT_DYLIB_PATH", vieneu_platform::ort_dylib_name()),
        ("SEA_G2P_LIB", vieneu_platform::sea_g2p_dylib_name()),
    ] {
        let target = app_root.join("lib").join(file);
        if std::env::var_os(var).is_none() {
            // SAFETY: single-shot init before any core constructor reads it.
            std::env::set_var(var, &target);
        }
        let target = std::env::var_os(var)
            .map(PathBuf::from)
            .unwrap_or_else(|| app_root.join("lib").join(file));
        if !target.exists() {
            return Err(format!("missing {var} target: {}", target.display()));
        }
    }
    Ok(())
}

fn assemble(app_root: &std::path::Path) -> Result<Handle, String> {
    for d in ["vieneu_turbo", "moss_onnx", "voices"] {
        let p = app_root.join(d);
        if !p.is_dir() {
            return Err(format!("missing {d} dir: {}", p.display()));
        }
    }
    let dict = app_root.join("sea_g2p.bin");
    if !dict.is_file() {
        return Err(format!("missing sea_g2p.bin: {}", dict.display()));
    }
    resolve_libs(app_root)?;
    let ort = vie_vieneu_turbo::OrtEnv::from_env()?;
    let inv = vie_vieneu_turbo::Inventory::from_models_dir(&app_root.join("vieneu_turbo"))?;
    Ok(Handle {
        app_root: app_root.to_path_buf(),
        ort,
        inv,
        opts: vie_vieneu_turbo::Opts {
            dict_path: dict,
            codec_dir: app_root.join("moss_onnx"),
            max_frames: 300,
        },
        lock: Mutex::new(()),
    })
}

/// `vieneu_load` — constructs env + inventory + opts; opens NO graph session
/// (spec Memory ruling). NULL on failure with `*err_out` owned error string.
#[no_mangle]
pub extern "C" fn vieneu_load(app_root: *const c_char, err_out: *mut *mut c_char) -> *mut Handle {
    let r = isolated(|| {
        let dir = take_utf8(app_root, "app_root")?;
        assemble(std::path::Path::new(dir))
    });
    match r {
        Ok(h) => {
            clear_err(err_out);
            Box::into_raw(Box::new(h))
        }
        Err(e) => {
            set_err(err_out, e);
            std::ptr::null_mut()
        }
    }
}

/// Voice lookup (Global Constraints): preset + enrolled in one namespace;
/// traversal (`/`, `\`) or unknown slug fails HERE, before any graph work.
/// Relative components (`.` / `..`) carry no separator, so they are named
/// explicitly: join(".") = the voices dir, join("..") = app_root.
pub fn resolve_voice_dir(voices_dir: &Path, slug: &str) -> Result<PathBuf, String> {
    let dir = voices_dir.join(slug);
    if slug.is_empty()
        || slug == "."
        || slug == ".."
        || slug.contains('/')
        || slug.contains('\\')
        || !dir.is_dir()
    {
        return Err(format!(
            "voice pack `{slug}` not found under {}",
            voices_dir.display()
        ));
    }
    Ok(dir)
}

/// Codes dump, byte-identical to the CLI's `--codes-out` text
/// (vieneu-cli/main.rs:200-208): one frame per line, 16 space-separated
/// ints, final newline.
fn dump_codes(codes: &[[i64; 16]], path: &Path) -> Result<(), String> {
    let mut s = String::new();
    for frame in codes {
        let line: Vec<String> = frame.iter().map(|v| v.to_string()).collect();
        s.push_str(&line.join(" "));
        s.push('\n');
    }
    std::fs::write(path, s).map_err(|e| format!("codes-out: {e}"))
}

fn synthesize_call(
    h: &Handle,
    text: &str,
    slug: &str,
    out_wav: &str,
    codes_out: Option<&str>,
) -> Result<String, String> {
    let pack_dir = resolve_voice_dir(&h.app_root.join("voices"), slug)?;
    // Memory ruling: the Mutex serializes the session work; a panicked call
    // leaves no stale session (they drop inside the unwind), so the lock is
    // taken back rather than poisoning the handle forever.
    let _guard = match h.lock.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    let pack = vie_vieneu_turbo::load_voice_pack(&pack_dir)?;
    let codes = vie_vieneu_turbo::synthesize_codes(text, pack, &h.opts, &h.ort, &h.inv)?;
    if let Some(p) = codes_out {
        dump_codes(&codes, Path::new(p))?;
    }
    let mut acoustic = vie_vieneu_turbo::AcousticSession {};
    let frames = vie_vieneu_turbo::render(&codes, &mut acoustic)?;
    let mut codec = vie_vieneu_turbo::CodecSession::from_env(&h.opts.codec_dir, &h.ort)?;
    let samples = vie_vieneu_turbo::codec_decode(&frames, &mut codec)?;
    vie_vieneu_turbo::save_wav(&samples, 48000, Path::new(out_wav))?;
    let secs = samples.len() as f64 / 48000.0;
    let cap = (codes.len() as u32 >= h.opts.max_frames) as u32; // Builder call 3
    Ok(format!(
        "frames={} samples={} secs={secs:.3} cap={cap}",
        codes.len(),
        samples.len()
    ))
}

/// `vieneu_synthesize` — greedy pipeline per call (sessions open and drop
/// here, per the spec Memory ruling). Returns an owned result string
/// `"frames=N samples=M secs=S.SSS cap=0|1"`, or NULL with `*err_out` set.
///
/// # Safety
/// The handle stays alive and the input strings and output pointers are valid for the call.
#[no_mangle]
pub unsafe extern "C" fn vieneu_synthesize(
    h: *mut Handle,
    text: *const c_char,
    voice_slug: *const c_char,
    out_wav: *const c_char,
    codes_out: *const c_char,
    err_out: *mut *mut c_char,
) -> *mut c_char {
    let r = isolated(|| {
        let handle = unsafe { h.as_ref() }.ok_or_else(|| "handle: NULL pointer".to_owned())?;
        let text = take_utf8(text, "text")?;
        let slug = take_utf8(voice_slug, "voice_slug")?;
        let out = take_utf8(out_wav, "out_wav")?;
        let codes_path = if codes_out.is_null() {
            None
        } else {
            Some(take_utf8(codes_out, "codes_out")?)
        };
        synthesize_call(handle, text, slug, out, codes_path)
    });
    match r {
        Ok(s) => match CString::new(s) {
            Ok(c) => {
                clear_err(err_out);
                c.into_raw()
            }
            Err(_) => {
                set_err(err_out, "internal error: result string contains NUL".to_owned());
                std::ptr::null_mut()
            }
        },
        Err(e) => {
            set_err(err_out, e);
            std::ptr::null_mut()
        }
    }
}

/// Enroll name rules — mirror of `vieneu-cli main.rs:68-85` (trim, non-empty,
/// ≤ 40 chars, no em dash); it lives in the binary today, so it is duplicated,
/// not shared. Extraction comes when Phase-4 touches both.
pub fn validate_enroll_name(name: &str) -> Result<String, String> {
    let name = name.trim().to_owned();
    if name.is_empty() {
        return Err("voice name is empty — pass a name".into());
    }
    if name.chars().count() > 40 {
        return Err("voice name: max 40 chars".into());
    }
    if name.contains('—') {
        return Err("voice name must not contain the em dash (—)".into());
    }
    // The name IS the pack slug: `.' / `..' or a name carrying a path
    // separator would land the pack outside voices/<name>/, unresolvable
    // by resolve_voice_dir (Review Focus 3 for the enroll half).
    if name == "." || name == ".." || name.contains('/') || name.contains('\\') {
        return Err(format!("voice name `{name}` is not a valid pack directory name"));
    }
    Ok(name)
}

/// Pack-dir refusal BEFORE any audio/model work (Review Focus 4): a non-empty
/// dir is never overwritten without force (the ABI's `force` int).
pub fn check_pack_dir(pack_dir: &Path, force: bool) -> Result<(), String> {
    let has_files = std::fs::read_dir(pack_dir)
        .map(|d| d.flatten().count() > 0)
        .unwrap_or(false);
    if has_files && !force {
        return Err(format!(
            "voice pack dir `{}` already has content; pass force=1 to overwrite it",
            pack_dir.display()
        ));
    }
    Ok(())
}

fn enroll_call(h: &Handle, ref_audio: &str, name: &str, force: bool) -> Result<String, String> {
    let name = validate_enroll_name(name)?;
    let pack_dir = h.app_root.join("voices").join(&name);
    // Lock BEFORE the pack-dir check: check + write both inside the Mutex,
    // so two concurrent force=0 enrolls cannot both pass the refusal and
    // let the second silently overwrite the first's pack (review pass 1).
    let _guard = match h.lock.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    check_pack_dir(&pack_dir, force)?;
    // WAV read before any model load (same order the CLI enforces).
    let (wav, sr) = vie_vieneu_turbo::read_wav_mono(Path::new(ref_audio))?;
    let t0 = Instant::now();
    let mut assets = vie_vieneu_turbo::enroll::load_assets(&h.inv, &h.ort)?;
    // The FFI takes no denoise switch: greedy-only v1 = the CLI's default
    // (`denoise = true`), the result string carries the bool for ABI v2.
    let mut pack = vie_vieneu_turbo::enroll::enroll_clip(&h.inv, &mut assets, &wav, sr, true)?;
    vie_vieneu_turbo::save_voice_pack(&pack_dir, &pack)?;
    pack.dir = pack_dir;
    let secs = t0.elapsed().as_secs_f64();
    Ok(format!("frames={} denoise=true secs={secs:.2}", pack.codes.len()))
}

/// `vieneu_enroll` — ref-audio clip → voice pack at app_root/voices/<name>/
/// (preset + enrolled live in one namespace). Name rules + pack-dir refusal
/// run before any audio work. Returns the owned
/// `"frames=N denoise=bool secs=S.SS"` or NULL with `*err_out` set.
///
/// # Safety
/// The handle stays alive and the input strings and output pointers are valid for the call.
#[no_mangle]
pub unsafe extern "C" fn vieneu_enroll(
    h: *mut Handle,
    ref_audio: *const c_char,
    name: *const c_char,
    force: c_int,
    err_out: *mut *mut c_char,
) -> *mut c_char {
    let r = isolated(|| {
        let handle = unsafe { h.as_ref() }.ok_or_else(|| "handle: NULL pointer".to_owned())?;
        let wav = take_utf8(ref_audio, "ref_audio")?;
        let name = take_utf8(name, "name")?;
        enroll_call(handle, wav, name, force != 0)
    });
    match r {
        Ok(s) => match CString::new(s) {
            Ok(c) => {
                clear_err(err_out);
                c.into_raw()
            }
            Err(_) => {
                set_err(err_out, "internal error: result string contains NUL".to_owned());
                std::ptr::null_mut()
            }
        },
        Err(e) => {
            set_err(err_out, e);
            std::ptr::null_mut()
        }
    }
}

/// `vieneu_free` — frees any owned string the ABI returned. `NULL` is a
/// documented no-op; strings are single-owner (freed exactly once, here).
///
/// # Safety
/// A non-null pointer comes from this ABI and has not already been freed.
#[no_mangle]
pub unsafe extern "C" fn vieneu_free(s: *mut c_char) {
    if s.is_null() {
        return;
    }
    drop(unsafe { CString::from_raw(s) });
}

/// `vieneu_free_handle` — frees a handle `vieneu_load` returned. `NULL` no-op.
///
/// # Safety
/// A non-null pointer comes from this ABI and has not already been freed.
#[no_mangle]
pub unsafe extern "C" fn vieneu_free_handle(h: *mut Handle) {
    if h.is_null() {
        return;
    }
    drop(unsafe { Box::from_raw(h) });
}
