//! `ffi_host` — the dart:ffi call pattern, proven outside Dart: dlopen the
//! built `libvieneu_ffi.so`, resolve the five symbols by NAME at runtime,
//! then load → synthesize → enroll → synthesize → free. Every symbol found
//! here by name is symbol-for-symbol what Dart's DynamicLibrary.lookup does.
//!
//! usage: ffi_host <libso> <app_root> <out_dir> <text_file> [ref_wav]
//! Writes under out_dir: host_synth.wav, host_synth.codes, and (with
//! ref_wav) host_enroll_wavs/{host_enroll_synth.wav,.codes}.
//! Exit 0 only if every call returned a success result string.

use libloading::Library;
use std::ffi::{c_char, c_int, CStr, CString};
use std::path::Path;
use std::ptr;

type LoadFn = unsafe extern "C" fn(*const c_char, *mut *mut c_char) -> *mut u8;
type SynthFn = unsafe extern "C" fn(
    *mut u8,
    *const c_char,
    *const c_char,
    *const c_char,
    *const c_char,
    *mut *mut c_char,
) -> *mut c_char;
type EnrollFn = unsafe extern "C" fn(*mut u8, *const c_char, *const c_char, c_int, *mut *mut c_char)
    -> *mut c_char;
type FreeFn = unsafe extern "C" fn(*mut c_char);
type FreeHandleFn = unsafe extern "C" fn(*mut u8);

struct Host {
    v_load: unsafe extern "C" fn(*const c_char, *mut *mut c_char) -> *mut u8,
    v_synth: SynthFn,
    v_enroll: EnrollFn,
    v_free: FreeFn,
    v_free_handle: FreeHandleFn,
}

fn die(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(1);
}

/// Result-or-error reader: a NULL result means the error string is owned in
/// `err_slot`; a non-NULL result is an owned success string. Both freed via
/// the ABI's free fn — the single-owner rule exercised both ways.
fn ok_or_die(p: *mut c_char, err_slot: &mut *mut c_char, v_free: &FreeFn, what: &str) -> String {
    let msg = if p.is_null() {
        if err_slot.is_null() {
            die(&format!("{what}: NULL with no error string"));
        }
        unsafe { CStr::from_ptr(*err_slot) }.to_string_lossy().into_owned()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    };
    if p.is_null() {
        if !err_slot.is_null() {
            unsafe { (v_free)(*err_slot) };
            *err_slot = ptr::null_mut();
        }
        die(&format!("{what}: {msg}"));
    }
    unsafe { (v_free)(p) };
    println!("{what} OK: {msg}");
    msg
}

fn load_and_run(libso: &Path, app_root: &str, out_dir: &Path, text: &str, ref_wav: Option<&str>) {
    unsafe {
        let lib = Library::new(libso).map_err(|e| format!("dlopen {}: {e}", libso.display())).unwrap();
        let v_load = lib.get::<LoadFn>(b"vieneu_load\0").unwrap().into_raw();
        let v_synth = lib.get::<SynthFn>(b"vieneu_synthesize\0").unwrap().into_raw();
        let v_enroll = lib.get::<EnrollFn>(b"vieneu_enroll\0").unwrap().into_raw();
        let v_free = lib.get::<FreeFn>(b"vieneu_free\0").unwrap().into_raw();
        let v_free_handle = lib.get::<FreeHandleFn>(b"vieneu_free_handle\0").unwrap().into_raw();
        let host = Host {
            v_load: *v_load,
            v_synth: *v_synth,
            v_enroll: *v_enroll,
            v_free: *v_free,
            v_free_handle: *v_free_handle,
        };

        let mut err: *mut c_char = ptr::null_mut();
        let app = CString::new(app_root).unwrap();
        let h = (host.v_load)(app.as_ptr(), &mut err);
        if h.is_null() {
            die("load: dlopen host could not get a handle (vieneu_load): see preceding error");
        }
        let text_c = CString::new(text).unwrap();
        let slug = CString::new("minh_quan_pro").unwrap();
        std::fs::create_dir_all(out_dir).unwrap();
        let wav = out_dir.join("host_synth.wav");
        let codes = out_dir.join("host_synth.codes");
        let r = (host.v_synth)(
            h,
            text_c.as_ptr(),
            slug.as_ptr(),
            cpath(&wav).as_ptr(),
            cpath(&codes).as_ptr(),
            &mut err,
        );
        ok_or_die(r, &mut err, &host.v_free, "synthesize(minh_quan_pro)");

        if let Some(ref_wav) = ref_wav {
            let ref_c = CString::new(ref_wav).unwrap();
            let name = CString::new("ffi-host-battery-01").unwrap();
            let r = (host.v_enroll)(h, ref_c.as_ptr(), name.as_ptr(), 1, &mut err);
            ok_or_die(r, &mut err, &host.v_free, "enroll(battery-01)");

            let wavs = out_dir.join("host_enroll_wavs");
            std::fs::create_dir_all(&wavs).unwrap();
            let r = (host.v_synth)(
                h,
                text_c.as_ptr(),
                name.as_ptr(), // enrolled pack — same namespace lookup
                cpath(&wavs.join("host_enroll_synth.wav")).as_ptr(),
                cpath(&wavs.join("host_enroll_synth.codes")).as_ptr(),
                &mut err,
            );
            ok_or_die(r, &mut err, &host.v_free, "synthesize(ffi-host-battery-01)");
        }
        (host.v_free_handle)(h);
    }
    // Gate-report instrumentation, the CLI's hwm_kb pattern (main.rs:233):
    // peak RSS of THIS process, read from /proc/self/status (Android).
    let hwm = std::fs::read_to_string("/proc/self/status").ok().and_then(|s| {
        s.lines()
            .find(|l| l.starts_with("VmHWM:"))
            .and_then(|l| l.split_whitespace().nth(1)?.parse::<usize>().ok())
    });
    println!("host done VmHWM={}", hwm.map_or_else(|| "?".to_owned(), |kb| format!("{kb} kB")));
}

// small helpers: paths + err-slot bookkeeping
fn cpath(p: &Path) -> CString {
    CString::new(p.to_str().unwrap()).unwrap()
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.len() < 4 {
        die("usage: ffi_host <libso> <app_root> <out_dir> <text_file> [ref_wav]");
    }
    let ref_wav = argv
        .get(4)
        .filter(|p| Path::new(p).exists())
        .map(|p| p.as_str());
    if argv.get(4).is_some() && ref_wav.is_none() {
        // never silently skip what the caller asked to enroll
        die(&format!("ref_wav `{}` not found", argv[4]));
    }
    let text = std::fs::read_to_string(&argv[3])
        .map_err(|e| format!("read {}: {e}", argv[3]))
        .unwrap();
    load_and_run(Path::new(&argv[0]), &argv[1], Path::new(&argv[2]), text.trim(), ref_wav);
}
