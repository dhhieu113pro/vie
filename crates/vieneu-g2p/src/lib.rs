//! Dynamic-loading wrapper around the sea-g2p C ABI (`libsea_g2p_rs.so`).
//!
//! The dylib path comes from `SEA_G2P_LIB` so the same crate works unchanged
//! when the library ships inside the app instead of the dev checkout.

#[cfg(not(target_os = "ios"))]
use libloading::{Library, Symbol};
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::path::Path;
#[cfg(not(target_os = "ios"))]
use std::sync::OnceLock;

/// ABI version this wrapper speaks; must match `SEA_G2P_ABI_VERSION` in sea_g2p.h.
const ABI_VERSION: i32 = 1;

/// Opaque handle from the C side.
#[repr(C)]
struct SeaG2p {
    _private: [u8; 0],
}

type OpenFn = unsafe extern "C" fn(*const c_char) -> *mut SeaG2p;
type CloseFn = unsafe extern "C" fn(*mut SeaG2p);
type StringFreeFn = unsafe extern "C" fn(*mut c_char);
type LastErrorFn = unsafe extern "C" fn() -> *const c_char;
type AbiVersionFn = unsafe extern "C" fn() -> c_int;
/// phonemize and normalize share the same signature.
type TransformFn = unsafe extern "C" fn(*const SeaG2p, *const c_char, c_int) -> *mut c_char;
type PuncNormFn = unsafe extern "C" fn(*const c_char) -> *mut c_char;

// The Library is leaked for the process lifetime: dropping it would dlclose the
// library out from under any Symbol still borrowed from it.
#[cfg(not(target_os = "ios"))]
static LIB: OnceLock<Library> = OnceLock::new();

#[cfg(not(target_os = "ios"))]
fn lib() -> Result<&'static Library, String> {
    if let Some(l) = LIB.get() {
        return Ok(l);
    }
    let path = std::env::var("SEA_G2P_LIB")
        .map_err(|_| "SEA_G2P_LIB is not set; it must point to libsea_g2p_rs.so".to_string())?;
    // Leaking the Library into the static: never unloaded, so symbols stay valid.
    let lib = unsafe { Library::new(&path) }
        .map_err(|e| format!("loading {path} via SEA_G2P_LIB failed: {e}"))?;
    let _ = LIB.set(lib); // on a race the loser's copy is dropped; refcounting keeps it loaded
    let lib = LIB
        .get()
        .ok_or_else(|| "sea-g2p library init failed".to_string())?;
    let abi: Symbol<AbiVersionFn> = sym(lib, b"sea_g2p_abi_version")?;
    let got = unsafe { abi() };
    if got != ABI_VERSION {
        return Err(format!(
            "sea-g2p ABI version {got} != expected {ABI_VERSION}; reinstall libsea_g2p_rs"
        ));
    }
    Ok(lib)
}

#[cfg(not(target_os = "ios"))]
fn sym<'a, T>(lib: &'a Library, name: &[u8]) -> Result<Symbol<'a, T>, String> {
    // Safety of `get` is the same contract the caller honours when invoking the symbol.
    unsafe { lib.get::<T>(name) }
        .map_err(|e| format!("resolving {} failed: {e}", String::from_utf8_lossy(name)))
}

fn last_err(f: LastErrorFn) -> String {
    let p = unsafe { f() };
    if p.is_null() {
        "sea-g2p call failed without an error message".to_string()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

struct Api {
    open: OpenFn,
    close: CloseFn,
    string_free: StringFreeFn,
    last_error: LastErrorFn,
    phonemize: TransformFn,
    normalize: TransformFn,
    punc_norm: PuncNormFn,
}

#[cfg(not(target_os = "ios"))]
fn api() -> Result<Api, String> {
    let lib = lib()?;
    Ok(Api {
        open: *sym(lib, b"sea_g2p_open")?,
        close: *sym(lib, b"sea_g2p_close")?,
        string_free: *sym(lib, b"sea_g2p_string_free")?,
        last_error: *sym(lib, b"sea_g2p_last_error")?,
        phonemize: *sym(lib, b"sea_g2p_phonemize")?,
        normalize: *sym(lib, b"sea_g2p_normalize")?,
        punc_norm: *sym(lib, b"sea_g2p_punc_norm")?,
    })
}

#[cfg(target_os = "ios")]
#[link(name = "sea_g2p_rs", kind = "static")]
extern "C" {
    fn sea_g2p_open(dict: *const c_char) -> *mut SeaG2p;
    fn sea_g2p_close(handle: *mut SeaG2p);
    fn sea_g2p_string_free(value: *mut c_char);
    fn sea_g2p_last_error() -> *const c_char;
    fn sea_g2p_abi_version() -> c_int;
    fn sea_g2p_phonemize(
        handle: *const SeaG2p,
        text: *const c_char,
        punc_norm: c_int,
    ) -> *mut c_char;
    fn sea_g2p_normalize(
        handle: *const SeaG2p,
        text: *const c_char,
        punc_norm: c_int,
    ) -> *mut c_char;
    fn sea_g2p_punc_norm(text: *const c_char) -> *mut c_char;
}

#[cfg(target_os = "ios")]
fn api() -> Result<Api, String> {
    if unsafe { sea_g2p_abi_version() } != ABI_VERSION {
        return Err("linked sea-g2p ABI version mismatch".into());
    }
    Ok(Api {
        open: sea_g2p_open,
        close: sea_g2p_close,
        string_free: sea_g2p_string_free,
        last_error: sea_g2p_last_error,
        phonemize: sea_g2p_phonemize,
        normalize: sea_g2p_normalize,
        punc_norm: sea_g2p_punc_norm,
    })
}

/// Opens the dict, runs one transform, closes the dict; punc_norm defaults to 0
/// because callers own the punctuation policy (profiles may add it later).
fn transform(
    normalize: bool,
    text: &str,
    dict_path: &Path,
    punc_norm: c_int,
) -> Result<String, String> {
    let Api {
        open,
        close,
        string_free,
        last_error,
        phonemize,
        normalize: normalizer,
        ..
    } = api()?;
    let func = if normalize { normalizer } else { phonemize };

    let dict = dict_path
        .to_str()
        .ok_or_else(|| "dict path is not valid UTF-8".to_string())?;
    let dict_c = CString::new(dict).map_err(|e| format!("dict path: {e}"))?;
    let text_c = CString::new(text).map_err(|e| format!("text: {e}"))?;

    let handle = unsafe { open(dict_c.as_ptr()) };
    if handle.is_null() {
        return Err(last_err(last_error));
    }

    let out = unsafe { func(handle, text_c.as_ptr(), punc_norm) };
    unsafe { close(handle) };
    if out.is_null() {
        return Err(last_err(last_error));
    }

    // Not `?`: the C string must be freed even when decoding fails.
    let owned = match unsafe { CStr::from_ptr(out) }.to_str() {
        Ok(s) => s.to_owned(),
        Err(e) => {
            unsafe { string_free(out) };
            return Err(format!("sea-g2p output is not UTF-8: {e}"));
        }
    };
    unsafe { string_free(out) };
    Ok(owned)
}

/// Text -> phonemes: normalisation, then G2P. `punc_norm` mirrors the C ABI's
/// final int: the Vieneu chain always runs it with `true` (`SEAPipeline.run`
/// in the Python engine, phonemize_text.py:106-113).
pub fn phonemize(text: &str, dict_path: &Path, punc_norm: bool) -> Result<String, String> {
    transform(false, text, dict_path, punc_norm as c_int)
}

/// Normalisation only — numbers, dates, units, abbreviations become words.
pub fn normalize(text: &str, dict_path: &Path) -> Result<String, String> {
    transform(true, text, dict_path, 0)
}

/// The trailing-punctuation rule on its own; needs no handle or dict.
pub fn punc_norm(text: &str) -> Result<String, String> {
    let Api {
        string_free,
        punc_norm: func,
        last_error,
        ..
    } = api()?;
    let text_c = CString::new(text).map_err(|e| format!("text: {e}"))?;
    let out = unsafe { func(text_c.as_ptr()) };
    if out.is_null() {
        return Err(last_err(last_error));
    }
    // Not `?`: the C string must be freed even when decoding fails.
    let owned = match unsafe { CStr::from_ptr(out) }.to_str() {
        Ok(s) => s.to_owned(),
        Err(e) => {
            unsafe { string_free(out) };
            return Err(format!("sea-g2p output is not UTF-8: {e}"));
        }
    };
    unsafe { string_free(out) };
    Ok(owned)
}
