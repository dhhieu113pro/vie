#![allow(dead_code)] // Each Cargo example uses a different subset of the client.

use libloading::Library;
use std::{
    ffi::{c_char, c_int, c_void, CStr, CString},
    fs,
    path::Path,
    ptr,
};

type ErrorOut = *mut *mut c_char;
type Open = unsafe extern "C" fn(*const c_char, ErrorOut) -> *mut c_void;
type Close = unsafe extern "C" fn(*mut c_void);
type Free = unsafe extern "C" fn(*mut c_char);
type Voices = unsafe extern "C" fn(*const c_void, *const c_char, ErrorOut) -> *mut c_char;
type Synthesize = unsafe extern "C" fn(
    *const c_void,
    *const c_char,
    *const c_char,
    *const c_char,
    *const c_char,
    f32,
    *const c_char,
    *mut f64,
    ErrorOut,
) -> c_int;
pub type Emit = extern "C" fn(*const f32, usize) -> c_int;
type Stream = unsafe extern "C" fn(
    *const c_void,
    *const c_char,
    *const c_char,
    u64,
    Option<Emit>,
    ErrorOut,
) -> c_int;

pub struct Reader {
    library: Library,
    handle: *mut c_void,
    close: Close,
    free: Free,
}

impl Reader {
    pub fn open(library: &Path, models: &Path) -> Result<Self, String> {
        // The caller passes a trusted, built Vie library; the public C ABI
        // defines these signatures. Resolve paths before invoking the loader.
        let path = fs::canonicalize(library).map_err(|e| format!("{}: {e}", library.display()))?;
        let library = unsafe { Library::new(path) }.map_err(|e| e.to_string())?;
        let open = symbol::<Open>(&library, b"vieneu_reader_open\0")?;
        let close = symbol::<Close>(&library, b"vieneu_reader_close\0")?;
        let free = symbol::<Free>(&library, b"vieneu_free\0")?;
        let models = c_path(models)?;
        let mut error = ptr::null_mut();
        let handle = unsafe { open(models.as_ptr(), &mut error) };
        if handle.is_null() {
            return Err(owned_message(error, free, "reader open failed"));
        }
        Ok(Self {
            library,
            handle,
            close,
            free,
        })
    }

    pub fn synthesize(
        &self,
        engine: &CStr,
        text: &CStr,
        voice: Option<&CStr>,
        output: &Path,
    ) -> Result<f64, String> {
        let run = symbol::<Synthesize>(&self.library, b"vieneu_reader_synthesize\0")?;
        let output = c_path(output)?;
        let mut seconds = 0.0;
        let mut error = ptr::null_mut();
        let result = unsafe {
            run(
                self.handle,
                engine.as_ptr(),
                text.as_ptr(),
                optional_cstr(voice),
                ptr::null(),
                1.0,
                output.as_ptr(),
                &mut seconds,
                &mut error,
            )
        };
        if result != 0 {
            return Err(owned_message(error, self.free, "synthesis failed"));
        }
        Ok(seconds)
    }

    pub fn stream(
        &self,
        text: &CStr,
        voice: Option<&CStr>,
        id: u64,
        emit: Emit,
    ) -> Result<(), String> {
        let run = symbol::<Stream>(&self.library, b"vieneu_reader_stream_turbo\0")?;
        let mut error = ptr::null_mut();
        let status = unsafe {
            run(
                self.handle,
                text.as_ptr(),
                optional_cstr(voice),
                id,
                Some(emit),
                &mut error,
            )
        };
        if status != 0 {
            return Err(owned_message(error, self.free, "stream failed"));
        }
        Ok(())
    }

    pub fn voices(&self, engine: &CStr) -> Result<String, String> {
        let voices = symbol::<Voices>(&self.library, b"vieneu_reader_voices\0")?;
        let mut error = ptr::null_mut();
        let result = unsafe { voices(self.handle, engine.as_ptr(), &mut error) };
        if result.is_null() {
            return Err(owned_message(error, self.free, "list voices failed"));
        }
        Ok(owned_message(result, self.free, ""))
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        // Field destruction unloads the library only after the handle is closed.
        unsafe { (self.close)(self.handle) };
    }
}

fn symbol<T: Copy>(library: &Library, name: &[u8]) -> Result<T, String> {
    // All callers pair a literal ABI symbol with the corresponding signature.
    unsafe { library.get::<T>(name) }
        .map(|value| *value)
        .map_err(|e| e.to_string())
}
fn optional_cstr(value: Option<&CStr>) -> *const c_char {
    value.map_or(ptr::null(), CStr::as_ptr)
}
pub fn c_path(path: &Path) -> Result<CString, String> {
    let value = path
        .to_str()
        .ok_or_else(|| format!("non-UTF-8 path: {}", path.display()))?;
    CString::new(value).map_err(|e| e.to_string())
}
fn owned_message(p: *mut c_char, free: Free, fallback: &str) -> String {
    if p.is_null() {
        return fallback.to_owned();
    }
    let result = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
    unsafe { free(p) };
    result
}
pub fn inspect_wav(path: &Path, rate: u32, threshold: f32) -> Result<(u64, bool), String> {
    let mut wav = hound::WavReader::open(path).map_err(|e| e.to_string())?;
    let spec = wav.spec();
    if (
        spec.channels,
        spec.bits_per_sample,
        spec.sample_rate,
        spec.sample_format,
    ) != (1, 16, rate, hound::SampleFormat::Int)
    {
        return Err(format!(
            "expected mono PCM16 at {rate} Hz: {}",
            path.display()
        ));
    }
    let count = u64::from(wav.duration());
    let mut non_silent = false;
    for sample in wav.samples::<i16>() {
        let sample = sample.map_err(|e| e.to_string())?;
        non_silent |= (f32::from(sample) / 32768.0).abs() > threshold;
    }
    Ok((count, non_silent))
}
