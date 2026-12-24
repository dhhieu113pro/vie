use std::ffi::{c_char, c_int, CString};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use serde_json::{json, Value};
use vie_vieneu_turbo::audio::wav_bytes;
use vie_vieneu_turbo::catalog::{self, default_voice_slug, VOICE_METADATA};
use vie_vieneu_turbo::engine::{Engine, EngineKind, NanoEngine};
use vie_vieneu_turbo::OrtEnv;
use vie_kokoro::{assets::VOICES as KOKORO_VOICES, KokoroEngine};
use vie_supertonic::{assets::VOICES as SUPERTONIC_VOICES, engine::SupertonicEngine};

use super::{clear_err, isolated, set_err, take_utf8};

// Turbo's small decode steps get slower with more threads.
// shortcut: measured on one x64 PC only, time it on a phone before trusting 2 there.
const TURBO_THREADS: usize = 2;

enum LoadedEngine {
    Turbo(Box<Engine>),
    Nano(Box<NanoEngine>),
    Kokoro(Box<KokoroEngine>),
    Supertonic(Box<SupertonicEngine>),
}

impl LoadedEngine {
    fn kind(&self) -> EngineKind {
        match self {
            Self::Turbo(_) => EngineKind::Turbo,
            Self::Nano(_) => EngineKind::Nano,
            Self::Kokoro(_) => EngineKind::Kokoro,
            Self::Supertonic(_) => EngineKind::Supertonic,
        }
    }

    fn load(kind: EngineKind, root: &Path) -> Result<Self, String> {
        if !kind.assets_present(root) {
            return Err(format!("{} is not installed", kind.name()));
        }
        let ort = OrtEnv::from_env()?;
        Ok(match kind {
            EngineKind::Turbo => Self::Turbo(Box::new(Engine::load_with_ort(
                root,
                ort.with_cpu_threads(TURBO_THREADS),
            )?)),
            EngineKind::Nano => Self::Nano(Box::new(NanoEngine::load(root)?)),
            EngineKind::Kokoro => {
                Self::Kokoro(Box::new(KokoroEngine::load(&root.join("kokoro"), &ort)?))
            }
            EngineKind::Supertonic => Self::Supertonic(Box::new(SupertonicEngine::load(
                &root.join("supertonic"),
                &ort,
            )?)),
        })
    }
}

// This receipt is written atomically by the mobile install adapter. A change
// forces a fresh session even when the engine kind and directory stay the same.
fn installed_revision(root: &Path, kind: EngineKind) -> Option<Vec<u8>> {
    let path = root
        .join(".reader-replay")
        .join(format!("{}.json", kind.model_id()));
    let mut receipt = Vec::new();
    fs::File::open(path)
        .ok()?
        .take(1025)
        .read_to_end(&mut receipt)
        .ok()?;
    (receipt.len() <= 1024).then_some(receipt)
}

#[derive(Default)]
struct Reader {
    engine: Option<LoadedEngine>,
    revision: Option<Vec<u8>>,
}

impl Reader {
    fn engine(&mut self, kind: EngineKind, root: &Path) -> Result<&mut LoadedEngine, String> {
        let revision = installed_revision(root, kind);
        if self.engine.as_ref().map(LoadedEngine::kind) != Some(kind) || self.revision != revision {
            // Release the previous model before allocating another one's sessions.
            self.engine = None;
            self.engine = Some(LoadedEngine::load(kind, root)?);
            self.revision = revision;
        }
        Ok(self.engine.as_mut().expect("engine loaded"))
    }
}

pub struct ReaderHandle {
    root: PathBuf,
    reader: Mutex<Reader>,
    cancelled_stream: AtomicU64,
}

fn engine_kind(value: *const c_char) -> Result<EngineKind, String> {
    let id = take_utf8(value, "model_id")?;
    EngineKind::from_model_id(id).ok_or_else(|| format!("unknown engine: {id}"))
}

fn voice_id<'a>(value: *const c_char) -> Result<Option<&'a str>, String> {
    if value.is_null() {
        return Ok(None);
    }
    let id = take_utf8(value, "voice_id")?;
    if matches!(id, "." | "..") || id.contains(['/', '\\', ':']) {
        return Err("invalid voice id".into());
    }
    Ok((!id.is_empty()).then_some(id))
}

fn status(result: Result<(), String>, error: *mut *mut c_char) -> c_int {
    match result {
        Ok(()) => {
            clear_err(error);
            0
        }
        Err(message) => {
            set_err(error, message);
            -1
        }
    }
}

/// Create a reader handle. Model sessions are loaded lazily by the first job.
/// Configure the process libraries before the first model is loaded.
///
/// # Safety
/// `models_root` is a valid C string and `error`, if supplied, is writable.
#[no_mangle]
pub unsafe extern "C" fn vieneu_reader_open(
    models_root: *const c_char,
    error: *mut *mut c_char,
) -> *mut ReaderHandle {
    match isolated(|| {
        let root = PathBuf::from(take_utf8(models_root, "models_root")?);
        if !root.is_dir() {
            return Err(format!("missing models root: {}", root.display()));
        }
        Ok(ReaderHandle {
            root,
            reader: Mutex::new(Reader::default()),
            cancelled_stream: AtomicU64::new(0),
        })
    }) {
        Ok(reader) => {
            clear_err(error);
            Box::into_raw(Box::new(reader))
        }
        Err(message) => {
            set_err(error, message);
            std::ptr::null_mut()
        }
    }
}

/// Write mono PCM16 WAV to a caller-owned path and return its duration in seconds.
///
/// # Safety
/// The handle stays alive for the call. Inputs are valid C strings, with NULL
/// allowed for voice and language. Output pointers, if supplied, are writable.
#[no_mangle]
pub unsafe extern "C" fn vieneu_reader_synthesize(
    handle: *const ReaderHandle,
    model: *const c_char,
    text: *const c_char,
    voice: *const c_char,
    language: *const c_char,
    speed: f32,
    output: *const c_char,
    duration: *mut f64,
    error: *mut *mut c_char,
) -> c_int {
    status(
        isolated(|| {
            let handle = unsafe { handle.as_ref() }.ok_or("reader handle is null")?;
            let kind = engine_kind(model)?;
            let text = take_utf8(text, "text")?;
            let output = take_utf8(output, "output")?;
            if text.trim().is_empty() || !speed.is_finite() || speed <= 0.0 {
                return Err("synthesis requires text and a positive speed".into());
            }
            let voice = voice_id(voice)?;
            let language = if language.is_null() {
                None
            } else {
                Some(take_utf8(language, "language")?)
            };
            let mut reader = handle.reader.lock().map_err(|error| error.to_string())?;
            let (pcm, sample_rate) = match reader.engine(kind, &handle.root)? {
                LoadedEngine::Turbo(engine) => (
                    engine
                        .synthesize(
                            text,
                            voice.unwrap_or_else(|| default_voice_slug()),
                            &handle.root,
                        )?
                        .0,
                    48_000,
                ),
                LoadedEngine::Nano(engine) => (
                    engine
                        .synthesize(
                            text,
                            voice.unwrap_or_else(|| default_voice_slug()),
                            &handle.root,
                        )?
                        .0,
                    engine.sample_rate(),
                ),
                LoadedEngine::Kokoro(engine) => (
                    engine.synthesize(text, voice, language, speed)?,
                    engine.sample_rate(),
                ),
                LoadedEngine::Supertonic(engine) => {
                    (engine.synthesize(text, voice, language, speed, 42)?, 44_100)
                }
            };
            if pcm.is_empty() {
                return Err("engine returned no audio".into());
            }
            fs::write(output, wav_bytes(&pcm, sample_rate))
                .map_err(|error| format!("write audio: {error}"))?;
            if let Some(duration) = unsafe { duration.as_mut() } {
                *duration = pcm.len() as f64 / f64::from(sample_rate);
            }
            Ok(())
        }),
        error,
    )
}

type EmitPcm = extern "C" fn(*const f32, usize) -> c_int;

/// Deliver Turbo mono PCM at 48 kHz. Use a monotonically increasing nonzero
/// stream ID for this handle. The callback can return nonzero to stop.
/// The callback runs on the caller's thread; its sample pointer is borrowed
/// for the duration of the callback.
///
/// # Safety
/// The handle stays alive throughout the call, inputs are valid C strings,
/// voice can be NULL, and `error`, if supplied, is writable.
#[no_mangle]
pub unsafe extern "C" fn vieneu_reader_stream_turbo(
    handle: *const ReaderHandle,
    text: *const c_char,
    voice: *const c_char,
    stream_id: u64,
    emit: Option<EmitPcm>,
    error: *mut *mut c_char,
) -> c_int {
    status(
        isolated(|| {
            let handle = unsafe { handle.as_ref() }.ok_or("reader handle is null")?;
            let text = take_utf8(text, "text")?;
            if text.trim().is_empty() {
                return Err("synthesis requires text".into());
            }
            let voice = voice_id(voice)?.unwrap_or_else(|| default_voice_slug());
            let emit = emit.ok_or("PCM callback is null")?;
            let cancelled = || stream_id <= handle.cancelled_stream.load(Ordering::Acquire);
            if cancelled() {
                return Err("Turbo stream cancelled".into());
            }
            let mut reader = handle.reader.lock().map_err(|error| error.to_string())?;
            if cancelled() {
                return Err("Turbo stream cancelled".into());
            }
            let LoadedEngine::Turbo(engine) = reader.engine(EngineKind::Turbo, &handle.root)?
            else {
                unreachable!("Turbo was loaded")
            };
            engine.stream(text, voice, &handle.root, |samples| {
                if !cancelled() && emit(samples.as_ptr(), samples.len()) == 0 {
                    Ok(())
                } else {
                    Err("Turbo stream cancelled".into())
                }
            })
        }),
        error,
    )
}

/// Cancel pending and active Turbo streams up to and including `stream_id`.
/// May be called from another thread while the handle is in use.
///
/// # Safety
/// Pass NULL or a live reader handle.
#[no_mangle]
pub unsafe extern "C" fn vieneu_reader_cancel_through(handle: *const ReaderHandle, stream_id: u64) {
    if let Some(handle) = unsafe { handle.as_ref() } {
        handle
            .cancelled_stream
            .fetch_max(stream_id, Ordering::Release);
    }
}

fn voice_row(id: &str, female: bool) -> Value {
    json!({
        "id": id,
        "name": id,
        "description": if female { "Nữ" } else { "Nam" },
        "gender": if female { "female" } else { "male" },
    })
}

fn voices(kind: EngineKind, root: &Path) -> Result<Vec<Value>, String> {
    Ok(match kind {
        EngineKind::Kokoro => KOKORO_VOICES
            .iter()
            .map(|id| voice_row(id, id.as_bytes().get(1) == Some(&b'f')))
            .collect(),
        EngineKind::Supertonic => SUPERTONIC_VOICES
            .iter()
            .map(|id| voice_row(id, id.starts_with('F')))
            .collect(),
        EngineKind::Turbo | EngineKind::Nano => {
            let dir = root.join("voices");
            let entries = match fs::read_dir(&dir) {
                Ok(entries) => entries,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
                Err(error) => return Err(format!("read voices: {error}")),
            };
            let mut names: Vec<_> = entries
                .filter_map(Result::ok)
                .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
                .filter_map(|entry| entry.file_name().into_string().ok())
                .collect();
            names.sort();
            names
                .into_iter()
                .map(|id| {
                    let entry = catalog::lookup(&id);
                    let name = entry
                        .as_ref()
                        .and_then(|value| value["name"].as_str())
                        .unwrap_or(&id);
                    let gender = entry
                        .as_ref()
                        .and_then(|value| value["gender"].as_str())
                        .unwrap_or("male");
                    json!({
                        "id": id,
                        "name": name,
                        "description": catalog::label(&id, &dir.join(&id)),
                        "gender": gender.to_ascii_lowercase(),
                    })
                })
                .collect()
        }
    })
}

/// Return the voice catalog as UTF-8 JSON. Free a successful result with
/// `vieneu_free`. The operation does not load a model.
///
/// # Safety
/// The handle remains alive, model is a valid C string, and `error`, if
/// supplied, is writable.
#[no_mangle]
pub unsafe extern "C" fn vieneu_reader_voices(
    handle: *const ReaderHandle,
    model: *const c_char,
    error: *mut *mut c_char,
) -> *mut c_char {
    match isolated(|| {
        let handle = unsafe { handle.as_ref() }.ok_or("reader handle is null")?;
        let rows = voices(engine_kind(model)?, &handle.root)?;
        CString::new(serde_json::to_vec(&rows).map_err(|error| error.to_string())?)
            .map_err(|error| error.to_string())
    }) {
        Ok(rows) => {
            clear_err(error);
            rows.into_raw()
        }
        Err(message) => {
            set_err(error, message);
            std::ptr::null_mut()
        }
    }
}

/// Enroll a native WAV sample and save the resulting voice to the model root.
///
/// # Safety
/// The handle stays alive for the call; model, id, label and wav are valid
/// C strings, and `error`, if supplied, is writable.
#[no_mangle]
pub unsafe extern "C" fn vieneu_reader_enroll(
    handle: *const ReaderHandle,
    model: *const c_char,
    id: *const c_char,
    label: *const c_char,
    wav: *const c_char,
    error: *mut *mut c_char,
) -> c_int {
    status(
        isolated(|| {
            let handle = unsafe { handle.as_ref() }.ok_or("reader handle is null")?;
            let kind = engine_kind(model)?;
            if !matches!(kind, EngineKind::Nano | EngineKind::Turbo) {
                return Err("this engine does not support cloning".into());
            }
            let id = take_utf8(id, "voice_id")?;
            if id.is_empty()
                || id.len() > 40
                || matches!(id, "." | "..")
                || !id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
            {
                return Err("invalid voice id".into());
            }
            let label = take_utf8(label, "label")?;
            let audio = Path::new(take_utf8(wav, "wav")?);
            let size = fs::metadata(audio)
                .map_err(|error| error.to_string())?
                .len();
            if !(44..=32 * 1024 * 1024).contains(&size) {
                return Err("choose a WAV at most 32 MB".into());
            }
            let (samples, rate) = vie_vieneu_turbo::read_wav_mono(audio)?;
            if samples.is_empty() || samples.len() as f64 / f64::from(rate) > 120.0 {
                return Err("choose a WAV with audio of at most 120 seconds".into());
            }

            let mut reader = handle.reader.lock().map_err(|error| error.to_string())?;
            let voices = handle.root.join("voices");
            fs::create_dir_all(&voices).map_err(|error| error.to_string())?;
            let pack = voices.join(id);
            fs::create_dir(&pack).map_err(|error| format!("create voice {id}: {error}"))?;
            let result = (|| {
                match kind {
                    EngineKind::Turbo => {
                        let ort = OrtEnv::from_env()?;
                        let inventory = vie_vieneu_turbo::Inventory::from_models_dir(
                            &handle.root.join("vieneu_turbo"),
                        )?;
                        let mut assets = vie_vieneu_turbo::enroll::load_assets(&inventory, &ort)?;
                        let voice = vie_vieneu_turbo::enroll::enroll_clip(
                            &inventory,
                            &mut assets,
                            &samples,
                            rate,
                            false,
                        )?;
                        vie_vieneu_turbo::save_voice_pack(&pack, &voice)?;
                    }
                    EngineKind::Nano => {
                        let LoadedEngine::Nano(engine) = reader.engine(kind, &handle.root)? else {
                            unreachable!("Nano was loaded");
                        };
                        engine.enroll(&samples, rate, false, &handle.root, id)?;
                    }
                    _ => unreachable!("voice cloning engine was validated"),
                }
                let metadata = json!({
                    "label": id,
                    "description": label,
                    "mine": true,
                    "gender": "",
                    "engine": if kind == EngineKind::Nano { "Nano" } else { "Turbo" },
                });
                let bytes = serde_json::to_vec(&metadata).map_err(|error| error.to_string())?;
                fs::write(pack.join(VOICE_METADATA), bytes)
                    .map_err(|error| format!("save voice metadata: {error}"))
            })();
            if result.is_err() {
                let _ = fs::remove_dir_all(pack);
            }
            result
        }),
        error,
    )
}

/// Release a reader handle and its resident engine.
///
/// # Safety
/// Pass NULL or a handle from `vieneu_reader_open` that is no longer in use.
/// Each non-null handle may be closed only once.
#[no_mangle]
pub unsafe extern "C" fn vieneu_reader_close(handle: *mut ReaderHandle) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::{CStr, CString};
    use std::ptr::{null, null_mut};

    use super::*;

    #[test]
    fn reader_opens_before_install_and_reports_missing_models() {
        let path = CString::new(std::env::temp_dir().to_str().unwrap()).unwrap();
        let mut error = null_mut();
        let reader = unsafe { vieneu_reader_open(path.as_ptr(), &mut error) };
        assert!(!reader.is_null());
        assert!(error.is_null());

        let missing_root =
            std::env::temp_dir().join(format!("vieneu-reader-{}", std::process::id()));
        let handle = ReaderHandle {
            root: missing_root,
            reader: Mutex::new(Reader::default()),
            cancelled_stream: AtomicU64::new(0),
        };
        let result = unsafe {
            vieneu_reader_synthesize(
                &handle,
                c"kokoro".as_ptr(),
                c"Hello".as_ptr(),
                null(),
                null(),
                1.0,
                c"unused.wav".as_ptr(),
                null_mut(),
                &mut error,
            )
        };
        assert_eq!(result, -1);
        assert!(unsafe { CStr::from_ptr(error) }
            .to_str()
            .unwrap()
            .contains("not installed"));
        unsafe { crate::vieneu_free(error) };
        unsafe { vieneu_reader_close(reader) };
    }

    #[test]
    fn reader_rejects_voice_paths_and_unknown_engines() {
        for value in [c"../voice", c"..", c"a/b", c"a\\b", c"C:voice"] {
            assert!(voice_id(value.as_ptr()).is_err());
        }
        assert_eq!(voice_id(c"huhi-123".as_ptr()).unwrap(), Some("huhi-123"));
        for (id, kind) in [
            (c"supertonic-3", EngineKind::Supertonic),
            (c"vieneu-turbo", EngineKind::Turbo),
            (c"vieneu-nano", EngineKind::Nano),
            (c"kokoro", EngineKind::Kokoro),
        ] {
            assert_eq!(engine_kind(id.as_ptr()).unwrap(), kind);
        }
        assert!(engine_kind(c"unknown".as_ptr()).is_err());
    }
}
