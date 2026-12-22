use std::ffi::{CStr, CString};
use std::fs;
use std::path::PathBuf;
use std::ptr;

use vieffi::{vieneu_free, vieneu_reader_close, vieneu_reader_open, vieneu_reader_synthesize};

fn native_error(error: *mut std::ffi::c_char) -> String {
    if error.is_null() {
        return "missing native error message".into();
    }
    let message = unsafe { CStr::from_ptr(error) }
        .to_string_lossy()
        .into_owned();
    unsafe { vieneu_free(error) };
    message
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 3, "usage: engine_smoke MODELS_DIR OUTPUT_DIR");
    let models = CString::new(args[1].as_str()).unwrap();
    let output_dir = PathBuf::from(&args[2]);
    fs::create_dir_all(&output_dir).expect("create output directory");
    let mut error = ptr::null_mut();
    let reader = unsafe { vieneu_reader_open(models.as_ptr(), &mut error) };
    assert!(!reader.is_null(), "{}", native_error(error));

    for (engine, text, voice, rate) in [
        (c"vieneu-turbo", c"Xin chào các bạn.", c"ngoc_huyen", 48_000),
        (c"vieneu-nano", c"Xin chào các bạn.", c"ngoc_huyen", 24_000),
        (c"kokoro", c"Hello from Vie.", c"af_heart", 24_000),
        (c"supertonic-3", c"Hello from Vie.", c"F1", 44_100),
    ] {
        let name = engine.to_str().unwrap();
        let output = output_dir.join(format!("{name}.wav"));
        let output_path = CString::new(output.to_str().unwrap()).unwrap();
        let mut duration = 0.0;
        let status = unsafe {
            vieneu_reader_synthesize(
                reader,
                engine.as_ptr(),
                text.as_ptr(),
                voice.as_ptr(),
                ptr::null(),
                1.0,
                output_path.as_ptr(),
                &mut duration,
                &mut error,
            )
        };
        assert_eq!(status, 0, "{name}: {}", native_error(error));
        let wav = fs::read(output).expect("read generated WAV");
        assert_eq!(&wav[..4], b"RIFF", "{name}");
        assert_eq!(&wav[8..12], b"WAVE", "{name}");
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), rate);
        assert!(duration > 0.0 && wav[44..].iter().any(|&byte| byte != 0));
        println!("{name}: {duration:.2}s at {rate} Hz");
        // A four-word sentence; anything this long means the engine is padding or babbling.
        assert!(duration < 6.0, "{name}: clip is too long");
    }

    unsafe { vieneu_reader_close(reader) };
}
