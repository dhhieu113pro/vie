mod support;

use serde_json::Value;
use std::{env, ffi::CString, fs, path::Path, process};
use support::{inspect_wav, Reader};

fn installed(models: &Path, engine: &str, id: &str) -> bool {
    if id.is_empty() || matches!(id, "." | "..") || id.contains(['/', '\\', ':']) {
        return false;
    }
    match engine {
        "kokoro" => models
            .join("kokoro/voices")
            .join(format!("{id}.bin"))
            .is_file(),
        "supertonic-3" => models
            .join("supertonic/voice_styles")
            .join(format!("{id}.json"))
            .is_file(),
        "vieneu-nano" => models
            .join("voices")
            .join(id)
            .join("speaker.emb.txt")
            .is_file(),
        _ => {
            let root = models.join("voices").join(id);
            root.join("ref_codes.txt").is_file() && root.join("speaker.emb.txt").is_file()
        }
    }
}

fn execute() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let usage = "usage: reader_cli LIBVIEFFI MODELS ENGINE [OUTPUT.wav | --list-voices] [--text TEXT] [--voice ID]";
    let library = args.next().ok_or(usage)?;
    if matches!(library.as_str(), "-h" | "--help") {
        println!("{usage}");
        return Ok(());
    }
    if library == "--verify-wav" {
        let path = args
            .next()
            .ok_or("--verify-wav requires a path and sample rate")?;
        let rate = args
            .next()
            .ok_or("--verify-wav requires a sample rate")?
            .parse()
            .map_err(|_| "invalid WAV sample rate")?;
        if args.next().is_some() {
            return Err("unexpected WAV validation argument".into());
        }
        let (samples, voiced) = inspect_wav(Path::new(&path), rate, 0.0)?;
        if !voiced {
            return Err(format!("no non-silent PCM: {path}"));
        }
        println!(
            "{path} ({:.2}s, mono PCM16 at {rate} Hz)",
            samples as f64 / f64::from(rate)
        );
        return Ok(());
    }
    let models = args.next().ok_or(usage)?;
    let engine = args.next().ok_or(usage)?;
    let (text, voice, rate) = match engine.as_str() {
        "vieneu-turbo" => ("Xin chào các bạn.", "ngoc_huyen", 48_000),
        "vieneu-nano" => ("Xin chào các bạn.", "ngoc_huyen", 24_000),
        "kokoro" => ("Hello from Vie.", "af_heart", 24_000),
        "supertonic-3" => ("Hello from Vie.", "F1", 44_100),
        _ => return Err(format!("unknown reader engine: {engine}")),
    };
    let (mut text, mut voice) = (text.to_owned(), voice.to_owned());
    let (mut list, mut output) = (false, None);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--list-voices" => list = true,
            "--text" => text = args.next().ok_or("--text requires a value")?,
            "--voice" => voice = args.next().ok_or("--voice requires an ID")?,
            value if !value.starts_with('-') && output.is_none() => output = Some(arg),
            _ => return Err(format!("unexpected argument: {arg}\n{usage}")),
        }
    }
    if list == output.is_some() {
        return Err(usage.into());
    }
    let models = fs::canonicalize(models).map_err(|e| e.to_string())?;
    let reader = Reader::open(Path::new(&library), &models)?;
    let engine_c = CString::new(engine.as_str()).map_err(|e| e.to_string())?;
    if list {
        let values: Vec<Value> =
            serde_json::from_str(&reader.voices(&engine_c)?).map_err(|e| e.to_string())?;
        let mut count = 0;
        for value in values {
            let Some(id) = value.get("id").and_then(Value::as_str) else {
                continue;
            };
            if installed(&models, &engine, id) {
                println!(
                    "{id}\t{}",
                    value.get("name").and_then(Value::as_str).unwrap_or(id)
                );
                count += 1;
            }
        }
        if count == 0 {
            return Err(format!(
                "no {engine} voices installed in {}",
                models.display()
            ));
        }
        return Ok(());
    }
    let output = output.ok_or(usage)?;
    let (text, voice) = (
        CString::new(text).map_err(|e| e.to_string())?,
        CString::new(voice).map_err(|e| e.to_string())?,
    );
    let seconds = reader.synthesize(&engine_c, &text, Some(&voice), Path::new(&output))?;
    let (_, voiced) = inspect_wav(Path::new(&output), rate, 0.0)?;
    if !voiced {
        return Err(format!("no non-silent PCM: {output}"));
    }
    println!("{output} ({seconds:.2}s, mono PCM16 at {rate} Hz)");
    Ok(())
}
fn main() {
    if let Err(error) = execute() {
        eprintln!("{error}");
        process::exit(1);
    }
}
