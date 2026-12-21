//! Reproducible model and native dependency preparation for Vie.
mod desktop;
mod dev;
mod smoke;

use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    fs::{File, OpenOptions},
    io::{self, Read},
    path::{Path, PathBuf},
    process::{Command, ExitCode},
    sync::atomic::{AtomicU64, Ordering},
};
use zip::ZipArchive;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const HOSTED_MANIFEST: &str = "https://termux.io.vn/tts-engine/v1.json";
const MAX_METADATA: u64 = 8 * 1024 * 1024;
const MAX_ARCHIVE: u64 = 8 * 1024 * 1024 * 1024;
const MAX_UNPACKED: u64 = 16 * 1024 * 1024 * 1024;
static STAGE_ID: AtomicU64 = AtomicU64::new(0);
const HELP: &str = "\
vie-assets
  fetch-hosted-pack ENGINE OUTPUT    Install kokoro, vieneu-turbo, or supertonic-3
  fetch-smoke-models OUTPUT          Fetch revision-pinned CI assets
  list-smoke-models                   Print revision-pinned paths and URLs as JSON
  prepare-desktop WHEEL_PLATFORM      Prepare native deps and write paths to GITHUB_ENV
  select-ios-simulator                Read simctl JSON and print the first available iPhone UDID
  verify-wav PATH RATE                Verify a non-silent mono PCM16 WAV at RATE Hz
  serve ROOT --port PORT              Serve local static files on 127.0.0.1
";

#[derive(Deserialize)]
struct Archive {
    url: String,
    bytes: u64,
    sha256: String,
}

#[derive(Deserialize)]
struct HostedPack {
    engine: Archive,
    voices: Archive,
}

fn main() -> ExitCode {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let outcome = match args.as_slice() {
        [cmd, engine, output] if cmd == "fetch-hosted-pack" => engine
            .to_str()
            .ok_or_else(|| "engine name is not UTF-8".into())
            .and_then(|engine| fetch_hosted(engine, Path::new(output))),
        [cmd, output] if cmd == "fetch-smoke-models" => smoke::fetch(Path::new(output)),
        [cmd] if cmd == "list-smoke-models" => smoke::list(),
        [cmd, wheel] if cmd == "prepare-desktop" => wheel
            .to_str()
            .ok_or_else(|| "wheel platform is not UTF-8".into())
            .and_then(desktop::prepare),
        [cmd] if cmd == "select-ios-simulator" => dev::select_ios_simulator(),
        [cmd, path, rate] if cmd == "verify-wav" => rate
            .to_str()
            .ok_or_else(|| "WAV rate is not UTF-8".into())
            .and_then(|rate| rate.parse::<u32>().map_err(Into::into))
            .and_then(|rate| dev::verify_wav(Path::new(path), rate)),
        [cmd, root, flag, port] if cmd == "serve" && flag == "--port" => port
            .to_str()
            .ok_or_else(|| "port is not UTF-8".into())
            .and_then(|port| port.parse::<u16>().map_err(Into::into))
            .and_then(|port| dev::serve(Path::new(root), port)),
        [cmd] if cmd == "-h" || cmd == "--help" => {
            print!("{HELP}");
            Ok(())
        }
        _ => {
            eprintln!("{HELP}");
            Err("invalid arguments".into())
        }
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("vie-assets: {error}");
            ExitCode::FAILURE
        }
    }
}

fn https(url: &str) -> Result<()> {
    if !url.starts_with("https://") || url.contains(['\r', '\n', '\0']) {
        return Err("download URL must use HTTPS and contain no control characters".into());
    }
    Ok(())
}

fn curl(url: &str, output: &Path, limit: u64) -> Result<()> {
    https(url)?;
    checked(
        Command::new("curl")
            // --disable must be first: do not inherit settings from .curlrc.
            .args([
                "--disable",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--retry",
                "4",
                "--connect-timeout",
                "20",
                "--max-time",
                "900",
                "--globoff",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--max-filesize",
                &limit.to_string(),
            ])
            .arg("--output")
            .arg(output)
            .arg("--")
            .arg(url),
    )?;
    let len = fs::metadata(output)?.len();
    if len == 0 || len > limit {
        return Err(format!("download has invalid size: {} bytes", len).into());
    }
    Ok(())
}

fn checked(cmd: &mut Command) -> Result<()> {
    let program = cmd.get_program().to_string_lossy().into_owned();
    match cmd.status() {
        Ok(status) if status.success() => Ok(()),
        Ok(status) => Err(format!("{program} failed: {status}").into()),
        Err(error) => Err(format!("could not run {program}: {error}").into()),
    }
}

fn file_sha256(path: &Path) -> Result<String> {
    let mut src = File::open(path)?;
    let mut digest = Sha256::new();
    // Buffer allocation is fixed regardless of the asset size.
    let mut block = vec![0; 128 * 1024];
    loop {
        let len = src.read(&mut block)?;
        if len == 0 {
            return Ok(format!("{:x}", digest.finalize()));
        }
        digest.update(&block[..len]);
    }
}

fn verified_download(entry: &Archive, archive: &Path, max: u64) -> Result<()> {
    if entry.bytes == 0
        || entry.bytes > max
        || entry.sha256.len() != 64
        || !entry.sha256.bytes().all(|x| x.is_ascii_hexdigit())
    {
        return Err("invalid expected size or SHA-256 in download manifest".into());
    }
    curl(&entry.url, archive, entry.bytes)?;
    if fs::metadata(archive)?.len() != entry.bytes
        || !file_sha256(archive)?.eq_ignore_ascii_case(&entry.sha256)
    {
        return Err("download failed its size or SHA-256 check".into());
    }
    Ok(())
}

fn exists_no_follow(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

struct Stage(PathBuf);
impl Stage {
    fn new(parent: &Path) -> Result<Self> {
        fs::create_dir_all(parent)?;
        for _ in 0..1024 {
            let counter = STAGE_ID.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!(".vie-assets-{}-{counter}", std::process::id()));
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error.into()),
            }
        }
        Err("could not create a staging directory".into())
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// Accept only portable paths. In particular, reject Windows reserved names
// even on Unix, as these are the same hosted packs for every platform.
fn safe_parts(name: &str) -> Result<Vec<&str>> {
    let name = name.strip_suffix('/').unwrap_or(name);
    let parts: Vec<_> = name.split('/').collect();
    for part in &parts {
        let stem = part.split('.').next().unwrap_or("").to_ascii_uppercase();
        let device = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
            || (stem.starts_with("COM") || stem.starts_with("LPT"))
                && matches!(
                    &stem[3..],
                    "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
                );
        if part.is_empty()
            || *part == "."
            || *part == ".."
            || part.ends_with(['.', ' '])
            || part.contains(['\\', ':', '*', '?', '<', '>', '|', '"'])
            || part.chars().any(char::is_control)
            || device
        {
            return Err(format!("unsafe archive path: {name:?}").into());
        }
    }
    Ok(parts)
}

fn extract_hosted(archive: &Path, models: &Path, kind: &str) -> Result<()> {
    let mut zip = ZipArchive::new(File::open(archive)?)?;
    let mut total: u64 = 0;
    for index in 0..zip.len() {
        let entry = zip.by_index(index)?;
        let parts = safe_parts(entry.name())?;
        let file_type = entry.unix_mode().unwrap_or_default() & 0o170000;
        if !matches!(file_type, 0 | 0o100000 | 0o040000) {
            return Err(format!("non-regular archive entry: {:?}", entry.name()).into());
        }
        if entry.is_dir() {
            continue;
        }
        total = total
            .checked_add(entry.size())
            .filter(|sum| *sum <= MAX_UNPACKED)
            .ok_or("archive expands beyond its extraction limit")?;
        let mut target = models.to_path_buf();
        for (index, part) in parts.iter().enumerate() {
            target.push(part);
            if index == 0 && part.eq_ignore_ascii_case("licenses") {
                target.push(kind);
            }
        }
        write_new_entry(entry, &target)?;
    }
    Ok(())
}

fn write_new_entry(entry: zip::read::ZipFile<'_, File>, path: &Path) -> Result<()> {
    let size = entry.size();
    fs::create_dir_all(path.parent().ok_or("archive entry has no parent")?)?;
    let mut dest = OpenOptions::new().write(true).create_new(true).open(path)?;
    // Read through the end so the ZIP decoder verifies CRC. Also reject
    // an entry whose real decompressed length exceeds its announced size.
    if io::copy(&mut entry.take(size.saturating_add(1)), &mut dest)? != size {
        return Err("archive entry length differs from its declared size".into());
    }
    Ok(())
}

fn absolute(path: &Path) -> Result<PathBuf> {
    Ok(if path.is_absolute() {
        path.to_path_buf()
    } else {
        env::current_dir()?.join(path)
    })
}

fn fetch_hosted(engine: &str, output: &Path) -> Result<()> {
    if !matches!(engine, "kokoro" | "vieneu-turbo" | "supertonic-3") {
        return Err(format!("unsupported hosted engine: {engine}").into());
    }
    let output = absolute(output)?;
    if exists_no_follow(&output)? {
        return Err(format!("model directory already exists: {}", output.display()).into());
    }
    let stage = Stage::new(output.parent().ok_or("output has no parent")?)?;
    let manifest = stage.0.join("manifest.json");
    curl(HOSTED_MANIFEST, &manifest, MAX_METADATA)?;
    let mut catalog: std::collections::HashMap<String, serde_json::Value> =
        serde_json::from_reader(File::open(&manifest)?)?;
    let pack: HostedPack = serde_json::from_value(
        catalog
            .remove(engine)
            .ok_or("engine missing from hosted manifest")?,
    )?;
    let models = stage.0.join("models");
    fs::create_dir(&models)?;
    for (kind, asset) in [("engine", &pack.engine), ("voices", &pack.voices)] {
        let archive = stage.0.join(format!("{kind}.zip"));
        println!("Downloading {engine} {kind}");
        verified_download(asset, &archive, MAX_ARCHIVE)?;
        extract_hosted(&archive, &models, kind)?;
        fs::remove_file(archive)?;
    }
    if exists_no_follow(&output)? {
        return Err(format!("model directory already exists: {}", output.display()).into());
    }
    fs::rename(models, &output)?;
    println!("Installed {engine} in {}", output.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use zip::{write::SimpleFileOptions, ZipWriter};

    #[test]
    fn rejects_relative_escape_and_windows_aliases() {
        for bad in [
            "",
            "/abs",
            "a//b",
            "../x",
            "a/../x",
            "a\\b",
            "C:/file",
            "a/NUL.txt",
            "a/LPT¹",
            "a/dir. ",
            "a/./b",
            "x\0y",
        ] {
            assert!(safe_parts(bad).is_err(), "{bad:?}");
        }
        assert_eq!(
            safe_parts("voices/ngoc_huyen/ref_codes.txt").unwrap().len(),
            3
        );
        assert_eq!(safe_parts("licenses/").unwrap(), ["licenses"]);
    }

    fn archive(path: &Path, items: &[(&str, &[u8])]) -> Result<()> {
        let mut writer = ZipWriter::new(File::create(path)?);
        for (name, value) in items {
            writer.start_file(*name, SimpleFileOptions::default())?;
            writer.write_all(value)?;
        }
        writer.finish()?;
        Ok(())
    }

    #[test]
    fn checks_file_fingerprint_and_protocol() -> Result<()> {
        let stage = Stage::new(&env::temp_dir())?;
        let file = stage.0.join("digest");
        fs::write(&file, b"abc")?;
        assert_eq!(
            file_sha256(&file)?,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert!(https("http://example.com").is_err());
        assert!(https("https://example.com/file").is_ok());
        Ok(())
    }

    #[test]
    fn separates_license_names_and_disallows_overwrite() -> Result<()> {
        let stage = Stage::new(&env::temp_dir())?;
        let engine = stage.0.join("engine.zip");
        let voice = stage.0.join("voice.zip");
        let out = stage.0.join("models");
        archive(
            &engine,
            &[("licenses/NOTICE.txt", b"engine"), ("model.onnx", b"abc")],
        )?;
        archive(&voice, &[("licenses/NOTICE.txt", b"voice")])?;
        extract_hosted(&engine, &out, "engine")?;
        extract_hosted(&voice, &out, "voices")?;
        assert_eq!(fs::read(out.join("licenses/engine/NOTICE.txt"))?, b"engine");
        assert_eq!(fs::read(out.join("licenses/voices/NOTICE.txt"))?, b"voice");
        assert!(extract_hosted(&engine, &out, "engine").is_err());
        Ok(())
    }

    #[test]
    fn disallows_zip_symlink() -> Result<()> {
        let stage = Stage::new(&env::temp_dir())?;
        let archive = stage.0.join("pack.zip");
        let mut writer = ZipWriter::new(File::create(&archive)?);
        writer.add_symlink("outside", "../outside", SimpleFileOptions::default())?;
        writer.finish()?;
        assert!(extract_hosted(&archive, &stage.0.join("models"), "engine").is_err());
        Ok(())
    }
}
