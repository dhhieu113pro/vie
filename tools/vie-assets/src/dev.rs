//! Local-only utilities used by CI; no new native dependencies.
use super::{safe_parts, File, Path, PathBuf, Result};
use serde::{
    de::{MapAccess, Visitor},
    Deserialize, Deserializer,
};
use std::{
    fs,
    io::{self, BufRead, BufReader, Read, Write},
    net::{Ipv4Addr, SocketAddrV4, TcpListener, TcpStream},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    thread,
    time::Duration,
};

#[derive(Deserialize)]
struct SimctlList {
    devices: RuntimeDevices,
}
struct RuntimeDevices(Vec<(String, Vec<Device>)>);
#[derive(Deserialize)]
struct Device {
    name: String,
    udid: String,
    #[serde(rename = "isAvailable")]
    available: Option<bool>,
}

// Read the JSON object's original order, matching the first-device selection
// made by the previous simctl helper without a new serde_json feature.
impl<'de> Deserialize<'de> for RuntimeDevices {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Ordered;
        impl<'de> Visitor<'de> for Ordered {
            type Value = RuntimeDevices;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a map of simulator runtimes")
            }
            fn visit_map<M: MapAccess<'de>>(
                self,
                mut map: M,
            ) -> std::result::Result<Self::Value, M::Error> {
                let mut runtimes = Vec::new();
                while let Some(runtime) = map.next_entry()? {
                    runtimes.push(runtime);
                }
                Ok(RuntimeDevices(runtimes))
            }
        }
        d.deserialize_map(Ordered)
    }
}

pub fn select_ios_simulator() -> Result<()> {
    let input = io::stdin().lock().take(4 * 1024 * 1024);
    let list: SimctlList = serde_json::from_reader(input)?;
    println!("{}", iphone_udid(&list)?);
    Ok(())
}

fn iphone_udid(list: &SimctlList) -> Result<&str> {
    let device = list
        .devices
        .0
        .iter()
        .filter(|(runtime, _)| runtime.contains(".iOS-"))
        .flat_map(|(_, devices)| devices)
        .find(|device| device.available != Some(false) && device.name.starts_with("iPhone"))
        .ok_or("no available iPhone simulator")?;
    let udid = device.udid.as_str();
    let groups = udid.split('-').collect::<Vec<_>>();
    if groups.iter().map(|p| p.len()).eq([8, 4, 4, 4, 12])
        && groups
            .iter()
            .all(|p| p.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        Ok(udid)
    } else {
        Err("invalid iPhone simulator UDID".into())
    }
}

pub fn verify_wav(path: &Path, rate: u32) -> Result<()> {
    if rate == 0 {
        return Err("WAV rate must be positive".into());
    }
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    if spec.channels != 1
        || spec.sample_rate != rate
        || spec.bits_per_sample != 16
        || spec.sample_format != hound::SampleFormat::Int
    {
        return Err(format!("expected mono {rate} Hz PCM16 WAV; got {spec:?}").into());
    }
    let mut any_nonzero = false;
    for sample in reader.samples::<i16>() {
        any_nonzero |= sample? != 0;
    }
    if !any_nonzero {
        return Err("WAV contains no nonzero samples".into());
    }
    println!(
        "{}: {} samples at {} Hz",
        path.display(),
        reader.duration(),
        rate
    );
    Ok(())
}

const HTTP_LIMIT: u64 = 16 * 1024;
const MAX_CLIENTS: usize = 32;
const IO_TIMEOUT: Duration = Duration::from_secs(15);

fn decode_path(path: &str) -> Option<String> {
    let raw = path.split('?').next()?.strip_prefix('/')?;
    let mut decoded = Vec::with_capacity(raw.len());
    let mut raw = raw.bytes();
    while let Some(byte) = raw.next() {
        if byte == b'%' {
            let first = (raw.next()? as char).to_digit(16)?;
            let second = (raw.next()? as char).to_digit(16)?;
            decoded.push(((first << 4) | second) as u8);
        } else {
            decoded.push(byte);
        }
    }
    String::from_utf8(decoded).ok()
}

fn resolve(root: &Path, request: &str) -> Option<PathBuf> {
    let path = decode_path(request)?;
    let mut target = root.to_path_buf();
    if !path.is_empty() {
        for part in safe_parts(&path).ok()? {
            if part.starts_with('.') {
                return None;
            }
            target.push(part);
        }
    }
    let target = fs::canonicalize(target).ok()?;
    let file = if target.is_dir() {
        fs::canonicalize(target.join("index.html")).ok()?
    } else {
        target
    };
    (file.starts_with(root) && file.is_file()).then_some(file)
}

fn mime(path: &Path) -> &'static str {
    match path.extension().and_then(|s| s.to_str()) {
        Some("html") => "text/html; charset=utf-8",
        Some("js" | "mjs") => "text/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("json") => "application/json",
        Some("wasm") => "application/wasm",
        Some("wav") => "audio/wav",
        _ => "application/octet-stream",
    }
}

fn response(stream: &mut TcpStream, status: &str, kind: &str, length: u64) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {length}\r\nConnection: close\r\nX-Content-Type-Options: nosniff\r\n\r\n"
    )
}

fn handle(root: &Path, mut stream: TcpStream) -> io::Result<()> {
    stream.set_read_timeout(Some(IO_TIMEOUT))?;
    stream.set_write_timeout(Some(IO_TIMEOUT))?;
    // Bound the request line and headers together; do not accept request bodies.
    let (method, target) = {
        let mut header = Vec::new();
        let mut reader = BufReader::new((&stream).take(HTTP_LIMIT));
        if reader.read_until(b'\n', &mut header)? == 0 || !header.ends_with(b"\r\n") {
            return Ok(());
        }
        let request = String::from_utf8_lossy(&header);
        let request = request
            .trim_end_matches(['\r', '\n'])
            .split_ascii_whitespace()
            .collect::<Vec<_>>();
        if request.len() != 3 || !matches!(request[2], "HTTP/1.0" | "HTTP/1.1") {
            return response(&mut stream, "400 Bad Request", "text/plain", 0);
        }
        let method = request[0].to_owned();
        let target = request[1].to_owned();
        loop {
            let mut line = Vec::new();
            if reader.read_until(b'\n', &mut line)? == 0 {
                return response(&mut stream, "400 Bad Request", "text/plain", 0);
            }
            if line == b"\r\n" {
                break;
            }
        }
        (method, target)
    };
    if !matches!(method.as_str(), "GET" | "HEAD") {
        return response(&mut stream, "405 Method Not Allowed", "text/plain", 0);
    }
    let Some(file) = resolve(root, &target) else {
        return response(&mut stream, "404 Not Found", "text/plain", 0);
    };
    let mut body = match File::open(&file) {
        Ok(body) => body,
        Err(_) => return response(&mut stream, "404 Not Found", "text/plain", 0),
    };
    response(&mut stream, "200 OK", mime(&file), body.metadata()?.len())?;
    if method == "GET" {
        io::copy(&mut body, &mut stream)?;
    }
    Ok(())
}

pub fn serve(root: &Path, port: u16) -> Result<()> {
    let root = fs::canonicalize(root)?;
    if !root.is_dir() {
        return Err("server root must be a directory".into());
    }
    let socket = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port))?;
    println!(
        "Serving {} at http://{}",
        root.display(),
        socket.local_addr()?
    );
    let root = Arc::new(root);
    let clients = Arc::new(AtomicUsize::new(0));
    for stream in socket.incoming() {
        let mut stream = stream?;
        if clients.fetch_add(1, Ordering::Relaxed) >= MAX_CLIENTS {
            clients.fetch_sub(1, Ordering::Relaxed);
            stream.set_write_timeout(Some(IO_TIMEOUT))?;
            let _ = response(&mut stream, "503 Service Unavailable", "text/plain", 0);
            continue;
        }
        let (root, clients) = (Arc::clone(&root), Arc::clone(&clients));
        thread::spawn(move || {
            let _ = handle(&root, stream);
            clients.fetch_sub(1, Ordering::Relaxed);
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Stage;

    #[test]
    fn selects_first_available_ios_device_in_input_order() -> Result<()> {
        let data: SimctlList = serde_json::from_str(
            r#"{"devices":{
          "com.apple.CoreSimulator.SimRuntime.watchOS-1":[{"name":"iPhone wrong family","udid":"00000000-0000-0000-0000-000000000000"}],
          "com.apple.CoreSimulator.SimRuntime.iOS-27-0":[{"name":"iPad","udid":"00000000-0000-0000-0000-000000000000"},{"name":"iPhone offline","isAvailable":false,"udid":"00000000-0000-0000-0000-000000000000"},{"name":"iPhone 27","udid":"10000000-0000-0000-0000-000000000000"}],
          "com.apple.CoreSimulator.SimRuntime.iOS-26-0":[{"name":"iPhone 26","udid":"20000000-0000-0000-0000-000000000000"}]
        }}"#,
        )?;
        assert_eq!(iphone_udid(&data)?, "10000000-0000-0000-0000-000000000000");
        assert!(iphone_udid(&serde_json::from_str(r#"{"devices":{}}"#)?).is_err());
        Ok(())
    }

    #[test]
    fn wave_validation_checks_rate_and_audio() -> Result<()> {
        let stage = Stage::new(&std::env::temp_dir())?;
        let wav = stage.0.join("test.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 24_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&wav, spec)?;
        writer.write_sample(0_i16)?;
        writer.finalize()?;
        assert!(verify_wav(&wav, 24_000).is_err());
        let mut writer = hound::WavWriter::create(&wav, spec)?;
        writer.write_sample(10_i16)?;
        writer.finalize()?;
        verify_wav(&wav, 24_000)?;
        assert!(verify_wav(&wav, 48_000).is_err());
        Ok(())
    }

    #[test]
    fn loopback_http_serves_wasm_and_rejects_escape() -> Result<()> {
        let stage = Stage::new(&std::env::temp_dir())?;
        let root = stage.0.join("site");
        fs::create_dir(&root)?;
        fs::write(root.join("index.html"), "<title>Vie</title>")?;
        fs::write(root.join("sample.wasm"), b"\0asm")?;
        fs::write(stage.0.join("outside"), b"private")?;
        #[cfg(unix)]
        std::os::unix::fs::symlink(stage.0.join("outside"), root.join("escape"))?;
        let root = fs::canonicalize(root)?;
        assert!(resolve(&root, "/%2e%2e/outside").is_none());
        assert!(resolve(&root, "/escape").is_none());
        assert!(resolve(&root, "/").is_some());
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let addr = listener.local_addr()?;
        let worker = thread::spawn(move || -> Result<()> {
            for _ in 0..2 {
                handle(&root, listener.accept()?.0)?;
            }
            Ok(())
        });
        for method in ["GET", "HEAD"] {
            let mut client = TcpStream::connect(addr)?;
            write!(
                client,
                "{method} /sample.wasm?test=1 HTTP/1.1\r\nHost: localhost\r\n\r\n"
            )?;
            let mut output = Vec::new();
            client.read_to_end(&mut output)?;
            let (header, body) = output.split_at(
                output
                    .windows(4)
                    .position(|part| part == b"\r\n\r\n")
                    .ok_or("missing HTTP headers")?
                    + 4,
            );
            let header = String::from_utf8_lossy(header);
            assert!(header.starts_with("HTTP/1.1 200 OK"));
            assert!(header.contains("Content-Type: application/wasm"));
            assert_eq!(body, if method == "GET" { &b"\0asm"[..] } else { &[] });
        }
        worker.join().map_err(|_| "server worker panicked")??;
        Ok(())
    }
}
