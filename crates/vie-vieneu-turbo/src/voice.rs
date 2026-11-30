//! Voice pack loader — gguf/voices text format over `models/voices/<slug>/`
//! (`ref_codes.txt`, `speaker.emb.txt`; §Voice equality / §Rust types).

use std::path::Path;

use crate::types::VoicePack;

pub fn load_voice_pack(dir: &Path) -> Result<VoicePack, String> {
    let codes_path = dir.join("ref_codes.txt");
    let emb_path = dir.join("speaker.emb.txt");
    let codes_raw = read(&codes_path)?;
    let codes: Vec<[i64; 16]> = codes_raw
        .lines()
        .enumerate()
        .map(|(i, line)| {
            let n = i + 1;
            let vals = line
                .split_whitespace()
                .map(|t| t.parse::<i64>())
                .collect::<Result<Vec<i64>, _>>()
                .map_err(|e| format!("{}: line {n}: {e}", codes_path.display()))?;
            vals.try_into().map_err(|v: Vec<i64>| {
                format!(
                    "{}: line {n}: expected 16 integers per frame, got {}",
                    codes_path.display(),
                    v.len()
                )
            })
        })
        .collect::<Result<_, _>>()?;
    if codes.is_empty() {
        return Err(format!("{}: no reference frames", codes_path.display()));
    }
    let emb_raw = read(&emb_path)?;
    let floats: Vec<f32> = emb_raw
        .split(',')
        .enumerate()
        .map(|(i, t)| {
            t.parse::<f32>()
                .map_err(|e| format!("{}: float {}: {e}", emb_path.display(), i + 1))
        })
        .collect::<Result<_, _>>()?;
    let emb: [f32; 192] = floats.try_into().map_err(|v: Vec<f32>| {
        format!("{}: expected 192 floats, got {}", emb_path.display(), v.len())
    })?;
    Ok(VoicePack {
        codes,
        emb,
        dir: dir.to_path_buf(),
    })
}

fn read(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// Pack writer — exact inverse of `load_voice_pack`: `ref_codes.txt` one frame
/// per line of 16 ints, `speaker.emb.txt` 192 comma-separated floats (one line).
/// `f32`'s Display prints the shortest round-trip form, so save→load is identity.
pub fn save_voice_pack(dir: &Path, pack: &VoicePack) -> Result<(), String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("create {}: {e}", dir.display()))?;
    let codes_path = dir.join("ref_codes.txt");
    let mut codes_s = String::new();
    for frame in &pack.codes {
        let line: Vec<String> = frame.iter().map(|v| v.to_string()).collect();
        codes_s.push_str(&line.join(" "));
        codes_s.push('\n');
    }
    std::fs::write(&codes_path, codes_s).map_err(|e| format!("{}: {e}", codes_path.display()))?;
    let emb_path = dir.join("speaker.emb.txt");
    let emb_s: Vec<String> = pack.emb.iter().map(|v| v.to_string()).collect();
    std::fs::write(&emb_path, emb_s.join(",")).map_err(|e| format!("{}: {e}", emb_path.display()))?;
    Ok(())
}
