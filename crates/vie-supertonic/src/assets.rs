//! Config, Unicode indexer and voice-style assets for Supertonic 3.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde_json::Value;

pub const VOICES: [&str; 10] = ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"];

#[derive(Debug, Clone)]
pub struct SupertonicConfig {
    pub sample_rate: u32,
    pub base_chunk: usize,
    pub compress: usize,
    pub latent_dim: usize,
}

#[derive(Debug, Clone)]
pub struct VoiceStyle {
    pub ttl: Vec<f32>,
    pub ttl_dims: [usize; 3],
    pub dp: Vec<f32>,
    pub dp_dims: [usize; 3],
}

fn read_json(path: &Path) -> Result<Value, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))
}

fn as_usize(v: &Value, field: &str) -> Result<usize, String> {
    v.as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| format!("invalid {field}: expected unsigned integer, got {v}"))
}

pub fn load_config(dir: &Path) -> Result<SupertonicConfig, String> {
    let j = read_json(&dir.join("onnx/tts.json"))?;
    let sample_rate = as_usize(&j["ae"]["sample_rate"], "ae.sample_rate")? as u32;
    let base_chunk = as_usize(&j["ae"]["base_chunk_size"], "ae.base_chunk_size")?;
    let compress = as_usize(&j["ttl"]["chunk_compress_factor"], "ttl.chunk_compress_factor")?;
    let latent_dim = as_usize(&j["ttl"]["latent_dim"], "ttl.latent_dim")?;
    Ok(SupertonicConfig { sample_rate, base_chunk, compress, latent_dim })
}

pub fn load_indexer(dir: &Path) -> Result<Vec<i64>, String> {
    let j = read_json(&dir.join("onnx/unicode_indexer.json"))?;
    let arr = j.as_array().ok_or("unicode_indexer.json is not an array")?;
    arr.iter()
        .map(|v| v.as_i64().ok_or_else(|| format!("invalid indexer entry: {v}")))
        .collect()
}

fn flatten_floats(v: &Value, out: &mut Vec<f32>) -> Result<(), String> {
    match v {
        Value::Array(items) => {
            for item in items {
                flatten_floats(item, out)?;
            }
            Ok(())
        }
        _ => {
            let f = v.as_f64().ok_or_else(|| format!("invalid style value: {v}"))?;
            out.push(f as f32);
            Ok(())
        }
    }
}

fn read_style_array(v: &Value, field: &str) -> Result<(Vec<f32>, [usize; 3]), String> {
    let dims = v["dims"]
        .as_array()
        .ok_or_else(|| format!("{field}.dims is not an array"))?;
    if dims.len() != 3 {
        return Err(format!("{field}.dims must have 3 entries, got {}", dims.len()));
    }
    let mut shape = [0usize; 3];
    for (i, d) in dims.iter().enumerate() {
        shape[i] = as_usize(d, &format!("{field}.dims[{i}]"))?;
    }
    let expected = shape[0]
        .checked_mul(shape[1])
        .and_then(|n| n.checked_mul(shape[2]))
        .ok_or_else(|| format!("{field}.dims product overflows"))?;
    let mut floats = Vec::with_capacity(expected);
    flatten_floats(&v["data"], &mut floats)?;
    if floats.len() != expected {
        return Err(format!("{field}.data has {} entries, expected {expected}", floats.len()));
    }
    Ok((floats, shape))
}

pub fn load_styles(dir: &Path) -> Result<BTreeMap<String, VoiceStyle>, String> {
    let mut out = BTreeMap::new();
    for voice in VOICES {
        let path = dir.join("voice_styles").join(format!("{voice}.json"));
        let j = read_json(&path)?;
        let (ttl, ttl_dims) = read_style_array(&j["style_ttl"], "style_ttl")?;
        let (dp, dp_dims) = read_style_array(&j["style_dp"], "style_dp")?;
        out.insert(voice.to_owned(), VoiceStyle { ttl, ttl_dims, dp, dp_dims });
    }
    Ok(out)
}
