//! Speaker encoder (xvector) — 1:1 port of `speaker/onnx_extractor.py`:
//! graph IO `input` (1,T,80) f32 → `output` (1,192); ≤ 30 s cap at the
//! SOURCE sample rate before fbank (:100-103); the fbank itself comes from
//! `fbank::speaker_fbank` (resample 16 kHz, mean-norm).

use std::path::Path;

use ort::session::Session;
use ort::value::Tensor;

use crate::backbone::{self, MemInfo};
use crate::fbank::speaker_fbank;

const EMBED_DIM: usize = 192;
const MAX_SECONDS: f64 = 30.0;

pub struct SpeakerSession {
    sess: Session,
}

impl SpeakerSession {
    pub fn load(onnx_path: &Path, ort: &crate::OrtEnv) -> Result<Self, String> {
        Self::load_with_mem(onnx_path, ort, &backbone::ProcMemInfo)
    }

    pub fn load_with_mem(
        onnx_path: &Path,
        ort: &crate::OrtEnv,
        mem: &dyn MemInfo,
    ) -> Result<Self, String> {
        let avail = mem.mem_available();
        let floor = backbone::min_avail_kib();
        if avail < floor {
            return Err(format!(
                "not enough RAM to load the speaker session: MemAvailable {avail} KiB < {floor} KiB required"
            ));
        }
        let sess = ort.session_builder()
            .and_then(|mut b| b.commit_from_file(onnx_path))
            .map_err(|e| format!("load {}: {e}", onnx_path.display()))?;
        Ok(Self { sess })
    }

    /// `embed` (onnx_extractor.py:92-107): mono → (T,80) mean-normed fbank → 192-d.
    pub fn embed(&mut self, wav: &[f32], sr: u32) -> Result<[f32; EMBED_DIM], String> {
        // cap at the source rate BEFORE resampling (:100-103)
        let cap = (sr as f64 * MAX_SECONDS) as usize;
        let mono: &[f32] = if wav.len() > cap { &wav[..cap] } else { wav };
        let feat = speaker_fbank(mono, sr)?;
        let t = feat.len();
        let flat: Vec<f32> = feat.into_iter().flatten().collect();
        let input =
            Tensor::from_array(([1usize, t, 80], flat)).map_err(|e| format!("fbank tensor: {e}"))?;
        let outs = self
            .sess
            .run(ort::inputs!["input" => input])
            .map_err(|e| format!("speaker run: {e}"))?;
        let (dims, out) = outs["output"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("speaker output: {e}"))?;
        let dims: Vec<usize> = dims.iter().map(|d| *d as usize).collect();
        if dims != [1, EMBED_DIM] {
            return Err(format!("speaker output shape {dims:?} != [1,192]"));
        }
        let mut emb = [0.0_f32; EMBED_DIM];
        emb.copy_from_slice(&out[..EMBED_DIM]);
        Ok(emb)
    }
}
