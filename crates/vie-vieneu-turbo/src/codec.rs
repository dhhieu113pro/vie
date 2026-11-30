//! MOSS codec decode — §Graphs + §Fixture recipe (d): `audio_codes` int32
//! (1,T,16) + `audio_code_lengths` (T,) → `audio` f32 (1,C,N); channels
//! averaged to mono f32 48 kHz (`onnx_runtime_lite.py:588-592`). No
//! resampling anywhere.

use ort::session::{Session, SessionOutputs};
use ort::value::Tensor;

use crate::backbone::{self, MemInfo};

pub struct CodecSession {
    sess: Session,
}

/// `moss_audio_tokenizer_encode.onnx` — ref-wav → MOSS codes
/// (`onnx_runtime_lite.py:590-621`): `waveform` f32 (1,2,n) stereo +
/// `input_lengths` int32 [n] → (1,T,16) int64, cut to the padded frame count.
pub struct CodecEncodeSession {
    sess: Session,
}

impl CodecEncodeSession {
    pub fn from_env(dir: &std::path::Path, ort: &crate::OrtEnv) -> Result<Self, String> {
        let avail = backbone::ProcMemInfo.mem_available();
        let floor = backbone::min_avail_kib();
        if avail < floor {
            return Err(format!(
                "not enough RAM to load the codec-encode session: MemAvailable {avail} KiB < {floor} KiB required"
            ));
        }
        let path = dir.join("moss_audio_tokenizer_encode.onnx");
        let sess = ort.session_builder()
            .and_then(|mut b| b.commit_from_file(&path))
            .map_err(|e| format!("load {}: {e}", path.display()))?;
        Ok(Self { sess })
    }
}

/// Mono f32 @48 kHz (already resampled) → (T,16) int64 codes
/// (`_encode_ref_wav` / `onnx_runtime_lite.py:599-621`): zero-pad to whole
/// codec frames, stereo-duplicate, cut the pad frame (#198).
pub fn codec_encode(
    wav_resampled: &[f32],
    session: &mut CodecEncodeSession,
) -> Result<Vec<[i64; 16]>, String> {
    if wav_resampled.is_empty() {
        return Err("empty clip to encode".into());
    }
    const FRAME: usize = 3840;
    let rem = wav_resampled.len() % FRAME;
    let mut padded: Vec<f32> = wav_resampled.to_vec();
    if rem != 0 {
        padded.extend(std::iter::repeat(0.0).take(FRAME - rem));
    }
    let n = padded.len();
    // (1, 2, n) stereo = L then R, both identical to the mono input → dup.
    let stereo: Vec<f32> = padded.clone().into_iter().chain(padded.into_iter()).collect();
    let c =
        Tensor::from_array(([1usize, 2usize, n], stereo)).map_err(|e| format!("wav tensor: {e}"))?;
    let lens =
        Tensor::from_array(([1usize], vec![n as i32])).map_err(|e| format!("lens tensor: {e}"))?;
    let outs = session
        .sess
        .run(ort::inputs!["waveform" => c, "input_lengths" => lens])
        .map_err(|e| format!("codec encode run: {e}"))?;
    let (shape, codes) = outs[0]
        .try_extract_tensor::<i32>()
        .map_err(|e| format!("codec encode output: {e}"))?;
    let dims: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
    // encoder returns one frame more than the input holds (#198) → cut.
    let t = match dims.as_slice() {
        [1, t, 16] => *t,
        [t, 16] => *t,
        other => return Err(format!("codec encode shape {other:?} != [1,T,16]")),
    };
    let frames: Vec<[i64; 16]> = (0..t.min(n / FRAME))
        .map(|r| codes[r * 16..r * 16 + 16].iter().map(|&c| c as i64).collect::<Vec<_>>().try_into().unwrap())
        .collect();
    Ok(frames)
}

impl CodecSession {
    pub fn from_env(dir: &std::path::Path, ort: &crate::OrtEnv) -> Result<Self, String> {
        Self::from_env_with_mem(dir, ort, &backbone::ProcMemInfo)
    }

    pub fn from_env_with_mem(
        dir: &std::path::Path,
        ort: &crate::OrtEnv,
        mem: &dyn MemInfo,
    ) -> Result<Self, String> {
        let avail = mem.mem_available();
        let floor = backbone::min_avail_kib();
        if avail < floor {
            return Err(format!(
                "not enough RAM to load the codec session: MemAvailable {avail} KiB < {floor} KiB required"
            ));
        }
        let path = dir.join("moss_audio_tokenizer_decode_full.onnx");
        let sess = ort.session_builder()
            .and_then(|mut b| b.commit_from_file(&path))
            .map_err(|e| format!("load {}: {e}", path.display()))?;
        Ok(Self { sess })
    }
}

/// The codes the decode loop produced → 48 kHz f32 mono samples.
pub fn codec_decode(codes: &[[i64; 16]], session: &mut CodecSession) -> Result<Vec<f32>, String> {
    if codes.is_empty() {
        return Err("no frames to decode".into());
    }
    let t = codes.len();
    let flat: Vec<i32> = codes.iter().flat_map(|f| f.iter().map(|&c| c as i32)).collect();
    let c = Tensor::from_array(([1usize, t, 16], flat)).map_err(|e| format!("codes tensor: {e}"))?;
    let lens = Tensor::from_array(([1usize], vec![t as i32])).map_err(|e| format!("lens tensor: {e}"))?;
    let outs = session
        .sess
        .run(ort::inputs!["audio_codes" => c, "audio_code_lengths" => lens])
        .map_err(|e| format!("codec run: {e}"))?;

    mono_samples(&outs)
}

pub(crate) fn mono_samples(outs: &SessionOutputs<'_>) -> Result<Vec<f32>, String> {
    let (shape, audio) = outs
        .get("audio")
        .ok_or("missing codec audio output")?
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("codec audio: {e}"))?;
    let dims: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
    if dims.len() != 3 || dims[0] != 1 || dims[1] == 0 {
        return Err(format!("codec audio shape {dims:?} != [1,C,N]"));
    }
    let (chans, n) = (dims[1], dims[2]);
    let lens = outs
        .get("audio_lengths")
        .ok_or("missing codec audio_lengths output")?
        .try_extract_tensor::<i32>()
        .map_err(|e| format!("codec lengths: {e}"))?
        .1
        .to_vec();
    if lens.first() != Some(&(n as i32)) {
        return Err(format!("codec audio_lengths {lens:?} != [{n}]"));
    }
    // out[0][0].mean(0) — channel-mean to mono, in numpy's element order.
    let mut wav = vec![0.0_f32; n];
    for (i, out) in wav.iter_mut().enumerate() {
        let mut acc = 0.0_f32;
        for cxi in 0..chans {
            acc += audio[cxi * n + i];
        }
        *out = acc / chans as f32;
    }
    Ok(wav)
}
