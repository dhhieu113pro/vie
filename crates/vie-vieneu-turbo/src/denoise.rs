//! Denoiser (resemble-enhance denoise core, ONNX) — numpy-math port of
//! `onnx_denoiser.py:_stft/_istft/_forward/denoise`. The ONNX graph boundary
//! is (mag, cos, sin) -> (sep_mag, sep_cos, sep_sin); everything around it is
//! numpy math ported 1:1. Constants quote onnx_denoiser.py:28-32,132-136.
//!
//! STFT layout is time-major: `spec[t]` holds the 841-bin rfft of frame t
//! (numpy's (f,T) transposed). `stft`/`istft` are pub only because the
//! round-trip/shape self-checks assert them from tests — they are numpy ports,
//! not a general DSP API.

use std::path::Path;

use num_complex::Complex;
use ort::session::Session;
use ort::value::Tensor;

use crate::audio;
use crate::backbone::{self, MemInfo};

const N_FFT: usize = 1680;
const HOP: usize = 420;
const WAV_RATE: u32 = 44_100;
const PAD: usize = N_FFT / 2; // 840
/// resemble inference_chunk npad (`onnx_denoiser.py:134`)
const NPAD: usize = 441;

/// hann, periodic (`onnx_denoiser.py:32`): 0.5 - 0.5*cos(2*pi*n/N)
fn win() -> Vec<f32> {
    (0..N_FFT)
        .map(|n| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / N_FFT as f64).cos()) as f32)
        .collect()
}

/// numpy `reflect` sampling at index `i` of the reflected coordinate system:
/// pattern repeats with period 2*(len-1), needs len >= 2 (numpy: error).
fn reflect_sample(x: &[f32], i: usize) -> f32 {
    let len = x.len();
    let d = i % (2 * len - 2);
    x[if d < len { d } else { 2 * len - 2 - d }]
}

/// `onnx_denoiser.py:35-43`: reflect-pad 840 both sides, hann-periodic window,
/// stride 420, rfft per frame, last frame dropped → time-major (T, 841).
pub fn stft(x: &[f32]) -> Vec<Vec<Complex<f32>>> {
    assert!(x.len() >= 2, "reflect pad needs >= 2 samples (numpy raises)");
    let len = x.len();
    let xp_len = len + 2 * PAD;
    let rows = 1 + (xp_len - N_FFT) / HOP; // (:39)
    let cols = rows - 1; // last frame dropped (:43)
    let w = win();
    let mut planner = realfft::RealFftPlanner::<f32>::new();
    let rfft = planner.plan_fft_forward(N_FFT);
    let mut spectrum = rfft.make_output_vec();
    let mut frame = vec![0.0_f32; N_FFT];
    let mut spec = Vec::with_capacity(cols);
    for t in 0..cols {
        for (n, slot) in frame.iter_mut().enumerate() {
            let p = n + t * HOP; // index into the padded xp
            let samp = if p < PAD {
                reflect_sample(x, PAD - p)
            } else if p >= len + PAD {
                reflect_sample(x, len - 2 - (p - len - PAD))
            } else {
                x[p - PAD]
            };
            *slot = samp * w[n];
        }
        rfft.process(&mut frame, &mut spectrum).expect("rfft sane");
        spec.push(spectrum.clone());
    }
    spec
}

/// `onnx_denoiser.py:46-64`: replicate-pad the last frame, irfft × window,
/// WOLA overlap-add with window² normalization /(max(wsum, 1e-11)),
/// center-trim, right-pad/truncate to out_len.
pub fn istft(spec: &[Vec<Complex<f32>>], out_len: usize) -> Vec<f32> {
    let t = spec.len() + 1; // replicate-pad last frame (:48)
    let siglen = N_FFT + HOP * (t - 1);
    let mut out = vec![0.0_f32; siglen];
    let mut wsum = vec![0.0_f32; siglen];
    let w = win();
    let mut planner = realfft::RealFftPlanner::<f32>::new();
    let irfft = planner.plan_fft_inverse(N_FFT);
    let mut samples = irfft.make_output_vec();
    for r in 0..t {
        let frame = if r < spec.len() { &spec[r] } else { spec.last().unwrap() };
        let mut spectrum: Vec<Complex<f32>> = frame.clone();
        // numpy irfft discards the imag parts of the DC/Nyquist bins; the
        // graph's float output carries tiny nonzero residue → zero them
        // (the mathematically required conjugate-symmetry at those bins).
        spectrum[0] = Complex::new(spectrum[0].re, 0.0);
        let nq = spectrum.len() - 1;
        spectrum[nq] = Complex::new(spectrum[nq].re, 0.0);
        irfft.process(&mut spectrum, &mut samples).expect("irfft sane");
        // numpy irfft carries the 1/N norm (norm="backward"); realfft's
        // inverse does not divide — apply it (round-trip pinned < 1e-4).
        for s in samples.iter_mut() {
            *s /= N_FFT as f32;
        }
        let s = r * HOP;
        for (i, &v) in samples.iter().take(N_FFT).enumerate() {
            out[s + i] += v * w[i];
            wsum[s + i] += w[i] * w[i];
        }
    }
    for (o, &ws) in out.iter_mut().zip(&wsum) {
        *o /= ws.max(1e-11_f32);
    }
    let mut result = out[PAD..siglen - PAD].to_vec(); // remove center padding (:61)
    result.resize(out_len, 0.0);
    result
}

/// `_normalize` (onnx_denoiser.py:67-68): x/(max|x| + 1e-7)
fn normalize(x: &[f32]) -> Vec<f32> {
    let m = x.iter().fold(0.0_f32, |a, &v| a.max(v.abs()));
    x.iter().map(|v| v / (m + 1e-7)).collect()
}

pub struct DenoiserSession {
    sess: Session,
}

impl DenoiserSession {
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
                "not enough RAM to load the denoiser session: MemAvailable {avail} KiB < {floor} KiB required"
            ));
        }
        let sess = ort.session_builder()
            .and_then(|mut b| b.commit_from_file(onnx_path))
            .map_err(|e| format!("load {}: {e}", onnx_path.display()))?;
        Ok(Self { sess })
    }

    /// `denoise` (onnx_denoiser.py:124-136): resample 44.1 kHz, abs_max scale,
    /// npad 441, forward, crop+rescale. Returns mono f32 @ WAV_RATE.
    pub fn denoise(&mut self, wav: &[f32], sr: u32) -> Result<Vec<f32>, String> {
        if wav.len() < 2 {
            return Err(format!(
                "audio too short to denoise ({} samples < 2; reflect pad needs >= 2)",
                wav.len()
            ));
        }
        let w = audio::resample(wav, sr, WAV_RATE)?;
        let length = w.len();
        // :132-133 — abs_max = max(|wav|.max(), 1e-7); w = wav / abs_max
        let abs_max = w.iter().fold(0.0_f32, |a, &v| a.max(v.abs())).max(1e-7);
        let mut w: Vec<f32> = w.iter().map(|v| v / abs_max).collect();
        w.resize(length + NPAD, 0.0); // npad=441 (:134)
        let o = self.forward(&w)?;
        Ok(o[..length]
            .iter()
            .map(|v| v * abs_max)
            .collect()) // (:136)
    }

    /// `_forward` (:113-122) — internal; x arrives abs_max-scaled + npad'd.
    fn forward(&mut self, x: &[f32]) -> Result<Vec<f32>, String> {
        let spec = stft(&normalize(x));
        let t = spec.len();
        let mut mag = vec![0.0_f32; 841 * t];
        let mut cos = vec![0.0_f32; 841 * t];
        let mut sin = vec![0.0_f32; 841 * t];
        for (ti, col) in spec.iter().enumerate() {
            for (f, &s) in col.iter().enumerate() {
                let phi = s.im.atan2(s.re); // np.angle
                mag[f * t + ti] = s.re.hypot(s.im);
                cos[f * t + ti] = phi.cos();
                sin[f * t + ti] = phi.sin();
            }
        }
        let outs = self
            .sess
            .run(ort::inputs![
                "mag" => Tensor::from_array(([1usize, 841, t], mag.clone())).map_err(|e| format!("mag tensor: {e}"))?,
                "cos" => Tensor::from_array(([1usize, 841, t], cos.clone())).map_err(|e| format!("cos tensor: {e}"))?,
                "sin" => Tensor::from_array(([1usize, 841, t], sin.clone())).map_err(|e| format!("sin tensor: {e}"))?,
            ])
            .map_err(|e| format!("denoiser run: {e}"))?;

        let unpack = |name: &str| -> Result<Vec<f32>, String> {
            let (dims, data) = outs[name]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("{name}: {e}"))?;
            let dims: Vec<usize> = dims.iter().map(|d| *d as usize).collect();
            if dims != [1, 841, t] {
                return Err(format!("{name} shape {dims:?} != [1,841,{t}]"));
            }
            Ok(data.to_vec())
        };
        let sep_mag = unpack("sep_mag")?;
        let sep_cos = unpack("sep_cos")?;
        let sep_sin = unpack("sep_sin")?;

        let mut sep = Vec::with_capacity(t);
        for ti in 0..t {
            let col = (0..841)
                .map(|f| sep_mag[f * t + ti] * (sep_cos[f * t + ti] + Complex::i() * sep_sin[f * t + ti]))
                .collect();
            sep.push(col);
        }
        Ok(istft(&sep, x.len())) // (:122)
    }
}
