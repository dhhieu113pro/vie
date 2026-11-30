//! `audio.rs` — WAV mono read + soxr resample (Phase 2 Task 2).
//! Device-required: battery-01/out.wav only exists on the phone (git-ignored). Skips otherwise.

use std::path::Path;

fn fpath(name: &str) -> PathBuf {
    let f = Path::new("tests/fixtures").join(name);
    // files are device-only parity data; tests are skipped when absent
    if !f.exists() { eprintln!("fixture {name} absent — skipping"); }
    f
}

use std::path::PathBuf;

#[test]
fn reads_battery01_out_wav() {
    let f = fpath("battery-01/out.wav");
    if !f.exists() { return; }
    let (wav, sr) = vie_vieneu_turbo::audio::read_wav_mono(&f).expect("read wav");
    let spec = hound::WavReader::open(&f).unwrap();
    let frames = spec.duration() as usize;
    assert_eq!(sr, 48000);
    assert_eq!(wav.len(), frames, "mono output must be frame-len");
    assert!(wav.iter().all(|x| x.is_finite()));
}

#[test]
fn read_wav_mono_means_multichannel() {
    // stereo i16 wav: L=100, R=200 -> every sample == mean 150/32768
    let dir = std::env::temp_dir().join(format!("vieneu-audio-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("stereo.wav");
    let spec = hound::WavSpec { channels: 2, sample_rate: 16000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut w = hound::WavWriter::create(&path, spec).unwrap();
    for _ in 0..100 {
        w.write_sample(100i16).unwrap();
        w.write_sample(200i16).unwrap();
    }
    drop(w);
    let (wav, sr) = vie_vieneu_turbo::audio::read_wav_mono(&path).unwrap();
    assert_eq!(sr, 16000);
    assert_eq!(wav.len(), 100);
    let want = 150.0 / 32768.0;
    assert!(wav.iter().all(|x| (x - want).abs() < 1e-6), "mean downmix, got {:#?}..", &wav[..4]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn resample_same_rate_is_passthrough() {
    let x: Vec<f32> = (0..1000).map(|i| (i as f32 / 1000.0).sin()).collect();
    let y = vie_vieneu_turbo::audio::resample(&x, 44100, 44100).unwrap();
    assert_eq!(y.len(), x.len());
    assert!(y.iter().zip(&x).all(|(a, b)| a == b));
}

#[test]
fn resample_empty_is_empty() {
    assert!(vie_vieneu_turbo::audio::resample(&[], 48000, 44100).unwrap().is_empty());
}

#[test]
fn resample_48k_to_16k_sine_length() {
    let x: Vec<f32> = (0..48_000).map(|i| (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 48_000.0).sin()).collect();
    let y = vie_vieneu_turbo::audio::resample(&x, 48_000, 16_000).unwrap();
    assert!((y.len() as i64 - 16_000).abs() <= 2, "got len {}", y.len());
    assert!(y.iter().all(|s| s.is_finite()));
}

#[test]
fn trims_to_head_seconds() {
    // prepare_reference keeps the FIRST 8 s (inference_v3_turbo.py:140-141: wav[..., :int(8*sr)])
    let x: Vec<f32> = (0..10_000).map(|i| i as f32).collect();
    let y = vie_vieneu_turbo::audio::trim_to_seconds(&x, 48_000, 0.1); // first 4800 samples
    assert_eq!(y.len(), 4_800);
    assert_eq!(y[0], 0.0);
    assert_eq!(y.last().copied(), Some(4_799.0));
    // short input survives untouched
    assert_eq!(vie_vieneu_turbo::audio::trim_to_seconds(&x, 48_000, 1.0), x);
}

/// Review Important 3: 24-bit PCM is in the plan's supported list — read as
/// f32 in [-1, 1), same scale as i16 (v / 8388608.0).
#[test]
fn read_wav_mono_reads_24bit() {
    let dir = std::env::temp_dir().join(format!("vieneu-audio24-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("p24.wav");
    let spec = hound::WavSpec { channels: 1, sample_rate: 16000, bits_per_sample: 24, sample_format: hound::SampleFormat::Int };
    let mut w = hound::WavWriter::create(&path, spec).unwrap();
    for v in [8_388_607i32, -8_388_607, 0, 4_194_303] {
        w.write_sample(v).unwrap();
    }
    drop(w);
    let (wav, sr) = vie_vieneu_turbo::audio::read_wav_mono(&path).unwrap();
    assert_eq!(sr, 16000);
    assert_eq!(wav.len(), 4);
    let max = 8_388_607.0_f32;
    for (got, want) in [
        (wav[0], 1.0),
        (wav[1], -1.0),
        (wav[2], 0.0),
        (wav[3], 0.5),
    ] {
        assert!((got - want).abs() <= 1.0 / max, "p24 sample {got} vs {want}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ── Python core_utils join parity edge (synthesize.rs ports) ────────────────

#[test]
fn edge_and_pause_pad_match_python_semantics() {
    let sr = 48_000u32;
    // 0.1 s of tone then 0.2 s of zeros (tail silence).
    let mut wav: Vec<f32> = (0..4_800).map(|i| 0.5 * (i as f32 / 10.0).sin()).collect();
    wav.resize(24_000, 0.0);
    let (lead, tail) = vie_vieneu_turbo::edge_silence(&wav, sr);
    assert_eq!(lead, 0, "tone starts at the very first window");
    assert_eq!(tail, 19_200, "tail = 0.4 s of zeros after the 0.1 s tone: {tail}");
    // All-silent wav → (len, 0), per the Python special case.
    let silent = vec![0.0f32; 12_000];
    let (silent_lead, silent_tail) = vie_vieneu_turbo::edge_silence(&silent, sr);
    assert_eq!((silent_lead, silent_tail), (12_000, 0));
    // pause_pad_samples: next starts with 0.02 s lead silence, prev tail 0.2 s
    // → shortfall only: 0.5 s − 0.2 s − 0.02 s.
    let mut next = vec![0.0f32; 960];
    next.extend((0..4_800).map(|i| 0.5 * (i as f32 / 10.0).sin()));
    let pad = vie_vieneu_turbo::pause_pad_samples(&wav, &next, sr, 0.5);
    let want = (0.5f64 * 48_000.0) as usize;
    assert_eq!(pad, want - tail - 960, "pad = shortfall {want} − tail {tail} − lead 960");
    // Already-silent → pad 0.
    assert_eq!(vie_vieneu_turbo::pause_pad_samples(&silent, &silent, sr, 0.3), 0, "(len,0) all-silent covers the gap");
    // join: three one-second tones, pauses (0.7, 0.5) with silent-free wavs:
    // inserted zeros = wanted − (tail=0 + lead=0) exactly.
    let tone: Vec<f32> = (0..4_800).map(|i| 0.5 * (i as f32 / 10.0).sin()).collect();
    let tone_full: Vec<f32> = (0..48_000).map(|i| 0.5 * (i as f32 / 48_000.0 * std::f32::consts::TAU).sin()).collect();
    let out = vie_vieneu_turbo::join_chunks_with_pauses(&[tone_full.clone(), tone_full.clone()], &[0.7], sr);
    assert_eq!(out.len(), 96_000 + (0.7 * 48_000.0) as usize, "joined length = chunks + inserted silence");
    assert!(out.iter().any(|s| s.abs() > 0.0), "audio present");
    let _ = tone;
}
