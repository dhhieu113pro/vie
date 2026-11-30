//! `fbank.rs` — 80-mel Kaldi fbank @16 kHz (Phase 2 Task 3).
//! Options must mirror `speaker/audio_utils.py:53-60` — knf-rs 0.3.2's C wrapper
//! (knfc.cc) sets exactly those values and no more (everything else is the knf
//! default, the same ones the Python `_kaldi_fbank` sets or relies on); the
//! per-bin mean-norm across time is OUR step (audio_utils.py:91, fbank.py:9).

#[test]
fn speaker_fbank_sine_dims() {
    let n = 48_000; // 1 s @48 kHz → 16 kHz exactly
    let x: Vec<f32> = (0..n).map(|i| (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 48_000.0).sin()).collect();
    let f = vie_vieneu_turbo::fbank::speaker_fbank(&x, 48_000).expect("fbank");
    // snip_edges=true: T = floor((N-400)/160)+1 = floor(15600/160)+1 = 98 (knf default 25ms len, 10ms shift)
    assert_eq!(f.len(), 98, "frame count per snip_edges");
    assert!(f.iter().all(|row| row.len() == 80), "80 mel bins");
    assert!(f.iter().flatten().all(|x| x.is_finite()));
}

#[test]
fn speaker_fbank_rejects_too_short() {
    let err = vie_vieneu_turbo::fbank::speaker_fbank(&[0.0; 100], 48_000).unwrap_err();
    assert!(err.contains("too short"), "got: {err}");
    // mirrors audio_utils.py:84-87: the message quotes the resampled 16 kHz count
    assert!(err.contains("16000"), "names the resampled rate, got: {err}");
}

#[test]
fn speaker_fbank_mean_norm_inner() {
    // column mean must be ~0 after mean-norm. The norm lives inside
    // knf_rs::compute_fbank (lib.rs:41-42); this asserts the normative
    // property on noise input whose raw per-bin means are nonzero.
    let n = 96_000;
    // pseudo-random deterministic noise (xorshift): broadband, so the raw
    // log-mel column means are clearly nonzero — the norm subtraction shows.
    let mut s: u32 = 0x9E37_79B9;
    let x: Vec<f32> = (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32 - 0.5) * 0.3
        })
        .collect();
    let f = vie_vieneu_turbo::fbank::speaker_fbank(&x, 48_000).expect("fbank");
    assert!(f.len() >= 100);
    for bin in 0..80 {
        let col: f32 = f.iter().map(|row| row[bin]).sum::<f32>() / f.len() as f32;
        assert!(col.abs() < 1e-3, "bin {bin} col mean {col}");
    }
}
