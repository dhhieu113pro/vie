//! Acoustic "render" stage (plan Task 12 interface).
//!
//! Ruling (ledger, Task 12): in the §Loop ground truth there is no post-decode
//! acoustic expansion — `_acoustic_frame` (`onnx_runtime_lite.py:327-359`)
//! already expands every backbone frame into its 16 residual-VQ codes during
//! the greedy loop (Task 11, exact parity fixture-proven), and the engine feeds
//! those codes straight into the MOSS codec (`_decode_codes`, `:588-592`).
//! `render` is therefore an identity passthrough, and `AcousticSession` exists
//! as the named handle for the per-frame local decoder path so later phases
//! (enrollment / streaming) can mount real work on it without a signature break.

pub struct AcousticSession {}

/// Expands each backbone speech-token into its frame's 16 codes — which the
/// §Loop decode already did; codes pass through unchanged.
pub fn render(codes: &Vec<[i64; 16]>, _session: &mut AcousticSession) -> Result<Vec<[i64; 16]>, String> {
    Ok(codes.clone())
}
