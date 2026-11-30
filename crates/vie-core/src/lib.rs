//! Speech synthesis engines selectable with Cargo features.
//!
//! Enable `vieneu` for Turbo and Nano, `kokoro` for Kokoro, or
//! `supertonic` for Supertonic 3. Each engine is also available as a
//! separate Cargo package.

pub use vie_runtime::OrtEnv;

#[cfg(feature = "vieneu")]
pub use vieneu_core as vieneu;
#[cfg(feature = "kokoro")]
pub use vieneu_kokoro as kokoro;
#[cfg(feature = "supertonic")]
pub use vieneu_supertonic as supertonic;
