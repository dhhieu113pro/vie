//! Speech synthesis engines selectable with Cargo features.
//!
//! Enable `vieneu` for Turbo and Nano, `kokoro` for Kokoro, or
//! `supertonic` for Supertonic 3. Each engine is also available as a
//! separate Cargo package.

pub mod replay;

pub use vie_runtime::OrtEnv;

#[cfg(feature = "vieneu")]
pub use vie_vieneu_turbo as vieneu;
#[cfg(feature = "kokoro")]
pub use vie_kokoro as kokoro;
#[cfg(feature = "supertonic")]
pub use vie_supertonic as supertonic;
