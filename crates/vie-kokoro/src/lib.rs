pub mod assets;
#[cfg(not(target_arch = "wasm32"))]
pub mod engine;
mod es;
pub mod text;

#[cfg(not(target_arch = "wasm32"))]
pub use engine::KokoroEngine;

#[cfg(not(target_arch = "wasm32"))]
pub use vie_runtime::OrtEnv;
