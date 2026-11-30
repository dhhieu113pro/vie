// ONNX inference orchestration lives here from Task 3 on. Every ORT-using task takes `OrtEnv`.

use std::sync::atomic::{AtomicBool, Ordering};

/// Device for newly built sessions. Sessions are rebuilt after a device switch.
static USE_GPU: AtomicBool = AtomicBool::new(false);
static ORT_READY: AtomicBool = AtomicBool::new(false);

/// Process-wide ONNX Runtime setup: the single ORT entry point every later task receives.
#[derive(Clone)]
pub struct OrtEnv {
    env: ort::environment::Environment,
    dylib_path: std::path::PathBuf,
    cpu_threads: Option<usize>,
}

impl OrtEnv {
    /// Loads the ORT dylib from `ORT_DYLIB_PATH` and initializes the ORT environment.
    /// Idempotent: ORT permits exactly one env per process, so repeat calls share it.
    pub fn from_env() -> Result<Self, String> {
        static CACHED: std::sync::OnceLock<Result<OrtEnv, String>> = std::sync::OnceLock::new();
        CACHED
            .get_or_init(|| {
                #[cfg(target_os = "ios")]
                let (env, dylib_path) = (
                    ort::init().build().map_err(|e| format!("ORT init: {e}"))?,
                    std::path::PathBuf::new(),
                );
                #[cfg(not(target_os = "ios"))]
                let (env, dylib_path) = {
                    let path = std::env::var("ORT_DYLIB_PATH").map_err(|_| {
                        "ORT_DYLIB_PATH is not set; point it at libonnxruntime.so".to_owned()
                    })?;
                    let env = ort::init_from(&path)
                        .map_err(|e| format!("ORT dylib load from `{path}`: {e}"))?
                        .build()
                        .map_err(|e| format!("ORT init from `{path}`: {e}"))?;
                    (env, path.into())
                };
                let env = Self {
                    env,
                    dylib_path,
                    cpu_threads: None,
                };
                ORT_READY.store(true, Ordering::Relaxed);
                Ok(env)
            })
            .clone()
    }

    /// Switch subsequent sessions to the CUDA EP; pass false for CPU.
    pub fn set_gpu(enabled: bool) {
        USE_GPU.store(enabled, Ordering::Relaxed);
    }

    pub fn gpu_enabled() -> bool {
        USE_GPU.load(Ordering::Relaxed)
    }

    pub fn gpu_available() -> bool {
        if !ORT_READY.load(Ordering::Relaxed) {
            return false;
        }
        use ort::ep::ExecutionProvider as _;
        ort::ep::CUDA::is_available().unwrap_or(false)
    }

    pub fn with_cpu_threads(mut self, threads: usize) -> Self {
        self.cpu_threads = Some(threads);
        self
    }

    /// Session builder with the active execution provider attached.
    pub fn session_builder(&self) -> ort::Result<ort::session::builder::SessionBuilder> {
        let mut builder = ort::session::builder::SessionBuilder::new(self.environment())?;
        if USE_GPU.load(Ordering::Relaxed) {
            builder = builder.with_execution_providers([ort::ep::CUDA::default().build()])?;
        } else {
            // CoreML rejects the empty attention cache used by Turbo's first inference.
            #[cfg(target_os = "macos")]
            {
                builder = builder
                    .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)?;
            }
            if let Some(threads) = self.cpu_threads {
                builder = builder.with_intra_threads(threads)?;
            }
        }
        Ok(builder)
    }

    pub fn dylib_path(&self) -> &std::path::Path {
        &self.dylib_path
    }

    /// The environment sessions are built from.
    pub fn environment(&self) -> &ort::environment::Environment {
        &self.env
    }
}
