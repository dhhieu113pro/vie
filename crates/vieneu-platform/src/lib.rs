//! Cross-platform names + paths for the dynlibs and third-party checkouts the
//! engine loads at runtime.

use std::path::{Path, PathBuf};

#[cfg(target_os = "android")]
pub fn ort_dylib_name() -> &'static str {
    "libonnxruntime.so"
}

#[cfg(windows)]
pub fn ort_dylib_name() -> &'static str {
    "onnxruntime.dll"
}

#[cfg(target_os = "macos")]
pub fn ort_dylib_name() -> &'static str {
    "libonnxruntime.dylib"
}

#[cfg(not(any(target_os = "android", target_os = "macos", windows)))]
pub fn ort_dylib_name() -> &'static str {
    "libonnxruntime.so"
}

#[cfg(target_os = "android")]
pub fn ort_dylib_dir() -> &'static str {
    "third_party/onnxruntime-android/jni/arm64-v8a"
}

#[cfg(windows)]
pub fn ort_dylib_dir() -> &'static str {
    // CUDA runtime also provides the CPU EP, so one dylib serves both
    // device choices selected at runtime.
    "third_party/onnxruntime-win-cuda/lib"
}

#[cfg(not(any(target_os = "android", windows)))]
pub fn ort_dylib_dir() -> &'static str {
    "third_party/onnxruntime/lib"
}

pub fn ort_dylib_path(repo_root: &Path) -> PathBuf {
    repo_root.join(ort_dylib_dir()).join(ort_dylib_name())
}

/// The full third_party-relative path of the ORT dylib as a plain string, for
/// join() sites that are built over an arbitrary repo-root expression.
pub fn ort_dylib_relpath() -> String {
    format!("{}/{}", ort_dylib_dir(), ort_dylib_name())
}

#[cfg(target_os = "android")]
pub fn sea_g2p_dylib_name() -> &'static str {
    "libsea_g2p_rs.so"
}

#[cfg(windows)]
pub fn sea_g2p_dylib_name() -> &'static str {
    "sea_g2p_rs.dll"
}

#[cfg(target_os = "macos")]
pub fn sea_g2p_dylib_name() -> &'static str {
    "libsea_g2p_rs.dylib"
}

#[cfg(not(any(target_os = "android", target_os = "macos", windows)))]
pub fn sea_g2p_dylib_name() -> &'static str {
    "libsea_g2p_rs.so"
}

pub fn sea_g2p_dylib_path(repo_root: &Path) -> PathBuf {
    repo_root
        .join("third_party/sea-g2p/target/release")
        .join(sea_g2p_dylib_name())
}

#[cfg(target_os = "android")]
pub fn ffi_dylib_name() -> &'static str {
    "libvieneu_ffi.so"
}

#[cfg(windows)]
pub fn ffi_dylib_name() -> &'static str {
    "vieneu_ffi.dll"
}

#[cfg(target_os = "macos")]
pub fn ffi_dylib_name() -> &'static str {
    "libvieneu_ffi.dylib"
}

#[cfg(not(any(target_os = "android", target_os = "macos", windows)))]
pub fn ffi_dylib_name() -> &'static str {
    "libvieneu_ffi.so"
}

/// `<target-dir>/<profile>/libvieneu_ffi.so` or `vieneu_ffi.dll`.
pub fn ffi_dylib_path(profile: &str) -> PathBuf {
    repo_root()
        .join("target")
        .join(profile)
        .join(ffi_dylib_name())
}

/// Walk up from the current crate dir to the workspace root (marker: a
/// `[workspace]` Cargo.toml). Used by tests and by released binaries that ship
/// inside the checkout.
pub fn repo_root() -> PathBuf {
    let start = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for dir in start.ancestors() {
        let manifest = dir.join("Cargo.toml");
        if let Ok(text) = std::fs::read_to_string(&manifest) {
            if text.contains("[workspace]") {
                return dir.to_path_buf();
            }
        }
    }
    start
}

/// Runtime fallback for binaries without a compile-time repo hint: walk up from
/// the executable dir (`target/<profile>/vieneu-http`) and accept the first
/// ancestor holding a workspace Cargo.toml.
pub fn find_workspace_root() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    for dir in exe.ancestors().skip(1) {
        let manifest = dir.join("Cargo.toml");
        if let Ok(text) = std::fs::read_to_string(&manifest) {
            if text.contains("[workspace]") {
                return Some(dir.to_path_buf());
            }
        }
    }
    None
}

/// User home dir, Windows-aware (USERPROFILE first, then $HOME). Some crates
/// inside the workspace read `$HOME` directly; route them here instead.
pub fn home_dir() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()))
        .map(PathBuf::from)
}

/// Executable file name for a crate binary on the host platform
/// (`vieneu-ai-gen` vs `vieneu-ai-gen.exe`).
pub fn host_bin_name(name: &str) -> String {
    if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    }
}

/// Create `dst` as a link to `src` (symlink on Unix). Windows: hard link for
/// files (no privilege), NTFS junction for dirs (no privilege), deep copy as
/// the last resort. Returns the strategy used.
pub fn link_or_copy(src: &Path, dst: &Path) -> std::io::Result<&'static str> {
    if dst.exists() {
        return Ok("existing");
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(src, dst)?;
        Ok("symlink")
    }
    #[cfg(windows)]
    {
        if src.is_dir() {
            if cmd(&format!("mklink /J \"{}\" \"{}\"", dst.display(), src.display())).is_ok() {
                return Ok("junction");
            }
            copy_dir(src, dst)?;
            return Ok("copy");
        }
        std::fs::hard_link(src, dst).map(|_| "hardlink").or_else(|_| {
            std::os::windows::fs::symlink_file(src, dst).map(|_| "symlink")
        })?;
        Ok("link")
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (src, dst);
        Err(std::io::Error::other(
            "no fs linking for this platform",
        ))
    }
}

/// Best-effort deep copy fallback (slow on big model trees; junction runs first).
#[cfg(windows)]
fn copy_dir(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let target = dst.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir(&entry.path(), &target)?;
        } else {
            std::fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

#[cfg(windows)]
fn cmd(args: &str) -> std::io::Result<()> {
    let output = std::process::Command::new("cmd").args(["/C", args]).output()?;
    if output.status.success() {
        Ok(())
    } else {
        Err(std::io::Error::other(
            String::from_utf8_lossy(&output.stderr).to_string(),
        ))
    }
}
