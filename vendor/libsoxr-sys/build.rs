// Patched vendored build (see README.md in this dir):
// - Unix (Termux/Linux/mac): pkg-config probe, same as the published 0.1.4.
// - Windows: no pkg-config is assumed to exist; link the libsoxr built by
//   tools/setup-windows.ps1 into third_party/soxr-install/{include,lib}.
//   Override the location with SOXR_INSTALL_DIR if you keep it elsewhere.

use std::path::PathBuf;

fn main() {
    if std::env::var("DOCS_RS").is_ok() {
        // do not probe for libsoxr when compiling at docs.rs
        return;
    }
    if !cfg!(windows) {
        // Original behavior: probe system/vendored pkg-config files.
        if let Err(e) = pkg_config::probe_library("soxr") {
            panic!(
                "Pkg-config failed - usually this is because libsoxr development headers are not installed.\n\n\
                 For Mac users using brew: brew install libsoxr\n\n\
                 For Debian/Ubuntu users:\n# apt-get install libsoxr0-dev\n\n\
                 For Windows: run tools/setup-windows.ps1 (builds third_party/soxr-install).\n\n\
                 pkg_config details:\n{}",
                e
            );
        }
        return;
    }

    // Windows (MSVC or GNU): find the CMake-built libsoxr.
    let manifest_dir = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set by cargo"),
    );
    let workspace_root = manifest_dir
        .ancestors()
        .nth(2)
        .expect("vendored crate lives two levels under the workspace root");

    let install_dir = std::env::var_os("SOXR_INSTALL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace_root.join("third_party/soxr-install"));

    let lib_dir = install_dir.join("lib");
    let header = install_dir.join("include").join("soxr.h");
    if !header.is_file() {
        panic!(
            "libsoxr headers not found at {} - run tools/setup-windows.ps1 first, \
             or set SOXR_INSTALL_DIR to the soxr install prefix",
            header.display()
        );
    }

    // Prefer a static archive (no runtime DLL to deploy); fall back to the
    // MSVC import lib / mingw archive. A soxr.lib that comes with a soxr.dll
    // is an import lib (link dynamic); without the DLL it is a static archive.
    let dll_present = lib_dir.join("soxr.dll").is_file();
    let candidates = ["soxr_static.lib", "soxr.lib", "libsoxr.a"];
    for file in candidates {
        if lib_dir.join(file).is_file() {
            let name = stem(file);
            let is_import_lib = file == "soxr.lib" && dll_present;
            let kind = if is_import_lib { "dylib" } else { "static" };
            println!("cargo:rerun-if-env-changed=SOXR_INSTALL_DIR");
            println!("cargo:rerun-if-changed={}", lib_dir.display());
            println!("cargo:rustc-link-search=native={}", lib_dir.display());
            println!("cargo:rustc-link-lib={kind}={name}");
            if is_import_lib {
                // soxr.dll must be next to every produced exe / on PATH.
                println!(
                    "cargo:warning=soxr linked as soxr.dll - copy it from {}/bin into PATH",
                    install_dir.display()
                );
            }
            return;
        }
    }
    panic!(
        "no soxr import/static library (.lib/.a) found in {} - run tools/setup-windows.ps1 first",
        lib_dir.display()
    );
}

fn stem(file: &str) -> String {
    // soxr.lib -> soxr, soxr_static.lib -> soxr, libsoxr.a -> soxr
    file.trim_end_matches(".lib")
        .trim_end_matches(".a")
        .trim_start_matches("lib")
        .to_string()
}
