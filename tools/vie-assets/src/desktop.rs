use super::{
    checked, curl, env, fs, safe_parts, verified_download, write_new_entry, Archive, Command,
    Deserialize, File, OpenOptions, Path, PathBuf, Result, Stage, ZipArchive, MAX_METADATA,
};
use std::io::Write;

const DEFAULT_ORT: &str = "1.31.1";
const INTEL_MAC_WHEEL: &str = "macosx_13_0_x86_64";
const INTEL_MAC_ORT: &str = "1.23.2";
const SEA_REV: &str = "e825173f235d08ea19315b2b279fb11153b44cea";
const SOXR_SOURCE: &str =
    "https://deb.debian.org/debian/pool/main/libs/libsoxr/libsoxr_0.1.3.orig.tar.xz";
const SOXR_SHA256: &str = "b111c15fdc8c029989330ff559184198c161100a59312f5dc19ddeb9b5a15889";
const MAX_WHEEL_BYTES: u64 = 256 * 1024 * 1024;
const MAX_NATIVE_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Deserialize)]
struct Pypi {
    urls: Vec<Wheel>,
}

#[derive(Deserialize)]
struct Wheel {
    filename: String,
    url: String,
    size: u64,
    digests: Digests,
}

#[derive(Deserialize)]
struct Digests {
    sha256: String,
}

fn repo_root() -> Result<PathBuf> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .map(Path::to_path_buf)
        .ok_or_else(|| "cannot resolve repo root".into())
}

fn opts(wheel: &str) -> Result<&'static str> {
    match (env::consts::OS, wheel) {
        ("windows", "win_amd64" | "win_arm64")
        | ("linux", "manylinux_2_28_x86_64" | "manylinux_2_28_aarch64")
        | ("macos", "macosx_14_0_arm64") => Ok(DEFAULT_ORT),
        ("macos", INTEL_MAC_WHEEL) => Ok(INTEL_MAC_ORT),
        (os, _) => {
            Err(format!("unrecognized or incompatible wheel platform {wheel} on {os}").into())
        }
    }
}

fn build_soxr(root: &Path, third: &Path, wheel: &str) -> Result<()> {
    let stage = Stage::new(third)?;
    let archive = stage.0.join("soxr-0.1.3.tar.xz");
    curl(SOXR_SOURCE, &archive, 8 * 1024 * 1024)?;
    if super::file_sha256(&archive)? != SOXR_SHA256 {
        return Err("libsoxr archive checksum mismatch".into());
    }
    // The archive digest is pinned before invoking the platform tar.
    checked(
        Command::new("tar")
            .arg("-xf")
            .arg(&archive)
            .arg("-C")
            .arg(&stage.0)
            .current_dir(root),
    )?;
    let source = stage.0.join("soxr-0.1.3-Source");
    let build = stage.0.join("soxr-build");
    let install = third.join("soxr-install");
    let arch = if wheel == "win_arm64" { "ARM64" } else { "x64" };
    checked(
        Command::new("cmake")
            .arg("-S")
            .arg(source)
            .arg("-B")
            .arg(&build)
            .args(["-A", arch, "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"])
            .arg(format!("-DCMAKE_INSTALL_PREFIX={}", install.display()))
            .args([
                "-DBUILD_SHARED_LIBS=OFF",
                "-DBUILD_TESTS=OFF",
                "-DWITH_OPENMP=OFF",
                "-DWITH_LSR_BINDINGS=OFF",
            ])
            .current_dir(root),
    )?;
    checked(
        Command::new("cmake")
            .arg("--build")
            .arg(build)
            .args(["--config", "Release", "--target", "install"])
            .current_dir(root),
    )
}

fn extract_ort(archive: &Path, out: &Path) -> Result<()> {
    let mut zip = ZipArchive::new(File::open(archive)?)?;
    let mut total: u64 = 0;
    for index in 0..zip.len() {
        let entry = zip.by_index(index)?;
        if entry.is_dir() || !entry.name().starts_with("onnxruntime/capi/") {
            continue;
        }
        let parts = safe_parts(entry.name())?;
        let basename = parts.last().ok_or("empty wheel path")?;
        if !basename.starts_with("libonnxruntime") && !basename.ends_with(".dll") {
            continue;
        }
        if !matches!(
            entry.unix_mode().unwrap_or_default() & 0o170000,
            0 | 0o100000
        ) {
            return Err("non-regular native library in wheel".into());
        }
        total = total
            .checked_add(entry.size())
            .filter(|sum| *sum <= MAX_NATIVE_BYTES)
            .ok_or("wheel runtime libraries exceed extraction limit")?;
        let path = out.join(basename);
        write_new_entry(entry, &path)?;
    }
    Ok(())
}

fn select_wheel(manifest: Pypi, platform: &str) -> Result<Wheel> {
    let suffix = format!("cp312-cp312-{platform}.whl");
    manifest
        .urls
        .into_iter()
        .find(|entry| entry.filename.ends_with(&suffix))
        .ok_or_else(|| format!("ONNX Runtime wheel matching {suffix} not found").into())
}

fn download_ort(
    third: &Path,
    wheel_platform: &str,
    version: &str,
    ort_name: &str,
) -> Result<PathBuf> {
    let stage = Stage::new(third)?;
    let metadata = stage.0.join("pypi.json");
    curl(
        &format!("https://pypi.org/pypi/onnxruntime/{version}/json"),
        &metadata,
        MAX_METADATA,
    )?;
    let wheel = select_wheel(
        serde_json::from_reader(File::open(metadata)?)?,
        wheel_platform,
    )?;
    let archive = stage.0.join("onnxruntime.whl");
    verified_download(
        &Archive {
            url: wheel.url,
            bytes: wheel.size,
            sha256: wheel.digests.sha256,
        },
        &archive,
        MAX_WHEEL_BYTES,
    )?;
    let unpacked = stage.0.join("unpacked");
    extract_ort(&archive, &unpacked)?;
    let out = third.join("onnxruntime").join("lib");
    if !unpacked.join(ort_name).is_file() {
        return Err(format!("ONNX Runtime wheel did not contain {ort_name}").into());
    }
    fs::create_dir_all(&out)?;
    for library in fs::read_dir(&unpacked)? {
        let library = library?;
        fs::rename(library.path(), out.join(library.file_name()))?;
    }
    Ok(out.join(ort_name))
}

fn build_sea(root: &Path, third: &Path, sea_name: &str) -> Result<PathBuf> {
    let sea = third.join("sea-g2p");
    checked(
        Command::new("git")
            .args(["init", "-q"])
            .arg(&sea)
            .current_dir(root),
    )?;
    checked(
        Command::new("git")
            .arg("-C")
            .arg(&sea)
            .args([
                "fetch",
                "-q",
                "--depth",
                "1",
                "https://github.com/pnnbao97/sea-g2p.git",
                SEA_REV,
            ])
            .current_dir(root),
    )?;
    checked(
        Command::new("git")
            .arg("-C")
            .arg(&sea)
            .args(["checkout", "-q", "--detach", SEA_REV])
            .current_dir(root),
    )?;
    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let target = sea.join("target");
    checked(
        Command::new(cargo)
            .args([
                "build",
                "--locked",
                "--release",
                "--no-default-features",
                "--features",
                "capi",
                "--manifest-path",
            ])
            .arg(sea.join("Cargo.toml"))
            .arg("--target-dir")
            .arg(&target)
            .current_dir(root),
    )?;
    Ok(target.join("release").join(sea_name))
}

fn export_env(output: &Path, variables: [(&str, PathBuf); 2]) -> Result<()> {
    let mut additions = String::new();
    for (name, path) in variables {
        if !path.is_file() {
            return Err(format!("missing {name} library: {}", path.display()).into());
        }
        let value = path.to_str().ok_or("library path is not UTF-8")?;
        if value.contains(['\r', '\n']) {
            return Err("library path cannot contain newlines".into());
        }
        additions.push_str(&format!("{name}={value}\n"));
    }
    let mut env = OpenOptions::new().append(true).create(true).open(output)?;
    env.write_all(additions.as_bytes())?;
    Ok(())
}

pub fn prepare(wheel: &str) -> Result<()> {
    let version = opts(wheel)?;
    let github_env = env::var_os("GITHUB_ENV")
        .ok_or("set GITHUB_ENV to a path for runtime environment variables")?;
    let root = repo_root()?;
    let third = root.join("third_party");
    fs::create_dir_all(&third)?;
    if cfg!(target_os = "windows") {
        build_soxr(&root, &third, wheel)?;
    }
    let (ort_name, sea_name) = match env::consts::OS {
        "windows" => ("onnxruntime.dll".into(), "sea_g2p_rs.dll"),
        "macos" => (
            format!("libonnxruntime.{version}.dylib"),
            "libsea_g2p_rs.dylib",
        ),
        _ => (format!("libonnxruntime.so.{version}"), "libsea_g2p_rs.so"),
    };
    let ort = download_ort(&third, wheel, version, &ort_name)?;
    let sea = build_sea(&root, &third, sea_name)?;
    export_env(
        Path::new(&github_env),
        [("ORT_DYLIB_PATH", ort), ("SEA_G2P_LIB", sea)],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn picks_exact_platform_and_python_tag() -> Result<()> {
        let receipt: Pypi = serde_json::from_str(
            r#"{"urls":[
            {"filename":"ort-cp311-cp311-win_arm64.whl","url":"https://wrong","size":42,"digests":{"sha256":"a"}},
            {"filename":"ort-cp312-cp312-win_amd64.whl","url":"https://wrong2","size":43,"digests":{"sha256":"a"}},
            {"filename":"ort-cp312-cp312-win_arm64.whl","url":"https://right","size":44,"digests":{"sha256":"a"}}
        ]}"#,
        )?;
        assert_eq!(select_wheel(receipt, "win_arm64")?.url, "https://right");
        assert!(opts("unsupported").is_err());
        Ok(())
    }

    #[test]
    fn environment_export_is_all_or_nothing() -> Result<()> {
        let stage = Stage::new(&env::temp_dir())?;
        let file = stage.0.join("output");
        let a = stage.0.join("first");
        let b = stage.0.join("second");
        fs::write(&a, "first")?;
        assert!(export_env(
            &file,
            [("ORT_DYLIB_PATH", a.clone()), ("SEA_G2P_LIB", b.clone())]
        )
        .is_err());
        assert!(!file.exists());
        fs::write(&b, "second")?;
        export_env(
            &file,
            [("ORT_DYLIB_PATH", a.clone()), ("SEA_G2P_LIB", b.clone())],
        )?;
        assert_eq!(
            fs::read_to_string(&file)?,
            format!(
                "ORT_DYLIB_PATH={}\nSEA_G2P_LIB={}\n",
                a.display(),
                b.display()
            )
        );
        Ok(())
    }
}
