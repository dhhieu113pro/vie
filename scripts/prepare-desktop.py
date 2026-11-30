"""Build native dependencies and set runtime paths for the desktop CI jobs."""
from pathlib import Path
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
THIRD = ROOT / "third_party"
DEFAULT_ORT_VERSION = "1.31.1"
INTEL_MAC_WHEEL = "macosx_13_0_x86_64"
INTEL_MAC_ORT_VERSION = "1.23.2"
SEA_REV = "e825173f235d08ea19315b2b279fb11153b44cea"


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def fetch(url):
    with urlopen(url, timeout=60) as response:
        return response.read()


def soxr_source():
    archive = THIRD / "soxr-0.1.3.tar.xz"
    data = fetch("https://deb.debian.org/debian/pool/main/libs/libsoxr/libsoxr_0.1.3.orig.tar.xz")
    expected = "b111c15fdc8c029989330ff559184198c161100a59312f5dc19ddeb9b5a15889"
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("libsoxr archive checksum mismatch")
    archive.write_bytes(data)
    run("tar", "-xf", str(archive), "-C", str(THIRD))
    return THIRD / "soxr-0.1.3-Source"


def main():
    wheel_platform = sys.argv[1]
    ort_version = INTEL_MAC_ORT_VERSION if wheel_platform == INTEL_MAC_WHEEL else DEFAULT_ORT_VERSION
    THIRD.mkdir(exist_ok=True)
    windows = platform.system() == "Windows"
    if windows:
        arch = "ARM64" if wheel_platform == "win_arm64" else "x64"
        build = str(THIRD / "soxr-build")
        run("cmake", "-S", str(soxr_source()), "-B", build, "-A", arch,
            "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
            f"-DCMAKE_INSTALL_PREFIX={THIRD / 'soxr-install'}",
            "-DBUILD_SHARED_LIBS=OFF", "-DBUILD_TESTS=OFF", "-DWITH_OPENMP=OFF",
            "-DWITH_LSR_BINDINGS=OFF")
        run("cmake", "--build", build, "--config", "Release", "--target", "install")

    ort_dir = THIRD / "onnxruntime" / "lib"
    ort_dir.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(fetch(f"https://pypi.org/pypi/onnxruntime/{ort_version}/json"))
    wheel = next(file for file in metadata["urls"]
                 if file["filename"].endswith(f"cp312-cp312-{wheel_platform}.whl"))
    data = fetch(wheel["url"])
    if hashlib.sha256(data).hexdigest() != wheel["digests"]["sha256"]:
        raise ValueError("ONNX Runtime wheel checksum mismatch")
    with ZipFile(io.BytesIO(data)) as archive:
        for member in archive.namelist():
            name = Path(member).name
            if member.startswith("onnxruntime/capi/") and (
                name.startswith("libonnxruntime") or name.endswith(".dll")
            ):
                (ort_dir / name).write_bytes(archive.read(member))

    if windows:
        ort = ort_dir / "onnxruntime.dll"
        sea_lib = "sea_g2p_rs.dll"
    elif platform.system() == "Darwin":
        ort = ort_dir / f"libonnxruntime.{ort_version}.dylib"
        sea_lib = "libsea_g2p_rs.dylib"
    else:
        ort = ort_dir / f"libonnxruntime.so.{ort_version}"
        sea_lib = "libsea_g2p_rs.so"
    if not ort.is_file():
        raise FileNotFoundError(ort)

    sea = THIRD / "sea-g2p"
    run("git", "init", "-q", str(sea))
    run("git", "-C", str(sea), "fetch", "-q", "--depth", "1",
        "https://github.com/pnnbao97/sea-g2p.git", SEA_REV)
    run("git", "-C", str(sea), "checkout", "-q", "--detach", "FETCH_HEAD")
    run("cargo", "build", "--locked", "--release", "--no-default-features", "--features", "capi",
        "--manifest-path", str(sea / "Cargo.toml"), "--target-dir", str(sea / "target"))
    libraries = {"ORT_DYLIB_PATH": ort, "SEA_G2P_LIB": sea / "target" / "release" / sea_lib}
    with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as env:
        for name, library in libraries.items():
            if not library.is_file():
                raise FileNotFoundError(library)
            print(f"{name}={library}", file=env)


if __name__ == "__main__":
    main()
