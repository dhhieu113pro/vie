"""Install one hosted Vie engine and its voice pack in a new model directory."""

import argparse
import hashlib
import json
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

MANIFEST = "https://termux.io.vn/tts-engine/v1.json"
ENGINES = ("kokoro", "vieneu-turbo", "supertonic-3")
CURL = ["curl", "-fsSL", "--retry", "4", "--connect-timeout", "20",
        "--proto", "=https", "--proto-redir", "=https"]


def install_archive(entry, archive, models, kind):
    subprocess.run([
        *CURL, "--max-filesize", str(entry["bytes"]), "-o", str(archive), "--", entry["url"],
    ], check=True)
    digest = hashlib.sha256()
    with archive.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    if archive.stat().st_size != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"{kind} ZIP failed its size or SHA-256 check")

    with ZipFile(archive) as pack:
        for info in pack.infolist():
            name = info.filename
            path = PurePosixPath(name)
            mode = info.external_attr >> 16
            if (not path.parts or path.is_absolute() or ".." in path.parts
                    or "\\" in name or ":" in name or stat.S_ISLNK(mode)):
                raise ValueError(f"unsafe path in {kind} ZIP: {name!r}")
            if info.is_dir():
                continue
            # Keep both original notices even if the archives use the same names.
            parts = path.parts
            if parts[0] == "licenses":
                parts = ("licenses", kind, *parts[1:])
            dest = models.joinpath(*parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with pack.open(info) as source, dest.open("xb") as output:
                shutil.copyfileobj(source, output)
    archive.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=ENGINES)
    parser.add_argument("output", type=Path, help="new model directory")
    args = parser.parse_args()
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        parser.error(f"model directory already exists: {output}")

    manifest = json.loads(subprocess.check_output([*CURL, MANIFEST]))
    pack = manifest[args.engine]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)
        models = stage / "models"
        models.mkdir()
        for kind in ("engine", "voices"):
            print(f"Downloading {args.engine} {kind}", flush=True)
            install_archive(pack[kind], stage / "pack.zip", models, kind)
        models.rename(output)
    print(f"Installed {args.engine} in {output}")


if __name__ == "__main__":
    main()
