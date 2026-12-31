"""Prepare an isolated photo runtime. Only this build step requires network access."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile


RELEASE = "https://github.com/greydanus/pengpt/releases/download/models-2026-11-16/"
WEIGHTS = {
    "weights.npz": "0f64b70c5baec9a07560e7c8b5d8add6ded5dade032f0b896227f4099c22eabe",
    "spm.model": "6ddd8c381ab9608a0dde7c517da11874b301011734d3b846b5ca5c28875e9884",
}
PYTHON_URL = "https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip"
PYTHON_HASH = "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3"


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Wrong SHA-256 for {path}")


def fetch(url, dest, expected):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
            partial = Path(temp) / dest.name
            with urllib.request.urlopen(url, timeout=120) as source, partial.open("wb") as out:
                shutil.copyfileobj(source, out)
            verify(partial, expected)
            partial.replace(dest)
    else:
        verify(dest, expected)


def windows_bundle(root):
    if any((root / name).exists() for name in ("python", "packages")):
        raise ValueError("Choose a clean build directory for the embedded Python and packages.")
    with tempfile.TemporaryDirectory() as temp:
        archive = Path(temp) / "python.zip"
        fetch(PYTHON_URL, archive, PYTHON_HASH)
        with zipfile.ZipFile(archive) as src:
            src.extractall(root / "python")
    (root / "python" / "python312._pth").write_text("python312.zip\n.\n..\\packages\n", encoding="ascii")
    subprocess.run(["uv", "pip", "install", "--target", str(root / "packages"), "--python-version", "3.12",
                    "--python-platform", "windows", "--only-binary", ":all:", "-r",
                    str(Path(__file__).with_name("photo-requirements.txt"))], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("--windows-x64", action="store_true", help="Add portable Python and Windows CPU packages with uv.")
    args = parser.parse_args()
    for name, sha in WEIGHTS.items():
        fetch(RELEASE + "inksight-" + name, args.runtime / "inksight" / name, sha)
    if args.windows_x64:
        windows_bundle(args.runtime)


if __name__ == "__main__":
    main()
