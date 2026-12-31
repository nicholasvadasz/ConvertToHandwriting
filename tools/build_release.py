"""Build one Inkscape installation ZIP from an explicit runtime file list."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from prepare_photo import WEIGHTS, verify


PROJECT = Path(__file__).resolve().parents[1]
EXTENSION = PROJECT / "extension" / "pengpt_handwriting"
MODEL_SHA256 = "4470544dc428d1da41a7c5c6096652556b1dc6afc4c87d1ccd1ee62716153514"
DECODER = "pengpt_decoder_win_x64.dll"
PHOTO_DECODER = "inksight_bf16_win_x64.dll"
CPU_PROBE = "pengpt_cpu_win_x64.dll"


def photo_files(runtime):
    for name, expected in WEIGHTS.items():
        verify(runtime / "inksight" / name, expected)
        yield runtime / "inksight" / name
    for name in ("python/python.exe", "python/python312._pth", "python/LICENSE.txt", "packages/torch/lib/torch_cpu.dll"):
        if not (runtime / name).is_file():
            raise ValueError(f"Photo runtime is missing {name}")
    for folder in ("python", "packages"):
        for path in (runtime / folder).rglob("*"):
            relative = path.relative_to(runtime / folder)
            if {"__pycache__", "include", ".git"}.intersection(relative.parts):
                continue
            # SciPy imports numpy.testing, which needs this runtime type from NumPy's test tree.
            if "tests" in relative.parts and relative.as_posix() != "numpy/_core/tests/_natype.py":
                continue
            if relative.parts[0] in ("bin", "share") or path.name in (".lock", "direct_url.json"):
                continue
            # Exclude setuptools launchers for multiple architectures and
            # development tools such as protoc. Only CPython starts a process.
            if folder == "packages" and path.suffix.lower() == ".exe":
                continue
            # scikit-image uses its .pyi stubs at runtime for lazy imports.
            if path.suffix.lower() in (".lib", ".pdb", ".pyc", ".whl"):
                continue
            if path.is_file():
                yield path


def mac_dependencies(packages):
    """Apple Silicon wheels for the CPython ABI in Inkscape 1.4.4."""
    for name in ("torch/_C.cpython-310-darwin.so", "torch/lib/libtorch_cpu.dylib",
                 "numpy/__init__.py", "skimage/__init__.py", "scipy/__init__.py",
                 "PIL/Image.py", "sentencepiece/__init__.py"):
        if not (packages / name).is_file():
            raise ValueError(f"Mac package is missing {name}")
    for wheel in packages.glob("*.dist-info/WHEEL"):
        tags = [line for line in wheel.read_text().splitlines() if line.startswith("Tag:")]
        if not any(tag.endswith("-any") or ("macosx" in tag and tag.endswith("_arm64")
                   and ("cp310-" in tag or "-abi3-" in tag)) for tag in tags):
            raise ValueError(f"Wrong architecture or ABI in {wheel}")
    for path in packages.rglob("*"):
        relative = path.relative_to(packages)
        if relative.parts[0] in ("bin", "share") or {"__pycache__", "include"}.intersection(relative.parts):
            continue
        if "tests" in relative.parts and relative.as_posix() != "numpy/_core/tests/_natype.py":
            continue
        if path.name in (".lock", "direct_url.json") or path.suffix.lower() in (".pyc", ".exe", ".pyd"):
            continue
        if path.is_file():
            yield "photo-runtime/macos-arm64-cp310/" + relative.as_posix(), path


def build(output, decoder=None, photo_runtime=None, photo_decoder=None, cpu_probe=None,
          gallery=False, photo_kit=None, mac_packages=None):
    if mac_packages and not photo_kit:
        raise ValueError("The offline Mac build also needs the InkSight weights.")
    if (gallery or photo_kit) and any((decoder, photo_runtime, photo_decoder, cpu_probe)):
        raise ValueError("Portable ZIPs must be platform neutral.")
    if gallery and photo_kit:
        raise ValueError("The photo kit is a separate download from the gallery ZIP.")
    if photo_decoder and not photo_runtime:
        raise ValueError("The photo decoder requires a photo runtime.")
    if (decoder or photo_decoder) and not cpu_probe:
        raise ValueError("Include the baseline --cpu-probe with the native decoders.")
    paths = {path.name: path for path in EXTENSION.glob("pengpt_*.py")}
    for name in ("pengpt_convert.inx", "style-samples.png", "hand-ids.txt"):
        paths[name] = EXTENSION / name
    # The recovery form is inert unless a user explicitly switches to it.
    # Inkscape must discover only one menu entry and one extension ID.
    paths["inkscape-controls.txt"] = PROJECT / "tools/basic.inx.template"
    vendor = ["pen.py", "LICENSE"]
    if gallery:
        for module in ("pengpt_inksight.py", "pengpt_photo_startup.py", "pengpt_photo_worker.py"):
            del paths[module]
    else:
        vendor.extend(("tracing.py", "photo_fit.py", "photo_model.py"))
    if cpu_probe:
        vendor.append("cpu_features.c")
        paths[f"pengpt_vendor/{CPU_PROBE}"] = cpu_probe
    if decoder:
        vendor.append("decoder.c")
    for name in vendor:
        paths[f"pengpt_vendor/{name}"] = EXTENSION / "pengpt_vendor" / name
    for name in ("LICENSE", "NOTICE"):
        paths[name] = PROJECT / name
    if decoder is not None:
        paths[f"pengpt_vendor/{DECODER}"] = decoder
    if photo_decoder is not None:
        paths[f"pengpt_vendor/{PHOTO_DECODER}"] = photo_decoder
        paths["pengpt_vendor/inksight_cpu.c"] = EXTENSION / "pengpt_vendor" / "inksight_cpu.c"
    paths["pengpt_vendor/hand.npz"] = EXTENSION / "pengpt_vendor" / "hand.npz"
    verify(paths["pengpt_vendor/hand.npz"], MODEL_SHA256)
    if photo_kit:
        for name, expected in WEIGHTS.items():
            verify(photo_kit / name, expected)
            paths["photo-runtime/inksight/" + name] = photo_kit / name
        if mac_packages:
            paths.update(mac_dependencies(mac_packages))
        else:
            paths["photo-runtime/requirements.txt"] = PROJECT / "tools/photo-requirements.txt"
            paths["photo-runtime/verify.py"] = PROJECT / "tools/verify_photo_kit.py"
            paths["photo-runtime/INSTALL.txt"] = PROJECT / "docs/photo-kit.txt"
    if photo_runtime is not None:
        for path in photo_files(photo_runtime):
            paths["photo-runtime/" + path.relative_to(photo_runtime).as_posix()] = path
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp, ZipFile(output, "w") as archive:
        if photo_runtime is not None and os.name == "nt":
            # Generate standard checked bytecode in a disposable directory.
            # Only include caches for files also distributed as readable source.
            compiled = Path(temp) / "packages"
            subprocess.run([photo_runtime / "python/python.exe", "-IB",
                            Path(__file__).with_name("pack_photo.py"), compiled], check=True)
            for cache in compiled.rglob("*.pyc"):
                relative = cache.relative_to(compiled)
                source = relative.parent.parent / (cache.name.split(".")[0] + ".py")
                if "photo-runtime/packages/" + source.as_posix() in paths:
                    paths["photo-runtime/packages/" + relative.as_posix()] = cache
        for name, path in sorted(paths.items()):
            entry = ZipInfo(f"pengpt_handwriting/{name}", (2026, 12, 2, 0, 0, 0))
            entry.external_attr = 0o100644 << 16
            entry.compress_type = ZIP_DEFLATED
            with path.open("rb") as src, archive.open(entry, "w") as dest:
                shutil.copyfileobj(src, dest, 1024 * 1024)
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with output.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
            md5.update(chunk)
    output.with_suffix(".zip.sha256").write_text(
        f"{sha.hexdigest()}  {output.name}\n", encoding="ascii"
    )
    # The gallery guide accepts an MD5 checksum as an alternative verification field.
    output.with_suffix(".zip.md5").write_text(
        f"{md5.hexdigest()}  {output.name}\n", encoding="ascii"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gallery", action="store_true", help="Build a portable, source-only extension with hand.npz.")
    parser.add_argument("--photo-kit", type=Path, help="Package InkSight weights for a local macOS or Linux venv.")
    parser.add_argument("--mac-packages", type=Path, help="Bundle matching Apple Silicon wheels with --photo-kit.")
    parser.add_argument("--cpu-probe", type=Path, help="Baseline Windows x64 CPU feature check.")
    parser.add_argument("--decoder", type=Path, help="Include the locally built Windows x64 decoder.")
    parser.add_argument("--photo-runtime", type=Path, help="Include a prepared Windows x64 photo runtime.")
    parser.add_argument("--photo-decoder", type=Path, help="Include the optional Windows BF16 InkSight decoder.")
    args = parser.parse_args()
    build(args.output, args.decoder, args.photo_runtime, args.photo_decoder, args.cpu_probe,
          args.gallery, args.photo_kit, args.mac_packages)


if __name__ == "__main__":
    main()
