"""Validate release ZIPs and the checksums uploaded with them."""

import argparse
import ast
import hashlib
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


ROOT = "pengpt_handwriting/"
MODEL = "4470544dc428d1da41a7c5c6096652556b1dc6afc4c87d1ccd1ee62716153514"


def check(path, full, kit=False, mac=False):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    assert path.with_suffix(".zip.sha256").read_text().split() == [digest, path.name]
    with ZipFile(path) as archive:
        names = archive.namelist()
        assert len(set(names)) == len(names)
        # Inkscape 1.4.4 treats any ZIP containing a setup.py as a pip package.
        assert not any(n.endswith("setup.py") for n in names)
        assert all(n.startswith(ROOT) and ".." not in PurePosixPath(n).parts and "\\" not in n for n in names)
        assert [n for n in names if n.endswith(".inx")] == [ROOT + "pengpt_convert.inx"]
        assert archive.testzip() is None
        assert hashlib.sha256(archive.read(ROOT + "pengpt_vendor/hand.npz")).hexdigest() == MODEL
        required = ["LICENSE", "NOTICE", "pengpt_vendor/LICENSE", "pengpt_handwriting.py",
                    "pengpt_dialog.py", "pengpt_controller.py", "pengpt_gtk.py", "inkscape-controls.txt"]
        if full:
            required.extend(["photo-runtime/inksight/weights.npz", "photo-runtime/inksight/spm.model",
                             "photo-runtime/python/python.exe", "photo-runtime/python/LICENSE.txt",
                             "pengpt_photo_worker.py", "pengpt_vendor/cpu_features.c",
                             "pengpt_vendor/pengpt_cpu_win_x64.dll", "pengpt_vendor/inksight_cpu.c",
                             "pengpt_vendor/inksight_bf16_win_x64.dll", "pengpt_vendor/decoder.c",
                             "pengpt_vendor/pengpt_decoder_win_x64.dll"])
            assert ROOT + "photo-runtime/photo-startup.bin" not in names
            for n in names:
                if n.endswith(".pyc"):
                    p = PurePosixPath(n)
                    assert p.parent.name == "__pycache__"
                    assert str(p.parent.parent / (p.name.split(".")[0] + ".py")) in names
            for n in names:
                if not n.lower().endswith((".pyd", ".exe", ".dll")):
                    continue
                with archive.open(n) as stream:
                    header = stream.read(64)
                    assert header[:2] == b"MZ", n
                    stream.seek(int.from_bytes(header[60:64], "little"))
                    assert stream.read(6) == b"PE\0\0\x64\x86", n
        elif kit or mac:
            if mac:
                package = "photo-runtime/macos-arm64-cp310/"
                required.extend([package + name for name in (
                    "torch/_C.cpython-310-darwin.so", "torch/lib/libtorch_cpu.dylib",
                    "numpy/__init__.py", "scipy/__init__.py", "skimage/__init__.py",
                    "PIL/Image.py", "sentencepiece/__init__.py")])
                assert ROOT + "photo-runtime/verify.py" not in names
                for name in names:
                    assert not name.lower().endswith((".pyd", ".exe", ".dll", ".pyc")), name
                    if not name.endswith((".so", ".dylib")):
                        continue
                    with archive.open(name) as stream:
                        header = stream.read(12)
                    assert (header[:8].hex() == "cffaedfe0c000001"
                            or header.hex() == "cafebabe000000010100000c"), name
            else:
                assert all(n.endswith((".py", ".inx", ".png", ".txt", ".npz", ".model", "/NOTICE", "/LICENSE"))
                           for n in names)
                required.extend(["photo-runtime/verify.py", "photo-runtime/INSTALL.txt",
                                 "photo-runtime/requirements.txt"])
            required.extend(["pengpt_photo_worker.py",
                             "pengpt_vendor/photo_fit.py", "pengpt_vendor/photo_model.py",
                             "pengpt_vendor/tracing.py"])
            for item, expected in (
                    ("weights.npz", "0f64b70c5baec9a07560e7c8b5d8add6ded5dade032f0b896227f4099c22eabe"),
                    ("spm.model", "6ddd8c381ab9608a0dde7c517da11874b301011734d3b846b5ca5c28875e9884")):
                with archive.open(ROOT + "photo-runtime/inksight/" + item) as stream:
                    assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
        else:
            assert all(n.endswith((".py", ".inx", ".png", ".txt", ".npz", "/NOTICE", "/LICENSE")) for n in names)
            assert not any("photo-runtime/" in n or n.endswith("pengpt_photo_worker.py") for n in names)
        for relative in required:
            assert ROOT + relative in names, relative
        for n in names:
            if n.endswith(".py") and not n.startswith(ROOT + "photo-runtime/"):
                ast.parse(archive.read(n), filename=n, feature_version=(3, 8))
    print(f"{path.name} passed, {len(names)} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gallery", type=Path)
    parser.add_argument("windows", nargs="?", type=Path)
    parser.add_argument("--photo-kit", type=Path)
    parser.add_argument("--mac", type=Path)
    args = parser.parse_args()
    check(args.gallery, full=False)
    if args.windows:
        check(args.windows, full=True)
    if args.photo_kit:
        check(args.photo_kit, full=False, kit=True)
    if args.mac:
        check(args.mac, full=False, mac=True)
