"""Test a built portable ZIP with just Python and NumPy, including on hosts without Tk."""

import argparse
import os
from pathlib import Path
import platform
import struct
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import xml.etree.ElementTree as ET
from zipfile import ZipFile


def check_dispatch(cpu):
    for system, bits, machines, expected in (
        ("win32", 64, (0, 0x8664), True),
        ("win32", 64, (0, 0xAA64), False),
        ("win32", 64, (0x8664, 0xAA64), False),
        ("win32", 32, (0x14C, 0x8664), False),
        ("win32", 64, OSError("missing API"), False),
        ("darwin", 64, None, False),
        ("linux", 64, None, False),
    ):
        fake = SimpleNamespace(platform=system, maxsize=(1 << (bits - 1)) - 1)
        with patch.object(cpu, "sys", fake), patch.object(cpu, "_windows_machines",
                return_value=machines, side_effect=machines if isinstance(machines, Exception) else None) as query:
            cpu.windows_x64.cache_clear()
            cpu.capabilities.cache_clear()
            assert cpu.windows_x64() is expected, (system, bits, machines)
            if system != "win32" or bits != 64:
                query.assert_not_called()
            if not expected:
                with patch.object(cpu, "Path", side_effect=AssertionError("accessed x64 probe")):
                    assert cpu.capabilities() == 0
    cpu.windows_x64.cache_clear()
    cpu.capabilities.cache_clear()


def check_kit(photo, cpu):
    with tempfile.TemporaryDirectory() as directory, patch.object(photo, "HERE", Path(directory)):
        folder = Path(directory)
        runtime = folder / "photo-runtime"
        for file in ("pengpt_photo_worker.py", "photo-runtime/inksight/weights.npz",
                     "photo-runtime/inksight/spm.model", "photo-runtime/python/python.exe"):
            path = folder / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch(mode=0o755)
        with patch.object(photo, "os", SimpleNamespace(name="nt", environ={})), \
                patch.object(cpu, "windows_x64", return_value=False):
            assert not photo.photos_available()
        posix = SimpleNamespace(name="posix", environ={}, access=os.access, X_OK=os.X_OK)
        with patch.object(photo, "os", posix):
            assert not photo.photos_available()
            (runtime / "bin").mkdir()
            (runtime / "bin/python").touch(mode=0o755)
            (runtime / "verify.py").touch()
            assert not photo.photos_available()
            (runtime / "verified").touch()
            assert photo.photos_available()
    with patch.dict(os.environ, {"PYTHONHOME": "bundle", "DYLD_LIBRARY_PATH": "bundle",
                                 "LD_LIBRARY_PATH": "bundle"}):
        environment = photo.worker_environment("auto")
        for key in ("PYTHONHOME", "DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH"):
            assert key not in environment and os.environ[key] == "bundle"


def exercise(folder):
    sys.path.insert(0, str(folder))
    import pengpt_cpu as cpu
    import pengpt_photo as photo
    from pengpt_sampling import open_model, sample, model_version
    from pengpt_paths import word_path
    from pengpt_presets import PRESETS

    check_dispatch(cpu)
    if (folder / "estimator.npz").is_file():
        import numpy as np
        from pengpt_compact import _project

        assert photo.photos_available()
        with np.load(folder / "estimator.npz", allow_pickle=False) as estimator:
            style = _project(estimator["mean"], estimator)
        assert style.shape == (208,) and np.isfinite(style).all()
    else:
        check_kit(photo, cpu)
        assert not photo.photos_available()
    assert cpu.capabilities() == 0
    assert model_version()[-1] == "numpy"
    model = open_model()
    import numpy as np
    assert model.native is None and len(PRESETS) == 4
    assert len(model.writers[1:]) == 1192
    assert "pengpt_native" not in sys.modules and "torch" not in sys.modules
    root = ET.parse(folder / "pengpt_convert.inx").getroot()
    assert root.find("{*}param[@name='dialog']").text == "true"
    assert list(folder.rglob("*.inx")) == [folder / "pengpt_convert.inx"]
    controls = ET.parse(folder / "inkscape-controls.txt").getroot()
    assert controls.find("{*}id").text == root.find("{*}id").text
    options = controls.findall("{*}param[@name='preset']/{*}option")
    assert [o.get("value") for o in options] == [*PRESETS, "custom", "saved"]
    import pengpt_controller
    assert "tkinter" not in sys.modules and "gi" not in sys.modules
    custom = next(w for w in model.writers[1:] if w not in {p.writer for p in PRESETS.values()})
    hands = [p[1:] for p in PRESETS.values()] + [(custom, 0.0, 0)]
    path = folder.parent / "Saved hand 01.npy"
    vector = model.w["writer_emb.weight"][1]
    for dtype in (">f4", "<f8"):
        np.save(path, np.asarray([*vector, 0.3], dtype=dtype), allow_pickle=False)
        hand = photo.read_hand(path)
        np.testing.assert_allclose(hand[0], vector)
        hands.append(hand)
    for recipe in hands:
        [points] = sample(model, ["Ink"], *recipe)
        assert len(points) > 1 and np.isfinite(points).all()
        assert word_path({"x": 12, "width": 40, "size": 15, "baseline": 20}, points).startswith("M")
    print(f"OK: {sys.platform} {platform.machine()}, {8 * struct.calcsize('P')} bit, "
          f"Python {platform.python_version()}, NumPy {np.__version__}, {len(hands)} renders")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--architecture", choices=["x86", "x64", "arm64"])
    args = parser.parse_args()
    if args.architecture:
        import sysconfig
        cpu_name = platform.machine().lower()
        if sys.platform == "win32" and sysconfig.get_platform() in ("win-arm64", "win-amd64"):
            cpu_name = sysconfig.get_platform().split("-")[-1]
        actual = "x86" if struct.calcsize("P") == 4 else {
            "arm64": "arm64", "aarch64": "arm64", "amd64": "x64", "x86_64": "x64",
        }[cpu_name]
        assert actual == args.architecture, (actual, args.architecture)
    with tempfile.TemporaryDirectory() as temp, ZipFile(args.archive) as archive:
        assert not any(n.endswith((".dll", ".so", ".dylib", ".exe", ".pyc", ".pyd"))
                       or "photo-runtime/" in n for n in archive.namelist())
        archive.extractall(temp)
        exercise(Path(temp) / "pengpt_handwriting")
