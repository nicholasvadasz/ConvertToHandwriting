"""Verify a private CPU photo environment before enabling the photo option."""

from pathlib import Path
import platform
import sys


def main():
    runtime = Path(__file__).resolve().parent
    if sys.version_info[:2] != (3, 12) or Path(sys.prefix).resolve() != runtime:
        raise SystemExit("Use the photo kit's own bin/python with Python 3.12.")
    machine = platform.machine().lower()
    if (sys.platform, machine) not in {
        ("darwin", "arm64"), ("linux", "aarch64"), ("linux", "x86_64")
    }:
        raise SystemExit("Use native Apple Silicon or 64-bit Linux on x86-64 or ARM64.")
    sys.path.insert(0, str(runtime.parent))
    from pengpt_photo_worker import PhotoModels
    from pengpt_vendor import photo_fit
    from skimage.morphology import skeletonize

    models = PhotoModels(runtime / "inksight", "fp32")
    if models.fast or len(models.pen.writers) < 2:
        raise RuntimeError("Could not verify the CPU models.")
    (runtime / "verified").write_text(f"{sys.platform} {machine}\n", encoding="ascii")
    print("Loaded InkSight and PenGPT. Restart Inkscape to use Photo or saved hand.")


if __name__ == "__main__":
    main()
