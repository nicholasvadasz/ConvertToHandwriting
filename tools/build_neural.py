"""Build the portable RC7 experimental photo extension and its SHA-256 file."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from build_release import PROJECT, build


PREFIX = "pengpt_handwriting/"
NEURAL = PROJECT / "experimental/neural"
# Pin every path and uncompressed byte to the reviewed experimental ZIP.
RC7_CONTENTS = "e6473c314be4bf34f2861e6306c540ef8ef4228e0b49c3d4e6f1b706f6cadac5"


def build_neural(output):
    with TemporaryDirectory() as directory:
        portable = Path(directory) / "portable.zip"
        build(portable, gallery=True)
        with ZipFile(portable) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
    for name in ("pengpt_compact.py", "pengpt_photo.py", "estimator.npz", "COMPACT.txt"):
        files[PREFIX + name] = (NEURAL / name).read_bytes()
    for name in files:
        if not name.endswith((".npz", ".png")):
            files[name] = files[name].replace(b"\r\n", b"\n")
    for ui in ("pengpt_dialog.py", "pengpt_gtk.py"):
        files[PREFIX + ui] = files[PREFIX + ui].replace(
            b'"Convert to Handwriting"', '"Convert to Handwriting · Neural experiment"'.encode())
    files[PREFIX + "NOTICE"] += b"\nExperimental neural matcher trained on synthetic PenGPT handwriting.\n"

    manifest = sha256()
    for name in sorted(files):
        manifest.update(name.encode() + b"\0" + sha256(files[name]).digest())
    if manifest.hexdigest() != RC7_CONTENTS:
        raise ValueError(f"Unexpected RC7 package contents: {manifest.hexdigest()}")
    print(f"Archive contents SHA-256: {manifest.hexdigest()}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w") as archive:
        for name in sorted(files):
            entry = ZipInfo(name, (2026, 12, 31, 13, 19, 56))
            entry.create_system = 0
            entry.external_attr = 0o600 << 16
            archive.writestr(entry, files[name], compress_type=ZIP_DEFLATED, compresslevel=9)
    digest = sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".zip.sha256").write_text(f"{digest}  {output.name}\n", encoding="ascii")
    print(f"{output.name} SHA-256: {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build_neural(parser.parse_args().output)
