"""Build one Inkscape installation ZIP from an explicit runtime file list."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


PROJECT = Path(__file__).resolve().parents[1]
EXTENSION = PROJECT / "extension" / "pengpt_handwriting"
MODEL_SHA256 = "4470544dc428d1da41a7c5c6096652556b1dc6afc4c87d1ccd1ee62716153514"
DECODER = "pengpt_decoder_win_x64.dll"


def build(output, decoder=None):
    paths = {path.name: path for path in EXTENSION.glob("pengpt_*.py")}
    for name in ("pengpt_convert.inx", "style-samples.png", "hand-ids.txt"):
        paths[name] = EXTENSION / name
    for name in ("pen.py", "LICENSE", "decoder.c"):
        paths[f"pengpt_vendor/{name}"] = EXTENSION / "pengpt_vendor" / name
    for name in ("LICENSE", "NOTICE"):
        paths[name] = PROJECT / name
    if decoder is not None:
        paths[f"pengpt_vendor/{DECODER}"] = decoder
    paths["pengpt_vendor/hand.npz"] = EXTENSION / "pengpt_vendor" / "hand.npz"
    files = {name: path.read_bytes() for name, path in paths.items()}
    if hashlib.sha256(files["pengpt_vendor/hand.npz"]).hexdigest() != MODEL_SHA256:
        raise ValueError("The bundled checkpoint does not match PenGPT's pinned release.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w") as archive:
        for name, data in sorted(files.items()):
            entry = ZipInfo(f"pengpt_handwriting/{name}", (2026, 12, 2, 0, 0, 0))
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data, compress_type=ZIP_DEFLATED)
    data = output.read_bytes()
    output.with_suffix(".zip.sha256").write_text(
        f"{hashlib.sha256(data).hexdigest()}  {output.name}\n", encoding="ascii"
    )
    # The gallery guide accepts an MD5 checksum as an alternative verification field.
    output.with_suffix(".zip.md5").write_text(
        f"{hashlib.md5(data).hexdigest()}  {output.name}\n", encoding="ascii"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--decoder", type=Path, help="Include the locally built Windows x64 decoder.")
    args = parser.parse_args()
    build(args.output, args.decoder)


if __name__ == "__main__":
    main()
