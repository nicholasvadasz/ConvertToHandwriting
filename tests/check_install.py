"""Smoke-test trusted release builds with the Windows Inkscape 1.4.4 manager."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from check_packages import check


def install_and_check(archive, profile):
    # Use a new process per ZIP because the manager reads its profile on import.
    base = Path(sys.executable).resolve().parents[1]
    extensions = base / "share" / "inkscape" / "extensions"
    sys.path[:0] = [str(extensions / "inkman" / "inkman"), str(extensions)]
    command = base / "bin" / "inkscape.com"
    os.environ.update(INKSCAPE_PROFILE_DIR=profile, INKSCAPE_COMMAND=str(command),
                      INKSCAPE_VERSION="1.4.4")
    from inkman.targets import TARGETS

    target = TARGETS[0]
    assert Path(target.path).resolve() == Path(profile).resolve() / "extensions"
    assert not target.is_pip_package(archive)
    identifier = target.generate_id(archive)
    assert identifier == "org.pengpt.inkscape.convert"
    files = list(target.install_zip_files(archive, identifier))
    with ZipFile(archive) as source:
        assert len(files) == len(source.namelist())
    actions = subprocess.check_output([command, "--action-list"], timeout=60)
    assert any(line.startswith(identifier.encode() + b":") for line in actions.splitlines())
    print(f"Inkscape recognized {identifier} after installing {len(files)} files.")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--profile-test":
        with tempfile.TemporaryDirectory() as folder:
            install_and_check(sys.argv[2], folder)
    else:
        if not 2 <= len(sys.argv) <= 4:
            raise SystemExit("Use check_install.py <universal.zip> [windows-x64.zip] [photo-kit.zip]")
        for index, name in enumerate(sys.argv[1:]):
            check(Path(name), full=index == 1, kit=index == 2)
            subprocess.run([sys.executable, "-B", __file__, "--profile-test", name], check=True)
