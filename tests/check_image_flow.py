"""Test a complete image-to-handwriting conversion with the installed photo build."""

import argparse
import base64
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from lxml import etree


PROJECT = Path(__file__).resolve().parents[1]
PHOTO = PROJECT / "docs/photo-hands.png"


def exercise(extension):
    sys.path.insert(0, str(extension))
    os.environ["GSETTINGS_BACKEND"] = "memory"
    if os.name == "nt":
        inkscape = Path(sys.executable).resolve().parent.parent
        sys.path.append(str(inkscape / "share/inkscape/extensions"))
        os.environ["INKSCAPE_COMMAND"] = str(inkscape / "bin/inkscape.com")
    import pengpt_photo as photo
    import pengpt_handwriting as main
    from pengpt_sampling import SamplingError
    from pengpt_gtk import Gtk, GLib, GtkPreview
    from pengpt_controller import PHOTO_INDEX

    assert photo.photos_available(), "Install the photo-enabled package"
    root = etree.parse(str(PROJECT / "tests/paragraph.svg")).getroot()
    source = etree.SubElement(root, main.SVG + "image", id="hand", width="320", height="120")
    url = "data:image/png;base64," + base64.encodebytes(PHOTO.read_bytes()).decode("ascii")
    source.set("{http://www.w3.org/1999/xlink}href", url)
    original_image = etree.tostring(source)
    picked = main.selected_image(root, ["hand", "centered"])
    assert picked.href == url
    assert main.selected_image(root, ["outer"]) is None
    for invalid in ("https://invalid.example/image", "file:///etc/passwd", "data:image/png;base64,@@"):
        try:
            photo.CanvasImage("test", invalid).fit(Event(), print, None)
        except SamplingError:
            pass
        else:
            raise AssertionError("Unrecognized image should not be accepted")

    def spin(predicate, status):
        limit = time.monotonic() + 180
        ctx = GLib.MainContext.default()
        while not predicate():
            if time.monotonic() > limit:
                raise AssertionError(status())
            if not ctx.iteration(False):
                time.sleep(0.01)

    def ready(dialog):
        spin(lambda: dialog.ready or not (dialog.photo_cancel or dialog.job), dialog.status.get_text)
        assert dialog.ready and dialog.visible.traces, dialog.status.get_text()
        assert dialog.photo_recipe and dialog.save_button.get_sensitive()
        assert "torch" not in sys.modules
        return dialog.visible.rendered

    mapped = os.environ.get("PENGPT_TEST_GUI") == "1"
    builder = GtkPreview.build_dialog
    renders = []

    def drive(dialog):
        builder(dialog)

        def interact():
            if mapped:
                dialog.window.show()
            if dialog.image is None:
                assert dialog.choose_image.get_visible()
                with patch.object(Gtk.FileChooserDialog, "show_all"):
                    dialog.choose_image.clicked()
                    dialog.chooser.response(Gtk.ResponseType.CANCEL)
                    assert dialog.hand.get_active() == 0
                    dialog.choose_image.clicked()
                    with patch.object(dialog.chooser, "get_filename", return_value=str(PHOTO)):
                        dialog.file_response(dialog.chooser, Gtk.ResponseType.ACCEPT, False, False)
            assert dialog.hand.get_active() == PHOTO_INDEX
            rendered = ready(dialog)
            if dialog.image_only:
                assert not dialog.apply.get_visible()
                return Gtk.ResponseType.CANCEL
            assert dialog.apply.get_sensitive()
            assert "optional" in dialog.status.get_text()
            renders.append(rendered)
            return Gtk.ResponseType.APPLY

        dialog.window.run = interact

    with tempfile.TemporaryDirectory() as tmp:
        location = Path(tmp)
        src = location / "text and image.svg"
        dst = location / "result.svg"
        src.write_bytes(etree.tostring(root))
        os.environ.update(INKSCAPE_PROFILE_DIR=tmp, DOCUMENT_PATH=str(src))

        def launch(ids):
            args = ["pengpt_handwriting.py", "--dialog=true", "--output", str(dst)]
            args.extend("--id=" + name for name in ids)
            with patch.object(sys, "argv", [*args, str(src)]):
                assert main.main() == 0

        with patch.object(main, "sys", SimpleNamespace(platform="darwin")), \
                patch.object(GtkPreview, "build_dialog", drive):
            launch(["centered", "hand"])
            converted = etree.parse(str(dst))
            assert etree.tostring(converted.find(".//*[@id='hand']")) == original_image
            assert converted.findall(".//" + main.SVG + "path")
            assert not list(location.rglob("*.npy"))
            dst.unlink()
            # Choosing the same file from disk should share the image-content cache.
            with patch.object(photo, "run_fitter", side_effect=AssertionError("unexpected refit")):
                launch(["centered"])
                assert len(renders) == 2 and json.dumps(renders[0]) == json.dumps(renders[1])
                dst.unlink()
                launch(["hand"])
                assert not dst.exists()
    print("Image and text, image from disk, direct Apply, cache reuse and image-only preview passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path, required=True)
    exercise(parser.parse_args().extension.resolve())
