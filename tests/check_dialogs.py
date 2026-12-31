"""Exercise automatic UI selection and real GTK controls without opening a user window."""

import argparse
import builtins
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

from lxml import etree


PROJECT = Path(__file__).resolve().parents[1]


def main(extension):
    sys.path.insert(0, str(extension))
    if os.name == "nt":
        inkscape = Path(sys.executable).resolve().parent.parent
        sys.path.append(str(inkscape / "share/inkscape/extensions"))
        os.environ["INKSCAPE_COMMAND"] = str(inkscape / "bin/inkscape.com")
    import pengpt_handwriting as extension_main
    from pengpt_handwriting import choose_hand, ConversionError
    from pengpt_photo import save_hand, read_hand
    from pengpt_sampling import open_model
    from pengpt_presets import PRESETS
    from pengpt_controller import PHOTO_INDEX

    document = etree.parse(str(PROJECT / "tests/paragraph.svg"))
    element = document.find(".//*[@id='centered']")
    sources = {"centered": (element, None)}

    def launch():
        return choose_hand(document, sources)

    with patch.dict(sys.modules, {"tkinter": None, "gi": None}):
        try:
            launch()
        except ConversionError as error:
            assert "inkscape-controls.txt" in str(error), error
        else:
            raise AssertionError("Expected recovery instructions without either toolkit")

    from pengpt_gtk import GtkPreview, Gtk, GLib

    def wait_for(dialog):
        deadline = time.monotonic() + 60
        while not dialog.ready or dialog.job or dialog.custom_timer or dialog.photo_cancel:
            while GLib.MainContext.default().iteration(False):
                pass
            if time.monotonic() >= deadline:
                raise AssertionError(dialog.status.get_text())
            time.sleep(0.01)
        assert dialog.apply.get_sensitive() and dialog.visible.traces
        return dialog.visible

    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        os.environ["INKSCAPE_PROFILE_DIR"] = folder
        model = open_model()
        saved = tmp / "A hand.npy"
        save_hand(saved, (model.w["writer_emb.weight"][1], 0.0, 0))
        original = GtkPreview.build_dialog
        selected = []

        def build(dialog):
            original(dialog)
            # Drive the real widgets and GLib timer queue without mapping a window.
            def interact():
                assert len(dialog.hand.get_model()) == len(PRESETS) + 2
                first = wait_for(dialog)
                assert dialog.canvas
                import cairo
                surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 700, 255)
                area = type("Area", (), {"get_allocated_width": lambda: 700, "get_allocated_height": lambda: 255})
                dialog.paint(area, cairo.Context(surface))
                assert min(bytes(surface.get_data())) < 64 and dialog.ink_bounds
                dialog.hand.set_active(1)
                assert wait_for(dialog).rendered != first.rendered
                dialog.hand.set_active(0)
                assert dialog.visible is first and dialog.ready
                dialog.hand.set_active(len(PRESETS))
                assert len(dialog.writer.get_model()) == 1192
                dialog.writer.get_child().set_text("unknown")
                assert not dialog.apply.get_sensitive()
                dialog.writer.get_child().set_text("slc6v")
                dialog.variation.set_value(0.15)
                dialog.seed.set_value(7)
                wait_for(dialog)
                assert dialog.current[1] == ("slc6v", 0.15, 7)
                dialog.hand.set_active(PHOTO_INDEX)
                assert not dialog.apply.get_sensitive()
                dialog.open_reference(str(saved), True)
                selected.append(wait_for(dialog).rendered)
                assert dialog.photo_recipe == read_hand(saved)
                assert dialog.save_button.get_sensitive()
                return Gtk.ResponseType.APPLY

            dialog.window.run = interact

        # macOS must never even probe Tk. Failing to create a Tk window
        # before opening GTK can still leave a native panic at shutdown.
        default_import = builtins.__import__

        def no_tk(name, *args, **kwargs):
            if name.split(".")[0] in {"pengpt_dialog", "tkinter", "_tkinter"}:
                raise AssertionError(f"macOS attempted to load {name}")
            return default_import(name, *args, **kwargs)

        with ExitStack() as mac:
            mac.enter_context(patch.object(extension_main, "sys", SimpleNamespace(platform="darwin")))
            mac.enter_context(patch.object(builtins, "__import__", no_tk))
            with patch.object(GtkPreview, "build_dialog", build):
                result = launch()
                assert selected and result == selected[0]
            with patch.object(Gtk.Dialog, "run", return_value=Gtk.ResponseType.CANCEL):
                assert launch() is None
            with patch.object(Gtk, "init_check", return_value=(False, [])):
                try:
                    launch()
                except ConversionError as error:
                    assert "inkscape-controls.txt" in str(error)
                else:
                    raise AssertionError("macOS needs recovery instructions without GTK")
        print("Mac dispatch passed Apply, reopen, Cancel and no-display recovery without importing Tk.")
        if sys.platform == "darwin":
            return

        # Other platforms must retain the automatic fallback when Tk is absent.
        with patch.dict(sys.modules, {"tkinter": None}), patch.object(GtkPreview, "build_dialog", build):
            result = launch()
            assert len(selected) == 2 and result is selected[1]
            # The persistent cache encodes fresh (text, path) tuples as lists.
            assert json.dumps(selected[0]) == json.dumps(selected[1])
        print("GTK fallback passed presets, cache, custom debounce, Cairo drawing, saved hand and Apply.")

    import pengpt_dialog as tk_ui
    with patch.object(GtkPreview, "run", side_effect=AssertionError("opened two dialogs")):
        with patch.object(tk_ui.PreviewDialog, "run", return_value=None):
            assert launch() is None
        with patch.object(tk_ui.PreviewDialog, "run", side_effect=OSError("render failed")):
            try:
                launch()
            except OSError as error:
                assert str(error) == "render failed"
            else:
                raise AssertionError("A rendering error was swallowed")
    with ExitStack() as stack:
        stack.enter_context(patch.object(tk_ui.tk, "Tk", side_effect=tk_ui.tk.TclError("missing init.tcl")))
        stack.enter_context(patch.object(Gtk.Dialog, "run", return_value=Gtk.ResponseType.CANCEL))
        assert launch() is None
        stack.enter_context(patch.object(Gtk, "init_check", return_value=(False, [])))
        try:
            launch()
        except ConversionError as error:
            assert "inkscape-controls.txt" in str(error)
        else:
            raise AssertionError("Expected instructions with no display")
    print("Broken Tk, unavailable display, cancellation and render errors passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path, default=PROJECT / "extension/pengpt_handwriting")
    main(parser.parse_args().extension.resolve())
