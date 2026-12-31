"""Exercise both UI paths. Map real GTK windows only on isolated CI displays."""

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
    os.environ["GSETTINGS_BACKEND"] = "memory"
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

    from pengpt_gtk import GtkPreview, Gtk, Gio, GLib

    def spin_until(condition, description):
        deadline = time.monotonic() + 60
        context = GLib.MainContext.default()
        while not condition():
            if time.monotonic() >= deadline:
                raise AssertionError(description())
            if not context.iteration(False):
                time.sleep(0.01)

    def wait_for(dialog):
        spin_until(lambda: dialog.ready and not (dialog.job or dialog.custom_timer or dialog.photo_cancel),
                   dialog.status.get_text)
        assert dialog.apply.get_sensitive() and dialog.visible.traces
        return dialog.visible

    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        os.environ["INKSCAPE_PROFILE_DIR"] = folder
        model = open_model()
        saved = tmp / "A hand é.npy"
        save_hand(saved, (model.w["writer_emb.weight"][model.writers.index("slc6v")], 0.0, 0))
        assert read_hand(saved) == read_hand(PROJECT / "docs/Dense-Print.npy")
        original = GtkPreview.build_dialog
        selected = []
        mapped = os.getenv("PENGPT_TEST_GUI") == "1"

        def check_picker(dialog):
            # Tests must enter through the actual button and response signal.
            # Calling open_reference directly misses hangs in the native panel.
            with patch.object(Gio.SettingsSchemaSource, "get_default", return_value=None):
                dialog.open_button.clicked()
                assert dialog.chooser is None and "unavailable" in dialog.status.get_text()
            dialog.open_button.clicked()
            picker = dialog.chooser
            assert isinstance(picker, Gtk.FileChooserDialog)
            assert picker.get_transient_for() is dialog.window
            dialog.open_button.clicked()
            assert dialog.chooser is picker
            tick = []
            dialog.schedule(10, tick.append, True)
            spin_until(lambda: tick, lambda: "GLib stopped dispatching while choosing a file")
            picker.response(Gtk.ResponseType.CANCEL)
            assert dialog.chooser is None and not dialog.ready
            dialog.open_button.clicked()
            dialog.chooser.response(Gtk.ResponseType.DELETE_EVENT)
            assert dialog.chooser is None and not dialog.ready

            dialog.path_entry.set_text(str(tmp / "photo.png"))
            dialog.path_entry.emit("activate")
            assert ".npy" in dialog.status.get_text() and not dialog.ready
            broken = tmp / "invalid.npy"
            broken.write_bytes(b"not a numpy array")
            for bad in (broken, tmp / "missing.npy"):
                dialog.path_entry.set_text(str(bad))
                dialog.path_entry.emit("activate")
                spin_until(lambda: not dialog.photo_cancel, dialog.status.get_text)
                assert not dialog.ready
                assert dialog.instructions.get_visible() == (not dialog.has_photos)
                assert dialog.status.get_text() and not dialog.apply.get_sensitive()
            dialog.open_button.clicked()
            picker = dialog.chooser
            if mapped:
                assert picker.get_mapped()
                assert picker.set_filename(str(saved))
                spin_until(lambda: picker.get_filename() == str(saved), lambda: "File not selected")
                picker.response(Gtk.ResponseType.ACCEPT)
                spin_until(lambda: not dialog.chooser, lambda: "File dialog did not close")
            else:
                # An unmapped GtkFileChooser doesn't populate its file list.
                with patch.object(picker, "get_filename", return_value=str(saved)):
                    dialog.file_response(picker, Gtk.ResponseType.ACCEPT, True, False)
            current = wait_for(dialog)
            assert not dialog.instructions.get_visible()
            dialog.open_button.clicked()
            dialog.chooser.response(Gtk.ResponseType.CANCEL)
            assert dialog.ready and dialog.visible is current and dialog.apply.get_sensitive()
            dialog.open_button.clicked()
            dialog.hand.set_active(0)
            assert dialog.chooser is None
            dialog.hand.set_active(PHOTO_INDEX)
            assert wait_for(dialog) is current
            dialog.save_button.clicked()
            assert dialog.chooser.get_action() == Gtk.FileChooserAction.SAVE
            assert dialog.chooser.get_do_overwrite_confirmation()
            dialog.chooser.response(Gtk.ResponseType.CANCEL)
            assert dialog.ready and dialog.visible is current
            dialog.save_button.clicked()
            exported = tmp / "Another hand.npy"
            if mapped:
                picker = dialog.chooser
                picker.set_current_folder(str(tmp))
                picker.set_current_name(exported.name)
                spin_until(lambda: picker.get_filename() == str(exported), lambda: "Missing save location")
                picker.response(Gtk.ResponseType.ACCEPT)
                spin_until(lambda: not dialog.chooser, lambda: "Save dialog did not close")
            else:
                with patch.object(dialog.chooser, "get_filename", return_value=str(exported)):
                    dialog.file_response(dialog.chooser, Gtk.ResponseType.ACCEPT, True, True)
            assert read_hand(exported) == read_hand(saved)
            exported.unlink()
            dialog.choose_file(False)
            assert dialog.chooser.get_action() == Gtk.FileChooserAction.OPEN
            dialog.chooser.response(Gtk.ResponseType.CANCEL)
            assert dialog.ready and dialog.visible is current
            dialog.open_reference(str(broken), True)
            spin_until(lambda: not dialog.photo_cancel, dialog.status.get_text)
            dialog.path_entry.set_text(str(saved))
            dialog.path_entry.emit("activate")
            assert wait_for(dialog) is current
            print("File selection passed cancel, close, retry, invalid file, paste and cached reopen.")

        def build(dialog):
            original(dialog)
            def interact():
                if mapped:
                    dialog.window.show()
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
                assert dialog.instructions.get_visible() == (not dialog.has_photos)
                if dialog.has_photos:
                    assert dialog.choose_image.get_visible() and dialog.open_button.get_visible()
                with ExitStack() as guard:
                    if not mapped:
                        guard.enter_context(patch.object(Gtk.FileChooserDialog, "show_all"))
                    guard.enter_context(patch.object(Gtk.FileChooserNative, "new", side_effect=AssertionError))
                    guard.enter_context(patch.object(Gtk.FileChooserDialog, "run", side_effect=AssertionError))
                    check_picker(dialog)
                selected.append(wait_for(dialog).rendered)
                assert dialog.photo_recipe == read_hand(saved)
                assert dialog.save_button.get_sensitive()
                return Gtk.ResponseType.APPLY

            dialog.window.run = interact

        def cancel_during_run(dialog):
            # Include the production modal loop, which is where a nested
            # blocking platform chooser could freeze the Mac preview.
            original(dialog)
            opened.append(dialog)

            def start():
                dialog.hand.set_active(PHOTO_INDEX)
                dialog.open_button.clicked()
                assert dialog.chooser.get_mapped()
                dialog.schedule(100, cancel_and_reopen)

            def cancel_and_reopen():
                dialog.chooser.response(Gtk.ResponseType.CANCEL)
                assert dialog.chooser is None and dialog.window.get_mapped()
                dialog.open_button.clicked()
                assert dialog.chooser.get_mapped()
                dialog.window.response(Gtk.ResponseType.CANCEL)

            dialog.schedule(100, start)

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
            if mapped:
                opened = []
                with patch.object(GtkPreview, "build_dialog", cancel_during_run):
                    assert launch() is None
                assert len(opened) == 1 and opened[0].chooser is None
                print("Live preview loop passed open, cancel, reopen and parent shutdown.")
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
    if os.getenv("PENGPT_TEST_GUI") == "1":
        import faulthandler
        faulthandler.dump_traceback_later(150, exit=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path, default=PROJECT / "extension/pengpt_handwriting")
    main(parser.parse_args().extension.resolve())
