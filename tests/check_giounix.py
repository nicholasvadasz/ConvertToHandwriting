"""Reproduce the macOS GioUnix import failure using Inkscape's actual PyGObject loader.

Run with the Inkscape 1.4.4 Windows Python distribution. The test supplies a
minimal macOS GioUnix namespace and older GLib version in a fresh process.
"""

import argparse
from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from unittest.mock import patch


def run_case(folder, baseline):
    import gi
    from gi import importer, module
    from gi.repository import GLib

    sys.path.insert(0, str(folder))
    assert "gi.repository.Gio" not in sys.modules
    override = "gi.overrides.GioUnix"
    raw = ModuleType("gi.repository.GioUnix")
    raw._namespace = "GioUnix"
    raw._version = "2.0"
    raw.test_marker = 42
    original = module.get_introspection_module
    repository = importer.repository

    def get_module(name):
        return raw if name == "GioUnix" else original(name)

    class WithGioUnix:
        def __getattr__(self, name):
            return getattr(repository, name)

        def is_registered(self, name, *args):
            return name == "GioUnix" or repository.is_registered(name, *args)

        def get_immediate_dependencies(self, name):
            if name == "GioUnix":
                return ["Gio-2.0"]
            return repository.get_immediate_dependencies(name)

    with ExitStack() as stack:
        stack.enter_context(patch.object(GLib, "MINOR_VERSION", 84))
        stack.enter_context(patch.object(importer, "repository", WithGioUnix()))
        stack.enter_context(patch.object(module, "get_introspection_module", get_module))
        stack.enter_context(patch.object(importer, "get_introspection_module", get_module))
        stack.enter_context(patch.object(sys, "platform", "darwin"))
        if baseline:
            gi.require_version("Gtk", "3.0")
            try:
                from gi.repository import Gtk
            except AttributeError as exc:
                assert "DesktopAppInfo" in str(exc), exc
                print("Reproduced unguarded GTK failure:", exc)
                return
            raise AssertionError("Fixture did not exercise the broken PyGObject override")
        from pengpt_gtk import GtkPreview, Gtk
        from gi.repository import GioUnix, Gio
        assert GioUnix.test_marker == 42
        assert override not in sys.modules
        assert Gio.File.new_for_path(str(folder)).get_path()
        assert Gtk.init_check(None)[0]
        from types import SimpleNamespace
        dialog = GtkPreview(SimpleNamespace(layout_id=None, checkpoint=None), {})
        try:
            dialog.build_dialog()
            assert len(dialog.hand.get_model()) == 6
        finally:
            dialog.window.destroy()
            dialog.close()
        print("Guarded import and real GTK dialog passed with the same missing symbol.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path,
                        default=Path(__file__).resolve().parents[1] / "extension/pengpt_handwriting")
    parser.add_argument("--case", choices=["baseline", "guarded"])
    args = parser.parse_args()
    if args.case:
        run_case(args.extension.resolve(), args.case == "baseline")
    else:
        for case in ("baseline", "guarded"):
            subprocess.run([sys.executable, "-B", __file__, "--extension", str(args.extension),
                            "--case", case], check=True)
