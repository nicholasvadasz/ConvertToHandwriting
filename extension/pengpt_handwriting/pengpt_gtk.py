"""GTK 3 preview for macOS and for other Inkscape installations without working Tk."""

from pathlib import Path
import sys

import gi


def _prepare_macos_gio():
    """Avoid the optional Linux desktop wrapper when macOS lacks its base class."""
    override = "gi.overrides.GioUnix"
    if "gi.repository.Gio" in sys.modules or override in sys.modules:
        return
    from gi.repository import GLib
    if (GLib.MAJOR_VERSION, GLib.MINOR_VERSION) >= (2, 86):
        return
    from gi.module import get_introspection_module
    from gi._gi import RepositoryError
    try:
        raw = get_introspection_module("GioUnix")
    except (ImportError, RepositoryError):
        return  # Gio already handles a completely absent namespace.
    if "DesktopAppInfo" in dir(raw):
        return
    # Some Inkscape 1.4.x app bundles expose GioUnix without DesktopAppInfo.
    # PyGObject's optional wrapper tries to subclass that missing type. Allow
    # its loader to use the raw namespace for this import only, before the
    # preview starts any threads. Never change files in Inkscape.app.
    sys.modules[override] = None
    try:
        from gi.repository import Gio  # noqa: F401
    finally:
        del sys.modules[override]


gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
if sys.platform == "darwin":
    _prepare_macos_gio()
from gi.repository import Gdk, Gio, GLib, Gtk

from pengpt_controller import (DEMO_URL, HOVER_ZOOM, PHOTO_HINT, PHOTO_INDEX, PREVIEW_READY, SAVED_HINT,
                               DialogUnavailable, PreviewController)
from pengpt_photo import save_hand
from pengpt_presets import PRESETS


def button(label, action):
    widget = Gtk.Button.new_with_label(label)
    widget.connect("clicked", lambda _: action())
    return widget


class GtkPreview(PreviewController):
    def run(self):
        self.window = None
        self.chooser = None
        self.timers = set()
        try:
            if not Gtk.init_check(None)[0]:
                raise DialogUnavailable("GTK could not connect to the display.")
            self.build_dialog()
            try:
                self.start_preview()
                if self.window.run() == Gtk.ResponseType.APPLY and self.ready and not self.image_only:
                    return self.visible.rendered
            finally:
                self.window.hide()
        finally:
            self.dismiss_chooser()
            for timer in self.timers:
                GLib.source_remove(timer)
            self.close()
            if self.window is not None:
                self.window.destroy()

    def schedule(self, milliseconds, callback, *args):
        def once():
            self.timers.discard(timer)
            callback(*args)
            return GLib.SOURCE_REMOVE

        timer = GLib.timeout_add(milliseconds, once)
        self.timers.add(timer)
        return timer

    def unschedule(self, timer):
        self.timers.remove(timer)
        GLib.source_remove(timer)

    def build_dialog(self):
        window = self.window = Gtk.Dialog(title="Convert to Handwriting", modal=True)
        window.add_button("_Close" if self.image_only else "_Cancel", Gtk.ResponseType.CANCEL)
        self.apply = window.add_button("_Apply", Gtk.ResponseType.APPLY)
        self.apply.set_sensitive(False)
        if self.image_only:
            self.apply.set_no_show_all(True)
            self.apply.hide()
        else:
            window.set_default_response(Gtk.ResponseType.APPLY)
        body = window.get_content_area()
        body.set_border_width(12)
        body.set_spacing(8)

        def row(*widgets):
            box = Gtk.Box(spacing=8)
            for widget in widgets:
                box.pack_start(widget, False, False, 0)
            body.pack_start(box, False, False, 0)
            return box

        samples = Gtk.EventBox(halign=Gtk.Align.CENTER)
        samples.add(Gtk.Image.new_from_file(str(Path(__file__).with_name("style-samples.png"))))
        samples.connect("button-press-event", self.choose_swatch)
        body.pack_start(samples, False, False, 0)
        self.hand = Gtk.ComboBoxText()
        for label in self.hand_names:
            self.hand.append_text(label)
        choices = [Gtk.Label(label="Handwriting style"), self.hand]
        if self.has_photos:
            self.choose_image = button("Choose image…", lambda: self.choose_file(False))
            choices.append(self.choose_image)
            if self.image is not None:
                choices.append(button("Use selected image", self.use_image))
        controls = row(*choices)

        self.writer = Gtk.ComboBoxText.new_with_entry()
        self.writer.get_child().set_width_chars(10)
        self.writer.get_child().set_placeholder_text("Hand ID")
        self.variation = Gtk.SpinButton.new_with_range(0, 1, 0.05)
        self.variation.set_digits(2)
        self.seed = Gtk.SpinButton.new_with_range(0, 2147483647, 1)
        self.custom = row(self.writer, Gtk.Label(label="Variation"), self.variation,
                          Gtk.Label(label="Seed"), self.seed, Gtk.LinkButton.new(DEMO_URL))
        self.writer.get_child().connect("changed", self.schedule_custom)
        for field in (self.variation, self.seed):
            field.connect("value-changed", self.schedule_custom)

        self.save_button = button("Save hand…", lambda: self.choose_file(True, export=True))
        self.allow_save(False)
        self.filename = Gtk.Label()
        self.open_button = button("Open .npy…", lambda: self.choose_file(True))
        if self.has_photos:
            self.photo = row(self.open_button, self.save_button, self.filename)
        else:
            self.photo = row(self.open_button, self.filename)
        self.instructions = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=14,
                                    halign=Gtk.Align.CENTER, valign=Gtk.Align.CENTER)
        self.instructions.set_size_request(560, 255)
        self.instructions.add(Gtk.Label(label=SAVED_HINT, justify=Gtk.Justification.CENTER))
        self.path_entry = Gtk.Entry()
        self.path_entry.set_placeholder_text("Or paste the .npy file path and press Return")
        self.path_entry.set_activates_default(False)
        self.path_entry.connect("activate", self.load_path)
        self.instructions.add(self.path_entry)
        body.pack_start(self.instructions, True, True, 0)

        # A minimal PyGObject installation can still convert without Pycairo.
        self.canvas = None
        try:
            gi.require_foreign("cairo")
        except (ImportError, ValueError):
            pass
        else:
            self.canvas = Gtk.DrawingArea()
            self.canvas.set_size_request(560, 255)
            self.canvas.add_events(Gdk.EventMask.POINTER_MOTION_MASK | Gdk.EventMask.LEAVE_NOTIFY_MASK)
            self.canvas.connect("draw", self.paint)
            self.canvas.connect("motion-notify-event", self.hover)
            self.canvas.connect("leave-notify-event", self.hover)
            body.pack_start(self.canvas, True, True, 0)
        self.status = Gtk.Label(label="Preparing your selection…", xalign=0)
        self.status.set_max_width_chars(78)
        self.status.set_line_wrap(True)
        self.spinner = Gtk.Spinner()
        row(self.status, self.spinner)
        body.show_all()
        if self.image_only:
            samples.hide()
            self.hand.hide()
            controls.get_children()[0].hide()
            self.open_button.hide()
        self.instructions.hide()
        self.photo.hide()
        self.custom.hide()
        self.hand.connect("changed", self.choose_preset)
        (self.choose_image if self.image_only else self.hand).grab_focus()

    def set_style(self, index):
        self.hand.set_active(index)

    def choose_swatch(self, widget, event):
        if event.button == 1:
            index = int(event.x * len(PRESETS) / widget.get_allocated_width())
            if 0 <= index < len(PRESETS):
                self.hand.set_active(index)

    def choose_preset(self, hand):
        index = hand.get_active()
        if index < 0:
            return
        self.dismiss_chooser()
        self.custom.set_visible(index == len(PRESETS))
        self.photo.set_visible(index == PHOTO_INDEX)
        self.select(index)
        if index == len(PRESETS) and not len(self.writer.get_model()):
            for writer in self.writer_ids:
                self.writer.append_text(writer)

    def schedule_custom(self, *_):
        if self.hand.get_active() == len(PRESETS):
            self.request_custom(self.writer.get_child().get_text(), self.variation.get_value(),
                                self.seed.get_value_as_int())

    def draw(self):
        self.zoom_anchor = self.ink_bounds = None
        if self.canvas:
            self.canvas.queue_draw()

    def hover(self, widget, event):
        anchor = None
        if self.ink_bounds and event.type == Gdk.EventType.MOTION_NOTIFY:
            x, y, w, h = self.ink_bounds
            if x <= event.x <= x + w and y <= event.y <= y + h:
                anchor = (event.x, event.y)
        if anchor != self.zoom_anchor:
            self.zoom_anchor = anchor
            widget.queue_draw()

    def paint(self, widget, ctx):
        ctx.set_source_rgb(1, 1, 1)
        ctx.paint()
        if not self.visible or not self.visible.traces:
            return
        left, top, right, bottom = self.visible.bounds
        width, height = widget.get_allocated_width(), widget.get_allocated_height()
        w, h = right - left, bottom - top
        scale = min(max(width - 44, 1) / max(w, 1), max(height - 44, 1) / max(h, 1))
        x, y = (width - w * scale) / 2, (height - h * scale) / 2
        self.ink_bounds = x, y, w * scale, h * scale
        if self.zoom_anchor:
            ax, ay = self.zoom_anchor
            x, y = ax + (x - ax) * HOVER_ZOOM, ay + (y - ay) * HOVER_ZOOM
            scale *= HOVER_ZOOM
        ctx.set_source_rgb(0, 0, 0)
        ctx.set_line_width(1)
        ctx.set_line_cap(1)
        ctx.set_line_join(1)
        for trace in self.visible.traces:
            ctx.new_sub_path()
            for px, py in trace:
                ctx.line_to(x + (px - left) * scale, y + (py - top) * scale)
        ctx.stroke()

    def set_status(self, value):
        self.status.set_text(value)

    def show_status(self, message, busy):
        empty = (self.hand.get_active() == PHOTO_INDEX and not self.has_photos
                 and self.photo_recipe is None and not busy)
        self.instructions.set_visible(empty)
        if self.canvas:
            self.canvas.set_visible(not empty)
        self.apply.set_sensitive(self.ready)
        self.spinner.set_property("active", busy)
        if message == PREVIEW_READY and not self.canvas:
            message = "Ready to apply. This installation lacks Cairo preview support."
        if self.hand.get_active() == PHOTO_INDEX and not self.filename.get_text() and self.has_photos:
            message += " " + PHOTO_HINT
        self.set_status(message)

    def allow_save(self, enabled):
        self.save_button.set_sensitive(enabled)

    def set_filename(self, value):
        self.filename.set_text(value)

    def load_path(self, entry):
        try:
            path = Path(entry.get_text().strip()).expanduser()
        except (RuntimeError, ValueError):
            path = Path()
        if not path.is_absolute() or path.suffix.lower() != ".npy":
            self.set_status("Paste the full path to a PenGPT .npy file, then press Return.")
            return
        self.open_reference(str(path), True)

    def dismiss_chooser(self):
        chooser, self.chooser = self.chooser, None
        if chooser is not None:
            chooser.destroy()

    def choose_file(self, saved, export=False):
        if self.chooser is not None or (export and self.photo_recipe is None):
            return
        # GTK can terminate the process if its file-chooser schema is absent.
        schemas = Gio.SettingsSchemaSource.get_default()
        if not schemas or not schemas.lookup("org.gtk.Settings.FileChooser", True):
            self.set_status("GTK file browsing is unavailable in this installation.")
            if self.instructions.get_visible():
                self.path_entry.grab_focus()
            return
        title = "Save hand" if export else ("Open a saved hand (.npy)" if saved else "Choose a handwriting image")
        action = Gtk.FileChooserAction.SAVE if export else Gtk.FileChooserAction.OPEN
        # Keep the preview's GLib loop in charge. A synchronous native panel
        # inside Gtk.Dialog.run() can strand the macOS dialog, even on Cancel.
        try:
            chooser = self.chooser = Gtk.FileChooserDialog(
                title=title, transient_for=self.window, action=action, modal=True, destroy_with_parent=True)
            chooser.add_buttons("_Cancel", Gtk.ResponseType.CANCEL,
                                "_Save" if export else "_Open", Gtk.ResponseType.ACCEPT)
            chooser.set_default_response(Gtk.ResponseType.ACCEPT)
            formats = Gtk.FileFilter()
            formats.set_name("PenGPT hand (.npy)" if saved else "Handwriting photos")
            for suffix in (("npy",) if saved else ("jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff")):
                formats.add_pattern("*." + suffix)
                formats.add_pattern("*." + suffix.upper())
            chooser.add_filter(formats)
            if export:
                chooser.set_current_name("My hand.npy")
                chooser.set_do_overwrite_confirmation(True)
            chooser.connect("response", self.file_response, saved, export)
            chooser.show_all()
        except (GLib.Error, OSError, RuntimeError) as error:
            self.dismiss_chooser()
            self.set_status(f"Could not open the file browser. {error}")

    def file_response(self, chooser, response, saved, export):
        if chooser is not self.chooser:
            return
        filename = chooser.get_filename() if response == Gtk.ResponseType.ACCEPT else None
        self.dismiss_chooser()
        if filename:
            if export:
                self.export_hand(filename)
            else:
                self.set_style(PHOTO_INDEX)
                self.open_reference(filename, saved)

    def export_hand(self, filename):
        if self.photo_recipe is None:
            return
        if Path(filename).suffix.lower() != ".npy":
            self.set_status("Use a filename ending in .npy to save this hand.")
            return
        try:
            save_hand(filename, self.photo_recipe)
        except OSError as error:
            self.set_status(str(error))
        else:
            self.set_status("Hand saved. Use Open .npy to reuse it with any text.")
