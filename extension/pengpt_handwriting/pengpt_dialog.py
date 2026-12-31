"""Use Tk when Inkscape's Python includes a working Tcl/Tk installation."""

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, font, messagebox, ttk
import webbrowser

from pengpt_controller import (DEMO_URL, HOVER_ZOOM, PHOTO_HINT, PHOTO_INDEX, SAVED_HINT,
                               DialogUnavailable, PreviewController)
from pengpt_photo import save_hand
from pengpt_presets import PRESETS


HAND_FILES = [("PenGPT hand", "*.npy")]


class PreviewDialog(PreviewController):
    def run(self):
        try:
            try:
                self.build_dialog()
            except (tk.TclError, OSError, ImportError, RuntimeError) as error:
                if hasattr(self, "root"):
                    try:
                        self.root.destroy()
                    except tk.TclError:
                        pass
                raise DialogUnavailable(str(error)) from error
            self.root.after_idle(self.start_preview)
            self.root.mainloop()
            return self.result
        except tk.TclError as error:
            raise OSError(f"Could not display the preview. {error}") from error
        finally:
            self.close()

    def build_dialog(self):
        root = self.root = tk.Tk()
        root.title("Convert to Handwriting")
        root.minsize(726, 428)
        root.protocol("WM_DELETE_WINDOW", root.destroy)
        root.bind("<Escape>", lambda _event: root.destroy())
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        body = ttk.Frame(root, padding=14)
        body.grid(sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.rowconfigure(3, weight=1)

        self.swatches = tk.PhotoImage(file=str(Path(__file__).with_name("style-samples.png")))
        samples = ttk.Label(body, image=self.swatches, cursor="hand2")
        samples.grid(row=0, column=0, pady=(0, 8))
        samples.bind("<Button-1>", self.choose_swatch)
        controls = ttk.Frame(body)
        controls.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(controls, text="Handwriting style").pack(side=tk.LEFT, padx=(0, 8))
        self.hand = ttk.Combobox(controls, values=self.hand_names, state="readonly", width=20)
        self.hand.current(0)
        self.hand.pack(side=tk.LEFT)
        self.hand.bind("<<ComboboxSelected>>", self.choose_preset)
        if self.image_only:
            samples.grid_remove()
            for widget in controls.winfo_children():
                widget.pack_forget()
        if self.has_photos:
            self.choose_image = ttk.Button(controls, text="Choose image…", command=self.choose_photo)
            self.choose_image.pack(side=tk.LEFT, padx=6)
            if self.image is not None:
                ttk.Button(controls, text="Use selected image", command=self.use_image).pack(side=tk.LEFT)

        self.custom = ttk.Frame(body)
        self.custom.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        self.writer = tk.StringVar()
        self.variation = tk.StringVar(value="0.00")
        self.seed = tk.StringVar(value="0")
        self.writer_entry = ttk.Combobox(self.custom, textvariable=self.writer, width=12, height=16,
                                         postcommand=self.filter_hands)
        variation = ttk.Spinbox(self.custom, textvariable=self.variation, from_=0, to=1,
                                increment=0.05, width=5)
        seed = ttk.Spinbox(self.custom, textvariable=self.seed, from_=0, to=2147483647, width=11)
        for title, control in (("Hand ID", self.writer_entry), ("Variation", variation), ("Seed", seed)):
            ttk.Label(self.custom, text=title).pack(side=tk.LEFT, padx=(0, 5))
            control.pack(side=tk.LEFT, padx=(0, 12))
        self.link_font = font.nametofont("TkDefaultFont").copy()
        self.link_font.configure(underline=True)
        demo_link = ttk.Label(self.custom, text=DEMO_URL, foreground="#0759ae",
                              cursor="hand2", font=self.link_font, takefocus=True)
        demo_link.pack(side=tk.LEFT)
        for event in ("<Button-1>", "<Return>", "<space>"):
            demo_link.bind(event, self.open_demo)
        for variable in (self.writer, self.variation, self.seed):
            variable.trace_add("write", self.schedule_custom)
        self.custom.grid_remove()

        self.photo = ttk.Frame(body)
        self.photo.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        if not self.image_only:
            ttk.Button(self.photo, text="Open .npy…", command=lambda: self.choose_photo(saved=True)).pack(
                side=tk.LEFT, padx=6)
        self.save_button = ttk.Button(self.photo, text="Save hand…", command=self.export_hand, state="disabled")
        if self.has_photos:
            self.save_button.pack(side=tk.LEFT)
        self.photo_name = tk.StringVar()
        ttk.Label(self.photo, textvariable=self.photo_name).pack(side=tk.LEFT, padx=10)
        self.photo.grid_remove()

        self.canvas = tk.Canvas(body, width=690, height=255, background="white",
                                highlightthickness=1, highlightbackground="#d3d8df")
        self.canvas.grid(row=3, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self.draw)
        self.canvas.bind("<Motion>", self.hover_zoom)
        self.canvas.bind("<Leave>", self.reset_zoom)
        footer = ttk.Frame(body)
        footer.grid(row=4, column=0, sticky="ew", pady=(11, 0))
        self.status = tk.StringVar(value="Preparing your selection…")
        ttk.Label(footer, textvariable=self.status, wraplength=455).pack(side=tk.LEFT)
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=58)
        self.apply = ttk.Button(footer, text="Apply", command=self.apply_preview, state="disabled")
        if not self.image_only:
            self.apply.pack(side=tk.RIGHT)
        ttk.Button(footer, text="Close" if self.image_only else "Cancel", command=root.destroy).pack(
            side=tk.RIGHT, padx=(0, 8))

        root.update_idletasks()
        x = max((root.winfo_screenwidth() - root.winfo_reqwidth()) // 2, 0)
        y = max((root.winfo_screenheight() - root.winfo_reqheight()) // 2, 0)
        root.geometry(f"+{x}+{y}")
        root.lift()
        (self.choose_image if self.image_only else self.hand).focus_set()

    def set_style(self, index):
        self.hand.current(index)
        self.choose_preset()

    def draw(self, _event=None):
        self.canvas.delete("ink")
        self.canvas.delete("hint")
        self.canvas.configure(cursor="")
        self.ink_bounds = self.zoom_anchor = None
        if self.hand.current() == PHOTO_INDEX and self.visible is None and self.current is None:
            x, y = self.canvas.winfo_width() / 2, self.canvas.winfo_height() / 2
            title = "Match handwriting from a photo" if self.has_photos else "Use a saved hand"
            hint = (PHOTO_HINT + "\nYour photo stays on this computer. Difficult samples can take longer."
                    "\nClick Apply when the preview is ready. Saving is optional." if self.has_photos else
                    SAVED_HINT)
            self.canvas.create_text(x, y - 32, text=title, font="TkHeadingFont",
                                    fill="#1e2835", tags="hint")
            self.canvas.create_text(x, y + 10, text=hint,
                                    justify=tk.CENTER, width=590, fill="#465365", tags="hint")
            return
        if self.visible is None or not self.visible.traces:
            return
        left, top, right, bottom = self.visible.bounds
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        w, h = right - left, bottom - top
        scale = min(max(width - 44, 1) / max(w, 1), max(height - 44, 1) / max(h, 1))
        pad_x, pad_y = (width - w * scale) / 2, (height - h * scale) / 2
        for trace in self.visible.traces:
            coords = [(pad_x + (x - left) * scale, pad_y + (y - top) * scale) for x, y in trace]
            self.canvas.create_line(coords, fill="black", width=1, capstyle=tk.ROUND,
                                    joinstyle=tk.ROUND, tags="ink")
        self.ink_bounds = self.canvas.bbox("ink")

    def hover_zoom(self, event):
        if self.ink_bounds is None:
            return
        left, top, right, bottom = self.ink_bounds
        if not (left <= event.x <= right and top <= event.y <= bottom):
            self.reset_zoom()
            return
        if self.zoom_anchor is None:
            self.canvas.scale("ink", event.x, event.y, HOVER_ZOOM, HOVER_ZOOM)
            self.canvas.configure(cursor="crosshair")
        else:
            x, y = self.zoom_anchor
            self.canvas.move("ink", (1 - HOVER_ZOOM) * (event.x - x),
                             (1 - HOVER_ZOOM) * (event.y - y))
        self.zoom_anchor = event.x, event.y

    def reset_zoom(self, _event=None):
        if self.zoom_anchor is not None:
            x, y = self.zoom_anchor
            self.canvas.scale("ink", x, y, 1 / HOVER_ZOOM, 1 / HOVER_ZOOM)
            self.canvas.configure(cursor="")
            self.zoom_anchor = None

    def apply_preview(self):
        if self.visible is not None and self.apply.instate(("!disabled",)):
            self.result = self.visible.rendered
            self.root.destroy()

    def open_demo(self, _event=None):
        try:
            opened = webbrowser.open_new_tab(DEMO_URL)
        except OSError:
            opened = False
        if not opened:
            self.status.set(f"Open this address in your browser: {DEMO_URL}")

    def filter_hands(self):
        query = self.writer.get().strip().lower()
        hands = self.writer_ids
        if query and query not in hands:
            hands = [id_ for id_ in hands if query in id_.lower()]
        self.writer_entry.configure(values=hands)

    def schedule(self, milliseconds, callback, *args):
        return self.root.after(milliseconds, callback, *args)

    def unschedule(self, timer):
        self.root.after_cancel(timer)

    def schedule_custom(self, *_):
        if self.hand.current() == len(PRESETS):
            self.request_custom(self.writer.get(), self.variation.get(), self.seed.get())

    def choose_swatch(self, event):
        column = event.x * len(PRESETS) // self.swatches.width()
        if 0 <= column < len(PRESETS):
            self.hand.current(column)
            self.choose_preset()

    def choose_preset(self, _event=None):
        index = self.hand.current()
        for panel, active in ((self.custom, len(PRESETS)), (self.photo, PHOTO_INDEX)):
            if index == active:
                panel.grid()
            else:
                panel.grid_remove()
        self.select(index)

    def allow_save(self, enabled):
        self.save_button.configure(state="normal" if enabled else "disabled")

    def set_filename(self, value):
        self.photo_name.set(value)

    def set_status(self, value):
        self.status.set(value)

    def choose_photo(self, saved=False):
        filename = filedialog.askopenfilename(
            parent=self.root, title="Open a saved hand" if saved else "Choose a handwriting photo",
            filetypes=HAND_FILES if saved else [("Handwriting photos", "*.jpg *.jpeg *.png *.webp *.tif *.tiff *.bmp")],
        )
        if filename:
            self.set_style(PHOTO_INDEX)
            self.open_reference(filename, saved)

    def export_hand(self):
        if self.photo_recipe is None:
            return
        filename = filedialog.asksaveasfilename(
            parent=self.root, title="Save hand", defaultextension=".npy",
            initialfile="My hand.npy", filetypes=HAND_FILES,
        )
        if filename:
            try:
                save_hand(filename, self.photo_recipe)
            except OSError as error:
                messagebox.showerror("Couldn’t save hand", str(error), parent=self.root)
            else:
                self.status.set("Hand saved. Use Open .npy to reuse it with any text.")

    def show_status(self, message, busy):
        self.apply.configure(state="normal" if self.ready else "disabled")
        self.status.set(message)
        if busy:
            self.progress.pack(side=tk.LEFT, padx=(9, 0))
            self.progress.start()
        else:
            self.progress.stop()
            self.progress.pack_forget()
