"""Show PenGPT previews in a single responsive window until Apply."""

from collections import OrderedDict
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
import tkinter as tk
from tkinter import font, ttk
import webbrowser

from pengpt_preload import preload_other_styles
from pengpt_presets import PRESETS
from pengpt_preview import PreviewCache, paths_key


DEMO_URL = "https://greydanus.github.io/pengpt/"
HOVER_ZOOM = 2.4
CUSTOM_DEBOUNCE_MS = 180
PREVIEW_READY = "Preview ready · Hover over the handwriting to zoom"


@dataclass
class Preview:
    rendered: list
    traces: list
    bounds: tuple


def placement_transforms(sources):
    from inkex import Transform

    transforms = []
    for source in sources.values():
        transform = Transform()
        for node in (*reversed(list(source.iterancestors())), source):
            if node.get("transform"):
                transform @= Transform(node.get("transform"))
        transforms.append(transform.matrix)
    return transforms


def make_preview(rendered, transforms):
    traces = []
    left = top = float("inf")
    right = bottom = float("-inf")
    for words, ((a, c, e), (b, d, f)) in zip(rendered, transforms):
        for _, path in words:
            # The converter emits open subpaths made from absolute coordinate pairs.
            for part in path.split("M")[1:]:
                trace = []
                for pair in part.split():
                    x, y = map(float, pair.split(","))
                    px, py = a * x + c * y + e, b * x + d * y + f
                    trace.append((px, py))
                    left, right = min(left, px), max(right, px)
                    top, bottom = min(top, py), max(bottom, py)
                if trace:
                    traces.append(trace)
    return Preview(rendered, traces, (left, top, right, bottom) if traces else (0, 0, 0, 0))


class PreviewDialog:
    def __init__(self, renderer, sources):
        self.renderer = renderer
        self.sources = sources
        self.layout_id = renderer.layout_id
        self.checkpoint = renderer.checkpoint
        self.cache = PreviewCache()
        self.previews = OrderedDict()
        self.transforms = None
        self.current = None
        self.visible = None
        self.writer_ids = None
        self.custom_timer = None
        self.ink_bounds = None
        self.zoom_anchor = None
        self.result = None
        self.job = None
        self.cancel_job = None
        self.job_request = None
        self.finished = SimpleQueue()

    def run(self):
        try:
            self.build_dialog()
            self.root.after_idle(self.choose_preset)
            self.root.mainloop()
            return self.result
        except tk.TclError as error:
            raise OSError(f"Could not open the handwriting preview window. {error}") from error
        finally:
            if self.job is not None:
                self.cancel_job.set()
                self.job.join(timeout=0.25)
            self.cache.close()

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
        self.hand = ttk.Combobox(
            controls, values=tuple(preset.name for preset in PRESETS.values()) + ("Custom Hand ID",),
            state="readonly", width=20,
        )
        self.hand.current(0)
        self.hand.pack(side=tk.LEFT)
        self.hand.bind("<<ComboboxSelected>>", self.choose_preset)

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
        self.apply.pack(side=tk.RIGHT)
        ttk.Button(footer, text="Cancel", command=root.destroy).pack(side=tk.RIGHT, padx=(0, 8))

        root.update_idletasks()
        x = max((root.winfo_screenwidth() - root.winfo_reqwidth()) // 2, 0)
        y = max((root.winfo_screenheight() - root.winfo_reqheight()) // 2, 0)
        root.geometry(f"+{x}+{y}")
        root.lift()
        self.hand.focus_set()

    def draw(self, _event=None):
        self.canvas.delete("ink")
        self.canvas.configure(cursor="")
        self.ink_bounds = self.zoom_anchor = None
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

    def cancel_custom_timer(self):
        if self.custom_timer is not None:
            self.root.after_cancel(self.custom_timer)
            self.custom_timer = None

    def schedule_custom(self, *_):
        if self.hand.current() != len(PRESETS):
            return
        self.cancel_custom_timer()
        self.current = None
        try:
            variation, seed = float(self.variation.get()), int(self.seed.get())
            if not (0 <= variation <= 1 and 0 <= seed <= 2147483647):
                raise ValueError
        except ValueError:
            self.update_view(None, "Use variation 0–1 and a seed from 0 to 2147483647.", keep_visible=True)
            return
        writer = self.writer.get().strip()
        if writer and writer not in self.writer_ids:
            self.update_view(None, "Choose a matching hand from the ID list.", keep_visible=True)
            return
        recipe = (writer, variation, seed)
        self.current = ("custom", recipe, "custom hand")
        preview = self.cached_preview(recipe)
        if preview is not None:
            self.update_view(preview, PREVIEW_READY)
            return
        self.update_view(None, "Updating custom hand…", keep_visible=True)
        self.custom_timer = self.root.after(CUSTOM_DEBOUNCE_MS, self.run_custom_preview)

    def run_custom_preview(self):
        self.custom_timer = None
        self.show_current()

    def choose_swatch(self, event):
        column = event.x * len(PRESETS) // self.swatches.width()
        if 0 <= column < len(PRESETS):
            self.hand.current(column)
            self.choose_preset()

    def choose_preset(self, _event=None):
        self.cancel_custom_timer()
        index = self.hand.current()
        if index == len(PRESETS):
            if self.writer_ids is None:
                catalog = Path(__file__).with_name("hand-ids.txt")
                self.writer_ids = catalog.read_text(encoding="utf-8").splitlines()
            self.custom.grid()
            self.schedule_custom()
            return
        self.custom.grid_remove()
        name = tuple(PRESETS)[index]
        preset = PRESETS[name]
        self.choose(name, preset[1:], preset.name)

    def choose(self, name, recipe, label):
        self.current = (name, recipe, label)
        self.show_current()

    def remember(self, recipe, rendered):
        if self.transforms is None:
            self.transforms = placement_transforms(self.sources)
        preview = make_preview(rendered, self.transforms)
        self.previews[recipe] = preview
        self.previews.move_to_end(recipe)
        if len(self.previews) > 12:
            self.previews.popitem(last=False)
        return preview

    def update_view(self, preview, message, busy=False, keep_visible=False):
        if preview is not None or not keep_visible:
            self.visible = preview
            self.draw()
        self.apply.configure(state="normal" if preview is not None else "disabled")
        self.status.set(message)
        if busy:
            self.progress.pack(side=tk.LEFT, padx=(9, 0))
            self.progress.start()
        else:
            self.progress.stop()
            self.progress.pack_forget()

    def cached_preview(self, recipe):
        preview = self.previews.get(recipe)
        if preview is not None:
            self.previews.move_to_end(recipe)
        elif self.layout_id is not None:
            cached = self.cache.get(paths_key(self.layout_id, recipe, self.checkpoint))
            if cached is not None:
                preview = self.remember(recipe, cached)
        return preview

    def show_current(self):
        if self.current is None or self.custom_timer is not None:
            return
        name, recipe, label = self.current
        if self.job is not None and self.job_request != self.current:
            self.cancel_job.set()
        preview = self.cached_preview(recipe)
        if preview is not None:
            self.update_view(preview, PREVIEW_READY)
            preload_other_styles(self.cache, self.layout_id, name, self.checkpoint)
            return
        self.update_view(None, f"Rendering {label}…", busy=True, keep_visible=True)
        if self.job is None:
            self.start_worker(self.current)

    def start_worker(self, request):
        self.cancel_job = Event()
        self.job_request = request
        self.job = Thread(target=self.render_preview, args=(request, self.cancel_job), daemon=True)
        self.job.start()
        self.root.after(20, self.poll_worker)

    def render_preview(self, request, cancelled):
        name, recipe, _ = request

        def check_cancelled():
            if cancelled.is_set():
                raise CancelledError()

        try:
            rendered = self.renderer.render(recipe, preload=name, check_cancelled=check_cancelled)
        except CancelledError:
            self.finished.put((request, None, None))
        except Exception as error:
            self.finished.put((request, None, str(error) or "PenGPT could not generate this preview."))
        else:
            self.finished.put((request, rendered, None))

    def poll_worker(self):
        try:
            request, rendered, error = self.finished.get_nowait()
        except Empty:
            if (self.current is not None and self.custom_timer is None
                    and self.apply.instate(("disabled",))):
                preview = self.cached_preview(self.current[1])
                if preview is not None:
                    self.update_view(preview, PREVIEW_READY)
            self.root.after(20, self.poll_worker)
            return
        self.job = None
        if rendered is not None:
            self.remember(request[1], rendered)
        elif error is not None:
            if (self.current == request and self.custom_timer is None
                    and self.apply.instate(("disabled",))):
                self.update_view(None, error, keep_visible=True)
                return
        self.show_current()
