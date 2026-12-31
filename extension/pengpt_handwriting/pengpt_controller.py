"""Shared handwriting preview state. UI callbacks run on the dialog's main thread."""

from collections import OrderedDict
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread

from pengpt_preload import preload_other_styles
from pengpt_photo import CanvasImage, PhotoSession, load_reference, photos_available
from pengpt_presets import PRESETS
from pengpt_preview import PreviewCache, paths_key


DEMO_URL = "https://greydanus.github.io/pengpt/"
HOVER_ZOOM = 2.4
CUSTOM_DEBOUNCE_MS = 180
PREVIEW_READY = "Preview ready · Hover over the handwriting to zoom"
PHOTO_INDEX = len(PRESETS) + 1
PHOTO_HINT = "Use a straight-on photo of a few lines of dark handwriting on plain paper."
SAVED_HINT = ("Open a .npy file to reuse a handwriting style.\n"
              "To create one, choose an image in the photo-enabled extension.\n\n"
              "Looking for a built-in hand? Click a sample above or choose Custom Hand ID.")


class DialogUnavailable(Exception):
    """The window could not be created. A different toolkit can be tried safely."""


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


class PreviewController:
    def __init__(self, renderer, sources, image=None, image_only=False):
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
        self.ready = False
        self.result = None
        self.job = None
        self.cancel_job = None
        self.job_request = None
        self.finished = SimpleQueue()
        self.photo_recipe = None
        self.photo_job = None
        self.photo_cancel = None
        self.photo_updates = SimpleQueue()
        self.photo_session = PhotoSession()
        self.has_photos = photos_available()
        self.image = image
        self.image_only = image_only

    def start_preview(self):
        if self.image is not None and self.has_photos:
            self.use_image()
        else:
            self.set_style(0)

    def use_image(self):
        self.set_style(PHOTO_INDEX)
        self.open_reference(self.image, False)

    def close(self):
        self.cancel_photo()
        self.photo_session.close()
        if self.photo_job is not None:
            self.photo_job.join(timeout=1)
        if self.job is not None:
            self.cancel_job.set()
            self.job.join(timeout=0.25)
        self.cache.close()

    @property
    def hand_names(self):
        return tuple(p.name for p in PRESETS.values()) + (
            "Custom Hand ID", "From image" if self.has_photos else "Saved hand (.npy)")

    def cancel_custom_timer(self):
        if self.custom_timer is not None:
            self.unschedule(self.custom_timer)
            self.custom_timer = None

    def request_custom(self, writer, variation, seed):
        self.cancel_custom_timer()
        self.current = None
        try:
            variation, seed = float(variation), int(seed)
            if not (0 <= variation <= 1 and 0 <= seed <= 2147483647):
                raise ValueError
        except ValueError:
            self.update_view(None, "Use variation 0–1 and a seed from 0 to 2147483647.", keep_visible=True)
            return
        writer = writer.strip()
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
        self.custom_timer = self.schedule(CUSTOM_DEBOUNCE_MS, self.run_custom_preview)

    def run_custom_preview(self):
        self.custom_timer = None
        self.show_current()

    def select(self, index):
        self.cancel_custom_timer()
        if index == PHOTO_INDEX:
            if self.has_photos:
                self.photo_session.preload()
            if self.photo_recipe is not None:
                self.choose("photo", self.photo_recipe, "your hand")
            elif self.photo_cancel is None:
                self.prepare_photo("Choose a handwriting image to preview its style on your text."
                                   if self.has_photos else "Open a PenGPT .npy file to preview it on your text.")
            return
        self.cancel_photo()
        if index == len(PRESETS):
            if self.writer_ids is None:
                catalog = Path(__file__).with_name("hand-ids.txt")
                self.writer_ids = catalog.read_text(encoding="utf-8").splitlines()
            self.schedule_custom()
            return
        name = tuple(PRESETS)[index]
        preset = PRESETS[name]
        self.choose(name, preset[1:], preset.name)

    def prepare_photo(self, message, busy=False):
        if self.job is not None:
            self.cancel_job.set()
        self.current = None
        self.photo_recipe = None
        self.allow_save(False)
        self.set_filename("")
        self.update_view(None, message, busy=busy)

    def cancel_photo(self):
        if self.photo_cancel is not None:
            self.photo_cancel.set()
            self.photo_cancel = None

    def open_reference(self, filename, saved):
        if not filename:
            return
        self.cancel_photo()
        if saved and Path(filename).suffix.lower() != ".npy":
            self.prepare_photo("Choose a PenGPT .npy file. Use Choose image in the photo-enabled extension for pictures.")
            return
        self.prepare_photo("Opening hand…" if saved else "Opening photo…", busy=True)
        name = filename.name if isinstance(filename, CanvasImage) else Path(filename).name
        self.set_filename(name if len(name) <= 36 else name[:16] + "…" + name[-16:])
        token = self.photo_cancel = Event()
        self.photo_job = Thread(target=self.fit_photo, args=(filename, token), daemon=True)
        self.photo_job.start()
        self.schedule(50, self.poll_photo, token)

    def fit_photo(self, filename, token):
        def report(message):
            self.photo_updates.put((token, "progress", message))

        try:
            recipe = load_reference(filename, token, report, self.photo_session)
        except CancelledError:
            return
        except Exception as error:
            self.photo_updates.put((token, "error", str(error) or "Couldn’t open this hand."))
        else:
            self.photo_updates.put((token, "ready", recipe))

    def poll_photo(self, token):
        if token is not self.photo_cancel:
            return
        while True:
            try:
                source, kind, value = self.photo_updates.get_nowait()
            except Empty:
                self.schedule(50, self.poll_photo, token)
                return
            if source is not token:
                continue
            if kind == "progress":
                self.set_status(value)
                continue
            self.photo_cancel = None
            self.photo_job = None
            if kind == "error":
                self.update_view(None, value)
            else:
                self.photo_recipe = value
                self.allow_save(True)
                self.choose("photo", value, "your hand")
            return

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
        self.ready = preview is not None
        if self.ready and self.image_only:
            message = "Sample preview. Save this hand to reuse it, or select your image and text together."
        elif self.ready and self.current and self.current[0] == "photo":
            message = "Click Apply to write your text in this hand. Saving a hand is optional."
        self.show_status(message, busy)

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
        self.schedule(20, self.poll_worker)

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
                    and not self.ready):
                preview = self.cached_preview(self.current[1])
                if preview is not None:
                    self.update_view(preview, PREVIEW_READY)
            self.schedule(20, self.poll_worker)
            return
        self.job = None
        if rendered is not None:
            # A poll can find the worker's SQLite result just before the thread
            # queues its completion. Keep the preview already displayed in that case.
            if request[1] not in self.previews:
                self.remember(request[1], rendered)
        elif error is not None:
            if (self.current == request and self.custom_timer is None
                    and not self.ready):
                self.update_view(None, error, keep_visible=True)
                return
        self.show_current()
