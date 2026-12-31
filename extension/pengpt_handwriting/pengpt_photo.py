"""Validated PenGPT hand files and cancellable local photo fitting."""

import base64
import binascii
from concurrent.futures import CancelledError
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import platform
from queue import Empty, Queue
import subprocess
import sys
import tempfile
from threading import Event, Lock, Thread

from pengpt_preview import PreviewCache, cache_key
from pengpt_sampling import SamplingError, model_version


HERE = Path(__file__).resolve().parent
STYLE_SIZE = 208  # Dimensions of hand.npz's writer embeddings.
INVALID_STYLE = "Choose a PenGPT hand (.npy) saved by this extension or PenGPT’s hand.py."
MAX_PHOTO_SIZE = 64 * 1024 * 1024


@dataclass(frozen=True)
class CanvasImage:
    """A directly selected raster. Never fetch URLs or follow paths from an SVG."""
    name: str
    href: str

    def fit(self, cancelled, report, session):
        if cancelled.is_set():
            raise CancelledError()
        if self.href[:5].lower() != "data:":
            raise SamplingError("This image is linked. Use Choose image to open its original file, "
                                "or embed it in Inkscape.")
        if len(self.href) > 2 * MAX_PHOTO_SIZE:
            raise SamplingError("Choose a handwriting image under 64 MB.")
        header, _, data = self.href.partition(",")
        formats = {"image/png": "png", "image/jpeg": "jpg", "image/jpg": "jpg",
                   "image/bmp": "bmp", "image/webp": "webp", "image/tiff": "tif"}
        fields = header[5:].lower().split(";")
        suffix = formats.get(fields[0])
        if not suffix or fields[-1] != "base64" or not data:
            raise SamplingError("Embed a PNG, JPEG, WebP, TIFF or BMP handwriting image in Inkscape.")
        try:
            encoded = b"".join(data.encode("ascii").split())
            if len(encoded) > 4 * ((MAX_PHOTO_SIZE + 2) // 3):
                raise SamplingError("Choose a handwriting image under 64 MB.")
            raw = base64.b64decode(encoded, validate=True)
        except (UnicodeError, binascii.Error) as error:
            raise SamplingError("Could not decode the image. Try Choose image instead.") from error
        if not raw or len(raw) > MAX_PHOTO_SIZE:
            raise SamplingError("Choose a readable handwriting image under 64 MB.")
        if cancelled.is_set():
            raise CancelledError()
        # Reuse exactly the same worker and photo content cache as the picker.
        with tempfile.TemporaryDirectory(prefix="pengpt-photo-") as folder:
            path = Path(folder) / ("sample." + suffix)
            path.write_bytes(raw)
            return load_reference(path, cancelled, report, session)


def recipe_from_style(style):
    import numpy as np

    if (style.shape != (STYLE_SIZE + 1,) or style.dtype.kind != "f"
            or not np.isfinite(style).all() or not 0 <= style[-1] <= 1.5
            or not 1e-8 < np.max(np.abs(style[:-1])) < 1e6):
        raise SamplingError(INVALID_STYLE)
    return tuple(map(float, style[:-1].astype(np.float32))), float(style[-1]), 0


def read_hand(path):
    """Read a small, plain float vector. Never deserialize objects or allocate from a file's shape."""
    import numpy as np

    fmt = np.lib.format
    with Path(path).open("rb") as file:
        raw = file.read(8193)
    if len(raw) > 8192:
        raise SamplingError(INVALID_STYLE)
    try:
        stream = io.BytesIO(raw)
        reader = {(1, 0): fmt.read_array_header_1_0, (2, 0): fmt.read_array_header_2_0}[fmt.read_magic(stream)]
        shape, _, dtype = reader(stream)
        if shape != (STYLE_SIZE + 1,) or dtype.kind != "f" or dtype.itemsize not in (4, 8):
            raise SamplingError(INVALID_STYLE)
        return recipe_from_style(np.frombuffer(stream.read(), dtype=dtype))
    except (KeyError, ValueError, EOFError, SyntaxError, TypeError, OverflowError) as error:
        raise SamplingError(INVALID_STYLE) from error


def save_hand(path, recipe):
    import numpy as np

    vector, temperature, _ = recipe
    with Path(path).open("wb") as file:
        np.save(file, np.asarray((*vector, temperature), dtype=np.float64), allow_pickle=False)


def photo_runtime():
    runtime = Path(os.environ.get("PENGPT_PHOTO_RUNTIME") or HERE / "photo-runtime").resolve()
    if os.name == "nt":
        from pengpt_cpu import windows_x64
        if not windows_x64():
            raise SamplingError("The included photo runtime needs native Windows x64. Open a saved hand (.npy).")
        python = runtime / "python/python.exe"
    elif (runtime / "macos-arm64-cp310").is_dir():
        # The Mac package carries its own wheels. Inkscape supplies only the
        # interpreter, in a new process, with no user or system site packages.
        if (sys.platform != "darwin" or platform.machine() != "arm64"
                or sys.version_info[:2] != (3, 10) or int(platform.mac_ver()[0].split(".")[0] or 0) < 14):
            raise SamplingError("The Mac photo build needs macOS 14+ and Apple Silicon Inkscape 1.4.4.")
        python = Path(sys.executable)
        if not (runtime / "macos-arm64-cp310/torch/lib/libtorch_cpu.dylib").is_file():
            raise SamplingError("Reinstall the complete Mac extension to enable photo matching.")
    else:
        python = runtime / "bin/python"
        if (runtime / "verify.py").is_file() and not (runtime / "verified").is_file():
            raise SamplingError("Finish the photo kit setup by running its verification step.")
    weights = runtime / "inksight"
    if (not os.access(python, os.X_OK) or not all(p.is_file() for p in (
            HERE / "pengpt_photo_worker.py", python, weights / "weights.npz", weights / "spm.model"))):
        raise SamplingError("Photo support is unavailable. Open a saved hand (.npy) or install a matching photo runtime.")
    return python, weights


def photos_available():
    try:
        photo_runtime()
        return True
    except (SamplingError, OSError):
        return False


def run_fitter(path, cancelled, report, session=None):
    attempt = session.attempt if session is not None else fit_once
    backend = os.getenv("PENGPT_PHOTO_BACKEND", "auto")
    recipe = attempt(path, cancelled, report, backend)
    if recipe is None and backend != "fp32" and not cancelled.is_set():
        # A fatal native or driver error can bypass the worker's Python exception
        # handler. Retry in a clean process with both accelerators disabled.
        report("Restarting photo recognition in full precision…")
        recipe = attempt(path, cancelled, report, "fp32")
    if cancelled.is_set():
        raise CancelledError()
    if recipe is None:
        raise SamplingError("Photo processing stopped. Try a smaller crop or check your photo runtime.")
    return recipe


def worker_environment(backend):
    env = dict(os.environ, PENGPT_PHOTO_BACKEND=backend)
    # A macOS app bundle or a Linux AppImage can otherwise redirect the
    # worker to Inkscape's own interpreter or incompatible shared libraries.
    for key in ("PYTHONHOME", "PYTHONPATH", "PYTHONEXECUTABLE", "__PYVENV_LAUNCHER__",
                "VIRTUAL_ENV", "DYLD_LIBRARY_PATH", "DYLD_FRAMEWORK_PATH", "LD_LIBRARY_PATH"):
        env.pop(key, None)
    # Apply OpenMP placement only inside the private Windows CPU worker.
    # Preserve explicit affinity preferences and Inkscape's own thread settings.
    if os.name == "nt" and "OMP_PROC_BIND" not in env and "OMP_PLACES" not in env:
        env.setdefault("KMP_AFFINITY", "granularity=fine,scatter,1,0")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    return env


class PhotoSession:
    """One isolated, reusable photo worker per preview dialog."""

    def __init__(self):
        self.process = None
        self.ready = Event()
        self.closed = Event()
        self.lock = Lock()

    def preload(self):
        # Avoid blocking Tk even during the first launch or an antivirus scan.
        def launch():
            with self.lock:
                if not self.closed.is_set() and self.process is None:
                    try:
                        self._start(os.getenv("PENGPT_PHOTO_BACKEND", "auto"))
                    except (OSError, SamplingError):
                        # The smaller package can still open saved .npy hands.
                        # Report missing photo support only on an actual import.
                        pass

        if self.process is None and not self.closed.is_set():
            Thread(target=launch, daemon=True).start()

    def _start(self, backend):
        python, weights = photo_runtime()
        command = [str(python), "-I", "-B"]
        if (weights.parent / "macos-arm64-cp310").is_dir():
            command.append("-S")
        command.extend([str(HERE / "pengpt_photo_worker.py"), str(weights)])
        self.events = Queue()
        self.backend = backend
        self.process = subprocess.Popen(
            command, cwd=HERE, env=worker_environment(backend),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="ascii", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.reader = Thread(target=self._read, args=(self.process.stdout, self.events), daemon=True)
        self.reader.start()

    def _read(self, pipe, events):
        try:
            for line in pipe:
                kind, value = json.loads(line)
                if kind == "ready":
                    self.ready.set()
                else:
                    events.put((kind, value))
        except (OSError, TypeError, ValueError):
            pass
        finally:
            self.ready.clear()
            events.put(("stopped", None))

    def _stop(self):
        child = self.process
        if child is None:
            return
        # Killing a busy worker cancels native inference immediately. The next
        # request gets new pipes, so late results cannot reach another photo.
        if child.poll() is None:
            child.kill()
        child.wait()
        try:
            child.stdin.close()
        except OSError:
            # Closing a pipe can retry a failed flush if the worker crashed.
            pass
        self.reader.join()
        child.stdout.close()
        self.ready.clear()
        self.process = None

    def close(self):
        self.closed.set()
        with self.lock:
            self._stop()

    def attempt(self, path, cancelled, report, backend):
        import numpy as np

        with self.lock:
            if self.closed.is_set() or cancelled.is_set():
                raise CancelledError()
            if self.process is not None and (self.backend != backend or self.process.poll() is not None):
                self._stop()
            if self.process is None:
                self._start(backend)
            if not self.ready.is_set():
                report("Starting local handwriting recognition…")
            try:
                self.process.stdin.write(json.dumps(str(path)) + "\n")
                self.process.stdin.flush()
            except OSError:
                self._stop()
                return None
            while not (cancelled.is_set() or self.closed.is_set()):
                try:
                    kind, value = self.events.get(timeout=0.05)
                except Empty:
                    continue
                if kind == "status":
                    report(value)
                elif kind == "hand":
                    return recipe_from_style(np.asarray(value))
                elif kind == "error":
                    raise SamplingError(value)
                else:
                    self._stop()
                    return None
            self._stop()
            raise CancelledError()


def fit_once(path, cancelled, report, backend):
    """Noninteractive conversions have no dialog to own a warm session."""
    session = PhotoSession()
    try:
        return session.attempt(path, cancelled, report, backend)
    finally:
        session.close()


def load_reference(path, cancelled, report, session=None):
    """Cache the fitted hand by image content, independently of the selected SVG."""
    import numpy as np

    if isinstance(path, CanvasImage):
        return path.fit(cancelled, report, session)
    path = Path(path).resolve()
    if path.suffix.lower() == ".npy":
        return read_hand(path)
    if not path.is_file() or path.stat().st_size > MAX_PHOTO_SIZE:
        raise SamplingError("Choose a handwriting photo under 64 MB.")
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            if cancelled.is_set():
                raise CancelledError()
            digest.update(chunk)
    key = cache_key("photo-v2", digest.digest(), model_version()[:2], os.getenv("PENGPT_PHOTO_BACKEND", "auto"))
    with PreviewCache() as cache:
        saved = cache.get(key)
        if saved is not None:
            try:
                return recipe_from_style(np.asarray(saved))
            except (SamplingError, ValueError, TypeError):
                pass
        recipe = run_fitter(path, cancelled, report, session)
        if cancelled.is_set():
            raise CancelledError()
        vector, temperature, _ = recipe
        cache.put(key, [*vector, temperature])
        return recipe
