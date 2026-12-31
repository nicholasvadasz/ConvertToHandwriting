"""Validated PenGPT hand files and cancellable local photo fitting."""

import base64
import binascii
from concurrent.futures import CancelledError
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import tempfile
from threading import Event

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
        # Reuse exactly the same estimator and photo content cache as the picker.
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


def photos_available():
    return (HERE / "estimator.npz").is_file()


class PhotoSession:
    """Keep the dialog's cancellation contract without a separate photo process."""
    process = None

    def __init__(self):
        self.closed = Event()

    def preload(self):
        # NumPy and the compact weights load on demand.
        pass

    def close(self):
        self.closed.set()


def run_fitter(path, cancelled, report, session=None):
    import numpy as np

    def check():
        if cancelled.is_set() or (session is not None and session.closed.is_set()):
            raise CancelledError()

    check()
    try:
        from pengpt_compact import estimate
        vector = estimate(path, cancelled, report)
    except ImportError as error:
        raise SamplingError("This build needs Pillow and NumPy in Inkscape's Python to read photos.") from error
    except (OSError, ValueError, KeyError) as error:
        raise SamplingError(str(error)) from error
    check()
    return recipe_from_style(np.r_[vector, 0.58])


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
    key = cache_key("compact-a7a6742184a06546", digest.digest(), model_version()[:2])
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
