"""Run InkSight and PenGPT style fitting outside Inkscape's Python process."""

import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    # Begin with the bundled interpreter's standard library. Native photo
    # modules must never replace Inkscape's NumPy inside the preview process.
    if sys.platform == "darwin" and sys.flags.no_site:
        sys.path.append(str(Path(sys.argv[1]).parent / "macos-arm64-cp310"))

from pengpt_cpu import AVX512_BF16, capabilities

FAST_CROPS = 10
RETRY_BELOW = 5


def supports_bf16(torch):
    # AVX-512 alone does not guarantee BF16 instructions or a fast CPU GEMM.
    try:
        return bool(capabilities() & AVX512_BF16 and torch.backends.mkldnn.is_available()
                    and torch.backends.cpu.get_cpu_capability() == "AVX512")
    except (RuntimeError, AttributeError):
        return False


class PhotoModels:
    """Hold one dialog's models. All crop data and trace buffers stay local to a request."""

    def __init__(self, weights, backend):
        import torch
        from pengpt_vendor.pen import Pen

        self.weights = weights
        self.backend = backend
        self.fast = backend != "fp32" and supports_bf16(torch)
        self.pen = Pen(str(HERE / "pengpt_vendor" / "hand.npz"))
        try:
            self.tracer = self.load_tracer(self.fast)
        except (RuntimeError, ValueError, ArithmeticError, OSError):
            if not self.fast:
                raise
            self.fast = False
            self.tracer = self.load_tracer(False)

    def load_tracer(self, fast):
        import torch
        from pengpt_vendor.tracing import InkSight

        torch.set_num_threads(min(8 if fast else 6, os.cpu_count() or 1))
        native = None
        if fast and self.backend in ("auto", "native"):
            from pengpt_inksight import native_decoder
            native = native_decoder()
        return InkSight(str(self.weights), device="cpu", fast=fast, native=native,
                        dtype=torch.bfloat16 if fast else torch.float32)

    def recognize(self, crops, height, status):
        import torch
        from pengpt_vendor import photo_fit

        def progress(total, done, active, step, maximum):
            finished = total - active + done
            detail = (f"{finished} of {total} traces complete" if finished
                      else f"step {step + 1} of up to {maximum}")
            status(f"Reading and tracing {total // 2} words locally… {detail}")

        def attempt(fast):
            # Only the usual precision stays resident. A difficult image can
            # temporarily use the full model without changing the next import.
            tracer = self.tracer if fast == self.fast else self.load_tracer(False)
            torch.set_num_threads(min(8 if fast else 6, os.cpu_count() or 1))
            tracer.progress = progress
            try:
                batch = crops[-FAST_CROPS:] if fast else crops
                return photo_fit.trace_words(tracer, batch, height)
            finally:
                tracer.progress = None

        return best_traces(attempt, len(crops), self.fast, status)


def best_traces(attempt, count, fast, status):
    if not fast:
        return attempt(False)
    try:
        quick = attempt(True)
    except (RuntimeError, ValueError, ArithmeticError, OSError):
        quick = []
    if len(quick) >= min(count, RETRY_BELOW):
        return quick
    status("Trying the full photo in higher precision for clearer words…")
    try:
        full = attempt(False)
    except (RuntimeError, ValueError, ArithmeticError, OSError):
        if len(quick) >= 3:
            return quick
        raise
    return full if len(full) >= len(quick) else quick


def send(kind, value):
    # The worker's stdout is a private newline-delimited JSON channel.
    # Readiness and segmentation progress can arrive from different threads.
    sys.stdout.write(json.dumps([kind, value], allow_nan=False) + "\n")
    sys.stdout.flush()


def status(message):
    send("status", message)


def prepare(photo):
    from PIL import Image
    from pengpt_vendor import photo_fit

    status("Looking for complete words…")
    try:
        image = photo_fit.load_photo(photo)
    except (OSError, ValueError, Image.DecompressionBombError):
        send("error", "Use a readable JPEG, PNG, WebP, BMP or TIFF photo under 50 megapixels.")
        return None
    crops, height = photo_fit.find_words(image)
    if len(crops) < 3:
        send("error", "Too few words. Try a few lines of dark handwriting on plain paper, with space around the edges.")
        return None
    return crops, height


def fit(models, crops, height):
    import numpy as np
    from pengpt_vendor import photo_fit

    words = models.recognize(crops, height, status)
    if len(words) < 3:
        send("error", "Couldn’t trace three clear words. Try a sharper, straight-on photo of a few lines in Latin script.")
        return
    status(f"Learning the hand from {len(words)} clear words…")
    vector, temperature = photo_fit.fit_style(models.pen, [w["text"] for w in words], [w["points"] for w in words])
    send("hand", np.r_[vector, temperature].tolist())


def serve(weights, backend):
    from concurrent.futures import ThreadPoolExecutor
    from pengpt_vendor import photo_fit  # noqa: F401

    def load():
        models = PhotoModels(weights, backend)
        send("ready", None)
        return models

    # Let the main thread segment a cold request while the models load.
    # Keep all Torch operations on the same thread and its OpenMP team.
    with ThreadPoolExecutor(max_workers=1) as pool:
        loading = pool.submit(load) if backend != "fp32" else None
        models = None if loading else load()
        for request in sys.stdin:
            prepared = prepare(Path(json.loads(request)))
            if prepared is not None:
                if loading is None:
                    fit(models, *prepared)
                else:
                    pool.submit(fit, loading.result(), *prepared).result()
            del prepared


if __name__ == "__main__":
    backend = os.getenv("PENGPT_PHOTO_BACKEND", "auto")
    try:
        serve(Path(sys.argv[1]), backend)
    except (ImportError, OSError) as error:
        component = getattr(error, "name", None) or "photo support"
        send("error", f"Couldn’t load {component}. Reinstall the full extension or check the photo runtime.")
        sys.exit(2)
