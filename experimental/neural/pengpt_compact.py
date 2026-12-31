"""Offline estimate of a PenGPT writer embedding from a line or page of ink.

The model was fitted on synthetic PenGPT strokes. This experimental estimator
does not transcribe the sample or infer the original order of strokes.
"""
from concurrent.futures import CancelledError
from pathlib import Path

import numpy as np


def _check(cancelled):
    if cancelled.is_set():
        raise CancelledError()


def _grayscale(path):
    from PIL import Image, ImageOps

    try:
        with Image.open(path, formats=("JPEG", "PNG", "WEBP", "BMP", "TIFF")) as src:
            if src.width * src.height > 40_000_000 or min(src.size) < 32:
                raise ValueError("Choose a clear sample up to 40 megapixels.")
            src.thumbnail((1950, 1950))
            image = ImageOps.exif_transpose(src)
            if image.mode in ("P", "LA", "RGBA") or "transparency" in image.info:
                layer = image.convert("RGBA")
                image = Image.new("RGB", layer.size, "white")
                image.paste(layer, mask=layer.getchannel("A"))
            return image.convert("L")
    except (OSError, Image.DecompressionBombError, KeyError, SyntaxError) as exc:
        raise ValueError("Use a readable JPEG or PNG of dark handwriting on light paper.") from exc


def _mask(image):
    # Use local paper brightness to reduce the influence of shadows.
    gray = np.asarray(image)
    radius = max(9, round(max(gray.shape) / 45))
    data = np.pad(gray, radius, mode="edge")
    sums = np.pad(data, ((1, 0), (1, 0))).cumsum(0, dtype="d").cumsum(1)
    d = 2 * radius + 1
    background = (sums[d:, d:] - sums[:-d, d:] - sums[d:, :-d] + sums[:-d, :-d]) / (d*d)
    diff = background - gray
    mask = diff > max(14, np.percentile(diff, 99.6) * .31)
    mask[mask.mean(1) > .74] = False
    mask[:, mask.mean(0) > .74] = False
    if mask.mean() > .28:
        raise ValueError("Crop to a few lines of dark handwriting on light paper.")
    p = np.pad(mask, 1)
    return mask & np.logical_or.reduce([
        p[1:-1, :-2], p[1:-1, 2:], p[:-2, 1:-1], p[2:, 1:-1],
        p[2:, :-2], p[2:, 2:], p[:-2, 2:], p[:-2, :-2],
    ])


def _thinning_tables():
    # Zhang-Suen thinning. For each 8-neighbor pattern, mark a center pixel
    # removable in the first or second pass without disconnecting the line.
    pattern = (np.arange(256)[:, None] >> np.arange(8)) & 1
    n, _, e, _, s, _, w, _ = pattern.T
    count = pattern.sum(1)
    transitions = (pattern * (1 - np.roll(pattern, 1, 1))).sum(1)
    base = (count >= 2) & (count <= 6) & (transitions == 1)
    return base & ((n*e*s + e*s*w) == 0), base & ((n*e*w + n*s*w) == 0)


def _skeleton(mask, cancelled):
    width = mask.shape[1] + 2
    a = np.pad(mask.astype(np.uint8), 1).ravel()
    idx = np.flatnonzero(a)
    tables = _thinning_tables()
    for _ in range(14):
        _check(cancelled)
        changed = False
        for table in tables:
            pattern = (a[idx-width] | (a[idx-width+1] << 1) | (a[idx+1] << 2) |
                       (a[idx+width+1] << 3) | (a[idx+width] << 4) |
                       (a[idx+width-1] << 5) | (a[idx-1] << 6) | (a[idx-width-1] << 7))
            remove = table[pattern]
            if remove.any():
                changed = True
                a[idx[remove]] = 0
                idx = idx[~remove]
        if not changed:
            break
    return a.reshape(-1, width)[1:-1, 1:-1]


def _descriptor(sk, cancelled):
    # Measure bends, line directions and adjacent strokes at five radii.
    y, x = np.nonzero(sk)
    if len(y) < 350 or len(y) > .2 * sk.size:
        raise ValueError("Use several clear words on plain paper.")
    if len(y) > 8500:
        choose = np.linspace(1, len(y) - 2, 8500, dtype=int)
        y, x = y[choose], x[choose]
    pad = 38
    pts = np.pad(sk, pad)
    y += pad
    x += pad
    total = np.pad(pts, ((1, 0), (1, 0))).cumsum(0, dtype="i").cumsum(1, dtype="i")

    def area(y, x, r):
        return (total[y+r+1, x+r+1] - total[y-r, x+r+1] -
                total[y+r+1, x-r] + total[y-r, x-r])

    out = []
    angles = np.arange(16) * np.pi / 8
    for radius in (4, 7, 12, 18, 26):
        _check(cancelled)
        size = max(1, int(radius * .21))
        ys = y[:, None] + np.rint(np.sin(angles) * radius).astype(int)
        xs = x[:, None] + np.rint(np.cos(angles) * radius).astype(int)
        hits = np.minimum(area(ys, xs, size).astype("f") / (size * 2), 1.0)
        joint = hits.T @ hits / len(x)
        mass = hits.sum(1)
        out.extend([joint[np.triu_indices(16)], np.percentile(mass, [10, 25, 50, 75, 90]), hits.mean(0)])
        tangent = hits @ np.exp(2j * angles).astype("complex64")
        strength = np.abs(tangent) / np.maximum(mass, 1e-6)
        index = (np.angle(tangent) / np.pi * 12 + .5).astype("f")
        lo = np.floor(index).astype(int)
        u = index - lo
        for scale in (1, strength**2):
            weight = scale * strength
            hist = (np.bincount(lo % 24, weights=(1-u)*weight, minlength=24) +
                    np.bincount((lo+1) % 24, weights=u*weight, minlength=24)) / len(x)
            out.append(hist)
        out.append(np.histogram(strength, bins=np.linspace(0, 1.01, 11))[0] / len(x))
    return np.concatenate(out).astype("f")


def _project(measurements, model):
    # The two output layers share a neural network trained on synthetic ink.
    z = (measurements - model["mean"]) / model["std"]
    if np.mean(np.abs(z)) > 2.5:
        raise ValueError("Try a closer crop of a few lines of dark handwriting on plain paper.")
    h = np.clip(z, -5, 5)
    for i in ("1", "2"):
        h = h @ model["w" + i] + model["b" + i]
        h = h / (1 + np.exp(-np.clip(h, -60, 60)))
    def direction(tag):
        v = h @ model[tag + "_weight"] + model[tag + "_bias"]
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)
    mix = model["mix"]
    return (1 - mix) * direction("shape") + mix * direction("stroke") + model["offset"]


def estimate(path, cancelled, report):
    _check(cancelled)
    report("Finding handwriting…")
    image = _grayscale(path)
    report("Estimating handwriting style…")
    _check(cancelled)
    vector = _descriptor(_skeleton(_mask(image), cancelled), cancelled)
    _check(cancelled)
    with np.load(Path(__file__).with_name("estimator.npz"), allow_pickle=False) as model:
        return _project(vector, model)
