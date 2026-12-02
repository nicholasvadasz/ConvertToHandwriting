"""Fit sampled pen strokes into positioned SVG words."""

from itertools import groupby

from pengpt_preview import stroke_key
from pengpt_sampling import sample


INK_STYLE = (
    "fill:none!important;stroke:#000!important;stroke-width:1px!important;"
    "stroke-opacity:1!important;stroke-linecap:round!important;"
    "stroke-linejoin:round!important;stroke-dasharray:none!important;"
    "vector-effect:non-scaling-stroke!important"
)


def word_path(word, points):
    left = min(x for x, _, _ in points)
    span = max(x for x, _, _ in points) - left
    width = word["width"]
    # PenGPT's point origin is the baseline and the typical x-height is 0.123.
    y_scale = word["size"] * 0.52 / 0.123
    moves = []
    for down, stroke in groupby(points, key=lambda p: p[2]):
        if not down:
            continue
        xy = [
            (word["x"] + ((x - left) * width / span if span > 1e-8 else width / 2),
             word["baseline"] + y * y_scale)
            for x, y, _ in stroke
        ]
        if len(xy) == 1:
            x, y = xy[0]
            xy.append((x + 0.0001, y))
        moves.append("M" + " ".join(f"{x:.5f},{y:.5f}" for x, y in xy))
    return " ".join(moves)


def prepare_paths(cache, paragraphs, recipe, checkpoint, get_model, check_cancelled=None):
    writer, temperature, seed = recipe
    rendered = []
    for words in paragraphs:
        if check_cancelled is not None:
            check_cancelled()
        if not words:
            rendered.append([])
            continue
        prompts = [word["text"] for word in words]
        key = stroke_key(prompts, writer, temperature, seed, checkpoint)
        sampled = cache.get(key)
        if sampled is None:
            sampled = sample(get_model(), prompts, writer, temperature, seed, check_cancelled)
            cache.put(key, sampled)
        rendered.append([
            (word["text"], word_path(word, points)) for word, points in zip(words, sampled)
        ])
    return rendered
