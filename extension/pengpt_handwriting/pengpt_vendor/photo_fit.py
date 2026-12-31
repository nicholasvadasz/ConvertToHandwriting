# Adapted from inference/hand.py by Sam Greydanus, Apache-2.0.
# https://github.com/greydanus/pengpt/tree/2345402e36b941e5a08f12a62cc8ef81cbfb0022
# Modified for Convert to Handwriting. Local recognition, bounded images, standalone input packing and Adam.
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from scipy import ndimage

from . import photo_model as P
from .tracing import PLAIN, flatten, ink_mask, pick, shrink, standardize, trace_round, variants


def load_photo(path, side=2000):
    with Image.open(path, formats=("JPEG", "PNG", "WEBP", "TIFF", "BMP")) as img:
        if img.width * img.height > 50_000_000:
            raise ValueError("Crop the photo to less than 50 megapixels.")
        img.draft("RGB", (side, side))
        img.thumbnail((side, side), Image.Resampling.LANCZOS)
        rgba = ImageOps.exif_transpose(img).convert("RGBA")
        paper = Image.new("RGB", rgba.size, "white")
        paper.paste(rgba, mask=rgba.getchannel("A"))
    gray = ImageOps.autocontrast(paper.convert("L"), cutoff=1)
    return ImageOps.invert(gray) if np.median(gray) < 100 else gray


def find_words(img, most=16):
    norm = flatten(img)
    mask = ink_mask(norm)
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n < 3 or n > 15000:
        return [], 0
    area = ndimage.sum(mask, lab, np.arange(1, n + 1))
    mid = np.median(area)
    h = np.median([b[0].stop - b[0].start for b, a in zip(ndimage.find_objects(lab), area) if a >= mid])
    edges = np.diff(np.pad(ndimage.binary_dilation(mask, structure=np.ones((max(1, int(0.6 * h)), 1))), ((0, 0), (1, 1))).astype(np.int8), axis=1)
    gaps = np.concatenate([np.flatnonzero(r == 1)[1:] - np.flatnonzero(r == -1)[:-1] for r in edges[::4]])
    gaps = np.log(gaps[(gaps > 0.1 * h) & (gaps < 4 * h)])
    lo, hi = np.percentile(gaps, [25, 90]) if len(gaps) else (0, 0)
    for _ in range(20 * (hi > lo)):
        near = np.abs(gaps - lo) < np.abs(gaps - hi)
        lo, hi = gaps[near].mean(), gaps[~near].mean()
    gap = np.clip(np.exp((lo + hi) / 2), 0.3 * h, 1.5 * h) if hi > lo else 0.5 * h
    blob, _ = ndimage.label(ndimage.binary_dilation(mask, structure=np.ones((max(1, int(0.12 * h)), max(3, int(gap))))))
    crops, pad = [], int(0.3 * h)
    for k, b in enumerate(ndimage.find_objects(blob), 1):
        ys, xs = np.nonzero((blob[b] == k) & mask[b])
        y0, y1, x0, x1 = b[0].start + ys.min(), b[0].start + ys.max() + 1, b[1].start + xs.min(), b[1].start + xs.max() + 1
        if min(y0, x0) <= 1 or y1 >= mask.shape[0] - 1 or x1 >= mask.shape[1] - 1 or not 0.5 * h <= y1 - y0 <= 3.2 * h or x1 - x0 < 1.5 * h:
            continue
        box = slice(max(0, y0 - pad), y1 + pad), slice(max(0, x0 - pad), x1 + pad)
        own = ndimage.binary_dilation((blob[box] == k) & mask[box], iterations=2)
        crops.append(Image.fromarray((np.where(own, norm[box], 1.0) * 255).astype(np.uint8)))
        crops[-1].info["row"] = (y0 + y1) / 2
    return sorted(crops, key=lambda c: -c.width)[:most], h



def trace_words(tracer, crops, h, limit=8):
    # Use InkSight's joint transcription + stroke prediction, entirely on device.
    preps = []
    for crop in crops:
        img, scale = shrink(crop.convert("RGB"))
        try:
            views = variants(img)
        except ValueError:
            continue
        preps.append({"row": {"text": "x" * round(crop.width / h)}, "scale": scale, "variants": views})
    found = trace_round(tracer, preps, [("mono", PLAIN), ("raw", PLAIN)], 32)
    passed = []
    for prep, candidates in zip(preps, found):
        reads = [read.strip() for _, _, _, read in candidates]
        words = [s for s in reads if 2 <= len(s) <= 12 and s.isascii() and s.isalpha()]
        if not words:
            continue
        # Prefer agreeing reads and require a geometric match to the actual ink.
        best = pick((prep["variants"]["clean"], words[-1], candidates, None))
        if not best.get("key", (False,))[0]:
            continue
        agree = len(set(s.lower() for s in reads)) == 1
        strokes = [np.asarray(s, float) / prep["scale"] for s in best["strokes"]]
        passed.append(((agree, best["key"][1]), dict(text=words[-1], strokes=strokes, frame="me",
                                                      writer="me", style="me", source="photo", license="")))
    passed.sort(key=lambda pair: pair[0], reverse=True)
    rows = standardize([row for _, row in passed[:limit]])
    for row in rows:
        row["points"] = np.concatenate([np.r_[np.c_[s, np.ones(len(s))], [[*s[-1], 0]]]
                                        for s in map(np.asarray, row["strokes"])])
    return rows


def fit_style(pen, texts, points, steps=30, lr=0.3):
    cfg = P.ModelConfig(n_layer=pen.n_layer, n_head=pen.n_head, n_embd=pen.hd * pen.n_head, pen_pos_bands=pen.bands, pen_rotary=pen.pen_rotary,
                        n_sources=len(pen.writers), vocab_size=pen.BOS + 1, block_size=pen.block_size,
                        context_vocab_size=len(pen.w["ctx_emb.weight"]), context_block_size=len(pen.w["ctx_pos_emb.weight"]))
    model = P.PenTransformer(cfg).eval().requires_grad_(False)
    model.load_state_dict({**{k.replace("writer_emb.", "source_emb."): torch.from_numpy(v) for k, v in pen.w.items()},
                           "pen_deltas": torch.from_numpy(pen.deltas)})
    # Pack PenDataset.make_item targets without loading training data or augmentations.
    st = P.ScribeTokenizer(pen.grid, pen.merges)
    seqs = [st.encode_word(points_i) for points_i in points]
    n = min(max(map(len, seqs)) + 2, pen.max_seq_length)
    X = torch.full((len(texts), n), st.PAD, dtype=torch.long)
    Y = torch.full_like(X, P.IGNORE_INDEX)
    X[:, 0] = st.BOS
    for i, tokens in enumerate(seqs):
        m = min(len(tokens), n - 2)
        X[i, 1:m + 1] = torch.from_numpy(tokens[:m])
        X[i, m + 1] = st.END
        count = m + int(m == len(tokens))
        Y[i, :count] = X[i, 1:count + 1]
    tok = P.ByteTokenizer(pen.text_end)
    C = torch.from_numpy(np.stack([tok.encode(t, pen.max_text_length + pen.text_end) for t in texts]))
    xy = model.pen_deltas[X].cumsum(1)
    rotary = P.pen_rotary_tables(torch.arange(n), xy, pen.hd) if pen.pen_rotary else P.rotary_tables(n, pen.hd, "cpu")
    x, (c, mask) = model.embed(X, xy), model.encode_context(C)
    v = model.source_emb.weight[0].clone().requires_grad_(True)
    # Standard Adam on the single writer vector. Avoid importing the training
    # optimizer and its graph compiler into a short-lived photo process.
    first, second = torch.zeros_like(v), torch.zeros_like(v)
    for step in range(steps + 1):
        logits = model.logits(x, torch.cat([P.rms_norm(v).expand(len(X), 1, -1), c[:, 1:]], 1), mask, rotary)
        if step < steps:
            v.grad = None
            F.cross_entropy(logits.transpose(1, 2), Y, ignore_index=P.IGNORE_INDEX).backward()
            with torch.no_grad():
                first.lerp_(v.grad, 0.1)
                second.mul_(0.999).addcmul_(v.grad, v.grad, value=0.001)
                den = (second.sqrt() / (1 - 0.999 ** (step + 1)) ** 0.5).add_(1e-8)
                v.addcdiv_(first, den, value=-lr / (1 - 0.9 ** (step + 1)))
    logits = logits.detach()[Y != P.IGNORE_INDEX]
    logp = F.log_softmax(logits, -1)
    real, temps = -logp.gather(1, Y[Y != P.IGNORE_INDEX][:, None]).mean().item(), np.linspace(0.05, 1.5, 59)
    return v.detach().numpy(), float(np.interp(real, [-(F.softmax(logits / t, -1) * logp).sum(1).mean().item() for t in temps], temps))
