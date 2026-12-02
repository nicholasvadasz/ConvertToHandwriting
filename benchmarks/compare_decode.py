"""Compare the release decoder, optional VNNI build, and speculative prototype."""

import argparse
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

project = Path(__file__).resolve().parents[1]
ext = project / "extension" / "pengpt_handwriting"
sys.path.insert(0, str(ext))
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
os.environ["PENGPT_BACKEND"] = "numpy"
from pengpt_native import NativeDecoder, load_native_decoder
from speculate import SpeculativePen
from pengpt_presets import PRESETS
from pengpt_sampling import CHECKPOINT, open_model, sample

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--vnni-library", type=Path, help="Path to an integer-activation build for this CPU.")
options = parser.parse_args()
text = "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs."
cases = [(p.name, text, p[1:]) for p in PRESETS.values()]
cases += [(f"Seed {seed}", "Café déjà vu. Ink, rhythm, and the zig-zag of quiet words.", ("slc6v", .12, seed))
          for seed in (21, 37)]
baseline = open_model()
candidate = open_model()
assert candidate.w["tok_emb.weight"].shape[1] == 208
assert candidate.n_layer == 8 and candidate.n_head == 4
assert max(layer["fc"].shape[0] for layer in candidate.layers) <= 1024

def timed(model, words, recipe):
    start = perf_counter()
    result = sample(model, words.split(), *recipe)
    return result, perf_counter() - start

reference = [timed(baseline, prompt, recipe) for _, prompt, recipe in cases]
variants = ["native", "speculate", "speculate+native"]
if options.vnni_library is not None:
    variants.insert(1, "vnni")
for name in variants:
    t = perf_counter()
    if name.startswith("speculate"):
        candidate = SpeculativePen(str(CHECKPOINT))
        if name.endswith("+native"):
            candidate.native = load_native_decoder(candidate, CHECKPOINT)
    elif name == "vnni":
        from numpy._core._multiarray_umath import __cpu_features__
        if not __cpu_features__.get("AVX512VNNI"):
            raise RuntimeError("This CPU does not support the VNNI experiment.")
        candidate.native = NativeDecoder(candidate, CHECKPOINT, options.vnni_library, integer_activations=True)
    else:
        candidate.native = load_native_decoder(candidate, CHECKPOINT)
    if "native" in name and candidate.native is None:
        print(f"{name}: native library is unavailable on this machine.", flush=True)
        continue
    print(f"{name}: pack/setup {perf_counter() - t:.3f}s", flush=True)
    ratios = []
    for (label, prompt, recipe), (expected, before) in zip(cases, reference):
        if name.startswith("speculate") and recipe[1] > 0:
            continue
        result, after = timed(candidate, prompt, recipe)
        matches = sum(a == b for a, b in zip(expected, result))
        print(f"{label}: {before:.3f} -> {after:.3f}s, {matches}/{len(expected)} exact words", flush=True)
        ratios.append(before / after)
    print(f"Median per-case speedup: {median(ratios):.2f}x", flush=True)
    if name.startswith("speculate"):
        print(f"Accepted {candidate.accepted}/{candidate.tested} guesses over {candidate.verified} passes.", flush=True)
