"""Run the bundled model and return serializable pen points."""

import os
from pathlib import Path


CHECKPOINT = Path(__file__).resolve().parent / "pengpt_vendor" / "hand.npz"


class SamplingError(Exception):
    pass


def model_version():
    try:
        details = CHECKPOINT.stat()
    except OSError as error:
        raise SamplingError(
            "Missing bundled hand.npz. Reinstall Convert to Handwriting from the complete extension ZIP."
        ) from error
    backend = "packed-v1" if native_available() else "numpy"
    return details.st_size, details.st_mtime_ns, backend


def native_available():
    if (os.getenv("PENGPT_BACKEND") == "numpy"
            or not CHECKPOINT.with_name("pengpt_decoder_win_x64.dll").is_file()):
        return False
    from pengpt_cpu import AVX2_FMA, capabilities
    return bool(capabilities() & AVX2_FMA)


def configure_blas():
    # Small matrix products run faster with one BLAS thread per inference process.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"


def open_model():
    model_version()
    configure_blas()
    try:
        from pengpt_vendor.pen import Pen
    except ImportError as error:
        raise SamplingError(
            "PenGPT requires NumPy in the Python used by Inkscape. See the setup instructions."
        ) from error
    try:
        model = Pen(str(CHECKPOINT))
    except (OSError, ValueError, KeyError, SystemExit) as error:
        raise SamplingError(f"Could not open the local PenGPT model. {error}") from error
    if native_available():
        from pengpt_native import load_native_decoder
        model.native = load_native_decoder(model, CHECKPOINT)
    return model


def sample(model, prompts, writer, temperature, seed, check_cancelled=None):
    fitted = isinstance(writer, tuple)
    if not fitted and writer not in model.writers:
        raise SamplingError("Unknown PenGPT writer ID. Pick a preset or enter a valid writer ID.")
    for word in prompts:
        if len(word.encode("utf-8")) > model.max_text_length - 4 * bool(model.hint):
            raise SamplingError(f"A word is too long for PenGPT: {word[:48]}…")
    # One new word at a time keeps the previous word as context when it fits.
    options = {"check_cancelled": check_cancelled} if check_cancelled is not None else {}
    if fitted:
        # PenGPT's hand.py limits sampling to the five most likely next moves.
        options["top_k"] = 5
    points = model.write(" ".join(prompts), writer, temperature=temperature,
                         seed=seed, n_at_a_time=1, **options)
    if len(points) != len(prompts):
        raise SamplingError("PenGPT returned a different number of words than expected.")
    for index, (word, points_for_word) in enumerate(zip(prompts, points)):
        if not len(points_for_word):
            [points[index]] = model.write(word, writer, n_at_a_time=1, **options)
        if not len(points[index]):
            raise SamplingError(f"PenGPT could not write “{word}”. Try a different writer.")
    return [word.tolist() for word in points]
