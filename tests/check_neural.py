"""Exercise the compact estimator in Inkscape's bundled Python."""

import argparse
from concurrent.futures import CancelledError
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event

import numpy as np
from PIL import Image


def exercise(extension):
    sys.path.insert(0, str(extension))
    import pengpt_photo as photo
    from pengpt_sampling import SamplingError, open_model, sample

    source = Path(__file__).resolve().parents[1] / "docs/photo-hands.png"
    assert photo.photos_available()
    recipe = photo.run_fitter(source, Event(), print)
    assert len(recipe[0]) == 208 and np.isfinite(recipe[0]).all()
    np.testing.assert_allclose(recipe[1:], (0.58, 0))
    with TemporaryDirectory() as temp:
        saved = Path(temp) / "My hand.npy"
        photo.save_hand(saved, recipe)
        reopened = photo.read_hand(saved)
        assert recipe == reopened
        model = open_model()
        words = ["Five", "brown", "foxes"]
        original = sample(model, words, *recipe)
        reused = sample(model, words, *reopened)
        assert len(original) == len(reused) == len(words)
        for first, second in zip(original, reused):
            assert len(first) > 1 and np.isfinite(first).all()
            np.testing.assert_array_equal(first, second)

        cancelled = Event()
        try:
            photo.run_fitter(source, cancelled, lambda message: cancelled.set())
        except CancelledError:
            pass
        else:
            raise AssertionError("Ignored cancellation during estimation")
        broken = Path(temp) / "bad.jpg"
        broken.write_bytes(b"invalid image")
        for kind in ("white", "transparent", "damaged"):
            file = broken
            if kind != "damaged":
                file = Path(temp) / (kind + ".png")
                color = (255, 255, 255, 255) if kind == "white" else (0, 0, 0, 0)
                Image.new("RGBA", (512, 256), color).save(file)
            try:
                photo.run_fitter(file, Event(), print)
            except SamplingError:
                pass
            else:
                raise AssertionError(f"Accepted a {kind} sample")
    assert "torch" not in sys.modules and "scipy" not in sys.modules
    print("Neural import, saved-hand render parity, cancellation and invalid images passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path, required=True)
    exercise(parser.parse_args().extension.resolve())
