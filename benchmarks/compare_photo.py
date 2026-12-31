"""Measure uncached photo fits with a fresh worker or a preloaded dialog session."""

import argparse
import os
from pathlib import Path
import statistics
import sys
from threading import Event
from time import perf_counter


SOURCE = Path(__file__).resolve().parents[1] / "extension" / "pengpt_handwriting"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, nargs="+")
    parser.add_argument("--extension", type=Path, default=SOURCE)
    parser.add_argument("--backend", choices=("auto", "bf16", "fp32"), action="append")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warm", action="store_true", help="Load the models once per backend and time startup separately")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    sys.path.insert(0, str(args.extension.resolve()))
    from pengpt_photo import PhotoSession, fit_once
    from pengpt_sampling import configure_blas

    configure_blas()
    for backend in args.backend or ("auto", "bf16"):
        session = PhotoSession()
        try:
            if args.warm:
                os.environ["PENGPT_PHOTO_BACKEND"] = backend
                start = perf_counter()
                session.preload()
                if not session.ready.wait(60):
                    raise RuntimeError("Worker did not finish loading. Check the photo runtime.")
                print(f"{backend}  startup={perf_counter() - start:.2f}s", flush=True)
            fit = session.attempt if args.warm else fit_once
            for path in args.photos:
                results = []
                for _ in range(args.repeat):
                    status = []
                    start = perf_counter()
                    recipe = fit(path.resolve(), Event(), status.append, backend)
                    elapsed = perf_counter() - start
                    if recipe is None:
                        raise RuntimeError("Photo worker exited unexpectedly")
                    results.append(elapsed)
                    words = next((s.split()[4] for s in status if s.startswith("Learning the hand from")), "?")
                    retried = any(s.startswith("Trying the full photo") for s in status)
                    print(f"{path.name}  {backend}  {elapsed:.2f}s  words={words}  retry={retried}", flush=True)
                if args.repeat > 1:
                    print(f"Median {statistics.median(results):.2f}s", flush=True)
        finally:
            session.close()


if __name__ == "__main__":
    main()
