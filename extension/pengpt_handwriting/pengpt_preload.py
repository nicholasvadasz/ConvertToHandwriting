"""Fill the preview cache for other built-in styles in the background."""

import os
from pathlib import Path
import sys
from uuid import uuid4
import warnings

from pengpt_paths import prepare_paths
from pengpt_presets import PRESETS
from pengpt_preview import PreviewCache, paths_key
from pengpt_sampling import SamplingError, model_version, open_model


def preload_other_styles(cache, layout_id, active, checkpoint):
    if active not in PRESETS or layout_id is None:
        return
    cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    if cpus < 2:
        return
    names = list(PRESETS)
    start = names.index(active)
    order = sorted((name for name in names if name != active),
                   key=lambda name: abs(names.index(name) - start))
    pending = [name for name in order
               if not cache.contains(paths_key(layout_id, PRESETS[name][1:], checkpoint))]
    if not pending:
        return
    layout = cache.get(layout_id)
    if not layout:
        return
    words = [word["text"] for paragraph in layout for word in paragraph]
    if len(words) > 160 or sum(len(word) for word in words) > 1200:
        return
    token = uuid4().hex
    if not cache.claim_preload(token):
        return
    import subprocess

    try:
        # The worker deliberately outlives this invocation and owns no Inkscape pipes.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="subprocess .* is still running", category=ResourceWarning)
            worker = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), layout_id, token,
                 str(2 if cpus >= 4 else 1), *pending],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
                start_new_session=os.name != "nt",
            )
            del worker
    except OSError:
        cache.release_preload(token)


def initialize_worker():
    global model, checkpoint
    checkpoint = model_version()
    model = open_model()


def preload_style(name, layout_id, layout):
    recipe = PRESETS[name][1:]
    with PreviewCache() as cache:
        key = paths_key(layout_id, recipe, checkpoint)
        if cache.contains(key):
            return
        try:
            rendered = prepare_paths(cache, layout, recipe, checkpoint, lambda: model)
        except SamplingError:
            return
        cache.put(key, rendered)


def run(layout_id, token, workers, names):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    if hasattr(os, "nice"):
        try:
            os.nice(5)
        except OSError:
            pass
    with PreviewCache() as cache:
        try:
            layout = cache.get(layout_id)
            if not layout:
                return
            with ProcessPoolExecutor(max_workers=min(workers, len(names)),
                                     initializer=initialize_worker,
                                     mp_context=multiprocessing.get_context("spawn")) as pool:
                jobs = [pool.submit(preload_style, name, layout_id, layout) for name in names]
                for job in jobs:
                    job.result()
        finally:
            cache.release_preload(token)


if __name__ == "__main__":
    layout_id, token, workers, *names = sys.argv[1:]
    run(layout_id, token, int(workers), names)
