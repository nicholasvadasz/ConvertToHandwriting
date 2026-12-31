"""Check saved hands, cancellation and caching. Pass --photo to run the offline model too."""

import argparse
from concurrent.futures import CancelledError
import os
from pathlib import Path
from threading import Event
import sys
import tempfile
from unittest.mock import patch


PROJECT = Path(__file__).resolve().parents[1]
EXTENSION = PROJECT / "extension" / "pengpt_handwriting"


def check_fallback(photo):
    from pengpt_photo_worker import best_traces, supports_bf16
    from types import SimpleNamespace
    from unittest.mock import Mock

    assert not supports_bf16(SimpleNamespace(cpu=SimpleNamespace()))
    if os.name == "nt":
        with patch.dict(os.environ, {}, clear=True):
            assert "scatter" in photo.worker_environment("auto")["KMP_AFFINITY"]
            assert "KMP_AFFINITY" not in os.environ
            os.environ["OMP_PROC_BIND"] = "spread"
            assert "KMP_AFFINITY" not in photo.worker_environment("auto")
            os.environ["KMP_AFFINITY"] = "disabled"
            assert photo.worker_environment("auto")["KMP_AFFINITY"] == "disabled"
    for enabled, quick, full, expected, calls in (
        (True, 8, 6, 8, [True]),
        (True, 4, 8, 8, [True, False]),
        (True, 3, 2, 3, [True, False]),
        (False, 8, 4, 4, [False]),
    ):
        attempts = []

        def attempt(fast):
            attempts.append(fast)
            return list(range(quick if fast else full))

        assert len(best_traces(attempt, 16, enabled, lambda _: None)) == expected
        assert attempts == calls
    attempt = Mock(side_effect=[RuntimeError("unsupported BF16 operation"), list(range(6))])
    assert len(best_traces(attempt, 10, True, lambda _: None)) == 6
    # On a hard worker crash, try a fresh process exactly once. A cancellation
    # or a normal input error must never cause a full-precision retry.
    with patch.dict(os.environ, PENGPT_PHOTO_BACKEND="auto"):
        with patch.object(photo, "fit_once", side_effect=[None, "ok"]) as fit:
            assert photo.run_fitter(None, Event(), lambda _: None) == "ok"
            assert [c.args[-1] for c in fit.call_args_list] == ["auto", "fp32"]
        with patch.object(photo, "fit_once", side_effect=CancelledError) as fit:
            try:
                photo.run_fitter(None, Event(), lambda _: None)
            except CancelledError:
                assert fit.call_count == 1
            else:
                raise AssertionError("Expected cancellation")


def check_hand_files(tmp, photo):
    import numpy as np
    from pengpt_sampling import SamplingError, open_model, sample
    from pengpt_preview import paths_key

    path = tmp / "sample.npy"
    model = open_model()
    writer = model.w["writer_emb.weight"][model.writers.index("slc6v")]
    np.save(path, np.r_[writer, 1.25])
    recipe = photo.read_hand(path)
    assert recipe[1:] == (1.25, 0)
    assert len(recipe[0]) == 208 and isinstance(recipe[0], tuple)
    photo.save_hand(path, recipe)
    assert recipe == photo.load_reference(path, Event(), print)
    assert paths_key("a", recipe, "v1") != paths_key("a", ("slc6v", 0, 0), "v1")
    assert len(sample(model, ["Test", "this"], *recipe)) == 2

    for bad in (np.ones(208), np.zeros(209), np.ones(209, dtype="int64"),
                np.array([{}], dtype=object), np.r_[writer, 2.0], np.r_[writer, np.nan],
                np.r_[writer, np.inf], np.ones((209, 1)), np.zeros(9999)):
        np.save(path, bad)
        try:
            photo.read_hand(path)
        except SamplingError:
            continue
        raise AssertionError(f"Accepted invalid hand of type {bad.dtype} and shape {bad.shape}")

    image = tmp / "words.jpg"
    image.write_bytes(b"first")
    with patch.object(photo, "run_fitter", return_value=recipe) as fit:
        assert photo.load_reference(image, Event(), print) == recipe
        assert photo.load_reference(image, Event(), print) == recipe
        assert fit.call_count == 1
        image.write_bytes(b"second")
        assert photo.load_reference(image, Event(), print) == recipe
        assert fit.call_count == 2
        cancel = Event()
        cancel.set()
        try:
            photo.load_reference(image, cancel, print)
        except CancelledError:
            pass
        else:
            raise AssertionError("Ignored cancellation")
    return recipe


def check_session(tmp, photo, path, progress):
    """Reuse a loaded worker across errors and stop it during active inference."""
    from pengpt_sampling import SamplingError

    session = photo.PhotoSession()
    try:
        session.preload()
        assert session.ready.wait(60), "Photo worker failed to preload"
        worker = session.process
        session.preload()
        bad = tmp / "unreadable.jpg"
        bad.write_bytes(b"invalid photo")
        try:
            photo.run_fitter(bad, Event(), progress, session)
        except SamplingError as error:
            assert "readable" in str(error)
        else:
            raise AssertionError("Accepted unreadable photo")
        recipe = photo.load_reference(path, Event(), progress, session)
        assert session.process is worker and worker.poll() is None

        cancel = Event()

        def stop_during_tracing(message):
            if message.startswith("Reading and tracing"):
                cancel.set()

        try:
            # Bypass the photo cache to force a real decode.
            photo.run_fitter(path.resolve(), cancel, stop_during_tracing, session)
        except CancelledError:
            assert worker.poll() is not None and not session.ready.is_set()
        else:
            raise AssertionError("Active photo fit was not cancelled")
        session.preload()
        assert session.ready.wait(60), "Worker failed to restart after cancellation"
        replacement = session.process
        assert replacement is not worker and replacement.poll() is None
    finally:
        session.close()
    assert replacement.poll() is not None and not session.ready.is_set()
    return recipe


def check_dialog(tmp, recipe, photo, reference):
    from lxml import etree
    import pengpt_dialog as ui
    from pengpt_handwriting import HandwritingRenderer
    from pengpt_presets import PRESETS

    path = tmp / "profile.npy"
    saved = tmp / "exported.npy"
    photo.save_hand(path, recipe)
    doc = etree.parse(str(PROJECT / "tests" / "paragraph.svg"))
    element = doc.find(".//*[@id='centered']")
    renderer = HandwritingRenderer(doc, ["centered"])
    dialog = ui.PreviewDialog(renderer, {"centered": element})
    dialog.build_dialog()
    dialog.root.withdraw()
    try:
        assert dialog.photo_session.process is None
        assert dialog.has_photos == photo.photos_available()
        expected_label = "Photo or saved hand" if dialog.has_photos else "Saved hand (.npy)"
        assert dialog.hand.cget("values")[ui.PHOTO_INDEX] == expected_label
        dialog.hand.current(ui.PHOTO_INDEX)
        dialog.choose_preset()
        assert dialog.apply.instate(("disabled",))
        with patch.object(ui.filedialog, "askopenfilename", return_value=str(reference or path)):
            dialog.choose_photo(saved=not reference)
        import time
        deadline = time.monotonic() + 60
        while dialog.apply.instate(("disabled",)) and time.monotonic() < deadline:
            dialog.root.update()
            time.sleep(0.02)
            if dialog.photo_cancel is None and dialog.job is None:
                break
        assert dialog.visible and dialog.photo_recipe == recipe, dialog.status.get()
        assert dialog.apply.instate(("!disabled",)) and dialog.save_button.instate(("!disabled",))
        assert dialog.visible.traces
        with patch.object(ui.filedialog, "askopenfilename", return_value=""):
            dialog.choose_photo(saved=True)
        assert dialog.photo_recipe == recipe and dialog.apply.instate(("!disabled",))
        with patch.object(ui.filedialog, "asksaveasfilename", return_value=""):
            dialog.export_hand()
        assert not saved.exists()
        with patch.object(ui.filedialog, "asksaveasfilename", return_value=str(saved)):
            dialog.export_hand()
        assert photo.read_hand(saved) == recipe
        visible = dialog.visible
        # Simulate the same render arriving on the worker queue after its
        # cached copy has already made it onto the canvas.
        dialog.finished.put((dialog.current, visible.rendered, None))
        dialog.poll_worker()
        assert dialog.visible is visible
        dialog.hand.current(len(PRESETS))
        dialog.choose_preset()
        dialog.hand.current(ui.PHOTO_INDEX)
        dialog.choose_preset()
        assert dialog.visible is visible
        with patch.object(ui.filedialog, "askopenfilename", return_value=str(saved)):
            dialog.choose_photo(saved=True)
        assert dialog.apply.instate(("disabled",))
        deadline = time.monotonic() + 5
        while dialog.photo_cancel is not None and time.monotonic() < deadline:
            dialog.root.update()
            time.sleep(0.02)
        assert dialog.photo_recipe == recipe, dialog.status.get()
        assert dialog.visible is visible, dialog.status.get()
        dialog.apply_preview()
        assert dialog.result == visible.rendered
    finally:
        if dialog.result is None:
            dialog.root.destroy()
        dialog.photo_session.close()
        dialog.cache.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path, default=EXTENSION)
    parser.add_argument("--photo", type=Path)
    parser.add_argument("--dialog", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.extension.resolve()))
    if os.name == "nt":
        inkscape = Path(sys.executable).resolve().parent.parent
        os.environ["INKSCAPE_COMMAND"] = str(inkscape / "bin" / "inkscape.com")
        sys.path.append(str(inkscape / "share" / "inkscape" / "extensions"))
    import pengpt_photo as photo
    if (args.extension / "pengpt_photo_worker.py").is_file():
        check_fallback(photo)
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        os.environ["INKSCAPE_PROFILE_DIR"] = str(tmp)
        recipe = check_hand_files(tmp, photo)
        assert "torch" not in sys.modules
        if args.photo:
            def progress(value):
                print(value.encode("ascii", "replace").decode(), flush=True)

            # Exercise real subprocess cancellation before expensive recognition starts.
            cancel = Event()
            try:
                photo.load_reference(args.photo, cancel, lambda _: cancel.set())
            except CancelledError:
                pass
            else:
                raise AssertionError("Fitter did not stop on cancellation")
            recipe = check_session(tmp, photo, args.photo, progress)
            assert len(recipe[0]) == 208
            with patch.object(photo, "run_fitter", side_effect=AssertionError("Cache miss")):
                assert photo.load_reference(args.photo, Event(), progress) == recipe
            assert "torch" not in sys.modules
        if args.dialog:
            check_dialog(tmp, recipe, photo, args.photo)
    print("Passed photo hand checks.")


if __name__ == "__main__":
    main()
