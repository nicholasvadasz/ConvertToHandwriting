"""Convert selected Inkscape text to local PenGPT handwriting."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import lru_cache
import io
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

from lxml import etree
import tinycss2

from pengpt_paths import INK_STYLE, prepare_paths
from pengpt_preload import preload_other_styles
from pengpt_presets import PRESETS
from pengpt_preview import PreviewCache, paths_key
from pengpt_sampling import SamplingError, configure_blas, model_version, open_model
from pengpt_snapshot import SVG, layout_key


INKSCAPE = "{http://www.inkscape.org/namespaces/inkscape}"
PENGPT = "{https://github.com/greydanus/pengpt/inkscape}"
SOURCE_ID = PENGPT + "source"
SOURCE_DISPLAY = PENGPT + "display"
SOURCE_DISPLAY_IMPORTANT = PENGPT + "display-important"
PAIR_ID = PENGPT + "pair"
TEXT_CONTAINERS = {SVG + tag for tag in ("g", "a", "svg")}


class ConversionError(Exception):
    pass


def declarations(element):
    return [item for item in tinycss2.parse_declaration_list(element.get("style", ""))
            if item.type != "error"]


def is_display(item):
    return item.type == "declaration" and item.lower_name == "display"


def display_value(element):
    values = [item for item in declarations(element) if is_display(item)]
    if not values:
        return None, False
    chosen = next((item for item in reversed(values) if item.important), values[-1])
    return tinycss2.serialize(chosen.value).strip(), chosen.important


def set_display(element, value, important=False):
    style = tinycss2.serialize([item for item in declarations(element) if not is_display(item)])
    if value is not None:
        style += "display:" + value + ("!important" if important else "")
    if style.strip():
        element.set("style", style)
    else:
        element.attrib.pop("style", None)


def restore_text(source, output):
    set_display(source, output.get(SOURCE_DISPLAY), output.get(SOURCE_DISPLAY_IMPORTANT) == "yes")


def grouped_text(container):
    for child in container:
        display, _ = display_value(child)
        if (display or child.get("display")) == "none":
            continue
        if child.get(SOURCE_ID):
            yield child
        elif child.tag == SVG + "text" and child.get("id"):
            if any(fragment.strip() for fragment in child.itertext()):
                yield child
        elif child.tag in TEXT_CONTAINERS:
            yield from grouped_text(child)


def paired_sources(root):
    """Resolve generated handwriting to editable text within its own sibling group."""
    by_id = {node.get("id"): node for node in root.iter() if node.get("id")}
    outputs = [node for node in root.iter(SVG + "g") if node.get(SOURCE_ID)]
    source_by_output = {}
    output_by_source = {}

    def bind(output, source):
        source_by_output[output] = source
        output_by_source[source] = output

    # Inkscape remaps SVG IDs during a duplicate, but preserves our custom attributes.
    for output in outputs:
        source = output.getprevious()
        while source is not None and not isinstance(source.tag, str):
            source = source.getprevious()
        if source is None or source.tag != SVG + "text" or not source.get("id"):
            continue
        pair = output.get(PAIR_ID)
        if pair:
            if pair == source.get(PAIR_ID):
                bind(output, source)
        elif output.get(SOURCE_ID) == source.get("id"):
            bind(output, source)
        elif display_value(source)[0] == "none":
            # In files made before pairing, adjacency plus matching contents repairs
            # a copied group whose reference still contains the original text ID.
            original = "".join(source.itertext())
            labels = "".join(path.get("aria-label", "") for path in output if path.tag == SVG + "path")
            if labels and "".join(original.split()) == "".join(labels.split()):
                bind(output, source)

    # A pair in an older document may have been reordered within its group.
    unpaired = {}
    pair_sources = {}
    for source in root.iter(SVG + "text"):
        if source.get("id") and source.get(PAIR_ID):
            pair_sources.setdefault((source.getparent(), source.get(PAIR_ID)), []).append(source)
    for output in outputs:
        if output in source_by_output:
            continue
        pair = output.get(PAIR_ID)
        if pair:
            candidates = pair_sources.get((output.getparent(), pair), [])
            source = candidates[0] if len(candidates) == 1 else None
        else:
            source = by_id.get(output.get(SOURCE_ID))
        if (source is not None and source.tag == SVG + "text"
                and source.getparent() is output.getparent() and source not in output_by_source
                and source.get(PAIR_ID) == pair):
            unpaired.setdefault(source, []).append(output)
    for source, matches in unpaired.items():
        if len(matches) == 1:
            bind(matches[0], source)
    return by_id, source_by_output, output_by_source


def selected_text(root, ids):
    by_id, source_by_output, output_by_source = paired_sources(root)
    sources = {}
    missing_source = False
    for object_id in ids:
        item = by_id.get(object_id)
        if item is None:
            continue
        output = next((node for node in (item, *item.iterancestors()) if node.get(SOURCE_ID)), None)
        if output is not None or item.tag == SVG + "text":
            candidates = (output if output is not None else item,)
        elif item.tag in TEXT_CONTAINERS:
            candidates = grouped_text(item)
        else:
            continue
        for candidate in candidates:
            if candidate.get(SOURCE_ID):
                source = source_by_output.get(candidate)
                if source is None:
                    missing_source = True
                    continue
                sources[source.get("id")] = (source, candidate)
            else:
                sources[candidate.get("id")] = (candidate, output_by_source.get(candidate))
    if not sources:
        if missing_source:
            raise ConversionError(
                "The selected handwriting has no editable text in its group. Copy the parent group to keep both."
            )
        raise ConversionError("Select text, converted handwriting, or a group containing either.")
    return sources, set(by_id)


def measure_layout(document, source_ids):
    # Loading Inkex is needed only when Inkscape must calculate new word positions.
    import inkex
    from pengpt_layout import measure

    try:
        original = inkex.load_svg(io.BytesIO(etree.tostring(document, encoding="utf-8")))
        layout = measure(original, source_ids)
    except inkex.AbortExtension as error:
        raise ConversionError(str(error)) from error
    return [[vars(word) for word in paragraph] for paragraph in layout]


def add_handwriting(source, previous, words, used_ids):
    group = etree.Element(SVG + "g", nsmap={"inkscape": INKSCAPE[1:-1], "pengpt": PENGPT[1:-1]})
    group_id = previous.get("id") if previous is not None else None
    if not group_id:
        while group_id is None or group_id in used_ids:
            group_id = "pengpt" + uuid4().hex[:12]
    used_ids.add(group_id)
    group.set("id", group_id)
    group.set(INKSCAPE + "label", "Handwriting")
    group.set(SOURCE_ID, source.get("id"))
    pair = source.get(PAIR_ID) or uuid4().hex
    source.set(PAIR_ID, pair)
    group.set(PAIR_ID, pair)
    display, important = display_value(source)
    if display is not None:
        group.set(SOURCE_DISPLAY, display)
        if important:
            group.set(SOURCE_DISPLAY_IMPORTANT, "yes")
    if source.get("transform") is not None:
        group.set("transform", source.get("transform"))
    for text, data in words:
        etree.SubElement(group, SVG + "path", {"d": data, "aria-label": text, "style": INK_STYLE})
    source.addnext(group)
    set_display(source, "none", True)


def remove_previous(source, previous):
    if previous is not None:
        if display_value(previous)[0] != "none":
            restore_text(source, previous)
        previous.getparent().remove(previous)


def layout_document(document, sources):
    replacements = [(id_, previous.get("id")) for id_, (_, previous) in sources.items() if previous is not None]
    if not replacements:
        return document
    working = deepcopy(document)
    by_id = {node.get("id"): node for node in working.getroot().iter() if node.get("id")}
    for source_id, previous_id in replacements:
        remove_previous(by_id[source_id], by_id[previous_id])
    return working


class HandwritingRenderer:
    def __init__(self, document, source_ids):
        self.document = document
        self.source_ids = source_ids
        self.checkpoint = model_version()
        self.layout_id = layout_key(document, source_ids)
        self.layout = None
        self.get_model = lru_cache(maxsize=1)(open_model)

    def measure(self, cache):
        if self.layout is None:
            if self.layout_id is not None:
                self.layout = cache.get(self.layout_id)
            if self.layout is None:
                configure_blas()
                with ThreadPoolExecutor(max_workers=1) as pool:
                    warmed = pool.submit(self.get_model)
                    measured = measure_layout(self.document, self.source_ids)
                    if not any(measured):
                        raise ConversionError("The selection has no visible words.")
                    self.layout = measured
                    if self.layout_id is not None:
                        cache.put(self.layout_id, self.layout)
                    warmed.result()
        return self.layout

    def render(self, recipe, preload=None, check_cancelled=None):
        max_temperature = 1.5 if isinstance(recipe[0], tuple) else 1
        if not (0 <= recipe[1] <= max_temperature and recipe[2] >= 0):
            raise ConversionError("Use variation 0–1 and a nonnegative seed.")
        with PreviewCache() as cache:
            key = paths_key(self.layout_id, recipe, self.checkpoint) if self.layout_id is not None else None
            rendered = cache.get(key) if key is not None else None
            layout = self.measure(cache) if rendered is None else None
            if check_cancelled is not None:
                check_cancelled()
            if preload is not None:
                preload_other_styles(cache, self.layout_id, preload, self.checkpoint)
            if rendered is not None:
                return rendered
            rendered = prepare_paths(cache, layout, recipe, self.checkpoint, self.get_model, check_cancelled)
            if key is not None:
                cache.put(key, rendered)
            return rendered


def selected_image(root, ids):
    """Only explicit image selections count. A logo inside a text group is not a sample."""
    from pengpt_photo import CanvasImage
    selected = set(ids)
    images = [node for node in root.iter(SVG + "image") if node.get("id") in selected]
    if len(images) != 1:
        return None
    image = images[0]
    return CanvasImage(image.get(INKSCAPE + "label") or "Selected image",
                       image.get("href") or image.get("{http://www.w3.org/1999/xlink}href") or "")


def preview_image(image):
    from pengpt_photo import photos_available
    if not photos_available():
        raise ConversionError("Install the extension with image matching to use a handwriting sample.")
    # A preview-only document keeps the original drawing completely untouched.
    root = etree.fromstring(b'<svg xmlns="http://www.w3.org/2000/svg" width="660" height="90">'
                            b'<text id="sample" x="15" y="50" style="font-size:25px">'
                            b'The quick brown fox jumps over the lazy dog.</text></svg>')
    choose_hand(root.getroottree(), {"sample": (root[0], None)}, image, image_only=True)


def choose_hand(document, sources, image=None, image_only=False):
    from pengpt_controller import DialogUnavailable

    configure_blas()
    renderer = HandwritingRenderer(document, list(sources))
    selected = {id_: source for id_, (source, _) in sources.items()}
    # On macOS even a failed Tk window can leave Tcl teardown callbacks
    # behind. A native Tcl panic cannot be caught by a Python try/except.
    # Choose GTK before importing the Tk module, including on repeat runs.
    if sys.platform != "darwin":
        try:
            from pengpt_dialog import PreviewDialog
        except (ImportError, OSError):
            pass
        else:
            try:
                return PreviewDialog(renderer, selected, image, image_only).run()
            except DialogUnavailable:
                pass
    # Only a missing toolkit or a window creation failure should switch UIs.
    # Cancellation, render errors and failed imports of hand files must not.
    try:
        from pengpt_gtk import GtkPreview
    except (ImportError, OSError, ValueError, AttributeError) as error:
        raise controls_error() from error
    try:
        return GtkPreview(renderer, selected, image, image_only).run()
    except DialogUnavailable as error:
        raise controls_error() from error


def controls_error():
    return ConversionError(
        "The handwriting preview could not open. To use Inkscape's own controls, "
        "close Inkscape, copy the contents of inkscape-controls.txt over pengpt_convert.inx "
        "in the installed pengpt_handwriting folder, then reopen Inkscape."
    )


def boolean(value):
    text = value.lower()
    if text in ("true", "1"):
        return True
    if text in ("false", "0"):
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_file", nargs="?")
    parser.add_argument("--output")
    parser.add_argument("--id", action="append", default=[])
    parser.add_argument("--selected-nodes", action="append", help=argparse.SUPPRESS)
    parser.add_argument("--preset", "--hand", choices=(*PRESETS, "custom", "saved"), default="custom")
    parser.add_argument("--saved", default="", help="Saved .npy file for the Saved hand option.")
    parser.add_argument("--preload", type=boolean, default=False)
    parser.add_argument("--dialog", type=boolean, default=False, help=argparse.SUPPRESS)
    parser.add_argument("--preview-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--writer", default="")
    parser.add_argument("--hand-file", type=Path, help="Use a saved PenGPT .npy hand or a handwriting photo.")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--seed", type=int, default=0)
    # An Inkscape window opened before an update can still send the old parameter.
    parser.add_argument("--pen_width", "--pen-width", help=argparse.SUPPRESS)
    options = parser.parse_args()
    try:
        if options.input_file is not None:
            os.environ.setdefault("DOCUMENT_PATH", options.input_file)
        xml_parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=True)
        document = etree.parse(options.input_file or sys.stdin.buffer, xml_parser)
        root = document.getroot()
        image = selected_image(root, options.id) if options.dialog else None
        if image and len(options.id) == 1:
            preview_image(image)
            return 0
        sources, used_ids = selected_text(root, options.id)
        working = layout_document(document, sources)
        if options.dialog:
            rendered = choose_hand(working, sources, image)
            if rendered is None:
                return 0
        else:
            preset = PRESETS.get(options.preset)
            recipe = (options.writer.strip(), options.temperature, options.seed) if preset is None else preset[1:]
            if options.preset == "saved":
                from pengpt_photo import read_hand
                saved = Path(options.saved)
                if saved.suffix.lower() != ".npy" or not saved.is_file():
                    raise ConversionError("Choose a saved PenGPT hand (.npy).")
                vector, temperature, _ = read_hand(saved)
                recipe = (vector, temperature, options.seed)
            elif options.hand_file:
                from threading import Event
                from pengpt_photo import load_reference
                vector, temperature, _ = load_reference(options.hand_file, Event(), lambda message: None)
                recipe = (vector, temperature, options.seed)
            rendered = HandwritingRenderer(working, list(sources)).render(
                recipe, preload=options.preset if options.preload else None
            )
        if options.preview_only:
            result = json.dumps(rendered, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        else:
            for words, (source, previous) in zip(rendered, sources.values()):
                if words:
                    remove_previous(source, previous)
                    add_handwriting(source, previous, words, used_ids)
            result = etree.tostring(document, encoding="utf-8", xml_declaration=True)
        if options.output is None:
            sys.stdout.buffer.write(result)
        else:
            Path(options.output).write_bytes(result)
    except (ConversionError, SamplingError, OSError, etree.XMLSyntaxError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
