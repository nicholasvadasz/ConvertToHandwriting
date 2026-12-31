"""Measure selected text with the same Inkscape engine that draws it."""

from __future__ import annotations

import csv
from contextlib import contextmanager
import io
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path
from queue import Empty, SimpleQueue
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic

import inkex
from inkex.units import parse_unit
from lxml import etree

SVG = "{http://www.w3.org/2000/svg}"
ROLE = "{http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd}role"
XML = "{http://www.w3.org/XML/1998/namespace}"
WRAPPING = ("shape-inside", "inline-size", "shape-padding", "shape-margin", "shape-subtract")
METRIC_PAINT = {
    "fill": "black", "fill-opacity": "1", "stroke": "none", "opacity": "1",
    "filter": "none", "clip-path": "none", "mask": "none", "text-decoration": "none",
    "text-decoration-line": "none",
}
FONT_PROPERTIES = (
    "font-family", "font-weight", "font-style", "font-stretch", "font-variant",
    "font-feature-settings", "font-variation-settings", "-inkscape-font-specification",
    "font-kerning", "letter-spacing", "text-transform",
)


@dataclass
class Piece:
    id: str
    text: str
    font: dict
    size: float
    visible: bool


@dataclass
class Word:
    pieces: list[Piece] = field(default_factory=list)


@dataclass
class Placement:
    text: str
    x: float
    baseline: float
    width: float
    size: float


def load_svg(path):
    with path.open("rb") as file:
        return inkex.load_svg(file)


def find_inkscape():
    configured = os.getenv("INKSCAPE_COMMAND")
    if configured:
        return configured
    interpreter = Path(sys.executable)
    candidates = []
    if sys.platform == "win32":
        candidates.extend(interpreter.with_name(n) for n in ("inkscape.com", "inkscape.exe"))
    elif sys.platform == "darwin":
        # Standard, user-local, and renamed Inkscape.app bundles.
        for parent in interpreter.parents:
            if parent.name == "Contents" and parent.parent.suffix == ".app":
                candidates.append(parent / "MacOS" / "inkscape")
        for prefix in (Path("/Applications"), Path.home() / "Applications"):
            candidates.append(prefix / "Inkscape.app" / "Contents" / "MacOS" / "inkscape")
    elif os.getenv("APPDIR"):
        candidates.append(Path(os.environ["APPDIR"]) / "usr" / "bin" / "inkscape")
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which("inkscape")


def inkscape_command(profile_dir):
    executable = find_inkscape()
    if not executable:
        raise inkex.AbortExtension("Could not find the Inkscape executable to measure the paragraph.")
    env = os.environ.copy()
    env.update(INKSCAPE_PROFILE_DIR=str(profile_dir), SELF_CALL="true", LC_NUMERIC="C")
    return executable, env


def run_inkscape(profile_dir, *args):
    executable, env = inkscape_command(profile_dir)
    try:
        result = subprocess.run(
            [executable, *map(str, args)],
            env=env,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise inkex.AbortExtension(f"Inkscape could not measure the paragraph. {error}") from error
    if result.returncode:
        detail = result.stderr.strip().splitlines()
        raise inkex.AbortExtension(detail[-1] if detail else "Inkscape could not measure the paragraph.")
    return result.stdout


@contextmanager
def inkscape_shell(profile_dir, work):
    """Run the dependent export and query in one isolated Inkscape process."""
    executable, env = inkscape_command(profile_dir)
    with subprocess.Popen(
        [executable, "--shell"], cwd=work, env=env, stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        chunks = SimpleQueue()

        def read_output():
            try:
                while chunk := process.stdout.read1(16384):
                    chunks.put(chunk)
            except OSError:
                pass
            finally:
                chunks.put(b"")

        def read_prompt(timeout):
            deadline = monotonic() + timeout
            output = bytearray()
            try:
                while not output.endswith(b"\n> "):
                    chunk = chunks.get(timeout=max(0, deadline - monotonic()))
                    if not chunk:
                        raise OSError("Inkscape shell closed before returning a result.")
                    output.extend(chunk)
            except Empty as error:
                raise TimeoutError("Inkscape shell did not return a prompt.") from error
            return output.decode("utf-8", errors="replace")

        def action(command):
            process.stdin.write(command.encode("ascii") + b"\n")
            process.stdin.flush()
            return read_prompt(12)

        reader = Thread(target=read_output, daemon=True)
        reader.start()
        try:
            read_prompt(6)
            yield action
        finally:
            if process.poll() is None:
                try:
                    process.stdin.write(b"quit\n")
                    process.stdin.flush()
                    process.wait(timeout=0.4)
                except (OSError, subprocess.TimeoutExpired):
                    process.kill()
                    process.wait()
            reader.join()


def has_wrapping(element):
    style = element.specified_style()
    return (
        style.get("shape-inside", "none") != "none"
        or style.get("inline-size", "auto") not in ("0", "0px", "auto", "none")
    )


def font_size(element, cache):
    if element in cache:
        return cache[element]
    value = element.cascaded_style().get("font-size", "inherit")
    parent = element.getparent()
    parent_size = font_size(parent, cache) if isinstance(parent, inkex.BaseElement) else 16
    named = {"xx-small": 9, "x-small": 10, "small": 13, "medium": 16,
             "large": 18, "x-large": 24, "xx-large": 32}
    if value in named:
        size = named[value]
    elif value in ("inherit", "unset"):
        size = parent_size
    elif value in ("larger", "smaller"):
        size = parent_size * (1.2 if value == "larger" else 1 / 1.2)
    else:
        parsed = parse_unit(value)
        if parsed is None:
            raise inkex.AbortExtension(f"Unsupported font size: {value}")
        number, unit = parsed
        if unit in ("%", "em", "ex"):
            size = parent_size * number * {"%": 0.01, "em": 1, "ex": 0.5}[unit]
        else:
            size = element.to_dimensionless(value)
    cache[element] = size
    return size


def add_probe(probe, source, identifiers, wrapped, shape_inside):
    """Wrap word fragments in measuring spans while keeping the SVG text flow."""
    words = []
    size_cache = {}
    pending = None

    def append_text(target, value, font, size, visible, preserve):
        nonlocal pending
        for match in re.finditer(r"\s+|\S+", value or ""):
            fragment = match.group()
            if fragment.isspace():
                # Splitting a normal text run at word boundaries leaves a whitespace-only
                # tail. Inkscape drops it unless xml:space is preserved. Keep the single
                # collapsed space in this unwrapped measuring copy, never in the SVG.
                if (not preserve and pending is not None and match.end() < len(value)
                        and not fragment.strip(" \t\r\n")):
                    fragment = "\u00a0"
                pending = None
                if len(target):
                    target[-1].tail = (target[-1].tail or "") + fragment
                else:
                    target.text = (target.text or "") + fragment
                continue
            if pending is None:
                pending = Word()
                words.append(pending)
            piece = Piece(f"word{next(identifiers)}", fragment, font, size, visible)
            pending.pieces.append(piece)
            target.add(inkex.Tspan(id=piece.id)).text = fragment

    def copy_text(element, root=False, preserve=False):
        nonlocal pending
        local = element.cascaded_style()
        computed = dict(element.specified_style())
        if local.get("display") == "none":
            return None
        if computed.get("writing-mode", "horizontal-tb") not in ("lr-tb", "lr", "horizontal-tb"):
            raise inkex.AbortExtension("PenGPT supports horizontal text.")
        if computed.get("direction", "ltr") != "ltr":
            raise inkex.AbortExtension("PenGPT supports left-to-right text.")
        if not root and (element.get(ROLE) == "line" or element.get("y") is not None):
            pending = None
        size = font_size(element, size_cache)
        target = inkex.TextElement() if root else inkex.Tspan()
        for key in ("x", "y", "dx", "dy", "rotate", ROLE, XML + "space", XML + "lang"):
            value = element.get(key)
            if value is not None:
                target.set(key, value)
        style = computed.copy() if root else dict(local)
        for key in WRAPPING:
            style.pop(key, None)
        style.update(METRIC_PAINT, **{"font-size": str(size)})
        if root and wrapped and shape_inside:
            style["text-anchor"] = "start"
        target.style = style
        font = {key: computed[key] for key in FONT_PROPERTIES if key in computed}
        visible = computed.get("visibility", "visible") not in ("hidden", "collapse")
        preserve = element.get(XML + "space", "preserve" if preserve else "default") == "preserve"
        preserve = preserve or computed.get("white-space") in ("pre", "pre-wrap", "break-spaces")
        append_text(target, element.text, font, size, visible, preserve)
        for child in element:
            if child.tag == SVG + "tspan":
                span = copy_text(child, preserve=preserve)
                if span is not None:
                    target.add(span)
            elif child.tag not in (SVG + "title", SVG + "desc", SVG + "metadata") and isinstance(child.tag, str):
                raise inkex.AbortExtension("Select a normal text object or an SVG 2 text box.")
            append_text(target, child.tail, font, size, visible, preserve)
        if not root and (element.get(ROLE) == "line" or element.get("y") is not None):
            pending = None
        return target

    target = copy_text(source, root=True)
    if target is None:
        return []
    probe.add(target)
    for word in words:
        for piece in word.pieces:
            reference = inkex.TextElement(id=f"ref{piece.id}", x="0", y="0")
            reference.style = piece.font
            reference.style["font-size"] = str(piece.size)
            reference.set(XML + "space", "preserve")
            reference.text = piece.text
            probe.add(reference)
    return words


def read_boxes(stdout):
    boxes = {}
    for row in csv.reader(io.StringIO(stdout)):
        if len(row) == 5 and row[0].startswith(("word", "refword")):
            boxes[row[0]] = tuple(map(float, row[1:]))
    return boxes


def placements(words, boxes):
    result = []
    for word in words:
        visible = [piece for piece in word.pieces if piece.visible and piece.id in boxes]
        if not visible:
            continue
        piece = next((item for item in visible if f"ref{item.id}" in boxes), None)
        if piece is None:
            continue
        baseline = boxes[piece.id][1] - boxes[f"ref{piece.id}"][1]
        left = min(boxes[item.id][0] for item in visible)
        right = max(boxes[item.id][0] + boxes[item.id][2] for item in visible)
        if right > left and piece.size > 0:
            text = "".join(fragment.text for fragment in visible)
            result.append(Placement(text, left, baseline, right - left, piece.size))
    return result


def measure(document, source_ids):
    """Get word bounds and baselines in each source object's local coordinates."""
    root = document.getroot()
    sources = [root.getElementById(id_) for id_ in source_ids]
    displayed = [
        all(element.cascaded_style().get("display") != "none" for element in (source, *source.iterancestors()))
        for source in sources
    ]
    eligible = [source for source, visible in zip(sources, displayed) if visible]
    if not eligible:
        return [[] for _ in sources]
    # One CSS pixel per user unit. Keep the original viewport span for SVG percentages.
    viewbox = root.get_viewbox()
    width = viewbox[2] if viewbox and viewbox[2] > 0 else root.viewport_width
    height = viewbox[3] if viewbox and viewbox[3] > 0 else root.viewport_height
    with TemporaryDirectory(prefix="inkscape-pengpt-") as temp:
        work = Path(temp)
        profile = work / "profile"
        profile.mkdir()
        (profile / "preferences.xml").write_text(
            '<inkscape><group id="options"><group id="svgexport" text_insertfallback="1"/>'
            '</group></inkscape>', encoding="utf-8"
        )
        wrapped = [has_wrapping(source) for source in eligible]
        if any(wrapped):
            document.write(str(work / "input.svg"), encoding="utf-8", xml_declaration=True)
            try:
                with inkscape_shell(profile, work) as action:
                    measured = measure_words(eligible, wrapped, width, height, work, profile, action)
            except OSError:
                (work / "fallback.svg").unlink(missing_ok=True)
                measured = measure_words(eligible, wrapped, width, height, work, profile)
        else:
            measured = measure_words(eligible, wrapped, width, height, work, profile)
    results = iter(measured)
    return [next(results) if visible else [] for visible in displayed]


def measure_words(sources, wrapped_sources, width, height, work, profile, action=None):
    fallback = None
    if any(wrapped_sources):
        fallback_svg = work / "fallback.svg"
        if action is None:
            run_inkscape(profile, work / "input.svg", "--export-plain-svg", f"--export-filename={fallback_svg}")
        else:
            action("file-open:input.svg;export-plain-svg;export-filename:fallback.svg;export-do")
        if not fallback_svg.is_file():
            if action is not None:
                raise OSError("Inkscape shell did not export the wrapped text layout.")
            raise inkex.AbortExtension("Inkscape did not export the wrapped text layout.")
        fallback = load_svg(fallback_svg).getroot()
    probe = inkex.SvgDocumentElement()
    probe.set("width", str(width))
    probe.set("height", str(height))
    identifiers = count()
    word_lists = []
    for source, wrapped in zip(sources, wrapped_sources):
        measured = fallback.getElementById(source.get("id")) if wrapped else source
        shape = source.specified_style().get("shape-inside", "none") != "none"
        if measured is None:
            raise inkex.AbortExtension("Inkscape omitted a selected text object from its layout export.")
        word_lists.append(add_probe(probe, measured, identifiers, wrapped, shape))
    probe_svg = work / "words.svg"
    probe_svg.write_bytes(etree.tostring(probe, encoding="utf-8", xml_declaration=True))
    output = run_inkscape(profile, probe_svg, "--query-all") if action is None else action("file-open:words.svg;query-all")
    boxes = read_boxes(output)
    if action is not None and not boxes and any(word_lists):
        raise OSError("Inkscape shell did not return the word measurements.")
    return [placements(words, boxes) for words in word_lists]
