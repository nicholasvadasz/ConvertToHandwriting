"""End-to-end checks using Inkscape and its Python dependencies."""

import os
from copy import deepcopy
from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import xml.etree.ElementTree as ET


PROJECT = Path(__file__).resolve().parents[1]
INX = Path(os.getenv("PENGPT_TEST_EXTENSION") or PROJECT / "extension" / "pengpt_handwriting").resolve()
FIXTURE = PROJECT / "tests" / "paragraph.svg"
SOURCE = "{https://github.com/greydanus/pengpt/inkscape}source"
PAIR = "{https://github.com/greydanus/pengpt/inkscape}pair"
NS = {"svg": "http://www.w3.org/2000/svg"}


def run(input_svg, output_svg, env, *options, expected_error=None):
    process = subprocess.run(
        [sys.executable, str(INX / "pengpt_handwriting.py"), *options,
         f"--output={output_svg}", str(input_svg)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        env=env, timeout=90,
    )
    if expected_error:
        assert expected_error in process.stderr, process.stderr
        assert not output_svg.exists()
        return None
    assert process.returncode == 0 and not process.stderr, process.stderr
    return ET.parse(output_svg).getroot()


def node(root, id_):
    return root.find(f".//*[@id='{id_}']")


def handwriting(root, id_):
    [group] = [item for item in root.iter() if item.get(SOURCE) == id_]
    return group


def cached_keys(work):
    [database] = work.glob("inkscape-pengpt-*/preview-*.sqlite3")
    with closing(sqlite3.connect(database)) as db:
        return {key for (key,) in db.execute("SELECT key FROM previews")}


def check_discovery():
    """Exercise app bundles and AppImages even on the Windows release machine."""
    import pengpt_layout as layout

    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=False):
        os.environ.pop("INKSCAPE_COMMAND", None)
        root = Path(tmp)
        bundle = root / "Renamed Inkscape.app" / "Contents"
        for name, python, binary in (
            ("darwin", bundle / "Resources/bin/python3", bundle / "MacOS/inkscape"),
            ("linux", root / "python3", root / "usr/bin/inkscape"),
            ("win32", root / "bin/python.exe", root / "bin/inkscape.com"),
        ):
            binary.parent.mkdir(parents=True, exist_ok=True)
            binary.touch(mode=0o755)
            os.environ["APPDIR"] = str(root)
            with patch.object(layout, "sys", SimpleNamespace(platform=name, executable=str(python))):
                assert layout.find_inkscape() == str(binary)
                with patch.dict(os.environ, {"INKSCAPE_COMMAND": "explicit-override"}):
                    assert layout.find_inkscape() == "explicit-override"


def main():
    inkscape = Path(sys.executable).resolve().parent.parent
    env = dict(os.environ)
    extensions = inkscape / "share" / "inkscape" / "extensions"
    if extensions.is_dir():
        env["PYTHONPATH"] = str(extensions) + os.pathsep + env.get("PYTHONPATH", "")
    default = inkscape / "bin" / "inkscape.com" if os.name == "nt" else shutil.which("inkscape")
    env.setdefault("INKSCAPE_COMMAND", str(default or ""))
    env["DOCUMENT_PATH"] = str(FIXTURE)
    assert Path(env["INKSCAPE_COMMAND"]).is_file(), "Set INKSCAPE_COMMAND to Inkscape's executable."
    sys.path.insert(0, str(INX))
    if extensions.is_dir():
        sys.path.append(str(extensions))
    check_discovery()
    from pengpt_presets import PRESETS

    inx = ET.parse(INX / "pengpt_convert.inx").getroot()
    schema = {"inx": "http://www.inkscape.org/namespace/inkscape/extension"}
    assert [(preset.name, preset.writer) for preset in PRESETS.values()] == [
        ("Simple Print", "qap4n"), ("Dense Print", "slc6v"),
        ("Basic Cursive", "z5mpi"), ("Intense Cursive", "7e381"),
    ]
    assert inx.find("inx:name", schema).text == "Convert to Handwriting…"
    menu = inx.find("inx:effect/inx:effects-menu/inx:submenu", schema)
    assert menu.attrib == {"name": "Text"} and len(menu) == 0
    assert {descriptor.name for descriptor in INX.glob("*.inx")} == {"pengpt_convert.inx"}
    effect = inx.find("inx:effect", schema)
    basic = inx.find("inx:param[@name='preset']", schema) is not None
    if basic:
        assert effect.get("needs-live-preview") == "true"
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            env.update(TEMP=temp, TMP=temp, TMPDIR=temp)
            params = ["--id=centered", "--writer=qap4n", "--temperature=0", "--seed=0"]
            from pengpt_sampling import open_model
            from pengpt_photo import save_hand
            saved = work / "Local hand.npy"
            model = open_model()
            save_hand(saved, (model.w["writer_emb.weight"][1], 0.0, 0))
            def render(name, *options):
                svg = run(FIXTURE, work / (name + ".svg"), env, *params, *options)
                paths = [path.get("d") for path in handwriting(svg, "centered")]
                assert paths and all(paths)
                return paths
            preset = render("preset", "--preset=simple-print", f"--saved={saved}")
            assert preset == render("custom", "--preset=custom", "--saved=")
            assert render("saved", "--preset=saved", f"--saved={saved}") == render("cli", f"--hand-file={saved}")
            run(FIXTURE, work / "missing.svg", env, *params, "--preset=saved", "--saved=",
                expected_error="Choose a saved PenGPT hand")
        print("Passed Basic controls and saved-hand conversion.")
        return
    assert inx.find("inx:param[@name='dialog']", schema).text == "true"
    assert effect.get("needs-live-preview") == "false" and effect.get("implements-custom-gui") == "true"
    assert (INX / "style-samples.png").is_file()
    hand_ids = set((INX / "hand-ids.txt").read_text(encoding="utf-8").splitlines())
    assert len(hand_ids) == 1192 and all(preset.writer in hand_ids for preset in PRESETS.values())
    from pengpt_dialog import DEMO_URL, PreviewDialog

    assert DEMO_URL == "https://greydanus.github.io/pengpt/"
    observed_values = []
    picker = SimpleNamespace(
        writer_ids=sorted(hand_ids),
        writer=SimpleNamespace(get=lambda: "slc6v"),
        writer_entry=SimpleNamespace(configure=lambda *, values: observed_values.append(values)),
    )
    PreviewDialog.filter_hands(picker)
    assert set(observed_values[-1]) == hand_ids
    picker.writer.get = lambda: "slc6"
    PreviewDialog.filter_hands(picker)
    assert "slc6v" in observed_values[-1] and "qap4n" not in observed_values[-1]
    with tempfile.TemporaryDirectory(prefix="pengpt-test-") as temp:
        work = Path(temp)
        env.update(TEMP=temp, TMP=temp, TMPDIR=temp)
        converted = work / "converted.svg"
        root = run(FIXTURE, converted, env, "--id=paragraph", "--id=centered")
        group = handwriting(root, "paragraph")
        assert "display:none" in node(root, "paragraph").get("style")
        assert group.get("transform") == "rotate(4)"
        assert list(node(root, "parent")) == [node(root, "paragraph"), group]
        labels = [word.get("aria-label") for word in group]
        assert " ".join(labels) == "First fancy red words and another line of text. Next line of words."
        assert all(word.tag == "{" + NS["svg"] + "}path" for word in group)
        ink_styles = {word.get("style") for word in group}
        assert len(ink_styles) == 1
        [ink] = ink_styles
        assert "stroke:#000!important" in ink and "stroke-width:1px!important" in ink
        assert "vector-effect:non-scaling-stroke" in ink

        def start_y(word):
            return float(word.get("d")[1:].split()[0].split(",")[1])

        def paths(group):
            return [path.get("d") for path in group.findall("svg:path", NS)]

        assert start_y(group[3]) > start_y(group[0]) + 15
        assert start_y(group[9]) > start_y(group[6]) + 15
        center = handwriting(root, "centered")
        delta = start_y(center[2]) - start_y(center[0])
        assert abs(delta - 25) < 1, f"Expected 25 px line spacing, got {delta}"
        assert 250 < float(center[0].get("d")[1:].split()[0].split(",")[0]) < 310

        grouped_preview = subprocess.run(
            [sys.executable, str(INX / "pengpt_handwriting.py"), "--id=outer", "--preview-only", str(FIXTURE)],
            env=env, check=True, capture_output=True, timeout=90,
        )
        assert [[path for _, path in words] for words in json.loads(grouped_preview.stdout)] == [
            paths(group), paths(center),
        ]
        grouped_svg = work / "grouped.svg"
        grouped = run(FIXTURE, grouped_svg, env, "--id=outer", "--id=parent", "--id=paragraph")
        assert {item.get(SOURCE) for item in grouped.iter() if item.get(SOURCE)} == {"paragraph", "centered"}
        assert list(node(grouped, "parent")) == [node(grouped, "paragraph"), handwriting(grouped, "paragraph")]
        outer = node(grouped, "outer")
        assert outer.get("transform") == "translate(8,5)"
        assert list(outer)[2:4] == [node(grouped, "centered"), handwriting(grouped, "centered")]
        assert outer[0].attrib == node(ET.parse(FIXTURE).getroot(), "decoration").attrib
        regenerated = run(grouped_svg, work / "grouped-again.svg", env, "--id=outer")
        for source_id in ("paragraph", "centered"):
            assert handwriting(regenerated, source_id).get("id") == handwriting(grouped, source_id).get("id")
            assert paths(handwriting(regenerated, source_id)) == paths(handwriting(grouped, source_id))

        # Inkscape remaps normal IDs and leaves extension metadata unchanged.
        for legacy in (False, True):
            original = ET.parse(grouped_svg).getroot()
            if legacy:
                for item in original.iter():
                    item.attrib.pop(PAIR, None)
            replica = deepcopy(node(original, "outer"))
            for item in replica.iter():
                if item.get("id"):
                    item.set("id", "copy-" + item.get("id"))
            original.append(replica)
            copied = work / f"copy-{legacy}.svg"
            ET.ElementTree(original).write(copied, encoding="utf-8")
            result = run(copied, work / f"restyled-copy-{legacy}.svg", env,
                         "--id=copy-outer", "--hand=dense-print")
            for source_id in ("paragraph", "centered"):
                old = handwriting(grouped, source_id)
                assert paths(handwriting(result, source_id)) == paths(old)
                new = handwriting(result, "copy-" + source_id)
                assert new.get("id") == "copy-" + old.get("id") and paths(new) != paths(old)

        original = ET.parse(grouped_svg).getroot()
        path_only = deepcopy(handwriting(original, "centered"))
        path_only.set("id", "paths-only")
        node(original, "outer").append(path_only)
        copied = work / "paths-only.svg"
        ET.ElementTree(original).write(copied, encoding="utf-8")
        run(copied, work / "unpaired.svg", env, "--id=paths-only", expected_error="no editable text in its group")

        hidden = work / "hidden-css.svg"
        hidden.write_text(FIXTURE.read_text(encoding="utf-8").replace(
            "</style>", " .hidden { display:none } .invisible { visibility:hidden }</style>"
        ).replace('<g display="none"><text id="hidden">Hidden text</text></g>',
                  '<g class="hidden"><text id="hidden">Hidden text</text></g>'
                  '<text id="invisible" class="invisible">Invisible text</text>'
                  '<text id="hidden-direct" class="hidden">Hidden text</text>'), encoding="utf-8")
        result = run(hidden, work / "visible-only.svg", env, "--id=outer")
        assert {item.get(SOURCE) for item in result.iter() if item.get(SOURCE)} == {"paragraph", "centered"}
        run(hidden, work / "hidden-only.svg", env, "--id=hidden-direct",
            expected_error="The selection has no visible words.")

        # A paint-only edit can reuse the finished SVG without loading Inkex.
        recolored = work / "recolored.svg"
        recolored.write_text(FIXTURE.read_text(encoding="utf-8").replace("#a52222", "#0044ff")
                             .replace("#222244", "#008844"), encoding="utf-8")
        keys_before = cached_keys(work)
        lightweight = dict(env, PYTHONPATH="")
        recolored_result = run(recolored, work / "recolored-ink.svg", lightweight,
                               "--id=paragraph", "--id=centered")
        assert cached_keys(work) == keys_before
        assert paths(handwriting(recolored_result, "paragraph")) == paths(group)
        assert "#008844" in node(recolored_result, "paragraph").get("style")

        group_id = group.get("id")
        root = ET.parse(converted).getroot()
        red_text = node(root, "paragraph").find("svg:tspan", NS)
        red_text.text = "brighter red"
        edited = work / "edited.svg"
        ET.ElementTree(root).write(edited, encoding="utf-8")
        root = run(edited, work / "regenerated.svg", env, f"--id={group_id}")
        new_group = handwriting(root, "paragraph")
        assert new_group.get("id") == group_id
        assert "display:none" in node(root, "paragraph").get("style")
        assert "display:none" not in (new_group.get("style") or "")
        assert new_group[1].get("aria-label") == "brighter"
        assert new_group[1].get("style") == ink

        recipe = PRESETS["intense-cursive"]
        preset = run(FIXTURE, work / "preset.svg", env, "--id=centered", "--hand=intense-cursive")
        keys_before = cached_keys(work)
        direct = run(FIXTURE, work / "custom.svg", lightweight, "--id=centered", "--preset=custom",
                     f"--writer={recipe.writer}", f"--temperature={recipe.temperature}", f"--seed={recipe.seed}")
        assert cached_keys(work) == keys_before

        preview_paths = paths(handwriting(preset, "centered"))
        assert preview_paths and preview_paths == paths(handwriting(direct, "centered"))
        assert preview_paths != paths(center)

        # Splitting an imported text node into probe spans must not swallow
        # the spaces between words when the SVG omitted xml:space.
        normal = work / "spaces.svg"
        normal.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="160">'
            '<g id="lines" style="font:38px Arial">'
            '<text id="implicit" x="40" y="70">The quick    brown fox</text>'
            '<text id="explicit" xml:space="preserve" x="40" y="70">The quick brown fox</text>'
            '</g></svg>', encoding="utf-8")
        spaced = run(normal, work / "spaces-out.svg", env, "--id=lines")
        assert paths(handwriting(spaced, "implicit")) == paths(handwriting(spaced, "explicit"))
        ready = subprocess.run(
            [sys.executable, str(INX / "pengpt_handwriting.py"), "--id=centered",
             "--preview-only", "--hand=intense-cursive", str(FIXTURE)],
            env=lightweight, check=True, capture_output=True,
        )
        assert [path for _, path in json.loads(ready.stdout)[0]] == preview_paths
        custom_options = ("--id=centered", "--hand=custom", "--writer=slc6v",
                          "--temperature=0.12", "--seed=21")
        custom = run(FIXTURE, work / "fresh-custom.svg", env, *custom_options)
        keys_before = cached_keys(work)
        repeat = run(FIXTURE, work / "cached-custom.svg", lightweight, *custom_options)
        assert cached_keys(work) == keys_before
        assert paths(handwriting(custom, "centered")) == paths(handwriting(repeat, "centered"))
        run(FIXTURE, work / "bad-writer.svg", env, "--id=centered", "--writer=bad-name",
            expected_error="Unknown PenGPT writer ID")
    print("Passed layout, group selection, duplicate restyling, hidden text, caching, and sampling.")


if __name__ == "__main__":
    main()
