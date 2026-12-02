# _Convert to Handwriting_ for Inkscape

An extension to turn formatted text into editable SVG pen strokes with [Sam Greydanus's PenGPT](https://github.com/greydanus/pengpt)
handwriting model within Inkscape, a popular vector graphics editor for pen plotting. Inference runs on device and places black 1 px strokes
using Inkscape's first party text layout.

![Convert to Handwriting preview of The only real test of intelligence is if you get what you want out of life.](docs/preview.png)

## Install

Tested on **Inkscape 1.4.4 for Windows x64** with its bundled Python, NumPy, and
Tkinter. Other installations need NumPy and Tkinter in the Python used by
Inkscape. The NumPy decoder is available when the Windows accelerator cannot
run.

1. Download the versioned extension ZIP from the project's Releases page.
2. In Inkscape, open **Extensions → Manage Extensions** and install the ZIP
   from the local file button on the second tab. You can also extract the
   `pengpt_handwriting` folder directly into **User extensions**, listed under
   **Edit → Preferences → System**.
3. Restart Inkscape.

The ZIP includes the PenGPT handwriting checkpoint, so the extension runs
offline as soon as it is installed.

## Use

1. Format a text object or a wrapping text box in Inkscape. With the Selector,
   select the text or a parent group containing one or more text objects.
2. Open **Extensions → Text → Convert to Handwriting**. Click a sample or use
   the style dropdown. Hover over the preview to magnify the strokes.
3. Click **Apply** to insert the previewed paths. To try another hand later,
   select the handwriting or its parent group and open the extension again.

The 4 presets were picked arbitrarily from the writer list as good bases to work off of:

| Preset | Writer ID |
| --- | --- |
| Simple Print | `qap4n` |
| Dense Print | `slc6v` |
| Basic Cursive | `z5mpi` |
| Intense Cursive | `7e381` |

Choose **Custom Hand ID** to search the writer list. Variation zero selects
the most likely strokes. Raise variation and change the seed to explore
another rendering. The [PenGPT demo](https://greydanus.github.io/pengpt/) is a
place to browse hands.

The supported workflow is horizontal, left-to-right text in the Latin script,
including SVG 2 wrapping and text inside nested groups. The extension keeps
the original text hidden in the SVG so the handwriting can be restyled.
Review generated words for legibility. To share a paths-only file, remove the
hidden text in a copy of the SVG.

The extension measures text once, keeps PenGPT loaded, and caches previews.
A native CPU decoder speeds up new renders on supported Windows PCs.

On a Ryzen 7 8845HS, a 17-word sample went from about **6 s to 2.6 s** for
the first preview and **2.6 s to 0.7 s** when switching to an uncached custom
hand.

## Develop and test

The extension's entry point handles selection and SVG changes. Layout
measurement, style presets, sampling, path generation, and the dialog live
in separate modules under `extension/pengpt_handwriting`. Add a preset in
`pengpt_presets.py`. Both decoders use the same writer IDs and sampling loop.

From the repository root on Windows, using the included checkpoint:

```powershell
$python = 'C:\Program Files\Inkscape\bin\python.exe'
& $python .\tests\check_extension.py
& $python .\benchmarks\compare_decode.py
```

Set `PENGPT_BACKEND=numpy` to use the reference decoder for an extension run.
Build the optional Windows DLL with Zig 0.15.2:

```powershell
$vendor = '.\extension\pengpt_handwriting\pengpt_vendor'
zig cc "$vendor\decoder.c" -target x86_64-windows-gnu -march=x86_64 -mavx2 -mfma -O3 -s -shared -o "$vendor\pengpt_decoder_win_x64.dll"
& $python .\tools\build_release.py .\dist\inkscape-pengpt-1.1.3.zip --decoder "$vendor\pengpt_decoder_win_x64.dll"
```

Omit `--decoder` to use NumPy on all systems. Every install ZIP includes the
pinned checkpoint. The builder verifies its SHA-256 and produces checksums for
the ZIP. See the [Inkscape submission guide](https://inkscape.gitlab.io/extensions/documentation/authors/submit.html) for packaging
and review details.

## License and credits

The extension code is licensed under [Apache-2.0](LICENSE). It incorporates
modified [PenGPT inference code](https://github.com/greydanus/pengpt/tree/1f53c20efb2d652c7bba2e7ed80ccfcbdcb6c72c/inference)
by Sam Greydanus, with the upstream license and modification notice retained.
See [NOTICE](NOTICE) and the [PenGPT project](https://github.com/greydanus/pengpt).
The bundled `hand.npz` is unchanged from the original PenGPT release. This
distribution follows Apache-2.0 attribution and notice requirements.
[PenGPT model release](https://github.com/greydanus/pengpt/releases/tag/models-2026-11-16).
