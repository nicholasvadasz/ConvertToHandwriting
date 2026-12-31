# _Convert to Handwriting_ for Inkscape

An extension to turn formatted text into editable SVG pen strokes with [Sam Greydanus's PenGPT](https://github.com/greydanus/pengpt)
handwriting model within Inkscape, a popular vector graphics editor for pen plotting. Inference runs on device and places black 1 px strokes
using Inkscape's first party text layout.

![Convert to Handwriting preview of The only real test of intelligence is if you get what you want out of life.](docs/preview.png)

## Install

Choose one extension ZIP. All builds include PenGPT, four presets,
1,192 writer IDs and saved hands. To [match handwriting from an image](#match-handwriting-from-an-image)
inside Inkscape, choose the build for your computer.

| Download | What it includes |
| --- | --- |
| **Apple Silicon** · `-macos-arm64.zip` | Image matching on macOS 14+ with the native Inkscape 1.4.4 app. Uses its bundled Python 3.10. No Terminal setup. |
| **Windows** · `-windows-x64.zip` | Image matching on native x64 Windows with x64 Inkscape. Includes a private runtime and native CPU acceleration. |
| **Universal** · no platform suffix | Presets, custom IDs and previously saved hands on Windows, macOS or Linux. The 5.9 MB ZIP omits image recognition. |
| **Photo kit** · `-photo-kit.zip` | Image matching on glibc Linux x86-64 or ARM64, or Apple Silicon with a [separate Python 3.12 environment](docs/photo-kit.txt). |

See [Releases](https://github.com/nicholasvadasz/ConvertToHandwriting/releases)
for published packages. Each ZIP installs the same menu item.

1. If upgrading from an earlier version, including Portable or Basic, move the old
   `pengpt_handwriting` folder out of User extensions first to keep a backup.
2. On **macOS**, unzip the download and open **Inkscape → Preferences →
   System → User extensions → Open**. Copy the entire `pengpt_handwriting`
   folder there. This works even when Manage Extensions won't open.
   On Windows and Linux, use **Extensions → Manage Extensions** and select the
   local ZIP on the second tab, or use **Edit → Preferences → System** to
   find the User extensions folder.
3. Restart Inkscape.

### How the preview opens

On macOS, the extension uses GTK 3 for the preview and file browser.
Opening a file leaves the preview's event loop running. The extension skips
Tcl/Tk and handles Inkscape builds missing `GioUnix.DesktopAppInfo`.
No changes to Inkscape.app are required.
If you enabled the built-in form in an earlier release, use the new folder's
`pengpt_convert.inx` to restore the interactive preview.

On Windows and Linux the extension tries Tk first and switches to GTK if
Tkinter is missing or the window can't open. Both dialogs share a renderer,
the preview cache, and the same Apply behavior. GTK can still convert text
without the Cairo drawing bindings, though the preview image needs them.

If the preview can't open a window, close Inkscape. In the installed
`pengpt_handwriting` folder, replace the contents of `pengpt_convert.inx`
with the contents of `inkscape-controls.txt` and restart Inkscape. This enables
Inkscape's built-in controls and Live Preview for presets, custom writer IDs
and saved hands. Reinstalling the ZIP restores automatic selection.

The [portability workflow](.github/workflows/portability.yml) checks the
packaged renderer on Windows, Linux and macOS. Linux and macOS jobs also
open the preview and file browser, cancel and reopen it, recover from
invalid files, load a saved hand, export it and apply the result.
See [test runs](https://github.com/nicholasvadasz/ConvertToHandwriting/actions)
for results by operating system and architecture.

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

### Match handwriting from an image

1. Select the text or text group you want to convert. If you already
   have an embedded handwriting image on the canvas, Shift-click that
   image too. Select the image itself, even if it's inside a group.
2. Open **Extensions → Text → Convert to Handwriting**. The selected
   image starts a preview automatically. To use an image on disk instead,
   click **Choose image…**. Linked images need their original file.
3. Check the preview, then click **Apply**. The text becomes editable pen
   strokes. Your source image stays in place. No intermediate file is required.

To try just an image, select it by itself and open the extension. The
preview shows a sample sentence without adding anything to your document.
**Save hand…** optionally exports the style to a small `.npy` file for reuse.

Use a straight-on photo of a few lines of dark handwriting on plain paper.
Leave a margin around the words. JPEG, PNG, WebP, TIFF and BMP work.
InkSight reads and traces the image locally. PenGPT learns the style from
three to eight clear words. A difficult sample can take a minute or more.

### Open a saved hand

Choose a sample or **Custom Hand ID** to browse the built-in styles. These
work without a file. A saved hand is a small PenGPT `.npy` file that you
can reuse with different text or transfer to another computer.

1. If you don't have a file yet, download [Dense Print.npy](https://raw.githubusercontent.com/nicholasvadasz/ConvertToHandwriting/v1.2.4-rc.6/docs/Dense-Print.npy)
   to try it. It contains the built-in PenGPT style `slc6v`.
2. Select text in Inkscape and choose **Extensions → Text → Convert to Handwriting**.
3. Choose **Saved hand (.npy) → Open .npy…**. In a photo-enabled build, use
   **From image → Open .npy…**. Select the file and check the
   preview before clicking **Apply**.

On a Mac with the universal ZIP, you can also select the file in Finder,
press **⌥⌘C** to copy its path, paste it into the empty saved-hand preview
and press **Return**. Opening a file uses that style for this conversion.
It doesn't add a permanent entry to the dropdown.

Files produced by PenGPT's `hand.py` also work.

Use your own writing or a sample you have permission to use. The result is
an approximation. Clear, separated words in Latin script work best. Check
the preview for spelling and legibility. The photo stays on your computer
and is never embedded in the SVG. The local preview cache can reuse a recent
fit. Treat saved hands as personal files.

![The same sentence written in print and cursive from two handwriting photos](docs/photo-hands.png)

The extension wrote this sentence using the [NIST print sample](https://github.com/greydanus/pengpt/blob/2345402e36b941e5a08f12a62cc8ef81cbfb0022/static/sample_print.jpg)
and [Sara Teasdale letter](https://github.com/greydanus/pengpt/blob/2345402e36b941e5a08f12a62cc8ef81cbfb0022/static/sample.jpg)
from PenGPT’s public-domain examples.

### Layout and performance

The supported workflow is horizontal, left-to-right text in the Latin script,
including SVG 2 wrapping and text inside nested groups. The extension keeps
the original text hidden in the SVG so the handwriting can be restyled.
Review generated words for legibility. To share a paths-only file, remove the
hidden text in a copy of the SVG.

The extension measures text once, keeps PenGPT loaded, and caches previews.
A native CPU decoder speeds up new renders on supported Windows PCs.

On a Ryzen 7 8845HS, a 17-word sample went from about **6 s to 2.6 s** for
the first preview and **2.6 s to 0.7 s** when switching to an uncached custom
hand. These timings cover rendering with a known hand.

On the same Ryzen, the full Windows build took **10.7–11.6 seconds** to show
a four-word preview from the two example photos with a fresh worker and an
empty photo cache. Loading starts while you choose a file. Once loaded,
a new photo took **7.9–8.6 seconds**. The worker keeps the models in memory
until you close the dialog. Choosing the same photo again can skip fitting.

The fast pass uses BF16 on compatible CPUs, traces up to ten words in two views,
and stops scoring text tokens once all active words reach the drawing
stage. It drops unfinished traces. If too few words pass the quality checks,
it retries in full precision with up to sixteen words and a longer tracing
budget. Other CPUs use full precision directly. The fitted hand can vary
slightly between decoders. Saved hands skip this step entirely.

## Develop and test

The extension's entry point handles selection and SVG changes. Layout
measurement, style presets, sampling, path generation, and the dialog live
in separate modules under `extension/pengpt_handwriting`. Add a preset in
`pengpt_presets.py`. Both decoders use the same writer IDs and sampling loop.

From the repository root on Windows, using the included checkpoint:

```powershell
$python = 'C:\Program Files\Inkscape\bin\python.exe'
& $python .\tests\check_extension.py
& $python .\tests\check_photo.py --dialog
& $python .\tests\check_dialogs.py
& $python .\tests\check_giounix.py
& $python .\benchmarks\compare_decode.py
```

Set `PENGPT_BACKEND=numpy` to use the reference decoder for an extension run.
Build the platform-neutral Inkscape gallery ZIP with the following command.

```powershell
& $python .\tools\build_release.py .\dist\ConvertToHandwriting.zip --gallery
& $python .\tests\check_portable.py .\dist\ConvertToHandwriting.zip
& $python .\tests\check_install.py .\dist\ConvertToHandwriting.zip
```

The gallery build uses NumPy on all systems. CPU dispatch checks the Windows
process and host architecture before it loads the x64 feature probe. Emulated,
32-bit and unknown machines skip the native decoders. Every install ZIP includes the
pinned checkpoint. The builder verifies its SHA-256 and produces checksums for
the ZIP. See the [Inkscape submission guide](https://inkscape.gitlab.io/extensions/documentation/authors/submit.html) for packaging
and review details.

### Build or test photo support

For the full Windows x64 ZIP, install Zig 0.15.2 and [uv](https://docs.astral.sh/uv/) on the
build machine. Start in a clean runtime directory. The preparation step fetches
the InkSight weights, vocabulary, portable CPython and CPU packages. It verifies
the model files and Python archive against pinned SHA-256 digests.

```powershell
$env:PENGPT_PHOTO_RUNTIME = "$PWD\dist\photo-runtime"
& $python .\tools\prepare_photo.py $env:PENGPT_PHOTO_RUNTIME --windows-x64
$vendor = '.\extension\pengpt_handwriting\pengpt_vendor'
zig cc "$vendor\cpu_features.c" -target x86_64-windows-gnu -march=x86_64 -O3 -s -shared -o "$vendor\pengpt_cpu_win_x64.dll"
zig cc "$vendor\decoder.c" -target x86_64-windows-gnu -march=x86_64 -mavx2 -mfma -O3 -s -shared -o "$vendor\pengpt_decoder_win_x64.dll"
zig cc "$vendor\inksight_cpu.c" -target x86_64-windows-gnu -march=x86_64 -mevex512 -mavx512f -mavx512bw -mavx512vl -mavx512bf16 -mavx512dq -mfma -fopenmp -O3 -fno-math-errno -c -o .\dist\inksight.o
zig dlltool -m i386:x86-64 -d .\tools\libiomp5md.def -l .\dist\omp.lib
zig cc -target x86_64-windows-gnu -O3 -s -shared .\dist\inksight.o .\dist\omp.lib -o "$vendor\inksight_bf16_win_x64.dll"
& $python .\tests\check_photo.py --dialog --photo .\sample.jpg
& $python .\tools\build_release.py .\dist\ConvertToHandwriting-windows-x64.zip --cpu-probe "$vendor\pengpt_cpu_win_x64.dll" --decoder "$vendor\pengpt_decoder_win_x64.dll" --photo-runtime $env:PENGPT_PHOTO_RUNTIME --photo-decoder "$vendor\inksight_bf16_win_x64.dll"
& $python .\tests\check_packages.py .\dist\ConvertToHandwriting.zip .\dist\ConvertToHandwriting-windows-x64.zip
& $python .\tests\check_install.py .\dist\ConvertToHandwriting.zip .\dist\ConvertToHandwriting-windows-x64.zip
```

The Windows builder generates standard Python bytecode caches alongside the
unchanged dependency sources. CPython validates each cache against its source.
The worker locates words while loading InkSight and converts memory-mapped
weights directly to BF16 on compatible CPUs. To check the installed runtime,
run `tests/check_photo_startup.py` with `photo-runtime/python/python.exe -IB`
from an extracted full ZIP. The install check exercises the Extension Manager
ZIP installer in temporary profiles with the Windows Inkscape 1.4.4 build.
To test all three installers, append the photo kit ZIP to the two ZIP paths
in the `check_install.py` command above.

The optional native decoder uses AVX-512 BF16 instructions and the OpenMP
runtime included with PyTorch. Omit the last three Zig commands and
`--photo-decoder` to use PyTorch alone. Set `PENGPT_PHOTO_BACKEND=bf16` to
disable the native DLL or `PENGPT_PHOTO_BACKEND=fp32` to force the full
pass. The default is `auto`. On a supported Windows machine, compare
decoder states and time uncached imports with the commands below.

```powershell
& "$env:PENGPT_PHOTO_RUNTIME\python\python.exe" -IB .\tests\check_inksight.py "$env:PENGPT_PHOTO_RUNTIME\inksight"
& $python .\benchmarks\compare_photo.py .\sample.jpg --backend auto --backend bf16
& $python .\benchmarks\compare_photo.py .\sample.jpg --backend auto --warm --repeat 3
```

Supply your own sample photo for the optional end-to-end test. The worker
uses `photo-runtime` inside the installed extension unless the environment
variable above points elsewhere. Only the photo worker imports PyTorch.
For a command-line conversion, pass `--hand-file` with a photo or saved
`.npy` file to `pengpt_handwriting.py`.

To build the experimental photo kit from the repository, use the following
commands. Its Python packages are installed on the target machine as described
in [photo-kit.txt](docs/photo-kit.txt). The gallery ZIP omits the photo worker,
so installing a virtual environment inside the gallery ZIP alone will not enable photos.

```sh
python3.12 tools/prepare_photo.py dist/runtime
python3.12 tools/build_release.py dist/ConvertToHandwriting-photo-kit.zip --photo-kit dist/runtime/inksight
```

To package the Apple Silicon extension with its Python dependencies, start
with a fresh destination directory. Run the following on a build machine
with uv. The ZIP uses the official app's Python ABI. The private wheels
load only in a separate worker process.

```sh
python3.12 tools/prepare_photo.py dist/runtime
uv pip install --target dist/mac-packages --python-version 3.10 --python-platform aarch64-apple-darwin --only-binary :all: -r tools/photo-requirements-mac.txt
python3.12 tools/build_release.py dist/ConvertToHandwriting-macos-arm64.zip --photo-kit dist/runtime/inksight --mac-packages dist/mac-packages
```

## License and credits

The extension code is licensed under [Apache-2.0](LICENSE). It incorporates
modified [PenGPT inference code](https://github.com/greydanus/pengpt/tree/1f53c20efb2d652c7bba2e7ed80ccfcbdcb6c72c/inference)
by Sam Greydanus, with the upstream license and modification notice retained.
See [NOTICE](NOTICE) and the [PenGPT project](https://github.com/greydanus/pengpt).
The bundled `hand.npz` is unchanged from the original PenGPT release. This
distribution follows Apache-2.0 attribution and notice requirements.
[PenGPT model release](https://github.com/greydanus/pengpt/releases/tag/models-2026-11-16).

The photo worker adapts [PenGPT's photo fitting and tracing code](https://github.com/greydanus/pengpt/tree/2345402e36b941e5a08f12a62cc8ef81cbfb0022/inference)
and uses [Google's InkSight](https://huggingface.co/Derendering/InkSight-Small-p)
for both reading and tracing. It requires no cloud account or API key.
The Windows ZIP retains the licenses of Python and the bundled packages.
