# Inkscape gallery draft

## Listing

**Convert to Handwriting**

Convert selected text, including text in nested groups, into editable SVG pen
strokes. Preview four built-in handwriting styles or choose from 1,192 PenGPT
writer IDs. The extension uses Inkscape's text measurements to preserve layout
and applies fixed black strokes. Inference runs offline with the bundled
PenGPT handwriting checkpoint.

Tested with Inkscape 1.4.4 on Windows x64. The extension is Apache-2.0 and uses
the PenGPT inference code by Sam Greydanus. The ZIP includes the unchanged
handwriting checkpoint and preserves the upstream Apache-2.0 license and
attribution. The attached icon and screenshot show the extension and its
preview. Add the public repository URL when it exists.

## Before uploading

- The complete ZIP was tested with the Inkscape 1.4.4 Extension Manager
  installer in a fresh Windows profile. It includes the checkpoint and the
  Windows x64 accelerator, with NumPy available as a fallback.
- Rebuild the upload ZIP if its contents change. The submission guide accepts a
  detached GnuPG signature or the ZIP's MD5 checksum in its verification field.
  For a signed release, use the key associated with the publisher's Inkscape
  profile. Retest the final upload ZIP in a fresh profile.
- Upload to the Extensions category with the tested Inkscape version, public
  repository URL, icon, screenshot, and verification value. Then request review
  in Inkscape's extensions chat.

[Submission guide](https://inkscape.gitlab.io/extensions/documentation/authors/submit.html) ·
[PenGPT checkpoint release](https://github.com/greydanus/pengpt/releases/tag/models-2026-11-16)
