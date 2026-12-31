#!/bin/bash
# Run in a disposable macOS runner with the Python, GTK and Inkex shipped by Inkscape.
set -euo pipefail
arch=$(uname -m)
case "$arch" in
  arm64)  sha=eacca94ab01e59467cdd5452a2867c3734450f9a4cfb3346956cc9b07f34f3f1 ;;
  x86_64) sha=17ff9f49b60115237cad9b60605950e26b11b04600e726a4513224aa373aee11 ;;
  *) exit 1 ;;
esac
workspace=$(mktemp -d)
curl --retry 3 -fLsS "https://media.inkscape.org/dl/resources/file/Inkscape-1.4.4_${arch}.dmg" -o "$workspace/app.dmg"
echo "$sha  $workspace/app.dmg" | shasum -a 256 --check
hdiutil attach -readonly -nobrowse -mountpoint "$workspace/volume" "$workspace/app.dmg"
trap 'hdiutil detach "$workspace/volume"' EXIT
app="$workspace/volume/Inkscape.app/Contents"
res="$app/Resources"
py="$app/Frameworks/Python.framework/Versions/Current"
ls "$app/MacOS" "$py/bin"
export INKSCAPE_COMMAND="$app/MacOS/inkscape"
export PATH="$app/MacOS:$res/bin:$PATH"
export PYTHONPATH="$res/share/inkscape/extensions:$res/lib/python3.10/site-packages"
export GI_TYPELIB_PATH="$res/lib/girepository-1.0"
export GSETTINGS_SCHEMA_DIR="$res/share/glib-2.0/schemas"
export XDG_DATA_DIRS="$res/share"
export DYLD_FALLBACK_LIBRARY_PATH="$res/lib:$app/Frameworks:/usr/lib"
python -m zipfile -e universal.zip "$workspace/installed"
"$py/bin/python3" -B tests/check_dialogs.py --extension "$workspace/installed/pengpt_handwriting"
