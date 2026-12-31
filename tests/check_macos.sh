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
ditto "$workspace/volume/Inkscape.app" "$workspace/Inkscape.app"
hdiutil detach "$workspace/volume"
app="$workspace/Inkscape.app/Contents"
res="$app/Resources"
py="$app/Frameworks/Python.framework/Versions/Current"
ls -l "$app/MacOS"
find "$res" -name python3
python -m zipfile -e universal.zip "$workspace/installed"
python -m zipfile -e neural.zip "$workspace/neural"
if [[ -n "${PENGPT_MAC_ZIP:-}" ]]; then
  python -m zipfile -e "$PENGPT_MAC_ZIP" "$workspace/with photos"
fi
export INKSCAPE_COMMAND="$app/MacOS/inkscape"
export PATH="$app/MacOS:$res/bin:$PATH"
export PYTHONPATH="$res/share/inkscape/extensions:$res/lib/python3.10/site-packages"
export GI_TYPELIB_PATH="$res/lib/girepository-1.0"
export GSETTINGS_SCHEMA_DIR="$res/share/glib-2.0/schemas"
export XDG_DATA_DIRS="$res/share"
export PENGPT_TEST_GUI=1
export DYLD_LIBRARY_PATH="$res/lib"
for python_bin in "$app/MacOS/python3" "$res/bin/python3" "$py/bin/python3"; do
  if [[ -x "$python_bin" ]]; then
    echo "Testing $python_bin"
    "$python_bin" -B -u tests/check_dialogs.py --extension "$workspace/installed/pengpt_handwriting"
    neural="$workspace/neural/pengpt_handwriting"
    "$python_bin" -B -u tests/check_neural.py --extension "$neural"
    "$python_bin" -B -u tests/check_dialogs.py --extension "$neural"
    "$python_bin" -B -u tests/check_image_flow.py --extension "$neural"
    if [[ -n "${PENGPT_MAC_ZIP:-}" ]]; then
      "$python_bin" -B -u tests/check_image_flow.py --extension "$workspace/with photos/pengpt_handwriting"
    fi
    exit 0
  fi
done
exit 1
