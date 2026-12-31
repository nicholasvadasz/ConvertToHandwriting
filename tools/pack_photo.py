"""Build standard CPython bytecode alongside the source in the release ZIP."""

from importlib.util import cache_from_source
from pathlib import Path
import py_compile
import sys


def main():
    packages = Path(sys.executable).resolve().parents[1] / "packages"
    destination = Path(sys.argv[1])
    # Only cache dependencies used by a CPU fit. Do not modify the build
    # interpreter, hook imports or rewrite the original dependency files.
    import numpy
    import torch
    import sentencepiece
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from skimage.morphology import skeletonize
    from PIL import ImageOps, JpegImagePlugin, PngImagePlugin

    sources = {Path(m.__file__) for m in sys.modules.copy().values()
               if str(getattr(m, "__file__", "")).endswith(".py")}
    if not (packages / "torch" / "__init__.py") in sources:
        raise RuntimeError("Use the isolated Windows photo interpreter.")
    for path in sorted(sources):
        if not path.is_relative_to(packages):
            continue
        relative = path.relative_to(packages)
        output = destination / cache_from_source(str(relative))
        py_compile.compile(str(path), cfile=str(output), dfile=relative.as_posix(),
                           invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH, doraise=True)


if __name__ == "__main__":
    main()
