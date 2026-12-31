"""Check fast CPU startup with the Python in an extracted Windows release."""

import importlib.util
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch


RUNTIME = Path(sys.executable).resolve().parents[1]
sys.path.insert(0, str(RUNTIME.parent))
import pengpt_photo_startup as startup
import pengpt_photo_worker as worker
from pengpt_cpu import AVX2_FMA, AVX512_BF16


def main():
    assert not (RUNTIME / "photo-startup.bin").exists()
    import numpy as np
    import torch
    from pengpt_vendor import photo_fit  # noqa: F401
    import pengpt_inksight

    for module in (torch, np):
        assert Path(module.__file__).is_relative_to(RUNTIME / "packages")
        cache = Path(importlib.util.cache_from_source(module.__file__))
        with cache.open("rb") as stream:
            assert stream.read(4) == importlib.util.MAGIC_NUMBER
            assert int.from_bytes(stream.read(4), "little") == 3  # checked hash
            assert stream.read(8) == importlib.util.source_hash(Path(module.__file__).read_bytes())
    for flags in (0, AVX2_FMA):
        with patch.object(worker, "capabilities", return_value=flags):
            assert not worker.supports_bf16(torch)
        with patch.object(pengpt_inksight, "capabilities", return_value=flags):
            assert pengpt_inksight.native_decoder() is None
    if worker.capabilities() & AVX512_BF16:
        assert worker.supports_bf16(torch)
        assert pengpt_inksight.native_decoder() is not None

    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)

        checkpoint = tmp / "sample.npz"
        array = np.arange(24, dtype=np.float16).reshape(3, 8)
        np.savez(checkpoint, a=array)
        loaded = startup.mapped_bf16(checkpoint)
        assert torch.equal(loaded["a"], torch.from_numpy(array).bfloat16())
        with checkpoint.open("r+b") as f:
            offset = startup._entries(f)["a"][1]
            f.seek(offset)
            f.write(b"\xff")
        assert startup.mapped_bf16(checkpoint) is None
        np.savez_compressed(checkpoint, a=array)
        assert startup.mapped_bf16(checkpoint) is None
        np.savez(checkpoint, a=array.astype(np.float32))
        assert startup.mapped_bf16(checkpoint) is None
        with np.load(checkpoint, allow_pickle=False) as normal:
            assert np.array_equal(normal["a"], array)
        print("Passed relocated imports, CPU selection, mapping and recovery checks.")


if __name__ == "__main__":
    main()
