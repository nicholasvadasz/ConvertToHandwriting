"""Read the bundled InkSight checkpoint without changing the Python or Torch runtime."""

import math
import mmap
import struct
import zipfile
import zlib


def _entries(file):
    """Locate the uncompressed float16 arrays in the pinned InkSight NPZ."""
    import numpy as np

    entries = {}
    with zipfile.ZipFile(file) as archive:
        for item in archive.infolist():
            if (item.compress_type != zipfile.ZIP_STORED or item.flag_bits & 1
                    or not item.filename.endswith(".npy") or item.file_size != item.compress_size):
                raise ValueError("Unsupported weight archive")
            file.seek(item.header_offset)
            header = file.read(30)
            if header[:4] != b"PK\x03\x04":
                raise ValueError("Invalid local header")
            name, extra = struct.unpack_from("<HH", header, 26)
            file.seek(name + extra, 1)
            start = file.tell()
            if np.lib.format.read_magic(file) != (1, 0):
                raise ValueError("Unsupported NPY header")
            shape, order, dtype = np.lib.format.read_array_header_1_0(file)
            end = start + item.file_size
            if (dtype != np.dtype("<f2") or order or any(n < 0 for n in shape)
                    or file.tell() + 2 * math.prod(shape) != end):
                raise ValueError("Unexpected weight layout")
            entries[item.filename[:-4]] = (shape, file.tell(), start, end, item.CRC)
    return entries


def mapped_bf16(path):
    """Convert from mapped FP16 directly to owned BF16 tensors. No pickle or extraction."""
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import torch

    def verify(entry):
        # ZipFile normally verifies these checksums on read. Overlap that work
        # with the tensor conversions instead of copying through ZipExtFile.
        _, _, start, end, checksum = entry
        with memoryview(mapping) as view:
            if zlib.crc32(view[start:end]) != checksum:
                raise zipfile.BadZipFile("InkSight checkpoint checksum mismatch")

    try:
        with open(path, "rb") as file:
            entries = _entries(file)
            with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as mapping:
                with ThreadPoolExecutor(max_workers=min(4, torch.get_num_threads())) as pool:
                    checks = [pool.submit(verify, entry) for entry in entries.values()]
                    weights = {
                        key: torch.from_numpy(np.ndarray(shape, dtype="<f2", buffer=mapping,
                                                         offset=offset)).to(torch.bfloat16)
                        for key, (shape, offset, *_) in entries.items()
                    }
                    for check in checks:
                        check.result()
                return weights
    except (OSError, ValueError, OverflowError, BufferError, EOFError, struct.error,
            zipfile.BadZipFile, MemoryError):
        # Compressed checkpoints and systems without mapping use NumPy.
        return None
