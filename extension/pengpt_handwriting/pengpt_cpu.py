"""Check CPU and OS support before loading either optional Windows decoder."""

from functools import lru_cache
from pathlib import Path
import sys


AVX2_FMA = 1
AVX512_BF16 = 2


def _windows_machines():
    """Return process and native system machine codes, including under emulation."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    current = kernel.GetCurrentProcess
    current.argtypes = []
    current.restype = wintypes.HANDLE
    query = kernel.IsWow64Process2
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.USHORT), ctypes.POINTER(wintypes.USHORT)]
    query.restype = wintypes.BOOL
    process, native = wintypes.USHORT(), wintypes.USHORT()
    if not query(current(), ctypes.byref(process), ctypes.byref(native)):
        raise ctypes.WinError(ctypes.get_last_error())
    return process.value, native.value


@lru_cache(maxsize=1)
def windows_x64():
    # A 64-bit Python alone cannot distinguish ARM64 and x86-64. Do not
    # even load the x86 feature probe on other machines or under emulation.
    if sys.platform != "win32" or sys.maxsize != 2**63 - 1:
        return False
    try:
        process, native = _windows_machines()
    except (OSError, AttributeError, ImportError):
        return False
    return native == 0x8664 and process in (0, 0x8664)


@lru_cache(maxsize=1)
def capabilities():
    if not windows_x64():
        return 0
    path = Path(__file__).resolve().parent / "pengpt_vendor" / "pengpt_cpu_win_x64.dll"
    if not path.is_file():
        return 0
    try:
        import ctypes
        probe = ctypes.CDLL(str(path)).pengpt_cpu_features
        probe.argtypes = []
        probe.restype = ctypes.c_uint
        return probe()
    except (OSError, AttributeError):
        return 0
