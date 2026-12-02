"""Run the handwriting model's token decoder with packed weights on x64 Windows."""

from ctypes import CDLL, Structure, c_float, c_int, c_void_p, sizeof
from pathlib import Path
import sys

import numpy as np


LIBRARY = "pengpt_decoder_win_x64.dll"
MATRICES = {
    "attn.q": (208, 208), "attn.kv": (416, 208), "attn.proj": (208, 208),
    "cross_attn.q": (208, 208), "cross_attn.proj": (208, 208), "fc": (832, 208), "fc_out": (208, 832),
}
NORMS = ("attn.q_norm", "attn.k_norm", "cross_attn.q_norm")


class Matrix(Structure):
    _fields_ = [("data", c_void_p), ("scale", c_void_p), ("sum", c_void_p),
                ("rows", c_int), ("cols", c_int)]


class Layer(Structure):
    _fields_ = [(name, Matrix) for name in ("q", "kv", "out", "cross_q", "cross_out", "fc", "fc_out")] + [
        (name, c_void_p) for name in ("q_norm", "k_norm", "cross_norm")
    ] + [("residual", c_float), ("input", c_float)]


class Context(Structure):
    _fields_ = [("keys", c_void_p), ("values", c_void_p), ("length", c_int)]


class NativeDecoder:
    def __init__(self, model, checkpoint, library, *, integer_activations=False):
        if ((model.n_layer, model.n_head, model.hd) != (8, 4, 52)
                or model.block_size > 256 or model.vector or model.pen_rotary):
            raise ValueError("Model dimensions differ from the compiled decoder.")
        self.library = CDLL(str(Path(library).resolve()))
        self.step = self.library.pengpt_step
        self.step.argtypes = [c_void_p] * 7 + [c_int, c_int, c_void_p]
        self.step.restype = None
        self.tensors = []
        self.layers = (Layer * 8)()
        with np.load(checkpoint) as packed:
            for index, weights in enumerate(model.layers):
                matrices = []
                for name, shape in MATRICES.items():
                    key = f"blocks.{index}.{name}.weight"
                    data = np.ascontiguousarray(packed[key])
                    scale = np.ascontiguousarray(packed[key + ".scale"], dtype=np.float32)
                    if data.shape != shape or data.dtype != np.int8 or scale.shape != (shape[0], 1):
                        raise ValueError(f"Incompatible packed weights for {name}.")
                    self.tensors.extend((data, scale))
                    sum_pointer = None
                    if integer_activations:
                        row_sum = data.sum(axis=1, dtype=np.int32)
                        self.tensors.append(row_sum)
                        sum_pointer = row_sum.ctypes.data
                    matrices.append(Matrix(data.ctypes.data, scale.ctypes.data, sum_pointer, *shape))
                norms = [np.ascontiguousarray(weights[name], dtype=np.float32) for name in NORMS]
                if any(norm.shape != (52,) for norm in norms):
                    raise ValueError("Incompatible attention normalization weights.")
                self.tensors.extend(norms)
                self.layers[index] = Layer(*matrices, *(a.ctypes.data for a in norms),
                                           model.w["resid_scale"][index], model.w["x0_scale"][index])

    def plan(self, cross, keys, values):
        pairs = [(np.ascontiguousarray(k), np.ascontiguousarray(v)) for k, v in cross]
        if any(not 0 < k.shape[1] <= 256 or k.shape != v.shape for k, v in pairs):
            return None
        context = (Context * len(pairs))(*(Context(k.ctypes.data, v.ctypes.data, k.shape[1]) for k, v in pairs))
        context.buffers = pairs  # Own the NumPy buffers referenced by the C pointers.
        result = np.empty((1, keys.shape[2] * keys.shape[-1]), dtype=np.float32)
        n = keys.shape[-2]
        step = self.step
        keys_pointer, values_pointer, result_pointer = keys.ctypes.data, values.ctypes.data, result.ctypes.data

        def decode(x0, cos, sin, position):
            step(self.layers, context, x0.ctypes.data, cos.ctypes.data, sin.ctypes.data,
                 keys_pointer, values_pointer, n, position, result_pointer)
            return result

        return decode


def load_native_decoder(model, checkpoint):
    if sys.platform != "win32" or sizeof(c_void_p) != 8:
        return None
    if int(np.__version__.split(".")[0]) >= 2:
        from numpy._core._multiarray_umath import __cpu_features__
    else:
        from numpy.core._multiarray_umath import __cpu_features__
    if not (__cpu_features__.get("AVX2") and __cpu_features__.get("FMA3")):
        return None
    library = checkpoint.with_name(LIBRARY)
    try:
        return NativeDecoder(model, checkpoint, library)
    except (OSError, KeyError, ValueError, AttributeError):
        return None
