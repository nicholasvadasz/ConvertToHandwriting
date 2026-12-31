"""Optional Windows x64 BF16 decoder. Imported only inside the photo worker."""

import ctypes as ct
from pathlib import Path
from pengpt_cpu import AVX512_BF16, capabilities

import torch


LIBRARY = "inksight_bf16_win_x64.dll"
D, H, HD, L, FF, MAX_BATCH, MAX_T = 768, 12, 64, 12, 2048, 20, 1024


def native_decoder():
    if not capabilities() & AVX512_BF16 or torch.backends.cpu.get_cpu_capability() != "AVX512":
        return None
    path = Path(__file__).resolve().parent / "pengpt_vendor" / LIBRARY
    try:
        # Use the OpenMP runtime already loaded by PyTorch, not a second pool.
        lib = ct.CDLL(str(path))
        step = lib.inksight_step
    except (AttributeError, OSError):
        return None
    step.argtypes = [ct.c_void_p] * 6 + [ct.c_int] * 5
    step.restype = ct.c_int
    return lambda model, cross, keys, values: Decoder(step, model, cross, keys, values)


def check(tensor, shape, dtype=torch.bfloat16):
    if tensor.device.type != "cpu" or tensor.dtype != dtype or tuple(tensor.shape) != shape:
        raise ValueError("Incompatible InkSight tensor for the native decoder.")


def packed(weight, k, n):
    check(weight, (k, n))
    # Tile by 16 output columns and interleave adjacent BF16 input pairs.
    return weight.reshape(k // 2, 2, n // 16, 16).permute(2, 0, 3, 1).contiguous()


class Decoder:
    def __init__(self, step, model, cross, keys, values):
        self.step = step
        self.slots, self.limit = keys.size(1), keys.size(3)
        self.context = cross[0][0].size(2)
        if not (1 <= self.slots <= MAX_BATCH and 1 <= self.limit <= MAX_T
                and 1 <= self.context <= MAX_T and len(model.dec) == len(cross) == L):
            raise ValueError("Unsupported InkSight dimensions.")
        for cache in (keys, values):
            check(cache, (L, self.slots, H, self.limit, HD))
            if not cache.is_contiguous():
                raise ValueError("Expected contiguous attention buffers.")
        self.keys, self.values = keys, values
        # Preserve the owners of every pointer for the whole decoding pass.
        self.buffers = []
        for i, (layer, (k, v)) in enumerate(zip(model.dec, cross)):
            def norm(name):
                value = layer[name + "__scale"]
                check(value, (D,))
                return value.contiguous()

            for tensor in (k, v):
                check(tensor, (self.slots, H, self.context, HD))
            bias = model.dec_bias[i].reshape(H, MAX_T).flip(-1).float().contiguous()
            check(bias, (H, MAX_T), torch.float32)
            wi = torch.cat([layer["mlp__wi_0__kernel"], layer["mlp__wi_1__kernel"]], dim=1)
            self.buffers.extend((
                norm("pre_self_attention_layer_norm"),
                packed(layer["qkv"], D, 3 * D),
                packed(layer["self_attention__out__kernel"], D, D),
                norm("pre_cross_attention_layer_norm"),
                packed(layer["encoder_decoder_attention__query__kernel"], D, D),
                packed(layer["encoder_decoder_attention__out__kernel"], D, D),
                norm("pre_mlp_layer_norm"),
                packed(wi, D, 2 * FF),
                packed(layer["mlp__wo__kernel"], FF, D),
                k.contiguous(), v.contiguous(), bias,
            ))
        self.layers = (ct.c_void_p * (12 * L))(*(t.data_ptr() for t in self.buffers))
        self.scratch = torch.zeros(MAX_BATCH * 3 * FF, dtype=torch.bfloat16)

    def __call__(self, x, rows, n):
        batch = len(x)
        check(x, (batch, 1, D))
        check(rows, (batch,), torch.int64)
        x, rows = x.contiguous(), rows.contiguous()
        ok = self.step(self.layers, x.data_ptr(), self.scratch.data_ptr(),
                       self.keys.data_ptr(), self.values.data_ptr(), rows.data_ptr(),
                       batch, self.slots, n, self.limit, self.context)
        if not ok:
            raise ValueError("Unsupported native decoder batch.")
        return x
