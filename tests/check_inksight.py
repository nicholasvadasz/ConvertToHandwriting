"""Run with the photo runtime to compare native decoder states with PyTorch."""

from pathlib import Path
import sys

import torch
import torch.nn.functional as F


SOURCE = Path(__file__).resolve().parents[1] / "extension" / "pengpt_handwriting"
sys.path.insert(0, str(SOURCE))
from pengpt_inksight import D, H, HD, L, MAX_BATCH, native_decoder
from pengpt_vendor.tracing import EOS, PLAIN, SIZE, InkSight, rms


def reference(model, x, rows, n, cross, keys, values):
    """Use identical inputs at every step to isolate floating-point differences."""
    bias = model.dec_bias[..., :n].flip(-1)
    for l, layer in enumerate(model.dec):
        h = rms(x, layer["pre_self_attention_layer_norm__scale"])
        q, k, v = (h[:, 0] @ layer["qkv"]).view(len(rows), 3, H, HD).unbind(1)
        keys[l, rows, :, n - 1] = k
        values[l, rows, :, n - 1] = v
        o = F.scaled_dot_product_attention(q[:, :, None], keys[l, rows, :, :n],
                                           values[l, rows, :, :n], attn_mask=bias[l], scale=1.0)
        x = x + o.reshape(x.shape) @ layer["self_attention__out__kernel"]
        h = rms(x, layer["pre_cross_attention_layer_norm__scale"])
        q = model.heads(h, layer["encoder_decoder_attention__query__kernel"])
        ck, cv = cross[l]
        o = F.scaled_dot_product_attention(q, ck[rows], cv[rows], scale=1.0)
        x = model.mlp(x + o.reshape(x.shape) @ layer["encoder_decoder_attention__out__kernel"], layer)
    return x


@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    torch.manual_seed(42)
    factory = native_decoder()
    if factory is None:
        raise SystemExit("The native BF16 decoder is unavailable.")
    model = InkSight(sys.argv[1], device="cpu", fast=True, dtype=torch.bfloat16)
    lengths = [20, 19, 16, 13, 12, 9, 8, 5, 4, 1]
    shape = (L, MAX_BATCH, H, len(lengths), HD)
    caches = [torch.zeros(shape, dtype=torch.bfloat16) for _ in range(4)]
    # Use InkSight's actual encoder. Its normalization scale is learned, so
    # unit-variance noise directly in context space would saturate attention.
    ids = torch.tensor(model.sp.encode(PLAIN) + [EOS]).expand(MAX_BATCH, -1)
    pixels = torch.randn(MAX_BATCH, 3, SIZE, SIZE, dtype=torch.bfloat16)
    ctx, _ = model.encode(pixels, ids)
    cross = [tuple(model.heads(ctx, layer[f"encoder_decoder_attention__{kind}__kernel"])
                   for kind in ("key", "value")) for layer in model.dec]
    step = factory(model, cross, *caches[:2])
    order = torch.randperm(MAX_BATCH)
    similarity = []
    for n, batch in enumerate(lengths, 1):
        rows = order[:batch]
        x = model.w["token_embedder__embedding"][torch.randint(0, 10000, (batch, 1))]
        cpu = step(x.clone(), rows, n)
        expected = reference(model, x, rows, n, cross, *caches[2:])
        similarity.extend(F.cosine_similarity(cpu.float(), expected.float(), dim=-1).flatten().tolist())
        assert torch.isfinite(cpu).all()
    print(f"Native decoder vs PyTorch across {len(similarity)} states: min cosine {min(similarity):.5f}")
    assert min(similarity) > 0.97
    try:
        step(x, torch.tensor([MAX_BATCH]), n)
    except ValueError:
        return
    raise AssertionError("Accepted an invalid cache row")


if __name__ == "__main__":
    main()
