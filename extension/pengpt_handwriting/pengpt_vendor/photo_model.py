# Adapted from pengpt.py by Sam Greydanus, Apache-2.0.
# https://github.com/greydanus/pengpt/tree/2345402e36b941e5a08f12a62cc8ef81cbfb0022
# Modified for Convert to Handwriting. Only the tokenizers and forward pass used by the style fitter are included.
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    arch: str = "pen"
    window: int = 10
    n_layer: int = 5
    n_head: int = 2
    n_embd: int = 64
    pen_pos_bands: int = 8
    pen_pos_jitter: int = 32
    pen_rotary: bool = False
    source_dropout: float = 0.1
    dropout: float = 0.0
    n_sources: int = 0
    context_dim: int = 0
    context_slots: int = 0
    context_width: int = 0
    context_kinds: int = 0
    vocab_size: int = -1
    block_size: int = -1
    context_vocab_size: int = -1
    context_block_size: int = -1

DIRECTIONS = np.array([(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)])
DOWN, UP, N_BASE = 8, 9, 10
IGNORE_INDEX = -1

_DIR_LOOKUP = np.full((3, 3), -1, dtype=np.int64)
for _i, (_dx, _dy) in enumerate(DIRECTIONS):
    _DIR_LOOKUP[_dx + 1, _dy + 1] = _i

class ScribeTokenizer:

    def __init__(self, grid, merges=None):
        self.grid = grid
        self.merges = [(int(a), int(b), int(c)) for a, b, c in (merges or [])]
        self._pairs = {(a, b): c for a, b, c in self.merges}
        self._inverse = {c: (a, b) for a, b, c in self.merges}
        n = N_BASE + len(self.merges)
        self.DOWN, self.UP = DOWN, UP
        self.PAD, self.END, self.WORD, self.BOS = n, n + 1, n + 2, n + 3
        self.vocab_size = n + 4


    def encode_word(self, points):
        return self.apply_merges(self.encode_base(points))

    def encode_base(self, points):
        return self.encode_bases([points])[0]

    def encode_bases(self, words):
        words = [np.asarray(w, dtype=float).reshape(-1, 3) for w in words]
        points, word = np.concatenate(words), np.repeat(np.arange(len(words)), [len(w) for w in words])
        down = points[:, 2] == 1
        if not down.any():
            return [np.zeros(0, dtype=np.int64) for _ in words]
        starts_word = np.concatenate([[True], word[1:] != word[:-1]])
        pen_was_up = ~np.concatenate([[False], down[:-1]])
        hop = (down & (starts_word | pen_was_up))[down]
        cell, word = np.rint(points[down, :2] / self.grid).astype(np.int64), word[down]
        first = np.concatenate([[True], word[1:] != word[:-1]])
        d = cell - np.where(first[:, None], 0, np.roll(cell, 1, 0))
        last = np.concatenate([hop[1:], [True]])
        n = np.abs(d).max(1)
        size = n + hop + last
        off = np.cumsum(size) - size
        out = np.empty(size.sum(), dtype=np.int64)
        seg = np.repeat(np.arange(len(d)), n)
        i = np.arange(len(seg)) - (np.cumsum(n) - n)[seg]
        long, short = n[seg], np.abs(d).min(1)[seg]
        minor = lambda k: -((long - 2 * k * short) // (2 * long))
        along = np.abs(d[seg]) == long[:, None]
        unit = np.sign(d[seg]) * np.where(along, 1, (minor(i + 1) - minor(i))[:, None])
        out[off[seg] + i] = _DIR_LOOKUP[tuple((unit + 1).T)]
        out[off[hop] + n[hop]] = DOWN
        out[off[last] + n[last] + hop[last]] = UP
        per_word = np.bincount(word, weights=size, minlength=len(words)).astype(np.int64)
        return np.split(out, np.cumsum(per_word)[:-1])

    def apply_merges(self, tokens):
        if not self._pairs:
            return tokens
        out = np.asarray(tokens, dtype=np.int64).copy()
        for a, b, merged in self.merges:
            matches = np.flatnonzero((out[:-1] == a) & (out[1:] == b))
            if not matches.size:
                continue
            if matches.size > 1 and (np.diff(matches) == 1).any():
                starts = np.r_[True, np.diff(matches) != 1]
                run_start = np.flatnonzero(starts)[np.cumsum(starts) - 1]
                matches = matches[(np.arange(matches.size) - run_start) % 2 == 0]
            out[matches] = merged
            remove = np.ones(len(out), dtype=bool)
            remove[matches + 1] = False
            out = out[remove]
        return out

class ByteTokenizer:

    PAD, END = 0, 257

    def __init__(self, end=True):
        self.end = end
        self.vocab_size = 258 if end else 257

    def encode(self, text, length):
        ids = [b + 1 for b in text.encode()][:length - self.end] + [self.END] * self.end
        return np.array(ids + [self.PAD] * (length - len(ids)), dtype=np.int64)


def _split_heads(t, n_head):
    B, T, C = t.shape
    return t.view(B, T, n_head, C // n_head).transpose(1, 2)


def _merge_heads(t):
    B, nh, T, hs = t.shape
    return t.transpose(1, 2).contiguous().view(B, T, nh * hs)


def rms_norm(x):
    return F.rms_norm(x, (x.size(-1),))


def rotary_tables(T, head_dim, device, base=10_000):
    inv_freq = base ** -(torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    angles = torch.outer(torch.arange(T, device=device).float(), inv_freq)
    return angles.cos(), angles.sin()


def pen_rotary_tables(t, pen_xy, head_dim, base=10_000, shortest=4.0, longest=512.0):
    n = head_dim // 4
    m = (head_dim // 2 - n) // 2
    k = torch.arange(n, device=t.device).float()
    seq = torch.outer(t.float(), base ** -(k / n)).expand(pen_xy.size(0), -1, -1)
    waves = 2 * torch.pi / (shortest * (longest / shortest) ** (k[:m] / max(m - 1, 1)))
    angles = torch.cat([seq, (pen_xy[..., None].float() * waves).flatten(-2)], dim=-1)[:, None]
    return angles.cos(), angles.sin()


def apply_rotary(x, cos, sin):
    d = x.size(-1) // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos + x2 * sin, x2 * cos - x1 * sin], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.q = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.kv = nn.Linear(cfg.n_embd, 2 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.q_norm = nn.RMSNorm(cfg.n_embd // cfg.n_head)
        self.k_norm = nn.RMSNorm(cfg.n_embd // cfg.n_head)
        self.n_head = cfg.n_head

    def forward(self, x, source=None, rotary=None, mask=None, cache=None):
        q = _split_heads(self.q(x), self.n_head)
        k, v = (_split_heads(t, self.n_head)
                for t in self.kv(x if source is None else source).split(x.size(-1), dim=2))
        q, k = self.q_norm(q), self.k_norm(k)
        if rotary is not None:
            q, k = apply_rotary(q, *rotary), apply_rotary(k, *rotary)
        if cache is not None:
            buf, t = cache
            buf.index_copy_(3, t, torch.stack([k, v]))
            k, v = buf
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        return self.proj(_merge_heads(y))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn = Attention(cfg)
        self.cross_attn = Attention(cfg)
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.fc_out = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, context, rotary, ctx_mask, self_mask=None, cache=None):
        drop = lambda branch: F.dropout(branch, self.dropout, self.training)
        x = x + drop(self.attn(rms_norm(x), rotary=rotary, mask=self_mask, cache=cache))
        x = x + drop(self.cross_attn(rms_norm(x), context, mask=ctx_mask))
        return x + drop(self.fc_out(F.relu(self.fc(rms_norm(x))).square()))


class PenTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.vocab_size > 0, "fill in the derived ModelConfig fields first"
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.ctx_emb = nn.Embedding(cfg.context_vocab_size, cfg.n_embd)
        self.ctx_pos_emb = nn.Embedding(cfg.context_block_size, cfg.n_embd)
        if cfg.context_slots > 0:
            self.ctx_proj = nn.Linear(cfg.context_width, 4 * cfg.n_embd, bias=False)
            self.ctx_slot = nn.Embedding(cfg.context_slots, 4 * cfg.n_embd)
            told = cfg.context_slots * (cfg.context_width + cfg.context_kinds)
            if cfg.context_kinds:
                self.ctx_kind = nn.Linear(cfg.context_kinds, 4 * cfg.n_embd, bias=False)
            if cfg.context_dim > told:
                self.hint_proj = nn.Linear(cfg.context_dim - told, cfg.n_embd, bias=False)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.resid_scale = nn.Parameter(torch.ones(cfg.n_layer))
        self.x0_scale = nn.Parameter(torch.zeros(cfg.n_layer))
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.n_sources > 0:
            self.source_emb = nn.Embedding(cfg.n_sources, cfg.n_embd)
        self.register_buffer("pen_deltas", torch.zeros(cfg.vocab_size, 2, dtype=torch.long))
        if cfg.pen_pos_bands > 0:
            self.pen_pos_proj = nn.Linear(4 * cfg.pen_pos_bands, cfg.n_embd, bias=False)
        self.init_weights()

    @torch.no_grad()
    def init_weights(self):
        s = 3 ** 0.5 * self.cfg.n_embd ** -0.5
        for name, p in self.named_parameters():
            if name.endswith(("attn.proj.weight", "fc_out.weight")):
                nn.init.zeros_(p)
            elif name.endswith("fc.weight"):
                nn.init.uniform_(p, -0.4 * s, 0.4 * s)
            elif p.ndim == 2 and (name.startswith("blocks.") or name.startswith("pen_pos")):
                nn.init.uniform_(p, -s, s)
        for emb in (self.tok_emb, self.ctx_emb, self.ctx_pos_emb):
            nn.init.normal_(emb.weight, std=0.8)
        nn.init.normal_(self.head.weight, std=0.001)
        if self.cfg.n_sources > 0:
            nn.init.normal_(self.source_emb.weight, std=0.8)

    def embed(self, idx, pen_xy):
        x = self.tok_emb(idx)
        if self.cfg.pen_pos_bands > 0:
            k = torch.arange(self.cfg.pen_pos_bands, device=idx.device)
            angles = pen_xy[..., None].float() * (torch.pi / 2 ** (k + 1))
            x = x + self.pen_pos_proj(torch.cat([angles.sin(), angles.cos()], dim=-1).flatten(-2))
        return rms_norm(x)

    def told_bytes(self, context):
        return rms_norm(self.ctx_emb(context) + self.ctx_pos_emb.weight[:context.size(1)]), context != 0

    def told_vectors(self, context):
        K, D, N, B = self.cfg.context_slots, self.cfg.context_width, self.cfg.context_kinds, len(context)
        told, end = context[:, :K * D].float().view(B, K, D), K * (D + N)
        c = self.ctx_proj(told) + self.ctx_slot.weight
        if N:
            c = c + self.ctx_kind(context[:, K * D:end].float().view(B, K, N))
        c, mask = rms_norm(c.view(B, 4 * K, -1)), (told.abs().amax(-1) > 0).repeat_interleave(4, 1)
        if context.size(1) > end:
            flags = context[:, end:].float()
            c = torch.cat([c, rms_norm(self.hint_proj(flags))[:, None]], 1)
            mask = torch.cat([mask, flags.any(1, keepdim=True)], 1)
        return c, mask

    def encode_context(self, context, source=None):
        c, mask = self.told_vectors(context) if context.is_floating_point() else self.told_bytes(context)
        if self.cfg.n_sources > 0:
            w = torch.zeros(len(context), dtype=torch.long, device=context.device) if source is None else source
            if self.training or self.cfg.source_dropout >= 1:
                w = torch.where(torch.rand(w.shape, device=w.device) < self.cfg.source_dropout, 0, w)
            c = torch.cat([rms_norm(self.source_emb(w))[:, None], c], dim=1)
            mask = torch.cat([torch.ones_like(mask[:, :1]), mask], dim=1)
        return c, (mask | ~mask.any(-1, keepdim=True))[:, None, None, :]

    def logits(self, x, c, ctx_mask, rotary, self_mask=None, caches=None):
        x0 = x
        for i, block in enumerate(self.blocks):
            x = block(self.resid_scale[i] * x + self.x0_scale[i] * x0, c, rotary, ctx_mask,
                      self_mask, caches[i] if caches else None)
        return 15 * torch.tanh(self.head(rms_norm(x)) / 15)
