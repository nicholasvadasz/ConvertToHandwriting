"""Evaluate a verified greedy continuation from recently seen pen-token n-grams."""

import numpy as np

from pengpt_vendor.pen import Pen, rms


class SpeculativePen(Pen):
    tested = accepted = verified = 0

    def advance(self, tokens, cross, keys, values, start, pen):
        count = len(tokens)
        end = start + count
        w = self.w
        width = w["tok_emb.weight"].shape[1]
        half = self.hd // 2
        positions = np.cumsum(self.deltas[tokens], axis=0) + pen
        x0 = w["tok_emb.weight"][tokens]
        if self.bands:
            angles = positions[:, :, None].astype(np.float32) * self.freq
            features = np.concatenate([np.sin(angles), np.cos(angles)], axis=-1).reshape(count, -1)
            x0 = x0 + features @ w["pen_pos_proj.weight"].T
        x = x0 = rms(x0)
        cos, sin = self.cos[start:end], self.sin[start:end]
        future = np.arange(end)[None] > np.arange(start, end)[:, None]
        scale = self.hd ** -0.5

        def rotate(u):
            first, second = u[..., :half], u[..., half:]
            return np.concatenate([first * cos + second * sin, second * cos - first * sin], axis=-1)

        def attention(q, k, v, mask=None):
            scores = (q @ k.swapaxes(-2, -1)) * scale
            if mask is not None:
                scores[:, mask] = -np.inf
            weights = np.exp(scores - scores.max(-1, keepdims=True))
            attended = (weights / weights.sum(-1, keepdims=True)) @ v
            return attended.swapaxes(0, 1).reshape(count, width)

        for i, layer in enumerate(self.layers):
            x = w["resid_scale"][i] * x + w["x0_scale"][i] * x0
            a = rms(x)
            kv = a @ layer["attn.kv"].T
            q = rotate(rms(self.heads(a @ layer["attn.q"].T)) * layer["attn.q_norm"])
            k = rotate(rms(self.heads(kv[:, :width])) * layer["attn.k_norm"])
            v = self.heads(kv[:, width:])
            keys[i, 0, :, start:end], values[i, 0, :, start:end] = k, v
            x = x + attention(q, keys[i, 0, :, :end], values[i, 0, :, :end], future) @ layer["attn.proj"].T
            q = rms(self.heads(rms(x) @ layer["cross_attn.q"].T)) * layer["cross_attn.q_norm"]
            x = x + attention(q, *cross[i]) @ layer["cross_attn.proj"].T
            hidden = np.maximum(rms(x) @ layer["fc"].T, 0) ** 2
            x = x + hidden @ layer["fc_out"].T
        logits = 15 * np.tanh((rms(x) @ w["head.weight"].T) / 15)
        logits = logits - logits.max(1, keepdims=True)
        logits = logits - np.log(np.exp(logits).sum(1, keepdims=True))
        return logits.argmax(axis=1), positions

    def write(self, *args, **kwargs):
        self.draft = {}
        return super().write(*args, **kwargs)

    def raw(self, text, writer="", prefix=(), temperature=0.0, top_k=None, rng=None,
            guidance=None, ink=None, strokes=None):
        if temperature > 0 or guidance not in (None, 1) or self.label_drop or self.vector or self.pen_rotary or self.hint:
            return super().raw(text, writer, prefix, temperature, top_k, rng, guidance, ink, strokes)
        w = self.w
        width = w["tok_emb.weight"].shape[1]
        writer_vector = w["writer_emb.weight"][self.writers.index(writer)]
        ids = [b + 1 for b in text.encode()][:self.max_text_length] + [257] * self.text_end
        context = np.concatenate([rms(writer_vector)[None],
                                  rms(w["ctx_emb.weight"][ids] + w["ctx_pos_emb.weight"][:len(ids)])])
        cross = [(rms(self.heads(kv[:, :width])) * layer["cross_attn.k_norm"], self.heads(kv[:, width:]))
                 for layer in self.layers for kv in [context @ layer["cross_attn.kv"].T]]
        seq = [self.BOS] + [int(t) for word in prefix for t in [*word, self.WORD, self.WORD]]
        origin = len(seq)
        n = min(self.max_seq_length, self.block_size)
        K = np.zeros((self.n_layer, 1, self.n_head, n, self.hd), dtype=np.float32)
        V = np.zeros_like(K)
        t = min(origin - 1, n - 1)
        pen = self._prefill(seq[:t], cross, K, V) if t else np.zeros(2, dtype=int)
        native = self.native.plan(cross, K, V) if self.native is not None else None
        if not hasattr(self, "draft"):
            self.draft = {}
        while t < n - 1:
            guess = []
            trail = seq[-3:]
            for _ in range(min(5, n - 2 - t)):
                token = self.draft.get(tuple(trail[-3:]), self.draft.get(tuple(trail[-2:])))
                if token is None or token == self.END:
                    break
                guess.append(token)
                trail.append(token)
            if not guess and native is not None:
                pen += self.deltas[seq[t]]
                token = w["tok_emb.weight"][seq[t]]
                if self.bands:
                    angles = pen[:, None].astype(np.float32) * self.freq
                    features = np.concatenate([np.sin(angles), np.cos(angles)], 1).ravel()
                    token = token + w["pen_pos_proj.weight"] @ features
                x = native(rms(token), self.cos[t], self.sin[t], t)
                logit = 15 * np.tanh((w["head.weight"] @ rms(x)[0]) / 15)
                logit -= logit.max()
                logit -= np.log(np.exp(logit).sum())
                choices = [logit.argmax()]
                positions = [pen]
            else:
                choices, positions = self.advance([seq[t], *guess], cross, K, V, t, pen)
            self.tested += len(guess)
            self.verified += bool(guess)
            for i, (token, position) in enumerate(zip(choices, positions)):
                token = int(token)
                for length in (2, 3):
                    if len(seq) >= length:
                        self.draft[tuple(seq[-length:])] = token
                seq.append(token)
                pen = position.copy()
                t += 1
                if token == self.END:
                    return np.array(seq[origin:]), True
                if i == len(guess) or token != guess[i]:
                    break
                self.accepted += 1
        return np.array(seq[origin:]), False
