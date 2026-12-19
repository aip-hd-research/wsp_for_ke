"""Numpy forward pass of GPT-NeoX (Pythia-14M), used by the ./fwd oracle outside the sandbox."""
from math import sqrt

import numpy as np
from scipy.special import erf


class NeoX:
    def __init__(self, W, n_layers=6, n_heads=4, rot=8, base=10000.0, eps=1e-5):
        self.W, self.L, self.H, self.rot, self.eps = W, n_layers, n_heads, rot, eps
        d = W["gpt_neox.embed_in.weight"].shape[1]
        self.hs = d // n_heads
        inv = 1.0 / (base ** (np.arange(0, rot, 2, dtype=np.float64) / rot))
        t = np.arange(2048, dtype=np.float64)
        fr = np.outer(t, inv)
        emb = np.concatenate([fr, fr], -1)
        self.cos, self.sin = np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)

    def ln(self, x, p):
        m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True)
        return (x - m) / np.sqrt(v + self.eps) * self.W[p + ".weight"] + self.W[p + ".bias"]

    def _rope(self, x, T):
        r = self.rot
        xr, xp = x[..., :r], x[..., r:]
        h = r // 2
        rh = np.concatenate([-xr[..., h:], xr[..., :h]], -1)
        xr = xr * self.cos[:T] + rh * self.sin[:T]
        return np.concatenate([xr, xp], -1)

    def logits(self, ids):
        """ids: list[int] -> logits [T, V] (float32)."""
        W = self.W
        T = len(ids)
        x = W["gpt_neox.embed_in.weight"][np.asarray(ids)].astype(np.float32)
        mask = np.triu(np.full((T, T), -np.inf, np.float32), 1)
        for l in range(self.L):
            p = f"gpt_neox.layers.{l}."
            h = self.ln(x, p + "input_layernorm")
            qkv = h @ W[p + "attention.query_key_value.weight"].T + W[p + "attention.query_key_value.bias"]
            qkv = qkv.reshape(T, self.H, 3 * self.hs).transpose(1, 0, 2)
            q, k, v = qkv[..., :self.hs], qkv[..., self.hs:2 * self.hs], qkv[..., 2 * self.hs:]
            q, k = self._rope(q, T), self._rope(k, T)
            s = q @ k.transpose(0, 2, 1) / np.float32(sqrt(self.hs)) + mask
            s = s - s.max(-1, keepdims=True); a = np.exp(s); a /= a.sum(-1, keepdims=True)
            o = (a @ v).transpose(1, 0, 2).reshape(T, -1)
            attn = o @ W[p + "attention.dense.weight"].T + W[p + "attention.dense.bias"]
            h2 = self.ln(x, p + "post_attention_layernorm")
            u = h2 @ W[p + "mlp.dense_h_to_4h.weight"].T + W[p + "mlp.dense_h_to_4h.bias"]
            u = 0.5 * u * (1.0 + erf(u / np.float32(sqrt(2.0)))).astype(np.float32)
            m = u @ W[p + "mlp.dense_4h_to_h.weight"].T + W[p + "mlp.dense_4h_to_h.bias"]
            x = x + attn + m
        x = self.ln(x, "gpt_neox.final_layer_norm")
        return x @ W["embed_out.weight"].T

    def last_logprobs(self, ids):
        lg = self.logits(ids)[-1].astype(np.float64)
        lg -= lg.max()
        return lg - np.log(np.exp(lg).sum())
