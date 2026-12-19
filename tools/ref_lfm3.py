#!/usr/bin/env python3
"""Exact float64 NumPy reference forward pass of LFM3 on a GGUF (dequantized weights).
Used to validate gojo kernels independently of llama.cpp's own approximations.
usage: ref_lfm3.py model.gguf tok1,tok2,... out.npy   (writes logits [T, vocab])"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.expanduser('~/Code/personal/gojo-deps/llama.cpp/gguf-py'))
from gguf import GGUFReader
from gguf.quants import dequantize

path, toks, out = sys.argv[1], [int(x) for x in sys.argv[2].split(',')], sys.argv[3]
r = GGUFReader(path)
T = {t.name: t for t in r.tensors}
def W(name):
    t = T[name]
    return dequantize(t.data, t.tensor_type).astype(np.float64).reshape([int(x) for x in reversed(t.shape)] if False else -1, int(t.shape[0]))
def kv(k):
    f = r.fields[k]; return f.parts[f.data[0]] if len(f.data) == 1 else [f.parts[i] for i in f.data]
eps = float(kv('lfm3.attention.layer_norm_rms_epsilon')[0])
hkv = [int(x[0]) for x in kv('lfm3.attention.head_count_kv')]
swa = [bool(x[0]) for x in kv('lfm3.attention.sliding_window_pattern')]
n_swa = int(kv('lfm3.attention.sliding_window')[0])
ff = W('rope_freqs.weight').reshape(-1)

def rms(x, w): return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w
def rope(x, pos, base, factors):  # x [T, H, 128], neox
    d = 128; i = np.arange(d // 2)
    theta = pos[:, None] * base ** (-2.0 * i / d)
    if factors is not None: theta = theta / factors
    c, s = np.cos(theta)[:, None, :], np.sin(theta)[:, None, :]
    x0, x1 = x[..., :64], x[..., 64:]
    return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1)
def silu(x): return x / (1 + np.exp(-x))

E = W('token_embd.weight')
x = E[toks]
Tn = len(toks); pos = np.arange(Tn, dtype=np.float64)
for il in range(24):
    b = f'blk.{il}.'
    h = rms(x, W(b + 'attn_norm.weight').reshape(-1))
    if hkv[il] == 0:
        bcx = h @ W(b + 'shortconv.in_proj.weight').T
        B, C, X = bcx[:, :2048], bcx[:, 2048:4096], bcx[:, 4096:]
        bx = np.concatenate([np.zeros((6, 2048)), B * X])
        cw = W(b + 'shortconv.conv.weight')  # [2048, 7]
        conv = np.stack([np.sum(bx[t:t + 7].T * cw, axis=1) for t in range(Tn)])
        o = (C * conv) @ W(b + 'shortconv.out_proj.weight').T
    else:
        q = (h @ W(b + 'attn_q.weight').T).reshape(Tn, 16, 128)
        k = (h @ W(b + 'attn_k.weight').T).reshape(Tn, 4, 128)
        v = (h @ W(b + 'attn_v.weight').T).reshape(Tn, 4, 128)
        g = h @ W(b + 'attn_gate.weight').T
        q = rms(q, W(b + 'attn_q_norm.weight').reshape(-1)); k = rms(k, W(b + 'attn_k_norm.weight').reshape(-1))
        base = 10000.0 if swa[il] else 1e6
        fac = None if swa[il] else ff
        q = rope(q, pos, base, fac); k = rope(k, pos, base, fac)
        att = np.zeros((Tn, 16, 128))
        for t in range(Tn):
            lo = max(0, t - n_swa + 1) if swa[il] else 0
            for hh in range(16):
                kk = k[lo:t + 1, hh // 4]; vv = v[lo:t + 1, hh // 4]
                s = kk @ q[t, hh] / np.sqrt(128)
                p = np.exp(s - s.max()); p /= p.sum()
                att[t, hh] = p @ vv
        att = att * (1 / (1 + np.exp(-g)))[:, :, None]
        o = att.reshape(Tn, 2048) @ W(b + 'attn_output.weight').T
    x = x + rms(o, W(b + 'post_attention_norm.weight').reshape(-1))
    h = rms(x, W(b + 'ffn_norm.weight').reshape(-1))
    f = (silu(h @ W(b + 'ffn_gate.weight').T) * (h @ W(b + 'ffn_up.weight').T)) @ W(b + 'ffn_down.weight').T
    x = x + rms(f, W(b + 'post_ffw_norm.weight').reshape(-1))
    print(f'l_out-{il} sum={x.sum():.6f} first={x[0,:3]}', file=sys.stderr)
h = rms(x, W('output_norm.weight').reshape(-1))
logits = h @ E.T
np.save(out, logits.astype(np.float32))
print('saved', logits.shape, file=sys.stderr)
