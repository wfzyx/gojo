#!/usr/bin/env python3
"""Batched PyTorch LFM3 forward on a GGUF (weights dequantized to fp16), for drafter training data.

Teacher-forces arbitrary token sequences and returns LFM3's final normed hidden state (the PHOTON chunk latent),
i.e. what gojo's prefill/verify computes, at thousands of tokens per second on a GPU.

usage as a check: lfm3_torch.py model.gguf llama.cpp-dir tok1,tok2,... ref_logits.npy
(prints the mean KL divergence of this implementation's logits against a reference, e.g. tools/ref_lfm3.py's)
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F


class LFM3:
    def __init__(self, gguf_path, llama_dir, dev="cuda", dtype=torch.float16):
        sys.path.insert(0, os.path.join(llama_dir, "gguf-py"))
        from gguf import GGUFReader
        from gguf.quants import dequantize
        r = GGUFReader(gguf_path)
        self.dev, self.dtype = dev, dtype
        T = {t.name: t for t in r.tensors}

        def W(name, dt=dtype):
            t = T[name]
            a = dequantize(t.data, t.tensor_type).reshape(-1, int(t.shape[0]))
            return torch.from_numpy(np.ascontiguousarray(a)).to(dev, dt)

        def kv(k):
            f = r.fields[k]
            return f.parts[f.data[0]] if len(f.data) == 1 else [f.parts[i] for i in f.data]

        self.eps = float(kv("lfm3.attention.layer_norm_rms_epsilon")[0])
        hkv = [int(x[0]) for x in kv("lfm3.attention.head_count_kv")]
        swa = [bool(x[0]) for x in kv("lfm3.attention.sliding_window_pattern")]
        self.n_swa = int(kv("lfm3.attention.sliding_window")[0])
        self.ff = W("rope_freqs.weight", torch.float32).reshape(-1)
        self.E = W("token_embd.weight")
        self.out_norm = W("output_norm.weight", torch.float32).reshape(-1)
        self.layers = []
        for il in range(24):
            b = f"blk.{il}."
            L = {"attn": hkv[il] != 0, "swa": swa[il],
                 "attn_norm": W(b + "attn_norm.weight", torch.float32).reshape(-1),
                 "post_attn": W(b + "post_attention_norm.weight", torch.float32).reshape(-1),
                 "ffn_norm": W(b + "ffn_norm.weight", torch.float32).reshape(-1),
                 "post_ffn": W(b + "post_ffw_norm.weight", torch.float32).reshape(-1),
                 "gateup": torch.cat([W(b + "ffn_gate.weight"), W(b + "ffn_up.weight")]),
                 "down": W(b + "ffn_down.weight")}
            if L["attn"]:
                L["qkvg"] = torch.cat([W(b + "attn_q.weight"), W(b + "attn_k.weight"), W(b + "attn_v.weight"), W(b + "attn_gate.weight")])
                L["q_norm"] = W(b + "attn_q_norm.weight", torch.float32).reshape(-1)
                L["k_norm"] = W(b + "attn_k_norm.weight", torch.float32).reshape(-1)
                L["wo"] = W(b + "attn_output.weight")
            else:
                L["in_proj"] = W(b + "shortconv.in_proj.weight")
                L["conv"] = W(b + "shortconv.conv.weight", torch.float32).reshape(2048, 1, 7)
                L["out_proj"] = W(b + "shortconv.out_proj.weight")
            self.layers.append(L)

    def rms(self, x, w):
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w

    def rope(self, x, base, factors):  # x [B, T, H, 128] fp32, neox
        T = x.shape[1]
        i = torch.arange(64, device=self.dev, dtype=torch.float32)
        theta = torch.arange(T, device=self.dev, dtype=torch.float32)[:, None] * base ** (-2.0 * i / 128)
        if factors is not None:
            theta = theta / factors
        c, s = torch.cos(theta)[None, :, None, :], torch.sin(theta)[None, :, None, :]
        x0, x1 = x[..., :64], x[..., 64:]
        return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], -1)

    @torch.no_grad()
    def forward(self, toks):
        """toks: LongTensor [B, T] -> final normed hidden state [B, T, 2048] (fp32)"""
        B, T = toks.shape
        x = self.E[toks].float()
        pos = torch.arange(T, device=self.dev)
        causal = pos[None, :] <= pos[:, None]
        swa_mask = causal & (pos[:, None] - pos[None, :] < self.n_swa)
        mm = lambda a, w: (a.to(self.dtype) @ w.T).float()
        for L in self.layers:
            h = self.rms(x, L["attn_norm"])
            if not L["attn"]:
                bcx = mm(h, L["in_proj"])
                Bm, Cm, X = bcx[..., :2048], bcx[..., 2048:4096], bcx[..., 4096:]
                bx = F.pad((Bm * X).transpose(1, 2), (6, 0))                        # [B, 2048, T+6]
                conv = F.conv1d(bx, L["conv"], groups=2048).transpose(1, 2)         # [B, T, 2048]
                o = mm(Cm * conv, L["out_proj"])
            else:
                y = mm(h, L["qkvg"])
                q = y[..., :2048].reshape(B, T, 16, 128)
                k = y[..., 2048:2560].reshape(B, T, 4, 128)
                v = y[..., 2560:3072].reshape(B, T, 4, 128)
                g = y[..., 3072:]
                q, k = self.rms(q, L["q_norm"]), self.rms(k, L["k_norm"])
                base, fac = (10000.0, None) if L["swa"] else (1e6, self.ff)
                q, k = self.rope(q, base, fac), self.rope(k, base, fac)
                k = k.repeat_interleave(4, dim=2); v = v.repeat_interleave(4, dim=2)
                a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                                   attn_mask=swa_mask if L["swa"] else causal)
                a = a.transpose(1, 2) * torch.sigmoid(g)[..., None]
                o = mm(a.reshape(B, T, 2048), L["wo"])
            x = x + self.rms(o, L["post_attn"])
            h = self.rms(x, L["ffn_norm"])
            gu = mm(h, L["gateup"])
            f = mm(F.silu(gu[..., :7680]) * gu[..., 7680:], L["down"])
            x = x + self.rms(f, L["post_ffn"])
        return self.rms(x, self.out_norm)


if __name__ == "__main__":
    gguf, llama, toks, ref = sys.argv[1], sys.argv[2], [int(t) for t in sys.argv[3].split(",")], sys.argv[4]
    m = LFM3(gguf, llama)
    h = m.forward(torch.tensor([toks], device="cuda"))[0]
    logits = (h.to(m.dtype) @ m.E.T).float()
    R = torch.from_numpy(np.load(ref)).cuda().float()
    lp, lq = F.log_softmax(R, -1), F.log_softmax(logits, -1)
    kld = (lp.exp() * (lp - lq)).sum(-1)
    print(f"mean KLD vs reference {kld.mean().item():.3e}, top-1 agreement {(R.argmax(-1) == logits.argmax(-1)).float().mean().item():.3f}")
