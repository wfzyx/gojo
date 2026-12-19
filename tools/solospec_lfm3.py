#!/usr/bin/env python3
"""SoloSpec-style self-drafting for LFM3: an offline feasibility test (acceptance length), not an inference path.

A LoRA "draft mode" over the frozen LFM3 reads a block [pending token, MASK x (Lb-1)] at positions s .. s+Lb-1. The
block attends to the frozen model's prefix KV (positions < s) and bidirectionally to itself (the short convs stay
causal), and row j proposes the token at s+j. The frozen model (LoRA off) verifies; with greedy decoding, draft j is
accepted iff drafts 1..j all equal LFM3's greedy continuation. Training data are LFM3-greedy continuations (gojo
gendata records), so the data tokens after the prompt are exactly what verification would accept.

Loss as in NVIDIA SoloSpec: el_weight * (1 - E[L]/n) + ce_weight * position-decayed CE on the greedy tokens, where
a_k = sum_v min(q_k(v), p_k(v)) against the frozen model's distribution and E[L] = sum_j prod_{k<=j} a_k.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lfm3_torch import LFM3

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="gojo gendata records (int32[L] tokens + f16[L][2048] latents)")
ap.add_argument("--plen", required=True)
ap.add_argument("--L", type=int, default=256)
ap.add_argument("--gguf", required=True)
ap.add_argument("--llama", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--rank", type=int, default=64)
ap.add_argument("--alpha", type=float, default=128)
ap.add_argument("--lb", type=int, default=8, help="block rows: pending + lb-1 drafts")
ap.add_argument("--nb", type=int, default=16, help="blocks per sequence per step")
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--el", type=float, default=2.7)
ap.add_argument("--ce", type=float, default=0.3)
ap.add_argument("--decay", type=float, default=0.043)
ap.add_argument("--eval", type=int, default=200, help="held-out records (the last ones)")
ap.add_argument("--eval-every", type=int, default=250)
ap.add_argument("--targets", default="qkvg,wo,in_proj,out_proj,gateup,down")
args = ap.parse_args()
dev = "cuda"
torch.manual_seed(0)
rng = np.random.default_rng(0)

REC = args.L * 4 + args.L * 2048 * 2
raw = np.memmap(args.data, dtype=np.uint8, mode="r")
nrec = raw.shape[0] // REC
toks = np.stack([raw[i * REC:i * REC + args.L * 4].view(np.int32) for i in range(nrec)]).astype(np.int64)
plen = np.fromfile(args.plen, dtype=np.int32).astype(np.int64)
assert len(plen) == nrec
train_ids, eval_ids = np.arange(nrec - args.eval), np.arange(nrec - args.eval, nrec)
print(f"{nrec} records, {len(train_ids)} train / {len(eval_ids)} eval", flush=True)

m = LFM3(args.gguf, args.llama)
T, Lb, NB = args.L, args.lb, args.nb
targets = set(args.targets.split(","))

# ---- LoRA parameters (fp32) ----
lora = {}
scale = args.alpha / args.rank
for il, Ly in enumerate(m.layers):
    for name in targets:
        if name in Ly:
            W = Ly[name]
            A = torch.empty(args.rank, W.shape[1], device=dev).uniform_(-1, 1) / math.sqrt(W.shape[1])
            B = torch.zeros(W.shape[0], args.rank, device=dev)
            lora[(il, name)] = (A.requires_grad_(), B.requires_grad_())
mask_emb = m.E.float().mean(0).clone().requires_grad_()
params = [p for ab in lora.values() for p in ab] + [mask_emb]
print(f"LoRA rank {args.rank} on {sorted(targets)}: {sum(p.numel() for p in params) / 1e6:.1f}M params", flush=True)
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)


def lin(h, il, name, use_lora):
    y = (h.to(m.dtype) @ m.layers[il][name].T).float()
    if use_lora and (il, name) in lora:
        A, B = lora[(il, name)]
        y = y + ((h.float() @ A.T) @ B.T) * scale
    return y


def rope_pos(x, pos, base, fac):  # x [B, N, H, 128], pos [B, N]
    i = torch.arange(64, device=dev, dtype=torch.float32)
    theta = pos.float()[..., None] * base ** (-2.0 * i / 128)
    if fac is not None:
        theta = theta / fac
    c, s = torch.cos(theta)[:, :, None, :], torch.sin(theta)[:, :, None, :]
    x0, x1 = x[..., :64], x[..., 64:]
    return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], -1)


@torch.no_grad()
def base_pass(tk):
    """Frozen LFM3 over [B, T]; returns final normed hidden [B, T, 2048] and per-layer prefix state."""
    Bn = tk.shape[0]
    x = m.E[tk].float()
    pos = torch.arange(T, device=dev)
    posb = pos[None].expand(Bn, T)
    causal = pos[None, :] <= pos[:, None]
    swa_mask = causal & (pos[:, None] - pos[None, :] < m.n_swa)
    cache = []
    for il, L in enumerate(m.layers):
        h = m.rms(x, L["attn_norm"])
        if not L["attn"]:
            bcx = lin(h, il, "in_proj", False)
            Bm, Cm, X = bcx[..., :2048], bcx[..., 2048:4096], bcx[..., 4096:]
            bx = Bm * X
            cache.append(bx.half())
            conv = F.conv1d(F.pad(bx.transpose(1, 2), (6, 0)), L["conv"], groups=2048).transpose(1, 2)
            o = lin(Cm * conv, il, "out_proj", False)
        else:
            y = lin(h, il, "qkvg", False)
            q = m.rms(y[..., :2048].reshape(Bn, T, 16, 128), L["q_norm"])
            k = m.rms(y[..., 2048:2560].reshape(Bn, T, 4, 128), L["k_norm"])
            v = y[..., 2560:3072].reshape(Bn, T, 4, 128)
            g = y[..., 3072:]
            base, fac = (10000.0, None) if L["swa"] else (1e6, m.ff)
            q, k = rope_pos(q, posb, base, fac), rope_pos(k, posb, base, fac)
            cache.append((k.half(), v.half()))
            a = F.scaled_dot_product_attention(q.transpose(1, 2), k.repeat_interleave(4, 2).transpose(1, 2),
                                               v.repeat_interleave(4, 2).transpose(1, 2),
                                               attn_mask=swa_mask if L["swa"] else causal)
            o = lin((a.transpose(1, 2) * torch.sigmoid(g)[..., None]).reshape(Bn, T, 2048), il, "wo", False)
        x = x + m.rms(o, L["post_attn"])
        h = m.rms(x, L["ffn_norm"])
        gu = lin(h, il, "gateup", False)
        x = x + m.rms(lin(F.silu(gu[..., :7680]) * gu[..., 7680:], il, "down", False), L["post_ffn"])
    return m.rms(x, m.out_norm), cache


def draft_pass(tk, starts, cache):
    """LoRA on. tk [B, T]; starts [B, NB] (pending-token positions). Returns final hidden [B, NB*Lb, 2048]."""
    Bn = tk.shape[0]
    R = NB * Lb
    j = torch.arange(Lb, device=dev)
    pos = (starts[:, :, None] + j).reshape(Bn, R)                         # [B, R]
    srow = starts[:, :, None].expand(Bn, NB, Lb).reshape(Bn, R)          # block start per row
    jrow = j[None, None].expand(Bn, NB, Lb).reshape(Bn, R)
    blk = torch.arange(NB, device=dev)[:, None].expand(NB, Lb).reshape(R)
    x = torch.where((jrow == 0)[..., None], m.E[tk.gather(1, pos.clamp(max=T - 1))].float(), mask_emb)
    kp = torch.arange(T, device=dev)
    base_vis = kp[None, None, :] < srow[..., None]                       # [B, R, T]
    swa_vis = base_vis & (pos[..., None] - kp[None, None, :] < m.n_swa)
    self_vis = (blk[:, None] == blk[None, :])[None].expand(Bn, R, R)
    mask_full = torch.cat([base_vis, self_vis], -1)[:, None]
    mask_swa = torch.cat([swa_vis, self_vis], -1)[:, None]
    for il, L in enumerate(m.layers):
        h = m.rms(x, L["attn_norm"])
        if not L["attn"]:
            bcx = lin(h, il, "in_proj", True)
            Bm, Cm, X = bcx[..., :2048], bcx[..., 2048:4096], bcx[..., 4096:]
            bxd = (Bm * X).reshape(Bn, NB, Lb, 2048)
            bb = cache[il]                                                # [B, T, 2048] f16
            conv = 0
            for o in range(7):
                w = L["conv"][:, 0, 6 - o]                                # weight for position pos - o
                drow = F.pad(bxd, (0, 0, o, 0))[:, :, :Lb].reshape(Bn, R, 2048)
                bpos = (pos - o)
                brow = bb.gather(1, bpos.clamp(min=0)[..., None].expand(Bn, R, 2048)).float()
                brow = brow * (bpos >= 0)[..., None]
                conv = conv + w * torch.where((jrow >= o)[..., None], drow, brow)
            o_ = lin(Cm * conv, il, "out_proj", True)
        else:
            y = lin(h, il, "qkvg", True)
            q = m.rms(y[..., :2048].reshape(Bn, R, 16, 128), L["q_norm"])
            k = m.rms(y[..., 2048:2560].reshape(Bn, R, 4, 128), L["k_norm"])
            v = y[..., 2560:3072].reshape(Bn, R, 4, 128)
            g = y[..., 3072:]
            base, fac = (10000.0, None) if L["swa"] else (1e6, m.ff)
            q, k = rope_pos(q, pos, base, fac), rope_pos(k, pos, base, fac)
            kb, vb = cache[il]
            K = torch.cat([kb.float(), k], 1).repeat_interleave(4, 2)
            V = torch.cat([vb.float(), v], 1).repeat_interleave(4, 2)
            a = F.scaled_dot_product_attention(q.transpose(1, 2), K.transpose(1, 2), V.transpose(1, 2),
                                               attn_mask=mask_swa if L["swa"] else mask_full)
            o_ = lin((a.transpose(1, 2) * torch.sigmoid(g)[..., None]).reshape(Bn, R, 2048), il, "wo", True)
        x = x + m.rms(o_, L["post_attn"])
        h = m.rms(x, L["ffn_norm"])
        gu = lin(h, il, "gateup", True)
        x = x + m.rms(lin(F.silu(gu[..., :7680]) * gu[..., 7680:], il, "down", True), L["post_ffn"])
    return m.rms(x, m.out_norm), pos


def sample_starts(ids):
    # pending token = a generated token (position >= plen), with all Lb-1 drafted positions inside the record
    s = np.zeros((len(ids), NB), dtype=np.int64)
    for b, r in enumerate(ids):
        hi = T - Lb
        lo = min(plen[r], hi)
        s[b] = rng.integers(lo, hi + 1, size=NB)
    return torch.from_numpy(s).to(dev)


def step_loss(ids, train=True):
    tk = torch.from_numpy(toks[ids]).to(dev)
    starts = sample_starts(ids)
    hb, cache = base_pass(tk)
    with torch.set_grad_enabled(train):
        hd, pos = draft_pass(tk, starts, cache)
        Bn, R = pos.shape
        jrow = torch.arange(Lb, device=dev).repeat(NB)[None].expand(Bn, R)
        act = jrow >= 1
        dl = (hd[act].to(m.dtype) @ m.E.T).float()                    # draft logits, rows j >= 1
        tgt = tk.gather(1, pos)[act]
        with torch.no_grad():
            vl = (hb.gather(1, (pos - 1).clamp(min=0)[..., None].expand(Bn, R, 2048))[act].to(m.dtype) @ m.E.T).float()
        log_q, log_p = F.log_softmax(dl, -1), F.log_softmax(vl, -1)
        acc = torch.logsumexp(torch.minimum(log_q, log_p), -1).exp().clamp(0, 1).reshape(Bn * NB, Lb - 1)
        el = 1 - torch.cumprod(acc, 1).sum(1).mean() / (Lb - 1)
        w = torch.exp(-args.decay * (jrow[act].float() - 1))
        ce = (F.cross_entropy(dl, tgt, reduction="none") * w).sum() / w.sum()
        loss = args.el * el + args.ce * ce
        hit = (dl.argmax(-1) == tgt).reshape(Bn * NB, Lb - 1)
        greedy_ok = (vl.argmax(-1) == tgt).float().mean()            # sanity: data == LFM3 greedy
    return loss, el, ce, hit, greedy_ok


def evaluate():
    hits = []
    with torch.no_grad():
        for i in range(0, len(eval_ids), args.bs):
            _, _, _, hit, gok = step_loss(eval_ids[i:i + args.bs], train=False)
            hits.append(hit.float())
    h = torch.cat(hits)
    lead = torch.cumprod(h, 1)
    per = h.mean(0).tolist()
    exp_k = [lead[:, :k].sum(1).mean().item() for k in range(1, Lb)]
    return per, exp_k, gok.item()


per, ek, gok = evaluate()
print(f"step 0 eval: per-position acc {[round(x, 3) for x in per]} accepted/block by draft len {[round(x, 2) for x in ek]} (greedy check {gok:.3f})", flush=True)
t0 = time.time()
for step in range(1, args.steps + 1):
    lr = args.lr * min(1.0, step / 100) * (0.5 * (1 + math.cos(math.pi * step / args.steps)))
    for gp in opt.param_groups:
        gp["lr"] = lr
    ids = rng.choice(train_ids, size=args.bs, replace=False)
    loss, el, ce, hit, _ = step_loss(ids)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    if step % 50 == 0:
        lead = torch.cumprod(hit.float(), 1).sum(1).mean().item()
        print(f"step {step} loss {loss.item():.3f} el {el.item():.3f} ce {ce.item():.3f} train accepted/block {lead:.2f} ({time.time() - t0:.0f}s)", flush=True)
    if step % args.eval_every == 0 or step == args.steps:
        per, ek, gok = evaluate()
        print(f"step {step} eval: per-position acc {[round(x, 3) for x in per]} accepted/block by draft len {[round(x, 2) for x in ek]} (greedy check {gok:.3f})", flush=True)
        torch.save({"lora": {f"{k[0]}.{k[1]}": (a.detach().cpu(), b.detach().cpu()) for k, (a, b) in lora.items()},
                    "mask_emb": mask_emb.detach().cpu(), "args": vars(args)}, args.out)
