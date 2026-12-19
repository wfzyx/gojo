#!/usr/bin/env python3
# Train the PHOTON-style sidecar v2 (multi-depth features, EAGLE-3 style) for gojo.
# Step 0 state = fc_feat([rms(f5); rms(f13); rms(f21); rms(h)]) from LFM3 (normed inputs of layers 5/13/21 + final latent);
# later draft steps use the drafter's own previous output state instead.
#
# LFM3's final normed hidden state h_t is the chunk latent. The sidecar is a small local decoder that, starting from
# a latent, autoregressively predicts the next latents and tokens of the chunk; LFM3 then verifies the whole chunk in
# one batched pass, so the output is exactly LFM3's.  Draft tokens are scored with LFM3's own (frozen) embedding
# restricted to a draft vocabulary.
#
# data: records of int32[L] tokens + f16[L][2048] latents (gojo gendata), first P tokens are corpus prompt.
import argparse, math, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--feats", required=True)
ap.add_argument("--gguf", required=True)
ap.add_argument("--llama", required=True, help="llama.cpp checkout (for gguf-py)")
ap.add_argument("--out", required=True)
ap.add_argument("--L", type=int, default=256)
ap.add_argument("--P", type=int, default=64)
ap.add_argument("--d", type=int, default=1024)
ap.add_argument("--ff", type=int, default=2816)
ap.add_argument("--heads", type=int, default=8)
ap.add_argument("--win", type=int, default=32)
ap.add_argument("--vocab", type=int, default=32768)
ap.add_argument("--unroll", type=int, default=4)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--steps", type=int, default=6000)
ap.add_argument("--lr", type=float, default=6e-4)
ap.add_argument("--eval", type=int, default=64, help="held-out records")
args = ap.parse_args()
dev = "cuda"
torch.manual_seed(0)

sys.path.insert(0, os.path.join(args.llama, "gguf-py"))
from gguf import GGUFReader
from gguf.quants import dequantize

NE = 2048
REC = args.L * 4 + args.L * NE * 2
raw = np.memmap(args.data, dtype=np.uint8, mode="r")
nrec = raw.shape[0] // REC
print(f"{nrec} records", flush=True)
toks = np.stack([raw[i * REC:i * REC + args.L * 4].view(np.int32) for i in range(nrec)])
def latents(i):
    return raw[i * REC + args.L * 4:(i + 1) * REC].view(np.float16).reshape(args.L, NE)
FREC = 3 * args.L * NE * 2
fraw = np.memmap(args.feats, dtype=np.uint8, mode="r")
assert fraw.shape[0] // FREC >= nrec, "feature file shorter than data"
def feats(i):
    return fraw[i * FREC:(i + 1) * FREC].view(np.float16).reshape(3, args.L, NE)

# draft vocabulary: most frequent tokens in the LFM3-generated region
cnt = np.bincount(toks[:, args.P:].ravel(), minlength=128000)
vocab = np.argsort(-cnt)[:args.vocab]
cov = cnt[vocab].sum() / cnt.sum()
print(f"draft vocab {args.vocab}: covers {cov * 100:.2f}% of generated tokens", flush=True)
remap = np.full(128000, -1, dtype=np.int64); remap[vocab] = np.arange(args.vocab)

rd = GGUFReader(args.gguf)
te = next(t for t in rd.tensors if t.name == "token_embd.weight")
E = torch.from_numpy(dequantize(te.data, te.tensor_type).reshape(128000, NE).astype(np.float16)).to(dev)
Ev = E[torch.from_numpy(vocab).to(dev)].contiguous()  # [V, 2048]

def rope(x, pos):  # x [B, T, H, hd]; NEOX
    hd = x.shape[-1]; half = hd // 2
    inv = 1.0 / (10000 ** (torch.arange(half, device=x.device, dtype=torch.float32) / half))
    ang = pos[:, None].float() * inv[None, :]
    c, s = ang.cos()[None, :, None, :], ang.sin()[None, :, None, :]
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1).to(x.dtype)

class Sidecar(nn.Module):
    def __init__(s, d, ff, heads):
        super().__init__()
        s.d, s.h, s.hd = d, heads, d // heads
        s.fnorm = nn.ModuleList([nn.RMSNorm(NE, eps=1e-5) for _ in range(4)])
        s.fc_feat = nn.Linear(4 * NE, d, bias=False)
        s.in_norm_z = nn.RMSNorm(d, eps=1e-5)
        s.in_norm_e = nn.RMSNorm(NE, eps=1e-5)
        s.fc = nn.Linear(d + NE, d, bias=False)
        s.n1 = nn.RMSNorm(d, eps=1e-5)
        s.qkv = nn.Linear(d, 3 * d, bias=False)
        s.o = nn.Linear(d, d, bias=False)
        s.n2 = nn.RMSNorm(d, eps=1e-5)
        s.gu = nn.Linear(d, 2 * ff, bias=False)
        s.down = nn.Linear(ff, d, bias=False)
        s.n3 = nn.RMSNorm(d, eps=1e-5)
        s.out = nn.Linear(d, NE, bias=False)
        s.out_norm = nn.RMSNorm(NE, eps=1e-5)
    def feat(s, F4):  # F4: list of 4 tensors [B, T, NE]
        return s.fc_feat(torch.cat([n(f) for n, f in zip(s.fnorm, F4)], -1))
    def forward(s, z, emb, win):
        B, T, _ = z.shape
        x = s.fc(torch.cat([s.in_norm_z(z), s.in_norm_e(emb)], -1))
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, s.hd).unbind(2)
        pos = torch.arange(T, device=x.device)
        q, k = rope(q, pos), rope(k, pos)
        i = pos[:, None]; j = pos[None, :]
        mask = (j <= i) & (i - j < win)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask)
        x = x + s.o(a.transpose(1, 2).reshape(B, T, s.d))
        g, u = s.gu(s.n2(x)).chunk(2, -1)
        x = x + s.down(F.silu(g) * u)
        return x, s.out_norm(s.out(s.n3(x)))   # (state for the next draft step, predicted latent for the head)

model = Sidecar(args.d, args.ff, args.heads).to(dev)
npar = sum(p.numel() for p in model.parameters())
print(f"sidecar params {npar / 1e6:.1f}M", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min(1, (st + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(st, args.steps) / args.steps)))

ntrain = nrec - args.eval
def batch(ids):
    H = torch.from_numpy(np.stack([latents(i) for i in ids])).to(dev)          # [B, L, 2048] f16
    Tk = torch.from_numpy(toks[ids].astype(np.int64)).to(dev)                    # [B, L]
    Fs = torch.from_numpy(np.stack([feats(i) for i in ids])).to(dev)           # [B, 3, L, 2048]
    return H, Tk, Fs

def run(H, Tk, Fs, unroll):
    # step k: position t consumes (state for t, token t+1) and predicts token t+2.
    emb = E[Tk[:, 1:]]
    tgt_tok = torch.from_numpy(remap).to(dev)[Tk[:, 2:]]
    valid = tgt_tok >= 0
    valid[:, :args.P - 2] = False
    losses, accs = [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = model.feat([Fs[:, 0, :-1].float(), Fs[:, 1, :-1].float(), Fs[:, 2, :-1].float(), H[:, :-1].float()])
        for k in range(unroll):
            st, pred = model(z, emb.float(), args.win)
            logits = pred[:, :-1][valid] @ Ev.T.to(pred.dtype)
            losses.append(F.cross_entropy(logits.float(), tgt_tok[valid]))
            accs.append((logits.argmax(-1) == tgt_tok[valid]).float().mean())
            # next step: position t+1 uses the drafter's own state from position t
            z = torch.cat([z[:, :1], st[:, :-1]], 1)
    return losses, accs

def evaluate():
    model.eval(); tot = None
    with torch.no_grad():
        for b0 in range(ntrain, nrec, args.bs):
            ids = list(range(b0, min(nrec, b0 + args.bs)))
            _, accs = run(*batch(ids), args.unroll + 2)
            a = torch.stack(accs)
            tot = a if tot is None else tot + a
    model.train()
    nb = math.ceil(args.eval / args.bs)
    acc = (tot / nb).tolist()
    # expected accepted tokens for a chain of len(acc), assuming independent per-step acceptance given the prefix
    exp_acc, run_p = 0.0, 1.0
    for a in acc: run_p *= a; exp_acc += run_p
    return acc, exp_acc

t0 = time.time()
rng = np.random.default_rng(0)
for st in range(args.steps + 1):
    if st % 500 == 0:
        acc, ea = evaluate()
        print(f"step {st} eval per-step acc {[round(a, 3) for a in acc]} expected accepted/chunk {ea:.2f} ({time.time() - t0:.0f}s)", flush=True)
    if st == args.steps: break
    ids = rng.integers(0, ntrain, args.bs)
    losses, accs = run(*batch(ids), args.unroll)
    loss = sum(w * l for w, l in zip([1.0, 0.9, 0.8, 0.7, 0.6, 0.5][:len(losses)], losses))
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    if st % 100 == 0:
        print(f"step {st} loss {loss.item():.3f} acc {[round(a.item(), 3) for a in accs]}", flush=True)

torch.save({"state": model.state_dict(), "vocab": vocab, "args": vars(args)}, args.out)
print("saved", args.out)
