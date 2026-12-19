#!/usr/bin/env python3
# Train the PHOTON-style sidecar (chunk drafter) for gojo.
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
ap.add_argument("--plen", default="", help="int32 prompt length per record (default: --P for all)")
ap.add_argument("--tf", default="", help="teacher-forced conversations: int32 [len, ids...] (latents from the PyTorch LFM3)")
ap.add_argument("--tf-every", type=int, default=2, help="every Nth training step is a teacher-forced batch")
ap.add_argument("--tf-len", type=int, default=512)
ap.add_argument("--tf-bs", type=int, default=8)
ap.add_argument("--evalonly", default="", help="checkpoint to evaluate instead of training")
ap.add_argument("--fakeq4", action="store_true", help="with --evalonly: round-trip exported weights through Q4_0")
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

# draft vocabulary: most frequent tokens in the LFM3-generated region
plen = np.fromfile(args.plen, dtype=np.int32).astype(np.int64) if args.plen else np.full(nrec, args.P, dtype=np.int64)
assert len(plen) == nrec, (len(plen), nrec)
gen_mask = np.arange(args.L)[None, :] >= plen[:, None]
cnt = np.bincount(toks[gen_mask].ravel(), minlength=128000)
vocab = np.argsort(-cnt)[:args.vocab]
cov = cnt[vocab].sum() / cnt.sum()
print(f"draft vocab {args.vocab}: covers {cov * 100:.2f}% of generated tokens", flush=True)
remap = np.full(128000, -1, dtype=np.int64); remap[vocab] = np.arange(args.vocab)

rd = GGUFReader(args.gguf)
te = next(t for t in rd.tensors if t.name == "token_embd.weight")
E = torch.from_numpy(dequantize(te.data, te.tensor_type).reshape(128000, NE).astype(np.float16)).to(dev)
Ev = E[torch.from_numpy(vocab).to(dev)].contiguous()  # [V, 2048]

# teacher-forced conversations: LFM3 latents computed on the fly; targets = LFM3's greedy choice at each position
tf_convs = []
if args.tf:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from lfm3_torch import LFM3
    a = np.fromfile(args.tf, dtype=np.int32); i = 0
    while i < len(a):
        n = int(a[i]); c = a[i + 1:i + 1 + n]; i += 1 + n
        if n >= args.tf_len: tf_convs.append(c[:args.tf_len].astype(np.int64))
    print(f"teacher-forced: {len(tf_convs)} conversations of >= {args.tf_len} tokens", flush=True)
    teacher = LFM3(args.gguf, args.llama, dev)
IM_START, IM_END, ASSIST, NL = 124899, 124900, 63514, 207
def assistant_mask(t):  # True for tokens inside an assistant turn (content and its <|im_end|>)
    m = np.zeros(len(t), dtype=bool); on = False
    for j in range(len(t)):
        if on: m[j] = True
        if t[j] == IM_END: on = False
        if j >= 2 and t[j] == NL and t[j - 1] == ASSIST and t[j - 2] == IM_START: on = True
    return m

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
        s.in_norm_h = nn.RMSNorm(NE, eps=1e-5)
        s.in_norm_e = nn.RMSNorm(NE, eps=1e-5)
        s.fc = nn.Linear(2 * NE, d, bias=False)
        s.n1 = nn.RMSNorm(d, eps=1e-5)
        s.qkv = nn.Linear(d, 3 * d, bias=False)
        s.o = nn.Linear(d, d, bias=False)
        s.n2 = nn.RMSNorm(d, eps=1e-5)
        s.gu = nn.Linear(d, 2 * ff, bias=False)
        s.down = nn.Linear(ff, d, bias=False)
        s.n3 = nn.RMSNorm(d, eps=1e-5)
        s.out = nn.Linear(d, NE, bias=False)
        s.out_norm = nn.RMSNorm(NE, eps=1e-5)  # predicted latent lives in LFM3's post-norm space
    def forward(s, hfeat, emb, win):
        B, T, _ = hfeat.shape
        x = s.fc(torch.cat([s.in_norm_h(hfeat), s.in_norm_e(emb)], -1))
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, s.hd).unbind(2)
        pos = torch.arange(T, device=x.device)
        q, k = rope(q, pos), rope(k, pos)
        i = pos[:, None]; j = pos[None, :]
        mask = (j <= i) & (i - j < win)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask)
        x = x + s.o(a.transpose(1, 2).reshape(B, T, s.d))
        g, u = s.gu(s.n2(x)).chunk(2, -1)
        x = x + s.down(F.silu(g) * u)
        return s.out_norm(s.out(s.n3(x)))

model = Sidecar(args.d, args.ff, args.heads).to(dev)
npar = sum(p.numel() for p in model.parameters())
print(f"sidecar params {npar / 1e6:.1f}M", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min(1, (st + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(st, args.steps) / args.steps)))

ntrain = nrec - args.eval
remap_t = torch.from_numpy(remap).to(dev)
def batch(ids):
    H = torch.from_numpy(np.stack([latents(i) for i in ids])).to(dev)          # [B, L, 2048] f16
    Tk = torch.from_numpy(toks[ids].astype(np.int64)).to(dev)                    # [B, L]
    Pl = torch.from_numpy(plen[ids]).to(dev)
    tgt = remap_t[Tk[:, 2:]]                                                     # token t+2, t in [0, L-2)
    ok = torch.arange(args.L - 2, device=dev)[None, :] >= (Pl[:, None] - 2)    # target inside the generated region
    return H, Tk, tgt, ok

def tf_batch(rng):
    sel = rng.integers(0, len(tf_convs), args.tf_bs)
    Tk = torch.from_numpy(np.stack([tf_convs[i] for i in sel])).to(dev)
    H = teacher.forward(Tk).to(torch.float16)                                    # [B, T, 2048]
    greedy = torch.cat([(H[b] @ E.T).argmax(-1)[None] for b in range(len(sel))])  # LFM3's choice after each position
    tgt = remap_t[greedy[:, 1:-1]]                                               # greedy token at t+2 (given h_{t+1})
    ok = torch.from_numpy(np.stack([assistant_mask(tf_convs[i])[2:] for i in sel])).to(dev)
    return H, Tk, tgt, ok

def run(H, Tk, tgt_tok, ok, unroll):
    # step k: position t consumes (latent estimate of h_t, token t+1) and predicts h_{t+1}, token t+2.
    L = H.shape[1]
    emb = E[Tk[:, 1:]]                         # token t+1 for t in [0, L-1)
    feat = H[:, :-1]
    losses, accs = [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for k in range(unroll):
            pred = model(feat.float(), emb.float(), args.win)          # [B, L-1, 2048]: latent of t+1
            p = pred[:, :-1]                                           # t in [0, L-2)
            # score only positions whose target is in LFM3's generated region and inside the vocab
            valid = (tgt_tok >= 0) & ok
            logits = p[valid] @ Ev.T.to(p.dtype)
            ce = F.cross_entropy(logits.float(), tgt_tok[valid])
            reg = F.smooth_l1_loss(p.float(), H[:, 1:-1].float())
            losses.append(ce + 0.5 * reg)
            accs.append((logits.argmax(-1) == tgt_tok[valid]).float().mean())
            # next step: position t+1 now uses the predicted latent of t+1 (the drafter's own output)
            feat = torch.cat([H[:, :1], pred[:, :-1].to(H.dtype)], 1)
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

def q4_roundtrip(w):  # llama.cpp Q4_0 along the input dim (blocks of 32)
    sh = w.shape; b = w.float().reshape(-1, 32)
    amax_i = b.abs().argmax(1, keepdim=True); mx = b.gather(1, amax_i)
    d = mx / -8; inv = torch.where(d != 0, 1 / d, torch.zeros_like(d))
    q = torch.clamp(torch.floor(b * inv + 8.5), 0, 15)
    return ((q - 8) * d).reshape(sh).to(w.dtype)

if args.evalonly:
    ck = torch.load(args.evalonly, map_location=dev, weights_only=False)  # our own checkpoint
    model.load_state_dict(ck["state"])
    if args.fakeq4:
        with torch.no_grad():
            for n, mod in model.named_modules():
                if isinstance(mod, nn.Linear): mod.weight.copy_(q4_roundtrip(mod.weight))
            Ev = q4_roundtrip(Ev)
    acc, ea = evaluate()
    print(f"eval{' (Q4_0 weights)' if args.fakeq4 else ''} per-step acc {[round(a, 3) for a in acc]} expected accepted/chunk {ea:.2f}")
    raise SystemExit

t0 = time.time()
rng = np.random.default_rng(0)
for st in range(args.steps + 1):
    if st % 500 == 0:
        acc, ea = evaluate()
        print(f"step {st} eval per-step acc {[round(a, 3) for a in acc]} expected accepted/chunk {ea:.2f} ({time.time() - t0:.0f}s)", flush=True)
    if st == args.steps: break
    if tf_convs and st % args.tf_every == args.tf_every - 1:
        losses, accs = run(*tf_batch(rng), args.unroll)
    else:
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
