#!/usr/bin/env python3
# Export a trained sidecar checkpoint to gojo's sidecar file (.photon):
#   magic "GOJOPHO1", u32 header_len, header JSON, then tensors (each 256-byte aligned, offsets in the header).
# Matrices are Q4_0 in gojo's repacked layout: qs = 16-byte blocks row-major (byte j: element j low nibble,
# element j+16 high nibble), d = f16 per block. Norm weights f32. The draft head is the LFM3 embedding rows of the
# draft vocabulary (Q4_0); vocab maps draft index -> LFM3 token id.
import argparse, json, os, sys
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--gguf", required=True)
ap.add_argument("--llama", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
sys.path.insert(0, os.path.join(args.llama, "gguf-py"))
from gguf import GGUFReader
from gguf.quants import dequantize

ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
st = {k: v.float().numpy() for k, v in ck["state"].items()}
cfg = ck["args"]
vocab = np.asarray(ck["vocab"], dtype=np.int32)

def q4_0(w):  # w [N, K] f32 -> (qs bytes [N, K/32, 16], d f16 [N, K/32])
    N, K = w.shape
    b = w.reshape(N, K // 32, 32)
    idx = np.abs(b).argmax(-1)
    mx = np.take_along_axis(b, idx[..., None], -1)[..., 0]
    d = mx / -8.0
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1), 0.0)
    q = np.clip(np.floor(b * inv[..., None] + 8.5), 0, 15).astype(np.uint8)
    qs = (q[..., :16] | (q[..., 16:] << 4)).astype(np.uint8)
    return qs, d.astype(np.float16)

rd = GGUFReader(args.gguf)
te = next(t for t in rd.tensors if t.name == "token_embd.weight")
E = dequantize(te.data, te.tensor_type).reshape(128000, 2048).astype(np.float32)

mats = {
    "fc": st["fc.weight"], "qkv": st["qkv.weight"], "o": st["o.weight"],
    "gu": st["gu.weight"], "down": st["down.weight"], "out": st["out.weight"], "head": E[vocab],
}
norms = {k: st[k + ".weight"] for k in ["in_norm_h", "in_norm_e", "n1", "n2", "n3", "out_norm"]}

blobs, hdr = [], {"d": cfg["d"], "ff": cfg["ff"], "heads": cfg["heads"], "win": cfg["win"], "vocab": int(len(vocab)), "tensors": {}}
off = 0
def add(name, arr):
    global off
    raw = np.ascontiguousarray(arr).tobytes()
    pad = (-off) % 256
    blobs.append(b"\0" * pad); off += pad
    hdr["tensors"][name] = [off, len(raw)]
    blobs.append(raw); off += len(raw)
for k, w in mats.items():
    qs, d = q4_0(w)
    add(k + ".qs", qs); add(k + ".d", d)
    hdr["tensors"][k + ".qs"].append(list(w.shape))
for k, w in norms.items(): add(k, w.astype(np.float32))
add("vocab", vocab)
h = json.dumps(hdr).encode()
with open(args.out, "wb") as f:
    f.write(b"GOJOPHO1"); f.write(np.uint32(len(h)).tobytes()); f.write(h)
    for b in blobs: f.write(b)
print("wrote", args.out, f"{(off) / 2**20:.1f} MiB", {k: v[2] if len(v) > 2 else None for k, v in hdr["tensors"].items() if k.endswith('.qs')})
