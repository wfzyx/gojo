#!/usr/bin/env python3
"""Test support for gojo --lora (numpy only): synthetic GGUF LoRAs and CPU-merged GGUFs.

  lora_test_tool.py make  BASE.gguf OUT_LORA.gguf [--rank 16] [--alpha 32] [--zero-b] [--f32] [--seed 1]
      A random adapter on every attn q/k/v/output, shortconv in/out and dense ffn gate/up/down matrix of BASE.
  lora_test_tool.py merge BASE.gguf LORA.gguf OUT.gguf [--scale 1.0]
      OUT = BASE with every targeted matrix replaced by an F32 tensor W + scale * alpha / r * B A  (W dequantised on the CPU;
      F32 / F16 / BF16 / Q8_0 / Q6_K sources).  `gojo gen --lora` on BASE must match `gojo gen` on OUT.
"""
import argparse
import re
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_lora_gguf import GGML_F16, GGML_F32, read_gguf_info, write_gguf  # noqa: E402

ALIGN = 32
TARGET = re.compile(r"blk\.\d+\.(attn_q|attn_k|attn_v|attn_output|shortconv\.in_proj|shortconv\.out_proj|ffn_gate|ffn_up|ffn_down)\.weight$")
BLOCK = {0: (1, 4), 1: (1, 2), 30: (1, 2), 8: (32, 34), 14: (256, 210)}


class Gguf:
    def __init__(self, path):
        self.path = path
        f = open(path, "rb")
        self.f = f
        f.read(4)
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        assert ver == 3
        kv_start = f.tell()
        for _ in range(nkv):
            self._skip_kv()
        self.kv_bytes = open(path, "rb").read(f.tell())[kv_start:]
        self.nkv = nkv
        self.tensors = []  # (name, dims(ggml order), type, offset)
        for _ in range(nt):
            n = self._s()
            (nd,) = struct.unpack("<I", f.read(4))
            d = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
            ty, off = struct.unpack("<IQ", f.read(12))
            self.tensors.append((n, d, ty, off))
        self.align = ALIGN
        self.data_start = (f.tell() + ALIGN - 1) // ALIGN * ALIGN
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def _s(self):
        (n,) = struct.unpack("<Q", self.f.read(8))
        return self.f.read(n).decode()

    def _skip_val(self, t):
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t in sz:
            self.f.read(sz[t])
        elif t == 8:
            self._s()
        elif t == 9:
            et, n = struct.unpack("<IQ", self.f.read(12))
            for _ in range(n):
                self._skip_val(et)

    def _skip_kv(self):
        self._s()
        (t,) = struct.unpack("<I", self.f.read(4))
        self._skip_val(t)

    def nbytes(self, dims, ty):
        be, bb = BLOCK[ty]
        n = 1
        for d in dims:
            n *= d
        return n // be * bb

    def raw(self, t):
        n, d, ty, off = t
        return self.mm[self.data_start + off: self.data_start + off + self.nbytes(d, ty)]

    def f32(self, t):
        n, d, ty, off = t
        raw = np.asarray(self.raw(t))
        shape = tuple(reversed(d))
        if ty == 0:
            return raw.view(np.float32).reshape(shape)
        if ty == 1:
            return raw.view(np.float16).astype(np.float32).reshape(shape)
        if ty == 30:
            return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if ty == 8:
            b = raw.reshape(-1, 34)
            dd = b[:, :2].copy().view(np.float16).astype(np.float32)
            return (b[:, 2:].view(np.int8).astype(np.float32) * dd).reshape(shape)
        if ty == 14:
            b = raw.reshape(-1, 210)
            ql, qh = b[:, :128].reshape(-1, 2, 64), b[:, 128:192].reshape(-1, 2, 32)
            sc = b[:, 192:208].view(np.int8).astype(np.float32).reshape(-1, 2, 8)
            dd = b[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(-1, 1, 1)
            out = np.empty((b.shape[0], 2, 4, 32), np.float32)
            lo1, lo2 = ql[:, :, :32], ql[:, :, 32:]
            q = [
                (lo1 & 15) | (((qh >> 0) & 3) << 4),
                (lo2 & 15) | (((qh >> 2) & 3) << 4),
                (lo1 >> 4) | (((qh >> 4) & 3) << 4),
                (lo2 >> 4) | (((qh >> 6) & 3) << 4),
            ]
            # scale index per element l: sc[l // 16 + 2 * i]
            for i in range(4):
                s = np.repeat(sc[:, :, [i * 2, i * 2 + 1]], 16, axis=2)  # [blk, half, 32]
                out[:, :, i, :] = dd * s * (q[i].astype(np.float32) - 32.0)
            return out.reshape(shape)
        raise SystemExit(f"error: cannot dequantise ggml type {ty} of {n}")


def cmd_make(a):
    _, base_t = read_gguf_info(a.base)
    kv, _ = read_gguf_info(a.base)
    rng = np.random.default_rng(a.seed)
    ty = GGML_F32 if a.f32 else GGML_F16
    out = []
    for n, shape in base_t.items():
        if not TARGET.search(n) or len(shape) != 2:
            continue
        N, K = shape
        A = (rng.standard_normal((a.rank, K)) * 0.02).astype(np.float32)
        B = np.zeros((N, a.rank), np.float32) if a.zero_b else (rng.standard_normal((N, a.rank)) * 0.01).astype(np.float32)
        out.append((n + ".lora_a", A, ty))
        out.append((n + ".lora_b", B, ty))
    size = write_gguf(a.out, kv["general.architecture"], "synthetic-test-lora", a.alpha, out)
    print(f"wrote {a.out}: {len(out) // 2} pairs, r={a.rank}, alpha={a.alpha}, {size / 1e6:.1f} MB")


def cmd_merge(a):
    lkv, lt = read_gguf_info(a.lora)
    alpha = float(lkv["adapter.lora.alpha"])
    lg = Gguf(a.lora)
    lora = {t[0]: t for t in lg.tensors}
    base = Gguf(a.base)
    names = {t[0] for t in base.tensors}
    merged = {}
    for n in names:
        if n + ".lora_a" in lora:
            A = lg.f32(lora[n + ".lora_a"])
            B = lg.f32(lora[n + ".lora_b"])
            W = base.f32(next(t for t in base.tensors if t[0] == n))
            r = A.shape[0]
            merged[n] = (W.astype(np.float64) + a.scale * alpha / r * (B.astype(np.float64) @ A.astype(np.float64))).astype(np.float32)
    print(f"merging {len(merged)} tensors (scale {a.scale}, alpha {alpha})")
    head = [b"GGUF", struct.pack("<IQQ", 3, len(base.tensors), base.nkv), base.kv_bytes]
    infos, off = [], 0
    blobs = []
    for n, d, ty, o in base.tensors:
        if n in merged:
            data = merged[n].tobytes()
            nty = GGML_F32
        else:
            data = None
            nty = ty
        size = len(data) if data is not None else base.nbytes(d, ty)
        infos.append((n, d, nty, off))
        blobs.append((n, data))
        off += (size + ALIGN - 1) // ALIGN * ALIGN
    for n, d, ty, o in infos:
        nb = n.encode()
        head.append(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(d)) + struct.pack("<" + "Q" * len(d), *d) + struct.pack("<IQ", ty, o))
    hb = b"".join(head)
    hb += b"\0" * ((-len(hb)) % ALIGN)
    bt = {t[0]: t for t in base.tensors}
    with open(a.out, "wb") as f:
        f.write(hb)
        for n, data in blobs:
            raw = data if data is not None else bytes(base.raw(bt[n]))
            f.write(raw)
            f.write(b"\0" * ((-len(raw)) % ALIGN))
    print(f"wrote {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make")
    m.add_argument("base")
    m.add_argument("out")
    m.add_argument("--rank", type=int, default=16)
    m.add_argument("--alpha", type=float, default=32.0)
    m.add_argument("--zero-b", action="store_true")
    m.add_argument("--f32", action="store_true")
    m.add_argument("--seed", type=int, default=1)
    g = sp.add_parser("merge")
    g.add_argument("base")
    g.add_argument("lora")
    g.add_argument("out")
    g.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    (cmd_make if a.cmd == "make" else cmd_merge)(a)


if __name__ == "__main__":
    main()
