#!/usr/bin/env python3
"""Synthetic muse-glimmer GGUF with random Magnitude Elastic (EQ1..EQ8) tensors, no real weights.

A tiny 4-layer model (d=512, 4/2 heads, hd=128, ff=1024, V=1024) whose projections, token_embd and output use a *mix* of EQ1..EQ8
(canonical Dual-Bank wire format, ggml ids 10101..10108) with the `.scale` (F32) / `.row_scale` (F16) companion tensors of the
magnitudedev/Muse-Glimmer-1.5-30B-Magnitude files. For `gojo verify-arch` (muse backend vs --generic) and the --eq-* load paths.

  python3 -I scripts/make_eq_test_gguf.py out.gguf [seed] [fixed_bits]
"""
import random
import struct
import sys

EQ_BYTES = {1: 35, 2: 68, 3: 101, 4: 134, 5: 169, 6: 202, 7: 235, 8: 268}
D, NH, NKV, HD, FF, V, NL = 512, 4, 2, 128, 1024, 1024, 4


def eq_blob(rng, bits, rows, k):
    sb, nblk = EQ_BYTES[bits], rows * k // 256
    out = bytearray(rng.randbytes(nblk * sb))
    for b in range(nblk):
        o = b * sb
        out[o] = (rng.randrange(5, 9) << 3) | rng.randrange(8)  # UE4M3 scale ~ 0.25 .. 2
        if bits > 4:
            out[o + 134] = (rng.randrange(3, 9) << 3) | rng.randrange(8)  # bank-1 relative scale
    return bytes(out)


def pad(n, a=32):
    return (n + a - 1) // a * a


def main():
    path = sys.argv[1]
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 7)
    fixed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    tensors = []  # (name, dims, ggml type, bytes)

    def f32(name, dims, vals):
        tensors.append((name, dims, 0, struct.pack("<%df" % len(vals), *vals)))

    def f16(name, dims, vals):
        tensors.append((name, dims, 1, b"".join(struct.pack("<e", v) for v in vals)))

    def eq(stem, k, rows, tscale):
        bits = fixed or rng.randrange(1, 9)
        tensors.append((stem + ".weight", [k, rows], 10100 + bits, eq_blob(rng, bits, rows, k)))
        f32(stem + ".scale", [1], [tscale])
        f16(stem + ".row_scale", [rows], [rng.uniform(0.7, 1.3) for _ in range(rows)])

    ts = 0.0035
    eq("token_embd", D, V, ts)
    eq("output", D, V, ts)
    f32("output_norm.weight", [D], [1.0] * D)
    for il in range(NL):
        p = "blk.%d." % il
        for n in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm"):
            f32(p + n + ".weight", [D], [rng.uniform(0.8, 1.2) for _ in range(D)])
        f32(p + "attn_q_norm.weight", [HD], [1.0] * HD)
        f32(p + "attn_k_norm.weight", [HD], [1.0] * HD)
        eq(p + "attn_q", D, NH * HD, ts)
        eq(p + "attn_k", D, NKV * HD, ts)
        eq(p + "attn_v", D, NKV * HD, ts)
        eq(p + "attn_gate", D, NH * HD, ts)
        eq(p + "attn_output", NH * HD, D, ts)
        eq(p + "ffn_gate", D, FF, ts)
        eq(p + "ffn_up", D, FF, ts)
        eq(p + "ffn_down", FF, D, ts)

    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    kv = []

    def put(key, t, val):
        kv.append(s(key) + struct.pack("<I", t) + val)

    u32 = lambda x: struct.pack("<I", x)
    f32v = lambda x: struct.pack("<f", x)
    put("general.architecture", 8, s("muse-glimmer"))
    for k, v in (("block_count", NL), ("embedding_length", D), ("feed_forward_length", FF), ("attention.head_count", NH),
                 ("attention.head_count_kv", NKV), ("attention.key_length", HD), ("attention.value_length", HD),
                 ("attention.sliding_window", 64), ("rope.dimension_count", HD), ("context_length", 4096), ("vocab_size", V)):
        put("muse-glimmer." + k, 4, u32(v))
    put("muse-glimmer.rope.freq_base", 6, f32v(500000.0))
    put("muse-glimmer.attention.layer_norm_rms_epsilon", 6, f32v(1e-5))
    put("muse-glimmer.final_logit_softcapping", 6, f32v(20.0))
    put("muse-glimmer.logit_scale", 6, f32v(0.1961161345243454))
    pat = [True, True, True, False][:NL]
    put("muse-glimmer.attention.sliding_window_pattern", 9, struct.pack("<IQ", 7, NL) + bytes(1 if b else 0 for b in pat))
    put("magnitude.input_basis.version", 4, u32(1))
    put("magnitude.input_basis.kind", 8, s("rht256"))

    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(kv)
    infos, off = b"", 0
    for name, dims, ty, data in tensors:
        infos += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", ty, off)
        off += pad(len(data))
    with open(path, "wb") as f:
        hdr = head + infos
        f.write(hdr + b"\0" * (pad(len(hdr)) - len(hdr)))
        for _, _, _, data in tensors:
            f.write(data + b"\0" * (pad(len(data)) - len(data)))
    print("wrote", path, "%d tensors" % len(tensors))


main()
