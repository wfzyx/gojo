#!/usr/bin/env python3
"""Convert a HF PEFT LoRA adapter (adapter_model.safetensors + adapter_config.json) to a GGUF LoRA gojo loads with --lora.

Needs only numpy.  Output is the standard llama.cpp GGUF LoRA layout:
  general.type = "adapter", adapter.type = "lora", adapter.lora.alpha = lora_alpha,
  one pair per target:  <gguf base tensor name>.lora_a  (numpy [r, in])   and  .lora_b  (numpy [out, r]),  F16 (default) or F32.
At run time gojo scales the delta by alpha / r (times the FILE:SCALE factor of --lora).

Fused GGUF tensors.  A base GGUF may fuse projections (qwen4exp: attn_qkv_gate = in_proj_qkv rows then in_proj_z rows,
ssm_beta_alpha, hc_*_down_inject).  The converter writes each HF projection under its UNFUSED GGUF name (attn_qkv.weight,
attn_gate.weight, ssm_beta.weight, ssm_alpha.weight, hc_attn_down.weight, hc_attn_inject.weight, ...); gojo resolves the
slice offset inside the fused tensor at load time, so one adapter works on fused and unfused bases.

qwen4exp quirks handled here:
  * Gated DeltaNet value heads.  HF stores V heads grouped (head h uses key head h // R); the qwen4exp GGUF (and gojo's GDN
    kernel, key head = h % NK) stores them tiled.  in_proj_qkv (V rows), in_proj_z, in_proj_a, in_proj_b (B rows) and
    out_proj (A columns) are permuted to match.  --no-v-reorder disables it.
  * self_attn.indexer.index_qk_proj (q rows then k rows) is split into indexer.q_proj / indexer.k_proj.

usage: convert_lora_gguf.py ADAPTER_DIR|adapter_model.safetensors [-o OUT.gguf] [--outtype f16|f32] [--config adapter_config.json]
       [--base-gguf BASE.gguf ...]   check every mapped tensor against the base GGUF (all shards) and read model dims
       [--arch auto|llama|qwen4exp] [--gguf-arch NAME] [--name NAME] [--no-v-reorder]
Run with `python3 -I` and keep the adapter (untrusted download) out of the working directory.
"""
import argparse
import json
import math
import re
import struct
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

ALIGN = 32
GGML_F32, GGML_F16 = 0, 1
FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


# ----------------------------------------------------------------------------------------------------------- safetensors
def read_safetensors(path):
    """name -> float32 ndarray (F32 / F16 / BF16 sources)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        h = json.loads(f.read(n))
        base = 8 + n
        out = OrderedDict()
        for k, v in h.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            f.seek(base + a)
            raw = np.frombuffer(f.read(b - a), np.uint8)
            dt = v["dtype"]
            if dt == "F32":
                arr = raw.view(np.float32)
            elif dt == "F16":
                arr = raw.view(np.float16).astype(np.float32)
            elif dt == "BF16":
                arr = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                raise SystemExit(f"error: unsupported safetensors dtype {dt} for {k}")
            out[k] = arr.reshape(v["shape"])
    return out


# ----------------------------------------------------------------------------------------------------------- GGUF reader (KV + tensor infos)
class R:
    def __init__(self, f):
        self.f = f

    def u(self, fmt):
        return struct.unpack("<" + fmt, self.f.read(struct.calcsize("<" + fmt)))

    def s(self):
        (n,) = self.u("Q")
        return self.f.read(n).decode()

    def val(self, t):
        if t in FMT:
            return self.u(FMT[t])[0]
        if t == 8:
            return self.s()
        if t == 9:
            et, n = self.u("IQ")
            return [self.val(et) for _ in range(n)]
        raise ValueError(t)


def read_gguf_info(path):
    """(kv dict, {tensor name: numpy-order shape}) without touching tensor data."""
    with open(path, "rb") as f:
        r = R(f)
        assert f.read(4) == b"GGUF", f"{path}: not a GGUF"
        ver, nt, nkv = r.u("IQQ")
        assert ver == 3
        kv = {}
        for _ in range(nkv):
            k = r.s()
            (t,) = r.u("I")
            kv[k] = r.val(t)
        ts = {}
        for _ in range(nt):
            n = r.s()
            (nd,) = r.u("I")
            d = r.u("Q" * nd)
            r.u("IQ")
            ts[n] = tuple(reversed(d))
    return kv, ts


# ----------------------------------------------------------------------------------------------------------- GGUF writer
def ws(o, s):
    b = s.encode()
    o.append(struct.pack("<Q", len(b)) + b)


def kv_str(head, k, v):
    ws(head, k)
    head.append(struct.pack("<I", 8))
    ws(head, v)


def kv_f32(head, k, v):
    ws(head, k)
    head.append(struct.pack("<If", 6, v))


def write_gguf(path, arch, name, alpha, tensors):
    """tensors: list of (gguf name, ndarray float32/float16 numpy-order [rows, cols], ggml type)."""
    head = [b"GGUF", struct.pack("<IQQ", 3, len(tensors), 5)]
    kv_str(head, "general.architecture", arch)
    kv_str(head, "general.type", "adapter")
    kv_str(head, "adapter.type", "lora")
    kv_f32(head, "adapter.lora.alpha", float(alpha))
    kv_str(head, "general.name", name)
    blobs, infos, off = [], [], 0
    for n, arr, ty in tensors:
        data = np.ascontiguousarray(arr, np.float16 if ty == GGML_F16 else np.float32).tobytes()
        pad = (-len(data)) % ALIGN
        infos.append((n, tuple(reversed(arr.shape)), ty, off))
        blobs.append(data + b"\0" * pad)
        off += len(data) + pad
    for n, dims, ty, o in infos:
        ws(head, n)
        head.append(struct.pack("<I", len(dims)) + struct.pack("<" + "Q" * len(dims), *dims) + struct.pack("<IQ", ty, o))
    hb = b"".join(head)
    hb += b"\0" * ((-len(hb)) % ALIGN)
    with open(path, "wb") as f:
        f.write(hb)
        for b in blobs:
            f.write(b)
    return len(hb) + off


# ----------------------------------------------------------------------------------------------------------- name mapping
def reorder_heads(a, axis, nk, rr, hd):
    """grouped (k * R + r) -> tiled (r * NK + k) head order along `axis` (heads of hd elements)."""
    shp = a.shape
    assert shp[axis] == nk * rr * hd, (shp, axis, nk, rr, hd)
    a = a.reshape(shp[:axis] + (nk, rr, hd) + shp[axis + 1:])
    a = np.swapaxes(a, axis, axis + 1)
    return a.reshape(shp)


class Dims:
    def __init__(self, nk=16, nv=32, hd=128, reorder=True):
        self.nk, self.nv, self.hd, self.reorder = nk, nv, hd, reorder


def ident(a):
    return a


def mk_rows(lo, hi):
    return lambda b: b[lo:hi]


def llama_rules():
    """(regex on the module path below `layers.N.`, gguf tensor, A transform, B transform)"""
    r = []
    for hf, g in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output"), ("out_proj", "attn_output")):
        r.append((rf"self_attn\.{hf}", f"{g}.weight", ident, ident))
    for hf, g in (("gate_proj", "ffn_gate"), ("up_proj", "ffn_up"), ("down_proj", "ffn_down")):
        r.append((rf"mlp\.{hf}", f"{g}.weight", ident, ident))
    # LFM2 / LFM3
    r.append((r"conv\.in_proj", "shortconv.in_proj.weight", ident, ident))
    r.append((r"conv\.out_proj", "shortconv.out_proj.weight", ident, ident))
    for hf, g in (("w1", "ffn_gate"), ("w3", "ffn_up"), ("w2", "ffn_down")):
        r.append((rf"feed_forward\.{hf}", f"{g}.weight", ident, ident))
    return r


def qwen4_rules(d):
    r = llama_rules()
    for hf, g in (("gate_proj", "ffn_gate_shexp"), ("up_proj", "ffn_up_shexp"), ("down_proj", "ffn_down_shexp")):
        r.append((rf"mlp\.shared_expert\.{hf}", f"{g}.weight", ident, ident))
    r.append((r"mlp\.shared_expert_gate", "ffn_gate_inp_shexp.weight", ident, ident))
    rr = d.nv // d.nk
    qk = 2 * d.nk * d.hd  # q + k rows of in_proj_qkv: V rows follow
    if d.reorder and rr > 1:
        v_qkv = lambda b: np.concatenate([b[:qk], reorder_heads(b[qk:], 0, d.nk, rr, d.hd)], 0)
        v_rows = lambda b: reorder_heads(b, 0, d.nk, rr, d.hd)
        v_scalar = lambda b: reorder_heads(b, 0, d.nk, rr, 1)
        v_cols = lambda a: reorder_heads(a, 1, d.nk, rr, d.hd)
    else:
        v_qkv = v_rows = v_scalar = v_cols = ident
    r += [
        (r"linear_attn\.in_proj_qkv", "attn_qkv.weight", ident, v_qkv),
        (r"linear_attn\.in_proj_z", "attn_gate.weight", ident, v_rows),
        (r"linear_attn\.in_proj_b", "ssm_beta.weight", ident, v_scalar),
        (r"linear_attn\.in_proj_a", "ssm_alpha.weight", ident, v_scalar),
        (r"linear_attn\.out_proj", "ssm_out.weight", v_cols, ident),
    ]
    for hf_blk, g in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
        r.append((rf"{hf_blk}\.input_mix_weight_down", f"{g}_down.weight", ident, ident))
        r.append((rf"{hf_blk}\.block_inject_weight", f"{g}_inject.weight", ident, ident))
        r.append((rf"{hf_blk}\.input_mix_weight_up", f"{g}_up.weight", ident, ident))
    r.append((r"ple\.key_proj", "ple_key.weight", ident, ident))
    r.append((r"ple\.value_proj", "ple_value.weight", ident, ident))
    # indexer: index_qk_proj rows = q (indexer.head_count * indexer.key_length) then k (indexer.key_length); handled as a split
    return r


TOP_RULES = [
    (r"hyper_connection_mixer\.input_mix_weight_down", "output_hc_down.weight"),
    (r"hyper_connection_mixer\.input_mix_weight_up", "output_hc_up.weight"),
    (r"lm_head", "output.weight"),
]


def map_module(mod, arch, d, idx_q_rows):
    """module path -> list of (gguf base tensor, A transform, B transform) or None (unmapped) / str (reason)."""
    m = re.search(r"layers\.(\d+)\.(.*)$", mod)
    if not m:
        for pat, g in TOP_RULES:
            if re.search(pat + "$", mod):
                return [(g, ident, ident)]
        if "embed_tokens" in mod:
            return "embedding LoRA is not supported"
        return None
    il, rest = int(m.group(1)), m.group(2)
    if arch == "qwen4exp" and re.fullmatch(r"self_attn\.indexer\.index_qk_proj", rest):
        return [(f"blk.{il}.indexer.q_proj.weight", ident, mk_rows(0, idx_q_rows)), (f"blk.{il}.indexer.k_proj.weight", ident, lambda b: b[idx_q_rows:])]
    if re.search(r"mlp\.experts", rest) or re.search(r"block_sparse_moe\.experts", rest):
        return "routed-expert LoRA is not supported"
    rules = qwen4_rules(d) if arch == "qwen4exp" else llama_rules()
    for pat, g, ta, tb in rules:
        if re.fullmatch(pat, rest):
            return [(f"blk.{il}.{g}", ta, tb)]
    return None


# fused base tensor -> (parts in row order); used only for --base-gguf validation
FUSED = {
    "attn_qkv.weight": "attn_qkv_gate.weight",
    "attn_gate.weight": "attn_qkv_gate.weight",
    "ssm_beta.weight": "ssm_beta_alpha.weight",
    "ssm_alpha.weight": "ssm_beta_alpha.weight",
    "hc_attn_down.weight": "hc_attn_down_inject.weight",
    "hc_attn_inject.weight": "hc_attn_down_inject.weight",
    "hc_ffn_down.weight": "hc_ffn_down_inject.weight",
    "hc_ffn_inject.weight": "hc_ffn_down_inject.weight",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("adapter", help="adapter directory or adapter_model.safetensors")
    ap.add_argument("-o", "--output")
    ap.add_argument("--outtype", choices=("f16", "f32"), default="f16")
    ap.add_argument("--config")
    ap.add_argument("--base-gguf", action="append", default=[])
    ap.add_argument("--arch", choices=("auto", "llama", "qwen4exp"), default="auto")
    ap.add_argument("--gguf-arch", help="general.architecture of the output (default: base GGUF's, else qwen4exp / llama)")
    ap.add_argument("--name")
    ap.add_argument("--no-v-reorder", action="store_true")
    ap.add_argument("--ssm-k-heads", type=int)
    ap.add_argument("--ssm-v-heads", type=int)
    ap.add_argument("--ssm-head-dim", type=int)
    a = ap.parse_args()

    p = Path(a.adapter)
    st_path = p / "adapter_model.safetensors" if p.is_dir() else p
    cfg_path = Path(a.config) if a.config else st_path.with_name("adapter_config.json")
    cfg = json.loads(cfg_path.read_text())
    if cfg.get("use_dora"):
        raise SystemExit("error: DoRA adapters are not supported (the GGUF LoRA format has no magnitude vector)")
    r_cfg, alpha = int(cfg["r"]), float(cfg["lora_alpha"])
    rslora = bool(cfg.get("use_rslora"))
    rank_pat, alpha_pat = cfg.get("rank_pattern") or {}, cfg.get("alpha_pattern") or {}
    out_path = Path(a.output) if a.output else st_path.with_suffix(".gguf")
    ty = GGML_F16 if a.outtype == "f16" else GGML_F32

    st = read_safetensors(st_path)
    names = list(st)
    arch = a.arch
    if arch == "auto":
        arch = "qwen4exp" if any("hyper_connection" in n or "linear_attn" in n for n in names) else "llama"

    kv, base_t = {}, {}
    for bp in a.base_gguf:
        k, t = read_gguf_info(bp)
        if not kv:
            kv = k
        base_t.update(t)
    barch = kv.get("general.architecture", "")
    gguf_arch = a.gguf_arch or barch or ("qwen4exp" if arch == "qwen4exp" else "llama")
    if not a.gguf_arch and not barch and arch != "qwen4exp":
        print("warning: no --base-gguf / --gguf-arch: writing general.architecture = 'llama'", file=sys.stderr)
    d = Dims(reorder=not a.no_v_reorder)
    d.nk = a.ssm_k_heads or int(kv.get(f"{barch}.ssm.group_count", d.nk))
    d.nv = a.ssm_v_heads or int(kv.get(f"{barch}.ssm.time_step_rank", d.nv))
    d.hd = a.ssm_head_dim or int(kv.get(f"{barch}.ssm.state_size", d.hd))
    idx_q = int(kv.get(f"{barch}.attention.indexer.head_count", 4)) * int(kv.get(f"{barch}.attention.indexer.key_length", 128))

    # group lora_A / lora_B per module
    mods = OrderedDict()
    other = []
    for n in names:
        m = re.fullmatch(r"(?:base_model\.model\.)?(.*)\.lora_([AB])(?:\.[A-Za-z0-9_]+)?\.weight", n)
        if not m:
            other.append(n)
            continue
        mods.setdefault(m.group(1), {})[m.group(2)] = n

    out, mapped, unmapped, factor_fixed = [], OrderedDict(), [], 0
    classes = OrderedDict()
    for mod, ab in mods.items():
        if "A" not in ab or "B" not in ab:
            unmapped.append((mod, "missing lora_A or lora_B"))
            continue
        res = map_module(mod, arch, d, idx_q)
        if res is None or isinstance(res, str):
            unmapped.append((mod, res or "no GGUF equivalent"))
            continue
        A, B = st[ab["A"]], st[ab["B"]]
        r_t = A.shape[0]
        assert B.shape[1] == r_t, (mod, A.shape, B.shape)
        mm = re.search(r"layers\.(\d+)\.(.*)$", mod)
        key = mm.group(2) if mm else mod
        want_alpha = float(next((v for pat, v in alpha_pat.items() if re.search(pat + "$", mod)), alpha))
        want_r = int(next((v for pat, v in rank_pat.items() if re.search(pat + "$", mod)), r_cfg))
        want = want_alpha / (math.sqrt(want_r) if rslora else want_r)
        factor = want / (alpha / r_t)
        for g, ta, tb in res:
            Ag, Bg = ta(A), tb(B)
            if abs(factor - 1) > 1e-6:
                Bg = Bg * np.float32(factor)
                factor_fixed += 1
            if ty == GGML_F16 and (np.abs(Ag).max() > 65000 or np.abs(Bg).max() > 65000):
                print(f"warning: {g}: values exceed F16 range, use --outtype f32", file=sys.stderr)
            out.append((g + ".lora_a", Ag, ty))
            out.append((g + ".lora_b", Bg, ty))
            mapped[g] = (Ag.shape, Bg.shape)
        classes.setdefault(re.sub(r"\d+", "N", key), []).append(mod)
    # fixed r per file: llama.cpp / gojo read r from the tensor shapes, alpha is the one global value
    rs = {s[0][0] for s in mapped.values()}

    # validate against the base GGUF
    missing, bad = [], []
    if base_t:
        for g, (sa, sb) in mapped.items():
            head, _, tail = g.rpartition(".")  # tail = weight
            stem = head.rsplit(".", 1)[0] if g.startswith("blk.") else ""
            short = g[len(stem) + 1:] if stem else g
            fused = (stem + "." if stem else "") + FUSED[short] if short in FUSED else None
            if g in base_t:
                bs = base_t[g] if len(base_t[g]) == 2 else (1, base_t[g][0])  # 1-D gate vector = one output row
                if len(bs) != 2 or bs[1] != sa[1] or bs[0] != sb[0]:
                    bad.append((g, g, bs, sa, sb))
            elif fused and fused in base_t:
                bs = base_t[fused]
                if len(bs) != 2 or bs[1] != sa[1] or bs[0] < sb[0]:
                    bad.append((g, fused, bs, sa, sb))
            else:
                missing.append(g)

    lines = [f"adapter: {st_path}  (r={r_cfg}, lora_alpha={alpha:g}, rslora={rslora}, {len(mods)} modules, {len(names)} tensors)"]
    lines.append(f"arch: {arch} -> general.architecture = {gguf_arch}" + (f"  (GDN V-head reorder {'ON' if d.reorder else 'off'}: NK={d.nk} NV={d.nv} hd={d.hd})" if arch == "qwen4exp" else ""))
    lines.append(f"mapped {len(mods) - len(unmapped)} / {len(mods)} modules -> {len(mapped)} GGUF tensors x (lora_a, lora_b), ranks {sorted(rs)}, scale-folded {factor_fixed}")
    for k, v in classes.items():
        lines.append(f"  {len(v):4d}  {k}")
    if unmapped:
        lines.append(f"UNMAPPED {len(unmapped)} modules:")
        for mod, why in unmapped[:20]:
            lines.append(f"  {mod}  ({why})")
    if other:
        lines.append(f"ignored {len(other)} non-LoRA tensors (e.g. {other[0]})")
    if base_t:
        lines.append(f"base GGUF check: {len(mapped) - len(missing) - len(bad)} / {len(mapped)} present with matching shapes, {len(missing)} missing, {len(bad)} shape mismatches")
        for g in missing[:10]:
            lines.append(f"  missing in base: {g}")
        for b in bad[:10]:
            lines.append(f"  shape mismatch: {b}")
    print("\n".join(lines))
    if not out:
        raise SystemExit("error: nothing mapped")
    size = write_gguf(out_path, gguf_arch, a.name or st_path.parent.name, alpha, out)
    print(f"wrote {out_path}: {len(out)} tensors, {size / 1e6:.1f} MB ({a.outtype})")
    if bad:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
