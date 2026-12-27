"""Shared helpers for convert_gptq.py / convert_nanoquant.py (numpy only; no torch, no gguf package).

* safetensors reader (mmap, bf16 as raw uint16)
* minimal GGUF v3 writer
* GPTQ_4 / NANOQUANT blob packers: the byte layout is specified in src/core/quant_ext.odin
"""
import json
import mmap
import os
import struct

import numpy as np

GGML_F32, GGML_F16 = 0, 1
GGML_GPTQ_4, GGML_NANOQUANT = 10200, 10201

QX_GPTQ_MAGIC = 0x51545047  # "GPTQ"
QX_NQ_MAGIC = 0x54514E4E  # "NNQT"
QX_F_GIDX, QX_F_SYM, QX_F_SCALES_F32, QX_F_ZP1 = 1, 2, 4, 8
QX_F_MID = 1

_ST_DTYPES = {
    "F64": np.float64, "F32": np.float32, "F16": np.float16, "BF16": np.uint16,
    "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8, "U8": np.uint8, "BOOL": np.bool_,
}


class SafeTensors:
    """Lazy reader of one .safetensors file. `get(name)` returns a numpy view (bf16 -> uint16 bits)."""

    def __init__(self, path):
        self.path = path
        self._f = open(path, "rb")
        n = struct.unpack("<Q", self._f.read(8))[0]
        self.meta = json.loads(self._f.read(n))
        self.meta.pop("__metadata__", None)
        self._base = 8 + n
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)

    def keys(self):
        return self.meta.keys()

    def dtype(self, name):
        return self.meta[name]["dtype"]

    def get(self, name):
        m = self.meta[name]
        a, b = m["data_offsets"]
        arr = np.frombuffer(self._mm, dtype=_ST_DTYPES[m["dtype"]], count=(b - a) // np.dtype(_ST_DTYPES[m["dtype"]]).itemsize,
                            offset=self._base + a)
        return arr.reshape(m["shape"])


class SafeTensorsDir:
    """All *.safetensors files of a directory behind one dict-like interface."""

    def __init__(self, d):
        files = sorted(f for f in os.listdir(d) if f.endswith(".safetensors"))
        if not files:
            raise SystemExit(f"no .safetensors files in {d}")
        self.shards = [SafeTensors(os.path.join(d, f)) for f in files]
        self.index = {k: s for s in self.shards for k in s.keys()}

    def __contains__(self, k):
        return k in self.index

    def keys(self):
        return self.index.keys()

    def get(self, k):
        return self.index[k].get(k)

    def dtype(self, k):
        return self.index[k].dtype(k)


def to_f32(a, st_dtype):
    """Tensor read from safetensors -> float32 ndarray."""
    if st_dtype == "BF16":
        return (a.astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float32)


# ------------------------------------------------------------------------------------------------ GGUF writer

_T_U32, _T_I32, _T_F32, _T_BOOL, _T_STR, _T_ARR, _T_U64 = 4, 5, 6, 7, 8, 9, 10


def _s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


class GGUFWriter:
    def __init__(self, alignment=32):
        self.kv = []
        self.tensors = []  # (name, dims(ne0 first), type, bytes)
        self.alignment = alignment

    def add(self, key, value):
        if isinstance(value, bool):
            v = struct.pack("<I", _T_BOOL) + struct.pack("<B", int(value))
        elif isinstance(value, int):
            v = struct.pack("<I", _T_U32) + struct.pack("<I", value) if value >= 0 else struct.pack("<I", _T_I32) + struct.pack("<i", value)
        elif isinstance(value, float):
            v = struct.pack("<I", _T_F32) + struct.pack("<f", value)
        elif isinstance(value, str):
            v = struct.pack("<I", _T_STR) + _s(value)
        else:
            raise TypeError(f"unsupported kv {key}: {type(value)}")
        self.kv.append(_s(key) + v)

    def add_tensor(self, name, dims, ggml_type, data):
        self.tensors.append((name, tuple(dims), ggml_type, data))

    def write(self, path):
        pad = lambda n: (n + self.alignment - 1) // self.alignment * self.alignment
        offs, o = [], 0
        for _, _, _, d in self.tensors:
            offs.append(o)
            o = pad(o + len(d))
        head = b"GGUF" + struct.pack("<IQQ", 3, len(self.tensors), len(self.kv)) + b"".join(self.kv)
        for (name, dims, ty, _), off in zip(self.tensors, offs):
            head += _s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims)
            head += struct.pack("<IQ", ty, off)
        with open(path, "wb") as f:
            f.write(head)
            f.write(b"\0" * (pad(len(head)) - len(head)))
            for (_, _, _, d), off in zip(self.tensors, offs):
                f.write(d)
                f.write(b"\0" * (pad(off + len(d)) - off - len(d)))


# ------------------------------------------------------------------------------------------------ blob packers

def _align16(n):
    return (n + 15) // 16 * 16


def _blob(magic, K, N, g, flags, parts):
    """parts: 5 byte strings (or None) for header slots 7..11; payloads are laid out in order, 16-byte aligned."""
    o, offs, body = 64, [], []
    for p in parts:
        if p is None:
            offs.append(0)
            continue
        offs.append(o)
        body.append(p + b"\0" * (_align16(len(p)) - len(p)))
        o += _align16(len(p))
    hdr = struct.pack("<16I", magic, 1, o, K, N, g, flags, *offs, 0, 0, 0, 0)
    return hdr + b"".join(body)


def pack_gptq(qweight, qzeros, scales, g_idx, K, N, group, sym, zp1, scales_f32=False):
    """qweight int32 [K/8, N], qzeros int32 [K/G, N/8] (None if sym), scales [K/G, N] f16 or f32, g_idx int32 [K] or None."""
    assert K % 8 == 0 and N % 8 == 0 and group % 32 == 0 and K % group == 0, (K, N, group)
    assert qweight.shape == (K // 8, N), qweight.shape
    flags = (QX_F_GIDX if g_idx is not None else 0) | (QX_F_SYM if sym else 0) | (QX_F_SCALES_F32 if scales_f32 else 0) | (QX_F_ZP1 if zp1 else 0)
    sc = scales.astype(np.float32 if scales_f32 else np.float16)
    assert sc.shape == (K // group, N), sc.shape
    parts = [
        np.ascontiguousarray(qweight, dtype="<i4").tobytes(),
        None if sym else np.ascontiguousarray(qzeros, dtype="<i4").tobytes(),
        np.ascontiguousarray(sc).tobytes(),
        None if g_idx is None else np.ascontiguousarray(g_idx, dtype="<i4").tobytes(),
        None,
    ]
    return _blob(QX_GPTQ_MAGIC, K, N, group, flags, parts)


def pack_nanoquant(V_words, U_words, s_pre, s_mid, s_post, K, N, rank):
    """V_words int32 [r, ceil(K/32)], U_words int32 [N, ceil(r/32)] (lsb_first, 0 -> +1, 1 -> -1); scales float32."""
    assert V_words.shape == (rank, (K + 31) // 32), V_words.shape
    assert U_words.shape == (N, (rank + 31) // 32), U_words.shape
    f = lambda a: np.ascontiguousarray(a, dtype="<f4").reshape(-1).tobytes()
    parts = [np.ascontiguousarray(V_words, dtype="<i4").tobytes(), np.ascontiguousarray(U_words, dtype="<i4").tobytes(),
             f(s_pre), None if s_mid is None else f(s_mid), f(s_post)]
    assert len(parts[2]) == 4 * K and len(parts[4]) == 4 * N
    return _blob(QX_NQ_MAGIC, K, N, rank, QX_F_MID if s_mid is not None else 0, parts)


# ------------------------------------------------------------------------------------------------ HF -> GGUF names

LAYER_MAP = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
}
GLOBAL_MAP = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight", "lm_head.weight": "output.weight"}


def gguf_arch(hf_cfg):
    """gojo --generic uses interleaved RoPE only for arch 'llama' / 'mistral'; HF checkpoints are half-split (NeoX), so
    llama-style models are emitted as 'qwen2' (same graph: GQA attention + SwiGLU, optional q/k/v bias)."""
    mt = hf_cfg.get("model_type", "llama")
    return mt if mt in ("qwen2", "qwen3") else "qwen2"


def add_model_kv(w, hf_cfg, name):
    arch = gguf_arch(hf_cfg)
    w.add("general.architecture", arch)
    w.add("general.name", name)
    heads = hf_cfg["num_attention_heads"]
    w.add(f"{arch}.context_length", int(hf_cfg.get("max_position_embeddings", 4096)))
    w.add(f"{arch}.embedding_length", int(hf_cfg["hidden_size"]))
    w.add(f"{arch}.block_count", int(hf_cfg["num_hidden_layers"]))
    w.add(f"{arch}.feed_forward_length", int(hf_cfg["intermediate_size"]))
    w.add(f"{arch}.attention.head_count", int(heads))
    w.add(f"{arch}.attention.head_count_kv", int(hf_cfg.get("num_key_value_heads", heads)))
    w.add(f"{arch}.attention.layer_norm_rms_epsilon", float(hf_cfg.get("rms_norm_eps", 1e-5)))
    w.add(f"{arch}.rope.freq_base", float(hf_cfg.get("rope_theta", 10000.0)))
    if "head_dim" in hf_cfg:
        w.add(f"{arch}.attention.key_length", int(hf_cfg["head_dim"]))
    return arch


def add_dense(w, gguf_name, a, st_dtype, force_f32=False):
    """Dense tensor -> GGUF F16 (matrices) / F32 (norms, biases)."""
    f = to_f32(a, st_dtype)
    if f.ndim == 1 or force_f32:
        w.add_tensor(gguf_name, f.shape[::-1], GGML_F32, np.ascontiguousarray(f, dtype="<f4").tobytes())
    else:
        w.add_tensor(gguf_name, f.shape[::-1], GGML_F16, np.ascontiguousarray(f, dtype="<f2").tobytes())
