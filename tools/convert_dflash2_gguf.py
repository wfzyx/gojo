#!/usr/bin/env python3
"""Convert a HF DFlash2 drafter (config.json + model.safetensors, BF16) to the Q8_0 GGUF gojo loads.

Needs only numpy.  A reference GGUF (e.g. RadixArk's dflash2-Qwen4-35B-A3B-Q8_0.gguf) supplies the tokenizer, the chat
template and every KV key; hyperparameters are then overwritten from config.json.  Tensor names, order and types
(Q8_0 vs F32) follow the reference.

usage: convert_dflash2_gguf.py REF.gguf HF_DIR OUT.gguf [--name NAME]
Run with `python3 -I` and keep HF_DIR (untrusted download) out of the working directory.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

ALIGN = 32
FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
GGML_F32, GGML_Q8_0 = 0, 8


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
            return (et, [self.val(et) for _ in range(n)])
        raise ValueError(t)


def ws(o, s):
    b = s.encode()
    o.append(struct.pack("<Q", len(b)) + b)


def wval(o, t, v):
    if t in FMT:
        o.append(struct.pack("<" + FMT[t], v))
    elif t == 8:
        ws(o, v)
    elif t == 9:
        et, items = v
        o.append(struct.pack("<IQ", et, len(items)))
        for x in items:
            wval(o, et, x)


def read_gguf(path):
    f = open(path, "rb")
    r = R(f)
    assert f.read(4) == b"GGUF"
    ver, nt, nkv = r.u("IQQ")
    assert ver == 3
    kv = []
    for _ in range(nkv):
        k = r.s()
        (t,) = r.u("I")
        kv.append([k, t, r.val(t)])
    ts = []
    for _ in range(nt):
        n = r.s()
        (nd,) = r.u("I")
        d = r.u("Q" * nd)
        ty, off = r.u("IQ")
        ts.append((n, d, ty, off))
    return kv, ts


def q8_0(x):
    """x: float32 [..., K] with K % 32 == 0 -> bytes of Q8_0 blocks (f16 scale + 32 int8), ggml reference rounding."""
    x = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(x).max(axis=1)
    d = amax / np.float32(127.0)
    with np.errstate(divide="ignore"):
        idv = np.where(d != 0, np.float32(1.0) / d, np.float32(0.0)).astype(np.float32)
    y = x * idv[:, None]
    q = (np.sign(y) * np.floor(np.abs(y) + np.float32(0.5))).astype(np.int8)  # roundf: ties away from zero, as ggml
    out = np.empty((x.shape[0], 34), np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def read_safetensors(path):
    f = open(path, "rb")
    (n,) = struct.unpack("<Q", f.read(8))
    h = json.loads(f.read(n))
    base = 8 + n
    out = {}
    for k, v in h.items():
        if k == "__metadata__":
            continue
        assert v["dtype"] in ("BF16", "F32"), v["dtype"]
        a, b = v["data_offsets"]
        f.seek(base + a)
        raw = np.frombuffer(f.read(b - a), np.uint8)
        if v["dtype"] == "BF16":
            arr = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            arr = raw.view(np.float32)
        out[k] = arr.reshape(v["shape"])
    return out


def hf_name(g):
    top = {
        "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
        "selector_predecessor.weight": "candidate_selector.predecessor_codebook",
        "selector_successor.weight": "candidate_selector.successor_codebook",
        "fc.weight": "fc.weight",
        "enc.output_norm.weight": "hidden_norm.weight",
        "output_norm.weight": "norm.weight",
    }
    if g in top:
        return top[g]
    _, i, rest = g.split(".", 2)
    m = {
        "attn_conv_base": "attention_conv.base_kernel",
        "attn_conv_proj.weight": "attention_conv.kernel_projection.weight",
        "attn_norm.weight": "input_layernorm.weight",
        "ffn_down.weight": "mlp.down_proj.weight",
        "ffn_gate.weight": "mlp.gate_proj.weight",
        "ffn_up.weight": "mlp.up_proj.weight",
        "ffn_conv_base": "mlp_conv.base_kernel",
        "ffn_conv_proj.weight": "mlp_conv.kernel_projection.weight",
        "ffn_norm.weight": "post_attention_layernorm.weight",
        "attn_k_norm.weight": "self_attn.k_norm.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "attn_q_norm.weight": "self_attn.q_norm.weight",
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
    }
    return f"layers.{i}.{m[rest]}"


def main():
    args = [a for a in sys.argv[1:]]
    name = None
    if "--name" in args:
        i = args.index("--name")
        name = args[i + 1]
        del args[i : i + 2]
    ref_path, hf_dir, out_path = args
    cfg = json.loads((Path(hf_dir) / "config.json").read_text())
    dc = cfg["dflash_config"]
    kv, ts = read_gguf(ref_path)

    upd = {
        "dflash.block_count": cfg["num_hidden_layers"],
        "dflash.context_length": cfg["max_position_embeddings"],
        "dflash.embedding_length": cfg["hidden_size"],
        "dflash.feed_forward_length": cfg["intermediate_size"],
        "dflash.attention.head_count": cfg["num_attention_heads"],
        "dflash.attention.head_count_kv": cfg["num_key_value_heads"],
        "dflash.rope.freq_base": float(cfg["rope_theta"]),
        "dflash.attention.layer_norm_rms_epsilon": cfg["rms_norm_eps"],
        "dflash.attention.key_length": cfg["head_dim"],
        "dflash.attention.value_length": cfg["head_dim"],
        "dflash.rope.dimension_count": int(cfg["head_dim"] * cfg["partial_rotary_factor"]),
        "dflash.block_size": dc["block_size"],
        "dflash.conv_kernel_size": dc["conv_kernel_size"],
        "dflash.conv_group_size": dc["conv_group_size"],
        "dflash.selector_rank": dc["selector_rank"],
        "dflash.selector_top_k": dc["selector_top_k"],
        "dflash.logit_scale": float(dc["output_multiplier"]),
        "dflash.attention.sliding_window": cfg["sliding_window"],
        "tokenizer.ggml.mask_token_id": dc["mask_token_id"],
    }
    layers = [x + 1 for x in dc["target_layer_ids"]]  # GGUF stores the tap after layer id (HF ids are the layer index)
    for e in kv:
        k, t = e[0], e[1]
        if k in upd:
            new = upd[k]
            if t == 6:
                new = float(np.float32(new))
            if new != e[2]:
                print(f"kv {k}: {e[2]} -> {new}")
            e[2] = new
        elif k == "dflash.target_layers":
            new = (e[2][0], layers)
            if new != e[2]:
                print(f"kv {k}: {e[2][1]} -> {layers}")
            e[2] = new
        elif k == "dflash.attention.sliding_window_pattern":
            e[2] = (e[2][0], [t_ == "sliding_attention" for t_ in cfg["layer_types"]])
        elif k == "general.name" and name:
            e[2] = name
    assert len(cfg["layer_types"]) == cfg["num_hidden_layers"]

    st = read_safetensors(Path(hf_dir) / "model.safetensors")
    assert len(st) == len(ts), (len(st), len(ts))
    head = [b"GGUF", struct.pack("<IQQ", 3, len(ts), len(kv))]
    for k, t, v in kv:
        ws(head, k)
        head.append(struct.pack("<I", t))
        wval(head, t, v)
    blobs, off = [], 0
    infos = []
    for n, dims, ty, _ in ts:
        arr = st.pop(hf_name(n))
        assert tuple(arr.shape) == tuple(reversed(dims)), (n, arr.shape, dims)
        if ty == GGML_Q8_0:
            data = q8_0(arr)
        elif ty == GGML_F32:
            data = np.ascontiguousarray(arr, np.float32).tobytes()
        else:
            raise ValueError(ty)
        pad = (-len(data)) % ALIGN
        infos.append((n, dims, ty, off))
        blobs.append(data + b"\0" * pad)
        off += len(data) + pad
    assert not st, list(st)
    for n, dims, ty, o in infos:
        ws(head, n)
        head.append(struct.pack("<I", len(dims)) + struct.pack("<" + "Q" * len(dims), *dims) + struct.pack("<IQ", ty, o))
    hb = b"".join(head)
    hb += b"\0" * ((-len(hb)) % ALIGN)
    with open(out_path, "wb") as f:
        f.write(hb)
        for b in blobs:
            f.write(b)
    print(f"wrote {out_path}: {len(ts)} tensors, {len(kv)} kv, {len(hb) + off} bytes")


if __name__ == "__main__":
    main()
