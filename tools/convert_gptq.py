#!/usr/bin/env python3
"""HuggingFace AutoGPTQ (INT4, .safetensors) -> gojo GGUF (GPTQ_4 = 10200 tensors) for `gojo ... --generic`.

usage: convert_gptq.py MODEL_DIR OUT.gguf

MODEL_DIR holds config.json, *.safetensors and (optionally) quantize_config.json.  Needs numpy only.
Supports bits=4, group_size 32 / 64 / 128 / ... / -1 (per column), sym or asym, desc_act (g_idx) and both zero-point
conventions (GPTQ v1 stores zero-1, gptq_v2 stores zero).  Llama / Mistral / Qwen2 / Qwen3 style decoders.
Not converted: the tokenizer (pass token ids with `gojo gen --tokens`).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qx_gguf as q  # noqa: E402


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src, out = sys.argv[1:]
    cfg = json.load(open(os.path.join(src, "config.json")))
    qc = {}
    for cand in ("quantize_config.json", "quantization_config.json"):
        if os.path.exists(os.path.join(src, cand)):
            qc = json.load(open(os.path.join(src, cand)))
    qc = {**cfg.get("quantization_config", {}), **qc}
    bits, group = qc.get("bits", 4), qc.get("group_size", 128)
    sym, v2 = bool(qc.get("sym", False)), "v2" in str(qc.get("checkpoint_format", qc.get("quant_method", ""))).lower()
    if bits != 4:
        raise SystemExit(f"only 4-bit GPTQ is supported (bits={bits})")
    st = q.SafeTensorsDir(src)
    w = q.GGUFWriter()
    arch = q.add_model_kv(w, cfg, os.path.basename(os.path.abspath(src)))
    print(f"arch {arch} bits={bits} group_size={group} sym={sym} gptq_v2={v2} desc_act={qc.get('desc_act')}")

    done, n_q = set(), 0

    def convert_linear(prefix, gname):
        nonlocal n_q
        qw = st.get(prefix + ".qweight")
        K, N = qw.shape[0] * 8, qw.shape[1]
        G = K if group == -1 else group
        scales = q.to_f32(st.get(prefix + ".scales"), st.dtype(prefix + ".scales"))
        f32s = st.dtype(prefix + ".scales") not in ("F16",)
        qz = st.get(prefix + ".qzeros")
        gi = st.get(prefix + ".g_idx") if (prefix + ".g_idx") in st else None
        if gi is not None and np.array_equal(gi, np.arange(K) // G):
            gi = None  # trivial act-order: plain k / G lookup is faster
        is_sym = False
        if sym and not v2:
            nib = (qz.astype(np.uint32)[..., None] >> (4 * np.arange(8, dtype=np.uint32))) & 15
            is_sym = bool((nib == 7).all())  # v1 sym stores zero - 1 = 7  ->  zero 8
        blob = q.pack_gptq(qw, None if is_sym else qz, scales, gi, K, N, G, is_sym, not v2, scales_f32=f32s)
        w.add_tensor(gname + ".weight", (K, N), q.GGML_GPTQ_4, blob)
        if (prefix + ".bias") in st:
            q.add_dense(w, gname + ".bias", st.get(prefix + ".bias"), st.dtype(prefix + ".bias"), force_f32=True)
            done.add(prefix + ".bias")
        done.update(prefix + s for s in (".qweight", ".qzeros", ".scales", ".g_idx"))
        n_q += 1

    for il in range(cfg["num_hidden_layers"]):
        for hf, gg in q.LAYER_MAP.items():
            p = f"model.layers.{il}.{hf}"
            if hf.endswith(".weight"):
                if p in st:
                    q.add_dense(w, f"blk.{il}.{gg}", st.get(p), st.dtype(p))
                    done.add(p)
            elif p + ".qweight" in st:
                convert_linear(p, f"blk.{il}.{gg}")
            elif p + ".weight" in st:  # a layer GPTQ left in 16 bit
                q.add_dense(w, f"blk.{il}.{gg}.weight", st.get(p + ".weight"), st.dtype(p + ".weight"))
                done.add(p + ".weight")
    for hf, gg in q.GLOBAL_MAP.items():
        if hf in st:
            q.add_dense(w, gg, st.get(hf), st.dtype(hf))
            done.add(hf)
    left = [k for k in st.keys() if k not in done and not k.endswith(("rotary_emb.inv_freq", ".g_idx"))]
    if left:
        print("note: tensors not converted:", ", ".join(sorted(left)[:8]), "..." if len(left) > 8 else "")
    w.write(out)
    print(f"wrote {out}: {n_q} GPTQ_4 matrices, {len(w.tensors)} tensors")


if __name__ == "__main__":
    main()
