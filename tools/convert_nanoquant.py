#!/usr/bin/env python3
"""SamsungLabs NanoQuant checkpoint -> gojo GGUF (NANOQUANT = 10201 tensors) for `gojo ... --generic`.

usage: convert_nanoquant.py MODEL_DIR_OR_CHECKPOINT OUT.gguf [--config CONFIG_DIR]

Reads what NanoQuant writes: a directory with model.safetensors + config.json (`NanoQuantModel.save_pretrained`), or a
`.pt` state dict saved by `nanoquant.main --qmodel_path` (needs torch; pass --config with the base model's config.json).
Per quantised Linear the checkpoint has  <p>.V_packed / V_shape  ([r, K] bits)  <p>.U_packed / U_shape  ([N, r] bits)
<p>.scale_pre [1,K]  <p>.scale_post [1,N]  [<p>.scale_mid [1,r]]  [<p>.bias]  with  y = s_post*(U (s_mid*(V (s_pre*x)))).
The 32-bit words (lsb_first: bit j of word w = column 32w+j, 0 -> +1, 1 -> -1) are copied unchanged; scales become f32.
Other tensors (embeddings, norms, any non-factorised layer) become F16 / F32.  The tokenizer is not converted.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qx_gguf as q  # noqa: E402


class TorchSD:
    """.pt state dict behind the SafeTensorsDir interface (bf16 -> uint16 bits)."""

    def __init__(self, path):
        import torch
        self.sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        self.torch = torch

    def __contains__(self, k):
        return k in self.sd

    def keys(self):
        return self.sd.keys()

    def dtype(self, k):
        return {self.torch.bfloat16: "BF16", self.torch.float16: "F16", self.torch.float32: "F32"}.get(self.sd[k].dtype, "I32")

    def get(self, k):
        t = self.sd[k]
        if t.dtype == self.torch.bfloat16:
            return t.view(self.torch.int16).numpy().view(np.uint16)
        return t.numpy()


def main():
    args = [a for a in sys.argv[1:]]
    cfg_dir = None
    if "--config" in args:
        i = args.index("--config")
        cfg_dir = args[i + 1]
        del args[i:i + 2]
    if len(args) != 2:
        raise SystemExit(__doc__)
    src, out = args
    if os.path.isdir(src):
        st, cfg_dir = q.SafeTensorsDir(src), cfg_dir or src
    else:
        st, cfg_dir = TorchSD(src), cfg_dir or os.path.dirname(os.path.abspath(src))
    cfg = json.load(open(os.path.join(cfg_dir, "config.json")))
    w = q.GGUFWriter()
    arch = q.add_model_kv(w, cfg, os.path.basename(os.path.abspath(src)))
    done, n_q, bits = set(), 0, []

    def f32(k):
        return q.to_f32(st.get(k), st.dtype(k)).reshape(-1)

    def convert_linear(prefix, gname):
        nonlocal n_q
        vs, us = st.get(prefix + ".V_shape").reshape(-1), st.get(prefix + ".U_shape").reshape(-1)
        rank, K = int(vs[0]), int(vs[1])
        N, rank_u = int(us[0]), int(us[1])
        assert rank == rank_u, (prefix, rank, rank_u)
        mid = f32(prefix + ".scale_mid") if (prefix + ".scale_mid") in st else None
        blob = q.pack_nanoquant(st.get(prefix + ".V_packed"), st.get(prefix + ".U_packed"), f32(prefix + ".scale_pre"), mid,
                                f32(prefix + ".scale_post"), K, N, rank)
        w.add_tensor(gname + ".weight", (K, N), q.GGML_NANOQUANT, blob)
        bits.append(rank * (K + N) / (K * N))
        if (prefix + ".bias") in st:
            q.add_dense(w, gname + ".bias", st.get(prefix + ".bias"), st.dtype(prefix + ".bias"), force_f32=True)
            done.add(prefix + ".bias")
        done.update(prefix + s for s in (".V_packed", ".V_shape", ".U_packed", ".U_shape", ".scale_pre", ".scale_mid", ".scale_post"))
        n_q += 1

    for il in range(cfg["num_hidden_layers"]):
        for hf, gg in q.LAYER_MAP.items():
            p = f"model.layers.{il}.{hf}"
            if hf.endswith(".weight"):
                if p in st:
                    q.add_dense(w, f"blk.{il}.{gg}", st.get(p), st.dtype(p))
                    done.add(p)
            elif p + ".V_packed" in st:
                convert_linear(p, f"blk.{il}.{gg}")
            elif p + ".weight" in st:
                q.add_dense(w, f"blk.{il}.{gg}.weight", st.get(p + ".weight"), st.dtype(p + ".weight"))
                done.add(p + ".weight")
    for hf, gg in q.GLOBAL_MAP.items():
        if hf in st:
            q.add_dense(w, gg, st.get(hf), st.dtype(hf))
            done.add(hf)
    left = [k for k in st.keys() if k not in done and "rotary_emb" not in k]
    if left:
        print("note: tensors not converted:", ", ".join(sorted(left)[:8]), "..." if len(left) > 8 else "")
    w.write(out)
    if bits:
        print(f"wrote {out} [{arch}]: {n_q} NANOQUANT matrices, mean {sum(bits) / len(bits):.3f} bit/weight (binary factors), {len(w.tensors)} tensors")


if __name__ == "__main__":
    main()
