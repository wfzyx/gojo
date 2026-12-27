#!/usr/bin/env python3
"""End-to-end converter + `--generic` check without torch: builds a tiny random decoder as an AutoGPTQ checkpoint and as a
NanoQuant checkpoint (HF-style .safetensors dirs), converts both with convert_gptq.py / convert_nanoquant.py, and writes a
dense F32 twin of each with the *same* effective weights.  `gojo gen --generic` on the quantised and dense GGUF must pick
the same tokens.

usage: qx_selftest.py OUT_DIR            then, for each pair printed:  gojo gen --generic -m X.gguf --tokens 1,5,9 -n 8
       qx_selftest.py OUT_DIR --run GOJO_BINARY        runs them locally and compares the token lines
"""
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qx_gguf as q  # noqa: E402

D, FF, H, KV, HD, L, V, G, R = 256, 512, 4, 2, 64, 2, 512, 128, 128
rng = np.random.default_rng(7)


def write_safetensors(path, tensors):
    meta, blobs, o = {}, [], 0
    for k, a in tensors.items():
        dt = {np.dtype("<f4"): "F32", np.dtype("<f2"): "F16", np.dtype("<i4"): "I32"}[a.dtype]
        b = np.ascontiguousarray(a).tobytes()
        meta[k] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [o, o + len(b)]}
        blobs.append(b)
        o += len(b)
    h = json.dumps(meta).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(len(h).to_bytes(8, "little") + h + b"".join(blobs))


def config():
    return {"model_type": "llama", "hidden_size": D, "intermediate_size": FF, "num_attention_heads": H, "num_key_value_heads": KV,
            "head_dim": HD, "num_hidden_layers": L, "vocab_size": V, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
            "max_position_embeddings": 512}


def dims():
    qd, kd = H * HD, KV * HD
    return {"self_attn.q_proj": (D, qd), "self_attn.k_proj": (D, kd), "self_attn.v_proj": (D, kd), "self_attn.o_proj": (qd, D),
            "mlp.gate_proj": (D, FF), "mlp.up_proj": (D, FF), "mlp.down_proj": (FF, D)}  # name: (K, N)


def common(dense):
    t = {"model.embed_tokens.weight": rng.normal(0, 0.5, (V, D)).astype("<f4"), "model.norm.weight": rng.uniform(0.8, 1.2, D).astype("<f4"),
         "lm_head.weight": rng.normal(0, 0.1, (V, D)).astype("<f4")}
    for il in range(L):
        t[f"model.layers.{il}.input_layernorm.weight"] = rng.uniform(0.8, 1.2, D).astype("<f4")
        t[f"model.layers.{il}.post_attention_layernorm.weight"] = rng.uniform(0.8, 1.2, D).astype("<f4")
    return t


def build_gptq(path_q, path_d):
    tq, td = common(False), None
    td = dict(tq)
    for il in range(L):
        for name, (K, N) in dims().items():
            p = f"model.layers.{il}.{name}"
            qw = rng.integers(0, 2**32, (K // 8, N), dtype=np.uint64).astype(np.uint32).view("<i4")
            qz = rng.integers(0, 2**32, (K // G, N // 8), dtype=np.uint64).astype(np.uint32).view("<i4")
            sc = rng.uniform(0.002, 0.006, (K // G, N)).astype("<f2")
            perm = rng.permutation(K)
            gi = (perm // G).astype("<i4") if il == 1 else (np.arange(K) // G).astype("<i4")  # layer 1: desc_act
            tq[p + ".qweight"], tq[p + ".qzeros"], tq[p + ".scales"], tq[p + ".g_idx"] = qw, qz, sc, gi
            nib = lambda a, n: ((a.view(np.uint32)[..., None] >> (4 * np.arange(8, dtype=np.uint32))) & 15).reshape(a.shape[0], -1)[:, :n]
            qv = nib(qw.T.copy().view("<i4"), K).T if False else ((qw.view(np.uint32)[:, None, :] >> (4 * np.arange(8, dtype=np.uint32))[None, :, None]) & 15).reshape(K, N)
            zv = nib(qz, N).astype(np.float32) + 1.0  # [K/G, N]
            w = (qv.astype(np.float32) - zv[gi]) * sc.astype(np.float32)[gi]  # [K, N]
            td[p + ".weight"] = w.T.astype("<f4")  # HF [out, in]
    for d, t in ((path_q, tq), (path_d, td)):
        os.makedirs(d, exist_ok=True)
        write_safetensors(os.path.join(d, "model.safetensors"), t)
        json.dump(config(), open(os.path.join(d, "config.json"), "w"))
    json.dump({"bits": 4, "group_size": G, "sym": False, "desc_act": True}, open(os.path.join(path_q, "quantize_config.json"), "w"))


def build_nq(path_q, path_d):
    tq = common(False)
    td = dict(tq)
    for il in range(L):
        for name, (K, N) in dims().items():
            p = f"model.layers.{il}.{name}"
            Vb = rng.integers(0, 2, (R, K)) * 2 - 1  # +-1
            Ub = rng.integers(0, 2, (N, R)) * 2 - 1
            pre, post = rng.uniform(0.5, 1.5, K), rng.uniform(0.5, 1.5, N) / np.sqrt(R * K * 0.3)
            mid = rng.uniform(0.5, 1.5, R) if il == 0 else None  # layer 1: no s_mid
            def pack(B):
                bits = (B < 0).astype(np.uint32)
                pad = (-bits.shape[1]) % 32
                bits = np.pad(bits, ((0, 0), (0, pad)))
                return (bits.reshape(bits.shape[0], -1, 32) << np.arange(32, dtype=np.uint32)).sum(2, dtype=np.uint64).astype(np.uint32).view("<i4")
            tq[p + ".V_packed"], tq[p + ".U_packed"] = pack(Vb), pack(Ub)
            tq[p + ".V_shape"], tq[p + ".U_shape"] = np.array([R, K], "<i4"), np.array([N, R], "<i4")
            tq[p + ".scale_pre"], tq[p + ".scale_post"] = pre.astype("<f4")[None], post.astype("<f4")[None]
            if mid is not None:
                tq[p + ".scale_mid"] = mid.astype("<f4")[None]
            W = (post[:, None] * (Ub * (mid if mid is not None else 1.0))) @ (Vb * pre[None, :])  # [N, K]
            td[p + ".weight"] = W.astype("<f4")
    for d, t in ((path_q, tq), (path_d, td)):
        os.makedirs(d, exist_ok=True)
        write_safetensors(os.path.join(d, "model.safetensors"), t)
        json.dump(config(), open(os.path.join(d, "config.json"), "w"))


def dense_gguf(src, out):
    st = q.SafeTensorsDir(src)
    w = q.GGUFWriter()
    q.add_model_kv(w, config(), "dense")
    for il in range(L):
        for hf, gg in q.LAYER_MAP.items():
            p = f"model.layers.{il}.{hf}"
            if hf.endswith(".weight") and p in st:
                q.add_dense(w, f"blk.{il}.{gg}", st.get(p), "F32")
            elif p + ".weight" in st:
                q.add_dense(w, f"blk.{il}.{gg}.weight", st.get(p + ".weight"), "F32", force_f32=True)
    for hf, gg in q.GLOBAL_MAP.items():
        q.add_dense(w, gg, st.get(hf), "F32", force_f32=(gg != "token_embd.weight" and gg != "output.weight") or True)
    w.write(out)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    pairs = []
    for kind, build, conv in (("gptq", build_gptq, "convert_gptq.py"), ("nq", build_nq, "convert_nanoquant.py")):
        qd, dd = os.path.join(out, kind + "_hf"), os.path.join(out, kind + "_dense_hf")
        build(qd, dd)
        subprocess.check_call([sys.executable, os.path.join(here, conv), qd, os.path.join(out, kind + ".gguf")])
        dense_gguf(dd, os.path.join(out, kind + "_dense.gguf"))
        pairs.append((os.path.join(out, kind + ".gguf"), os.path.join(out, kind + "_dense.gguf")))
    for a, b in pairs:
        print(a, b)
    if "--run" in sys.argv:
        exe = sys.argv[sys.argv.index("--run") + 1]
        ok = True
        for a, b in pairs:
            outs = []
            for f in (a, b):
                r = subprocess.run([exe, "gen", "--generic", "-m", f, "--tokens", "1,5,9", "-n", "8", "-r", "1"], capture_output=True, text=True)
                outs.append(r)
                if r.returncode:
                    print(r.stderr[-800:])
            print(os.path.basename(a), "->", outs[0].stdout.strip().splitlines()[-1:] , "| dense:", outs[1].stdout.strip().splitlines()[-1:])
            ok &= outs[0].stdout == outs[1].stdout and outs[0].returncode == 0
        print("SELFTEST", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
