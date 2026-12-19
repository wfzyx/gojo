#!/usr/bin/env python3
"""Build a llama.cpp-format KLD base file from the exact float64 reference.
usage: ref_to_kld.py model.gguf src.kld n_chunks out.kld"""
import sys, os, subprocess, struct
import numpy as np
model, src, nch, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
with open(src, 'rb') as f:
    assert f.read(8) == b'_logits_'
    n_ctx, n_vocab, n_chunk = struct.unpack('<Iii', f.read(12))
    toks = np.frombuffer(f.read(4 * n_ctx * n_chunk), dtype=np.int32).reshape(n_chunk, n_ctx)
here = os.path.dirname(os.path.abspath(__file__))
nv = 2 * ((n_vocab + 1) // 2) + 4
first = n_ctx // 2
with open(out, 'wb') as f:
    f.write(b'_logits_'); f.write(struct.pack('<Iii', n_ctx, n_vocab, nch))
    f.write(toks[:nch].astype(np.int32).tobytes())
    for c in range(nch):
        tmp = f'/tmp/claude-1000/ref_c{c}.npy'
        subprocess.run([sys.executable, os.path.join(here, 'ref_lfm3.py'), model, ','.join(map(str, toks[c])), tmp], check=True, stderr=subprocess.DEVNULL)
        L = np.load(tmp).astype(np.float32)
        for i in range(first, n_ctx - 1):
            lg = L[i]
            mx = lg.max(); mn = max(lg.min(), mx - 16)
            lse = np.float32(np.log(np.sum(np.exp((lg - mx).astype(np.float64)))))
            min_lp = np.float32(mn - mx - lse)
            scale = np.float32((mx - mn) / 65535.0)
            q = np.where(lg > mn, np.rint((lg - mn) / scale), 0).astype(np.uint16)
            rec = np.zeros(nv, dtype=np.uint16)
            rec[:4].view(np.float32)[:] = [scale, min_lp]
            rec[4:4 + n_vocab] = q
            f.write(rec.tobytes())
        print('chunk', c, 'done', file=sys.stderr)
