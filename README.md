# gojo

An LFM3 inference engine in Odin + Vulkan built on ideas from PHOTON (hierarchical chunk latents with
bounded local state). Target: LFM3-1.7B Q4_0 GGUF on an RTX 3070 Ti Laptop GPU.

## Design

**Base engine: LFM3 math, unchanged.** These are PHOTON's inference-system ideas:

- **Bounded local state.** Short-conv layers keep a 6-tap state. Sliding-window attention layers keep a ring
  buffer (window + ubatch, rounded to 64). Only the 6 global-attention layers grow a KV cache.
- **Chunk-parallel prefill.**
  - Tensor-core GEMMs with Q4_0 decoded on load (NV_cooperative_matrix2, vector decode).
  - One-pass flash attention that folds the 4 query heads of a KV head into tile rows.
- **Decode.**
  - Fused matvecs (norm and residual prologues, conv/swiglu epilogues).
  - A command buffer recorded once and replayed, with the position held in a params buffer.

**PHOTON sidecar (`model.photon`): chunk drafting with exact verification.** LFM3's final normed hidden state at a
position is the *chunk latent*. A small local decoder (the sidecar, about 19M params plus the draft head) works
from that latent:

- It autoregressively predicts the next latents and tokens of the chunk. This is PHOTON's top-down local decoder.
- It runs as a single persistent megakernel: one workgroup per SM, grid barriers between phases, all C draft
  steps in one dispatch.
- LFM3 then verifies the whole chunk (C+1 tokens) in one batched pass:
  - multi-token matvecs that read every weight once;
  - fused LM-head argmax;
  - per-token conv-state history, so any accepted prefix can be committed.
- Every emitted token is LFM3's own greedy choice. Outputs are identical to plain greedy decoding, so there is
  no KLD change. The sidecar only changes speed.

A whole cycle (commit, draft, verify) is one pre-recorded command buffer. The host writes 5 words and reads back
C+1 tokens.

## Tools

- `tools/ref_lfm3.py`: exact float64 reference.
- `tools/ref_to_kld.py`: writes llama.cpp KLD-base files.
- `gojo gendata`: self-distillation data (greedy continuations plus per-position latents).
- `tools/train_sidecar.py`: trains the sidecar (PyTorch). It unrolls on its own predicted latents.
- `tools/export_sidecar.py`: converts a checkpoint to the `.photon` format (Q4_0, repacked for gojo).

## Commands

```
gojo bench    -m model.gguf [-p 512] [-n 128]
gojo kld      -m model.gguf -f base.kld
gojo specgen  -m model.gguf --sidecar model.photon --tokens 1,2,3 [-n 256] [--chunk 7]
gojo spectest -m model.gguf --tokens ...    (verification exactness test with an oracle drafter)
```

## Adaptive cycles

The engine measures tokens/second for each cycle type as it runs, then uses whichever is fastest at the moment:
- **Drafter:** the sidecar drafts the chunk and LFM3 checks it.
- **Context lookup:** if the last 3 tokens appeared earlier, the tokens that followed them are proposed and checked.
- **Single-token:** a 1-token check (fused LM-head argmax, with no copy of the logits back to the host). It runs a
  little faster than plain decoding.

It tries the drafter again from time to time. On ordinary chat text the drafter rarely pays off, so the engine mostly
runs single-token cycles. On text that repeats its context, it runs drafter and lookup cycles.

## Results (RTX 3070 Ti Laptop, on AC power, LFM3-1.7B-QAD-Q4_0, llama.cpp Vulkan with flash attention)

| | gojo | llama.cpp | gojo vs llama.cpp |
|---|---|---|---|
| Prefill pp512 (3 alternating runs) | 10.10–10.33k t/s | 9.36–10.04k t/s | +5% (+1–8% per pair) |
| Prefill pp4096 (3 alternating runs, 1024-token batches) | 9.44–9.86k t/s | 8.99–9.37k t/s | +5% (+1–5% per pair) |
| Decode tg64 (bench, plain decoding) | 258–262 t/s | 213–218 t/s | +21% |
| Decode, 6 chat prompts, 256 tokens (eval time of the 255 tokens after the first, both engines) | 333–377 t/s (PHOTON engine, drafter tf2, adaptive) | 205–213 t/s (llama-completion, greedy, --ignore-eos) | +70% |
| Peak VRAM, 4096 context | 1218 MiB with the tf2 sidecar (1153 MiB without) | 1322–1330 MiB | −8% (−13% without the sidecar) |
| Decode, same 6 chat prompts, PHOTON drafter only (prompt lookup off) | 332–371 t/s (plain decoding on the same runs: 252–256 t/s) | 205–213 t/s | +68% (+38% over gojo's plain decoding) |
| KLD vs BF16 (wikitext, 40×512) | 0.1992 | 0.1994 | −0.1% (same) |

Percentages compare range midpoints. Prefill gojo led in every alternating pair (pp512 by 1–8%, pp4096 by 1–5%). Both engines' prefill matmuls run at
about 35 TFLOPS, roughly this GPU's tensor-core peak, so the lead comes from the work around them. The drafter-only
row shows what the PHOTON sidecar contributes by itself: +30–45% over plain decoding.

The speculative path emits only tokens the LFM3 check picks as its greedy choice. In one of 6 chat runs it differed
from gojo's plain decoding path at token 197, where the top two logits were 0.0014 apart. The batched check sums in a
different order from single-token decoding, so it can flip ties that close. The check pass's logits are within
KLD ~4e-6 of the decode path.

On text that repeats its context, lookup and drafter cycles reach 3–5 accepted tokens per cycle and 500–700 t/s. Do not
benchmark on raw wikitext continuations: LFM3's greedy output there collapses into loops, which inflates every
speculative number.
