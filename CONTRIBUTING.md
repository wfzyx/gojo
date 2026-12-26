# Contributing to 🕶️ `gojo`

Thanks for wanting to contribute! Whether you're onboarding a new GGUF architecture, writing a faster Vulkan compute shader, or tuning MoE offload, this guide covers `gojo`'s architecture, build/test tools, and PR verification standards.

> **Using a coding agent (Claude Code, Codex, Antigravity, etc.)?** Point it straight at **[skills/gojo-kernel-authoring/SKILL.md](skills/gojo-kernel-authoring/SKILL.md)** — it contains the full 4-phase workflow, AMD RDNA3 / NVIDIA hardware gotchas, and pre-commit checklist.

---

## Two-Tier Architecture

`gojo` separates day-0 compatibility from flagship performance:

1. **Generic Reference Driver (`src/core/generic.odin`, `shaders/generic_*.comp`):**
   Reads raw GGUF bytes directly with zero weight repacking and zero shape/alignment constraints. Use `--generic` to get day-0 inference and exact KLD parity against `llama.cpp`.
2. **Specialized Arch Backends (`src/models/<arch>.odin`, `shaders/<arch>_*.comp`):**
   Pre-recorded static Vulkan command buffers over a single 5-buffer descriptor set (`weights`, `acts`, `kvbuf`, `params`, `io`), repacked coalesced `uvec4` quant layouts, fused prologues/epilogues, split-K attention, native RDNA3 WMMA / NVIDIA MMA kernels, and GPU+CPU MoE offload with lock-free mailboxes.

---

## Building

Requirements: `odin`, `glslc` (shaderc), `cc` (C compiler with AVX2/F16C), and a Vulkan 1.3 driver (`libvulkan.so.1`).

```bash
# Native build -> build/gojo
./build.sh

# Portable x86-64-v3 build (for deploying to another Linux machine) -> build/gojo-port
PORTABLE=1 ./build.sh
```

---

## Verification & Debugging Commands

Every PR touching kernels, sampling, or drafters must pass the relevant parity gates:

```bash
# Force the universal generic reference driver (ground-truth oracle)
./build/gojo gen --generic -m model.gguf --tokens 1,2,3 -n 64 --draft 4

# CI/CD kernel verification gate: compare specialized arch vs --generic (no llama.cpp needed)
./build/gojo verify-arch -m model.gguf --tokens 1,6,6423,708 -n 32 --max-kld 0.005 --min-speedup 1.5

# Measure KL divergence vs a llama.cpp .kld baseline (add GOJO_KLD_DECODE=1 for decode KLD)
./build/gojo kld -m model.gguf -f base.kld --chunks 4

# Verify bit-exact multi-token speculative verification (must report mean KL 0.000000)
GOJO_NOADAPT=1 GOJO_SPEC_CHECK=4,2,1,3,4,1,1,2,4,3 ./build/gojo gen -m model.gguf -f prompt.ids

# Verify vendor-recommended sampling defaults across all registered archs
python3 scripts/ci_check_sampling.py

# Built-in GPU self-tests
./build/gojo fw-test      # freeweights FP64 Gram-Schmidt + ortho_proj.comp
./build/gojo draft-test   # N-gram lookup + DFlash / DFlash 2 / DSpark GPU kernels
```

---

## Speculative Drafter Stack

| Drafter | External Weights | Best For | When to Choose It |
|---|---:|---|---|
| **Native MTP** | 0 MB (built-in) | `qwen4exp`, `nemochonk`, DeepSeek-V3/V4, GLM | **Always try first** when the model ships MTP layers. Zero setup, bit-exact. |
| **DFlash 2 / DSpark** | ~100–320 MB | Muse Glimmer 1.5 30B, Qwen3.8-27B, Gemma-4, LFM3, large dense/MoE | **Best overall** when a pre-trained open checkpoint exists (block-parallel, highest acceptance at `k = 4..16`). |
| **Context N-gram Lookup** | 0 MB | Code editing, diffs, JSON/XML, RAG | **Always-free fallback**—zero weights, zero training, ~1–2 µs/step, lossless. |

---

## Key Environment Variables

| Variable | Description |
|---|---|
| `GOJO_PROF=1` / `GOJO_PROF_T=T` | Print per-kernel GPU timestamp breakdown for `T=1` (or `T`-token verify). |
| `GOJO_SPEC_CHECK=4,2,1,...` | Verify multi-token decode logits match `T=1` decode bit-for-bit (`KL = 0`). |
| `GOJO_KLD_DECODE=1` | Evaluate KLD using the decode path instead of batched prefill. |
| `GOJO_MOE_PROFILE=file` | Load initial MoE expert cache ranking (`GOJO_MOE_PROFILE_OUT=file` writes it). |
| `GOJO_DECAY` / `GOJO_MARGIN` / `GOJO_SPARE` | Tune MoE expert cache adaptivity (defaults: `0.95` / `1.0` / `20`). |
| `GOJO_FREEWEIGHTS=path` / `GOJO_FW_SCALE=f` | Override auto-discovered `freeweights` `.gguf` map or projection strength (default `1.0`; `0` disables). |
| `GOJO_NO_SDMA=1` | Opt out of automatic `RADV_EXPERIMENTAL=transfer_queue` on AMD RADV. |

---

## Testbed Specs & Dense Speculative Reference

| | Tower (AMD) | Laptop (NVIDIA) | Reference (Apple) |
|---|---|---|---|
| **GPU** | RX 7900 XT (20 GB GDDR6) | RTX 3070 Ti Laptop (8 GB GDDR6) | Apple M5 Max (Unified) |
| **Memory BW** | 800 GB/s (~650 GB/s practical RADV) | 448 GB/s | 614 GB/s |
| **Backend** | `gojo` Vulkan 1.3 (RADV) | `gojo` Vulkan 1.3 | LiquidAI `lfm3-metal` (Metal 4) |

### LFM3-1.7B + DFlash2 (15-Node Tree, Stock Q4_0 GGUFs, 512/512 Exact Parity)

| Engine / Hardware | `train` (peak / median) | Cycle Time | `qa` | `prose` | `code` | Parity |
|---|---:|---:|---:|---:|---:|---|
| **`gojo` (RX 7900 XT · Vulkan)** | **`2,447.0`** / **`2,436 t/s`** | **`3.07 ms`** | **`1,429.2 t/s`** | **`1,148.2 t/s`** | **`1,119.3 t/s`** | **512/512 exact** |
| **LiquidAI `lfm3-metal` (M5 Max · Metal 4)** | `2,439.7 t/s` | `3.185 ms` | — | — | — | exact |
| **`gojo` (RTX 3070 Ti Laptop · Vulkan)** | `~1,086 t/s` | `~6.4 ms` | `549.8 t/s` | `440.5 t/s` | `418.7 t/s` | **512/512 exact** |

---

## Repository Layout

```text
gojo/
├── build.sh                          # Compiles GLSL -> SPIR-V, C CPU workers, and Odin host
├── scripts/
│   └── ci_check_sampling.py          # CI check for vendor-recommended sampling defaults
├── src/
│   ├── main.odin                     # Unified arch-dispatched CLI
│   ├── core/                         # Shared runtime & universal fallback (package gojo_core)
│   │   ├── common.odin               # Args, repacking helpers, KLD evaluator
│   │   ├── vkctx.odin                # Vulkan 1.3 compute + async transfer queue context
│   │   ├── gguf.odin                 # Zero-copy mmap GGUF v3 reader
│   │   ├── generic.odin              # Universal raw-GGUF reference driver (--generic)
│   │   ├── tokenizer.odin            # Zero-dependency GGUF BPE / SentencePiece tokenizer
│   │   ├── sampler.odin              # Stochastic sampler + vendor-recommended defaults
│   │   ├── serve.odin                # OpenAI HTTP server (/health, /v1/models, /v1/chat/completions)
│   │   ├── freeweights.odin          # Always-on opt-out orthogonal subspace projection
│   │   └── drafter.odin              # N-gram lookup + DFlash / DFlash 2 / DSpark drafter
│   └── models/                       # Specialized arch backends, 1 file per arch (package gojo_models)
│       ├── qwen4exp.odin             # Qwen4 / Qwen3.8 MoE offload + MTP
│       ├── nemochonk.odin            # NemoChonk-Nano-95B MoE offload + MTP
│       ├── hy_v4_flash.odin          # Hy4.1-flash 220B MoE offload
│       ├── inkling2.odin             # Inkling 2 Mini looped transformer
│       ├── lfm2moe.odin              # LFM2-MoE offload
│       ├── lfm3.odin                 # LFM3 dense + DFlash2 15-node tree + GPU spec_accept
│       ├── muse_glimmer.odin         # Muse Glimmer 1.5 30B + DFlash2
│       └── dory2.odin                # Dory2
├── cpu/                              # AVX2/F16C C worker pools for RAM-offloaded MoE experts
├── shaders/                          # GLSL 4.60 compute shaders (generic_*, ortho_proj, dflash*, arch kernels)
└── skills/gojo-kernel-authoring/     # Step-by-step skill for authoring fast arch kernels
```
