# 🕶️ gojo

**A high-performance, Vulkan-only LLM & MoE-offload inference engine written in Odin + GLSL.**

`gojo` runs models that exceed VRAM via GPU+CPU hybrid MoE expert offload, speculative decoding, and pre-recorded static Vulkan compute graphs—on both **NVIDIA** and **AMD (RADV)** GPUs—**beating Avalon (+11–16%) and Strata (+51–60%) on the same RX 7900 XT in portable Vulkan** while preserving **exact `llama.cpp` KLD parity**.

![MoE Offload Benchmarks](docs/moe_offload.png)

### Same-GPU Benchmarks — AMD RX 7900 XT (20 GB)

| Engine | Qwen4-35B-A3B (`UD-Q4_K_M`, 35.2 GB) | Qwen3.8-Flash-Next 125B (`UD-IQ1_S`, 66.4 GB) | Inkling 2 Mini (`UD-Q4_K_M`, Looped) | NemoChonk-Nano-95B (`UD-IQ2_XXS`, 26.8 GB) |
|---|---:|---:|---:|---:|
| **`gojo` (Vulkan · Lossless)** | **`175.9 t/s`** *(MTP)* | **`109.1 t/s`** *(MTP)* | **`66.5 t/s`** | **`114.4 t/s`** *(MTP)* |
| **Avalon** | `151.0 t/s` | `98.0 t/s` | — | — |
| **Strata (ROCm HIP)** | `116.4 t/s` | `68.0 t/s` | — | — |
| **`llama.cpp` (Vulkan)** | `61.9 t/s` | `~5.0 t/s` | `49.0 t/s` | — |

### Same-GPU Benchmarks — NVIDIA RTX 3070 Ti Laptop (8 GB)

| Engine | Qwen4-35B-A3B (`UD-Q4_K_M`, 35.2 GB) |
|---|---:|
| **`gojo` (Vulkan · Lossless)** | **`72.1 t/s`** *(MTP)* |
| **Strata (CUDA)** | `66.8 t/s` |
| **`llama.cpp` (Vulkan)** | `~19–33 t/s` |

*Every table above compares engines strictly on the same GPU. All `gojo` runs use stock GGUFs with verified lossless `llama.cpp` parity (`KLD 0.022–0.024` on Qwen4-35B-A3B, bit-exact multi-token verification).*

---

## Highlights

- **Fastest Lossless Vulkan MoE Offload Engine:** On an **RX 7900 XT 20 GB** running stock GGUFs with **exact `llama.cpp` parity**, `gojo` reaches **`175.9 t/s`** on **Qwen4-35B-A3B** (+16% vs Avalon, +51% vs Strata HIP), **`109.1 t/s`** on **Qwen3.8-Flash-Next 125B** (+11% vs Avalon, +60% vs Strata HIP), **`114.4 t/s`** on **NemoChonk-Nano-95B**, and **`66.5 t/s`** on **Inkling 2 Mini** (+36% vs `llama.cpp`).
- **Matches Apple Metal 4 (M5 Max) in Portable Vulkan:** On **LFM3-1.7B Q4_0 + DFlash2** (15-node candidate tree, GPU `spec_accept`, 2-deep queued cycles), `gojo` hits **`2,447.0 tok/s`** (`3.07 ms/cycle`) on an **AMD RX 7900 XT (RADV Vulkan)** with **512/512 exact greedy parity** — matching LiquidAI's official Metal 4 M5 Max demo (`2,439.7 tok/s`, `3.185 ms/cycle`).
- **Exact `llama.cpp` KLD Parity:** Verified across prefill and decode (`KLD 0.0222–0.0244` on Qwen4-35B-A3B vs `0.0232` for `llama.cpp` Vulkan), with bit-exact multi-token speculative verification (`GOJO_SPEC_CHECK` `mean KL = 0.000000`).
- **Auto-Dispatched Architectures + Universal Generic Fallback:** Reads `general.architecture` from GGUF metadata and dispatches to specialized fast kernels (`qwen4exp`, `nemochonk`, `hy_v4_flash`, `inkling2`, `lfm2moe`, `lfm3`, `muse-glimmer`, `dory2`) or falls back automatically to raw-GGUF **generic Vulkan kernels** (`--generic`).
- **Speculative Decoding:**
  - **Native MTP** (`--draft N`) with cost-aware adaptive draft length (`SpecCost`) and bit-exact rollback.
  - **Context N-gram Lookup** (zero-weight prompt/context lookup drafting).
  - **Unified Block-Parallel Drafter** kernels & loader for **DFlash / DFlash 2 / DSpark** (`-md draft.gguf`, non-causal block attention, 2-tap in-block conv, pairwise path selector, low-rank Markov head, and confidence-scheduled truncation).

### Speculative Drafter Stack

| Drafter | External Weights | Best For | When to Choose It |
|---|---:|---|---|
| **Native MTP** | 0 MB (built-in) | `qwen4exp`, DeepSeek-V3/V4, GLM | **Always try first** when the model ships MTP layers. Zero setup, bit-exact. |
| **DFlash 2 / DSpark** | ~100–320 MB | Muse Glimmer 1.5 30B, Qwen3.8-27B, Gemma-4, LFM3, large dense/MoE | **Best overall** when a pre-trained open checkpoint exists (block-parallel, highest acceptance at `k = 4..16`, huge win for RAM-offloaded dense models). |
| **Context N-gram Lookup** | 0 MB | Code editing, diffs, JSON/XML, RAG | **Always-free fallback**—zero weights, zero training, ~1–2 µs/step, lossless. |
- **Always-On `freeweights` Orthogonal Subspace Projection:** Zero-weight-edit runtime projection ($x \leftarrow x - s \sum_j (x \cdot d_j) d_j$, FP64 double Gram-Schmidt) automatically enabled whenever a compatible `.gguf` direction map is present next to the model or in `~/.cache/llama-decensor/`—zero overhead when absent.

---

## Testbed Specs & Dense Speculative Benchmarks

### Testbed Specs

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

## Building

Requirements: `odin`, `glslc` (shaderc), `cc` (C compiler with AVX2/F16C), and a Vulkan 1.3 driver (`libvulkan.so.1`).

```bash
# Native build -> build/gojo
./build.sh

# Portable x86-64-v3 build (for deploying to another Linux machine) -> build/gojo-port
PORTABLE=1 ./build.sh
```

---

## Usage

Architectures are auto-dispatched from GGUF `general.architecture` (`qwen4exp`, `lfm2moe`, `lfm3`, or `generic` fallback):

```bash
# Serve an OpenAI-compatible API (/health, /v1/models, /v1/chat/completions) — drop-in for llama-swap
./build/gojo serve -m model.gguf --port 8080

# Generate tokens (auto-dispatches fast kernels or generic fallback)
./build/gojo gen -m model.gguf -f prompt.ids -n 512 -r 2 --draft 3

# Force the universal generic reference driver (dense + MoE RAM offload + arch quirks)
./build/gojo gen --generic -m model.gguf --tokens 1,2,3 -n 64 --draft 4

# CI/CD kernel verification gate: compare specialized arch vs --generic (zero llama.cpp needed)
./build/gojo verify-arch -m model.gguf --tokens 1,6,6423,708 -n 32 --max-kld 0.005 --min-speedup 1.5

# Measure KL divergence vs a llama.cpp .kld baseline (add GOJO_KLD_DECODE=1 for decode KLD)
./build/gojo kld -m model.gguf -f base.kld --chunks 4

# Verify bit-exact multi-token speculative verification (must report mean KL 0.000000)
GOJO_NOADAPT=1 GOJO_SPEC_CHECK=4,2,1,3,4,1,1,2,4,3 ./build/gojo gen -m model.gguf -f prompt.ids

# Run built-in GPU self-tests
./build/gojo fw-test      # freeweights FP64 Gram-Schmidt + ortho_proj.comp
./build/gojo draft-test   # N-gram lookup + DFlash / DFlash 2 / DSpark GPU kernels
```

### Key Environment Variables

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

## Architecture & Adding New Models

`gojo` uses a **two-tier architecture** so community contributors can onboard any new model in hours without sacrificing flagship speed:

1. **Generic Reference Driver (`src/core/generic.odin`, `shaders/generic_*.comp`):**
   Reads raw GGUF bytes directly with zero weight repacking and zero shape/alignment constraints. Use `--generic` to get day-0 inference and exact KLD parity against `llama.cpp`.
2. **Specialized Arch Backends (`src/models/<arch>.odin`, `shaders/<arch>_*.comp`):**
   Pre-recorded static Vulkan command buffers over a single 5-buffer descriptor set (`weights`, `acts`, `kvbuf`, `params`, `io`), repacked coalesced `uvec4` quant layouts, fused prologues/epilogues, split-K attention, and GPU+CPU MoE offload with lock-free mailboxes.

See **[skills/gojo-kernel-authoring/SKILL.md](skills/gojo-kernel-authoring/SKILL.md)** for the full step-by-step guide (including NVIDIA/AMD Vulkan tuning rules, shared-memory bank-conflict avoidance, MoE mailbox visibility, and pre-commit verification gates) usable by both humans and coding agents.

---

## Repository Layout

```text
gojo/
├── build.sh                          # Compiles GLSL -> SPIR-V, C CPU workers, and Odin host
├── src/
│   ├── main.odin                     # Unified arch-dispatched CLI
│   ├── core/                         # Shared runtime & universal fallback (package gojo_core)
│   │   ├── common.odin               # Args, repacking helpers, KLD evaluator
│   │   ├── vkctx.odin                # Vulkan 1.3 compute + async transfer queue context
│   │   ├── gguf.odin                 # Zero-copy mmap GGUF v3 reader
│   │   ├── generic.odin              # Universal raw-GGUF reference driver (--generic, dense split, MoE offload, arch quirks)
│   │   ├── tokenizer.odin            # Zero-dependency GGUF BPE / SentencePiece tokenizer
│   │   ├── serve.odin                # Minimal OpenAI HTTP server (/health, /v1/chat/completions) for llama-swap
│   │   ├── freeweights.odin          # Always-on orthogonal subspace projection loader & hook
│   │   └── drafter.odin              # N-gram lookup + DFlash / DFlash 2 / DSpark drafter
│   └── models/                       # Specialized arch backends, 1 file per arch (package gojo_models)
│       ├── qwen4exp.odin             # qwen4exp specialized MoE offload + MTP backend
│       ├── lfm2moe.odin              # lfm2moe specialized MoE offload backend
│       └── lfm3.odin                 # lfm3 specialized dense + DSpark/DFlash backend
├── cpu/                                       # AVX2/F16C C worker pools (qwen4exp_cpu.c, lfm2moe_cpu.c)
├── shaders/                                   # GLSL 4.60 compute shaders (generic_*, ortho_proj, dflash_*, qwen4exp_*, lfm2moe_*, lfm3)
└── skills/gojo-kernel-authoring/     # Agent & contributor skill for authoring fast arch kernels
```
