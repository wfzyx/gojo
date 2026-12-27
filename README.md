# 🕶️ gojo

**Run massive MoE & dense LLMs on a single AMD or NVIDIA GPU in pure Vulkan — faster than Strata, Avalon, Magnitude, and `llama.cpp`, with exact `llama.cpp` output quality.**

Written from scratch in **Odin + GLSL**. No CUDA lock-in, no ROCm headaches, no quality-degrading shortcuts.

![MoE Offload Benchmarks](docs/moe_offload.png)

### Same-GPU Benchmarks — AMD RX 7900 XT (20 GB)

| Engine | Qwen4-35B-A3B (`UD-Q4_K_M`, 35.2 GB) | Qwen4-35B-A3B (`EQ3`, 15.6 GB) | Qwen3.8-Flash-Next 125B (`UD-IQ1_S`, 66.4 GB) | Inkling 2 Mini (`UD-Q4_K_M`, Looped) | NemoChonk-Nano-95B (`UD-IQ2_XXS`, 26.8 GB) |
|---|---:|---:|---:|---:|---:|
| **`gojo` (Vulkan · Lossless)** | **`175.9 t/s`** | **`127.0 t/s`** | **`109.1 t/s`** | **`66.5 t/s`** | **`114.4 t/s`** |
| **Avalon** | `151.0 t/s` | — | `98.0 t/s` | — | — |
| **Magnitude** | — | `93.2 t/s` *(DFlash2)* · `76.9 t/s` *(plain)* | — | — | — |
| **Strata (ROCm HIP)** | `116.4 t/s` | — | `68.0 t/s` | — | — |
| **`llama.cpp` (Vulkan)** | `61.9 t/s` | — | `~5.0 t/s` | `49.0 t/s` | — |

### Same-GPU Benchmarks — NVIDIA RTX 3070 Ti Laptop (8 GB)

| Engine | Qwen4-35B-A3B (`UD-Q4_K_M`, 35.2 GB) |
|---|---:|
| **`gojo` (Vulkan · Lossless)** | **`72.1 t/s`** |
| **Strata (CUDA)** | `66.8 t/s` |
| **`llama.cpp` (Vulkan)** | `~19–33 t/s` |

*Bonus: On dense speculative decoding (**LFM3-1.7B + DFlash2**), `gojo` hits **`2,447 tok/s`** (`3.07 ms/cycle`, 512/512 exact parity) on an RX 7900 XT — matching Apple Metal 4 on an M5 Max (`2,439.7 tok/s`, `3.185 ms/cycle`).*

---

## Why `gojo`?

- **Beats Strata (+51–60%), Magnitude (+36% on its own EQ3 format), & Avalon (+11–16%) — Losslessly:** Every model runs stock GGUFs with verified `llama.cpp` KLD parity and vendor-recommended sampling defaults. Fast without making your model dumber.
- **Broadest Exotic & Standard Quant Support in Vulkan:**
  - Standard & I-quants: `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q2_K`–`Q6_K`, `IQ1_S`, `IQ2_XXS/XS/S`, `IQ3_XXS/S`, `IQ4_NL/XS`, `Q2_0`, `MXFP4`.
  - **Magnitude Elastic Quantization (`EQ1–EQ8` + fused `RHT256` Hadamard):** native Vulkan trellis decoding — **`127.0 t/s`** on `Qwen4-35B-A3B-EQ3` (`+36%` faster than Magnitude's own engine).
  - **Pulsar `MT12` Lossless Weight Compression:** automatic lossless packing on `Q4_0` projections (and `--pulsar` for `Q4_K`, `--disable-pulsar` to opt out).
  - **GPTQ INT4 (`desc_act`, symmetric/asymmetric) & NanoQuant Sub-1-Bit Low-Rank Binary:** native Vulkan kernels (`gptq_mv.comp`, `nanoquant_mv.comp`) + GGUF converters ([tools/convert_gptq.py](tools/convert_gptq.py), [tools/convert_nanoquant.py](tools/convert_nanoquant.py)).
- **Built-In Opt-Out Freehands / Freeweights Orthogonal Projection:** Drop a compatible `.gguf` direction map next to your model (or in `~/.cache/llama-decensor/`) and `gojo` applies runtime orthogonal subspace projection automatically — zero weight edits, zero overhead when absent, and instant opt-out via `--disable-freehands` (or `GOJO_DISABLE_FREEHANDS=1` / `GOJO_FW_SCALE=0`).
- **Opt-In HorizonKV (`--horizon-kv` / `--horizon-kv-dir`):** Constant-VRAM tiered `int8` KV offloading with `DC-Box` (`UB ∪ Midpoint`) pruning in Host RAM (default) or NVMe (`--horizon-kv-dir`) for ultra-long contexts (`64K–1M`) on 8–20 GB GPUs. *Disclaimer: strictly opt-in approximate attention (`--horizon-kv` is OFF by default); standard mode stays bit-exact full-KV.*
- **Seismic-Lite `--generic` + First-Load Per-GPU `--tune` Cache:** Vectorized LDS-staged multi-row + deterministic split-K generic matmul with automatic per-GPU benchmarking, parity verification, and disk caching (`~/.cache/gojo/tune/`). Gives up to **`2.6×` decode speedup** on any unseen GGUF architecture across AMD, NVIDIA, and Intel GPUs (`gojo tune-test`).
- **Shared-Prefix Multi-Agent Batching (`--parallel N`) + Disk Prompt KV Cache (`--kv-cache-dir`):** Inspired by `blood.cpp` / `llama.blood` — up to 16 concurrent local agents share one prefix KV read (`10.5×` attention throughput on RX 7900 XT, `7.5×` on RTX 3070 Ti, bit-exact greedy parity), and `--kv-cache-dir` persists long prompt KV snapshots to SSD (`60.8×` faster cold-restart TTFT; `gojo batch-test`).
- **Works on AMD & NVIDIA via Vulkan 1.3:** One codebase, one binary, both vendors. Includes fast specialized kernels for `qwen4exp`, `nemochonk`, `hy_v4_flash`, `inkling2`, `lfm2moe`, `lfm3`, `muse-glimmer`, `qwen35`, and `dory2`, plus hybrid VRAM + pinned-RAM + SDMA lookahead MoE offloading and `--generic` fallback.
- **Speculative Decoding Built In:** Native MTP (`--draft 3`), DFlash 2 / DSpark (`-md draft.gguf`), and zero-weight N-gram lookup.
- **Drop-In OpenAI API Server:** Ready for `llama-swap`, Open WebUI, and any OpenAI-compatible client, with automatic vendor-recommended sampling defaults (`scripts/ci_check_sampling.py`).

---

## Quick Start

**Requirements:** `odin`, `glslc` (shaderc), `cc`, and a Vulkan 1.3 driver (`libvulkan.so.1`).

```bash
# 1. Build
./build.sh

# 2. Start an OpenAI-compatible server (/v1/chat/completions, /v1/models, /health)
./build/gojo serve -m /path/to/model.gguf --port 8080

# 3. Optional power-user flags
./build/gojo serve -m /path/to/model.gguf --kv-cache-dir ~/.cache/gojo/kv --parallel 8
./build/gojo gen   -m /path/to/model.gguf --generic --tune -n 512
./build/gojo gen   -m /path/to/model.gguf --generic --horizon-kv --horizon-kv-budget 1024 -n 512

# 4. Built-in verification & benchmark suites
./build/gojo fw-test      # Freehands / Freeweights orthogonal projection
./build/gojo quant-test   # GPTQ INT4 + NanoQuant sub-1-bit parity & GB/s
./build/gojo tune-test    # Seismic-lite per-GPU auto-tuner & cache
./build/gojo batch-test   # Shared-prefix multi-agent attention + --kv-cache-dir
./build/gojo hkv-test     # HorizonKV DC-Box recall + Host RAM / NVMe roundtrip
```

---

## Add Your Favorite Model (Human or AI Agent!)

Want `gojo` to run your favorite model at flagship speed? We ship a step-by-step kernel authoring skill built for both human contributors and coding agents:

- **Kernel Authoring Skill:** [skills/gojo-kernel-authoring/SKILL.md](skills/gojo-kernel-authoring/SKILL.md) — walks you from day-0 `--generic` bootstrap to custom Vulkan shaders, KLD parity checks, vendor-recommended sampling, and PR verification.
- **Architecture, Env Vars & Deep Docs:** [CONTRIBUTING.md](CONTRIBUTING.md)

---

## License

MIT + NC (No Anthropic / No Claude) — see [LICENSE.md](LICENSE.md).
