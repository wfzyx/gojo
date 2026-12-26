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

- **Beats Strata (+51–60%), Magnitude (+36% on its own EQ3 format), & Avalon (+11–16%) — Losslessly:** Every model runs stock GGUFs (including GSQ-RCO & Magnitude `EQ1–EQ8` + `RHT256`) with verified `llama.cpp` KLD parity. Fast without making your model dumber.
- **Built-In Opt-Out Abliteration (`freeweights`):** Drop a compatible `.gguf` direction map next to your model (or in `~/.cache/llama-decensor/`) and `gojo` applies runtime orthogonal projection automatically — zero weight edits, zero overhead when absent, and instant opt-out with `GOJO_FW_SCALE=0`.
- **Works on AMD & NVIDIA via Vulkan 1.3:** One codebase, one binary, both vendors. Includes fast specialized kernels for `qwen4exp`, `nemochonk`, `hy_v4_flash`, `inkling2`, `lfm2moe`, `lfm3`, `muse-glimmer`, and `dory2`, plus an automatic `--generic` fallback for other GGUFs.
- **Speculative Decoding Built In:** Native MTP (`--draft 3`), DFlash 2 / DSpark (`-md draft.gguf`), and zero-weight N-gram lookup.
- **Drop-In OpenAI API Server:** Ready for `llama-swap`, Open WebUI, and any OpenAI-compatible client.

---

## Quick Start

**Requirements:** `odin`, `glslc` (shaderc), `cc`, and a Vulkan 1.3 driver (`libvulkan.so.1`).

```bash
# 1. Build
./build.sh

# 2. Start an OpenAI-compatible server (/v1/chat/completions, /v1/models, /health)
./build/gojo serve -m /path/to/model.gguf --port 8080

# 3. Or run directly from the CLI
./build/gojo gen -m /path/to/model.gguf -f prompt.ids -n 512 --draft 3
```

---

## Add Your Favorite Model (Human or AI Agent!)

Want `gojo` to run your favorite model at flagship speed? We ship a step-by-step kernel authoring skill built for both human contributors and coding agents:

- **Kernel Authoring Skill:** [skills/gojo-kernel-authoring/SKILL.md](skills/gojo-kernel-authoring/SKILL.md) — walks you from day-0 `--generic` bootstrap to custom Vulkan shaders, KLD parity checks, vendor-recommended sampling, and PR verification.
- **Architecture, Env Vars & Deep Docs:** [CONTRIBUTING.md](CONTRIBUTING.md)

---

## License

MIT + NC (No Anthropic / No Claude) — see [LICENSE.md](LICENSE.md).
