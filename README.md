# 🕶️ gojo

**Run massive MoE & dense LLMs on a single AMD or NVIDIA GPU in pure Vulkan — faster than Strata, Avalon, Magnitude, and `llama.cpp`, with exact `llama.cpp` output quality.**

Written from scratch in **Odin + GLSL**. No CUDA lock-in, no ROCm headaches, no quality-degrading shortcuts.

### 📖 Documentation: **<https://wfzyx.github.io/gojo/>**

Every flag, API endpoint, quant format and benchmark lives in the docs.

![MoE Offload Benchmarks](docs/moe_offload.png)

## Why gojo

- **Single binary, Odin + Vulkan 1.3:** one codebase for AMD and NVIDIA (Intel works via `--generic`).
- **Specialized + Day-0 backends:** fast kernels for `qwen4exp`, `qwen35`, `nemochonk`, `lfm3`, `lfm2moe`, `muse_glimmer`, `hy_v4_flash`, `inkling2`, `dory2`; `--generic` runs any other GGUF.
- **Exact `MXFP4 → INT8` DP4A**, plus Magnitude `EQ1–EQ8`, GPTQ INT4, NanoQuant and every standard GGUF quant. Stock GGUFs, verified `llama.cpp` KLD parity.
- **Muse Glimmer 1.5 `EQ1–EQ8`** (`magnitudedev/Muse-Glimmer-1.5-30B-Magnitude`): any mix of `EQ1–EQ8` per tensor through `core.gemm` (fused `RHT256`, DFlash 2 verify, `--generic` too). `--eq-max-bits N` / `--eq-vram-fit` slice `EQk` down by bitplanes at load. Verified with `gojo quant-test` (no real checkpoint run yet).
- **Multi-GPU layer-split** (`--devices`), GPU routed MoE and GPU MLA in `--generic`.
- **Runtime LoRA** (`--lora FILE[:SCALE]`, `gen`/`serve`, `qwen4exp` and `--generic`): applies a GGUF adapter on top of any base quant, no merge, no cost without the flag. Convert HF PEFT adapters with `tools/convert_lora_gguf.py`; check with `gojo lora-test` and `gojo lora-verify`.
- **Speculative decoding:** DFlash 2, MTP, N-gram lookahead.
- **Long context and agents:** opt-in HorizonKV (`--horizon-kv`), shared-prefix `--parallel N`, disk `--kv-cache-dir`.
- **OpenAI-compatible server** with `/v1/decision` and Platonic-Context `/v1/embeddings`.

## Quick Start

Needs `odin`, `glslc`, `cc`, and a Vulkan 1.3 driver.

```bash
./build.sh                                           # 1. build
./build/gojo gen   -m /path/to/model.gguf -n 256     # 2. generate
./build/gojo serve -m /path/to/model.gguf --port 8080 # 3. OpenAI-compatible server
```

Unsupported architecture? Add `--generic`. Check your setup with `./build/gojo doctor -m model.gguf`.

## Headline benchmarks

Qwen4-35B-A3B `UD-Q4_K_M` (35.2 GB), decode tokens/s:

| Engine | RX 7900 XT (20 GB) | RTX 3070 Ti Laptop (8 GB) |
|---|---:|---:|
| **`gojo` (Vulkan, lossless)** | **175.9** | **72.1** |
| Avalon | 151.0 | — |
| Strata (ROCm HIP / CUDA) | 116.4 | 66.8 |
| `llama.cpp` (Vulkan) | 61.9 | ~19–33 |

Also on the RX 7900 XT:

- Qwen4-35B-A3B `EQ3` at **127.1 t/s** (MTP) vs Magnitude DFlash2 91.7 t/s.
- Qwen3.8-Flash-Next 125B (`UD-IQ1_S`, 66.4 GB) at **109.1 t/s** vs Avalon 98.0 t/s.
- LFM3-1.7B + DFlash2 at **2,447 tok/s**.

Full tables: [Benchmarks](https://wfzyx.github.io/gojo/benchmarks.html).

## Learn more

[Quick Start](https://wfzyx.github.io/gojo/) · [Architectures](https://wfzyx.github.io/gojo/architectures.html) · [Quantization](https://wfzyx.github.io/gojo/quantization.html) · [Multi-GPU & MoE](https://wfzyx.github.io/gojo/multi-gpu.html) · [Memory & Speculative](https://wfzyx.github.io/gojo/memory.html) · [API](https://wfzyx.github.io/gojo/api.html) · [CLI](https://wfzyx.github.io/gojo/cli.html)

Add a model: [kernel authoring skill](skills/gojo-kernel-authoring/SKILL.md) · [CONTRIBUTING.md](CONTRIBUTING.md)

> HorizonKV is opt-in approximate attention; the default path is bit-exact full-KV.

## License

MIT + NC (No Anthropic / No Claude) — see [LICENSE.md](LICENSE.md).
