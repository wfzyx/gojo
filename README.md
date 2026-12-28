# 🕶️ gojo

**Run massive MoE & dense LLMs on a single AMD or NVIDIA GPU in pure Vulkan — faster than Strata, Avalon, Magnitude, and `llama.cpp`, with exact `llama.cpp` output quality.**

Written from scratch in **Odin + GLSL**. No CUDA lock-in, no ROCm headaches, no quality-degrading shortcuts.

![MoE Offload Benchmarks](docs/moe_offload.png)

### Same-GPU Benchmarks — AMD RX 7900 XT (20 GB)

| Engine | Qwen4-35B-A3B (`UD-Q4_K_M`, 35.2 GB) | Qwen4-35B-A3B (`EQ3`, 15.6 GB) | Qwen3.8-Flash-Next 125B (`UD-IQ1_S`, 66.4 GB) | Inkling 2 Mini (`UD-Q4_K_M`, Looped) | NemoChonk-Nano-95B (`UD-IQ2_XXS`, 26.8 GB) |
|---|---:|---:|---:|---:|---:|
| **`gojo` (Vulkan · Lossless)** | **`175.9 t/s`** | **`127.1 t/s`** *(MTP)* · **`94.8 t/s`** *(plain)* | **`109.1 t/s`** | **`66.5 t/s`** | **`114.4 t/s`** |
| **Avalon** | `151.0 t/s` | — | `98.0 t/s` | — | — |
| **Magnitude (v0.3.55)** | — | `91.7 t/s` *(DFlash2)* · `75.8 t/s` *(plain)* · `74.5 t/s` *(MTP)* | — | — | — |
| **Strata (ROCm HIP)** | `116.4 t/s` | — | `68.0 t/s` | — | — |
| **`llama.cpp` (Vulkan)** | `61.9 t/s` | — | `~5.0 t/s` | `49.0 t/s` | — |

![Magnitude Elastic Quants EQ3 Head-to-Head](docs/magnitude_eq3_h2h.png)

### Same-GPU Benchmarks — NVIDIA RTX 3070 Ti Laptop (8 GB)

| Engine | Qwen4-35B-A3B (`UD-Q4_K_M`, 35.2 GB) |
|---|---:|
| **`gojo` (Vulkan · Lossless)** | **`72.1 t/s`** |
| **Strata (CUDA)** | `66.8 t/s` |
| **`llama.cpp` (Vulkan)** | `~19–33 t/s` |

*Bonus: On dense speculative decoding (**LFM3-1.7B + DFlash2**), `gojo` hits **`2,447 tok/s`** (`3.07 ms/cycle`, 512/512 exact parity) on an RX 7900 XT — matching Apple Metal 4 on an M5 Max (`2,439.7 tok/s`, `3.185 ms/cycle`).*

---

## Why `gojo`?

- **Beats Strata (+51–60%), Magnitude (+39% on its own EQ3 format), & Avalon (+11–16%) — Losslessly:** Every model runs stock GGUFs with verified `llama.cpp` KLD parity and vendor-recommended sampling defaults. Fast without making your model dumber.
- **Broadest Exotic & Standard Quant Support in Vulkan:**
  - Standard & I-quants: `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q2_K`–`Q6_K`, `IQ1_S`, `IQ2_XXS/XS/S`, `IQ3_XXS/S`, `IQ4_NL/XS`, `Q2_0`, `MXFP4`.
  - **Magnitude Elastic Quantization (`EQ1–EQ8` + fused `RHT256` Hadamard):** native Vulkan trellis decoding — **`127.1 t/s`** MTP / **`94.8 t/s`** plain on `Qwen4-35B-A3B-EQ3` (`-c 4096`, 100% VRAM on both: **`+39%`** vs Magnitude DFlash2 `91.7 t/s`, **`+25%`** plain, **`+71%`** MTP).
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

## Highlights & Features

### Quantization — exotic and standard, one engine
- **Standard GGUF types:** `F32 / F16 / BF16`, `Q2_K … Q8_0`, `IQ1_S`, `IQ2_*`, `IQ3_*`, `IQ4_*` — all verified against `llama.cpp` KLD.
- **Magnitude `EQ1–EQ8` + fused `RHT256`:** runs Magnitude's own format natively (`127.1 t/s` MTP / `94.8 t/s` plain on `Qwen4-35B-A3B-EQ3`, 15.6 GB, `-c 4096`, 100% VRAM).
- **Pulsar `MT12` lossless compression:** bit-exact weight compression, **default ON for `Q4_0`**; add `--pulsar` to also pack `Q4_K` (`--disable-pulsar` / `GOJO_DISABLE_PULSAR=1` turns it off).
- **GPTQ INT4** (`desc_act`, symmetric and asymmetric) via `tools/convert_gptq.py`, and **NanoQuant sub-1-bit** low-rank binary weights via `tools/convert_nanoquant.py` — both run through `--generic` (`gojo quant-test` checks GPU vs CPU exactness).
- **MXFP4** MTP (native multi-token prediction heads).
- **Integer-exact `MXFP4 → INT8` DP4A (`v_dot4_i32_i8` / `dp4a`):** raw 17 B / 32-weight `MXFP4` blocks stay in VRAM (zero bloat); every `E2M1` weight doubled is an exact `int8` in `[-12, 12]`, so the weight conversion error is `0.000%` (the only error is the per-32 `INT8` activation quantization, `~0.37%` RMS). Works on Vega 20 / MI60, RDNA and NVIDIA via `VK_KHR_shader_integer_dot_product`; `--generic` and `core.gemm` use it automatically for any `MXFP4` tensor, including GPU MoE experts and MLA weights (f32 `generic_mv` decode when `dp4a` is missing). Inspired by `arXiv:2611.00486`; verify with `gojo quant-test` (GPU vs exact CPU reference, GB/s and TOPS).

### Freehands / Freeweights — orthogonal subspace projection
Always-on runtime orthogonal projection against a drop-in `.decensor.gguf` direction map (zero weight edits, zero overhead when no map is present). Disable with `--disable-freehands` (alias `--disable-freeweights`) or `GOJO_DISABLE_FREEHANDS=1`; scale with `GOJO_FW_SCALE`. Verify with `gojo fw-test`, or extract a per-layer direction map. With no flags, `fw-extract` uses a built-in preset of ~30 defensive-security / reverse-engineering / CTF / sysadmin prompts against ~30 general coding / CS prompts; pass `--pos` / `--neg` to use your own prompt files. It runs natively on `nemochonk` (all layers, projected on each of the 3 hyper-connection streams) and on the `--generic` backend for other architectures:

```bash
./build/gojo fw-extract -m model.gguf --chat   # no --pos/--neg: built-in defensive-security / reverse-engineering / CTF / sysadmin preset vs general coding prompts; auto-saves to ~/.cache/llama-decensor/<family>.decensor.gguf
./build/gojo fw-extract -m model.gguf --pos pos.txt --neg neg.txt --chat   # your own prompt files instead of the preset; auto-saves to ~/.cache/llama-decensor/<family>.decensor.gguf
./build/gojo fw-extract -m model.gguf --pos pos.txt --neg neg.txt -o my.decensor.gguf --layer-min 8 --layer-max 20 --scale 1.0 --full-proj   # explicit path, layer range, full projection
```

### HorizonKV — constant-VRAM long context (`--horizon-kv`, opt-in)
Run `64K–1M` token contexts on an 8–20 GB GPU: the GPU holds a **fixed `--horizon-kv-budget` tokens per full-attention layer** (default `1024` = 64 sinks + 448 recalled + 512 recent) no matter how large `-c` is.

- Older `B=16` blocks spill to a **cold `int8` tier** in Host RAM (fastest on discrete-GPU PCs) or on NVMe with `--horizon-kv-dir DIR` (page-aligned `pread`/`pwrite` + `POSIX_FADV_DONTNEED`).
- Each block carries a **DC-Box** index (`bmin/bmax` `int8` + outward-rounded scale). Recall ranks blocks by **`UB ∪ Midpoint`**: the upper bound catches sharp isolated needle tokens, the box midpoint suppresses high-variance noise blocks. The selected blocks are dequantized into the GPU recall slots every `--horizon-kv-refresh` steps (default `16`).
- **Disclaimer — this is approximate attention.** It is **off by default**; the default path stays bit-exact full-KV with `llama.cpp` KLD parity. With context ≤ budget nothing is evicted and output is bit-identical to full KV. Beyond the budget, recall depends on how sharp the needle is: `gojo hkv-test` shows 100% recall of sharply-keyed needles at `16K` and `64K` (vs 0% for naive rotating eviction) but low recall for weak, noise-level keys. Small budgets can lose facts on real models — raise `--horizon-kv-budget` if answers degrade.
- **Measured (`gojo hkv-test`, `1024`-token budget):** GPU KV is `16×` smaller at `16K` and `64×` smaller at `64K` tokens; sharply-keyed needles are recalled `100%` (UB ∪ Midpoint) vs `0%` for naive rotating eviction; Host RAM and NVMe cold blocks round-trip bit-exactly; one refresh costs about `1.3 ms` (`16K`) to `3.6 ms` (`64K`) per layer on an RX 7900 XT host CPU, amortized over `16` steps. On `LFM3-1.7B` (`1283`-token prompt, planted fact), the default budget recalled the fact and matched full-KV greedy output `24/24` tokens on the RX 7900 XT; budgets of `256` and `512` lost it.
- `--generic` backend only; no speculative decoding, `--parallel`, or `--kv-cache-dir` snapshots while it is on.

```bash
./build/gojo serve -m model.gguf --generic -c 65536 --horizon-kv                         # cold tier in Host RAM
./build/gojo serve -m model.gguf --generic -c 262144 --horizon-kv --horizon-kv-dir /mnt/nvme/hkv
./build/gojo hkv-test [-m model.gguf]                                                   # needle recall, VRAM, RAM/NVMe roundtrip
```

### Seismic-Lite `--generic` + first-load `--tune` cache
The `--generic` matvec is a vectorized, LDS-staged multi-row + split-K kernel. `--tune` benchmarks kernel configs once per GPU and caches them on disk; later runs load the cache automatically (`--no-tune` ignores it, `--tune-refresh` rebuilds it). `2.61×` decode speedup on `LFM3-1.7B --generic`. Verify with `gojo tune-test`.

### Multi-GPU layer-split (`--devices`, `--tensor-split`; `--generic` gen / serve / kld)
Pipeline parallelism over N Vulkan devices, so a model larger than one GPU (e.g. 4x MI60) splits cleanly. Layers `[0, n_layer)` are cut into contiguous ranges, one per device; each device owns its weights, KV cache, activations and shader pipelines (including the GEMM kernels). Embedding runs on the first device, output norm + `lm_head` on the last. Only the `[M, n_embd]` f32 hidden state crosses a boundary (device → host-visible staging → next device), about 0.5 ms per hop on an RTX 3070 Ti.
- `--devices 0,1,...` or `--devices all` (every discrete GPU). Repeating an index (`--devices 0,0`) makes N independent logical `VkDevice`s on one GPU: a parity / handoff test on a single-GPU machine. Output is bit-identical to one device (64/64 greedy tokens, `max|logit diff| = 0`).
- `--tensor-split w0,w1,...` sets the layer-split weights (default: each device's VRAM). Example: `--devices 0,1 --tensor-split 1,3` puts 25% of the layers on device 0.
- Needs devices of one vendor / driver. `-ngl` is ignored (all layers live on the GPUs); `--horizon-kv`, `--parallel N`, `--kv-cache-dir`, `/v1/embeddings` hidden states and dory2 are not supported in this mode. Without `--devices` the single-GPU path is unchanged.

### GPU routed MoE, GPU MLA and automatic MXFP4 DP4A in `--generic`
`--generic` no longer sends routed experts and DeepSeek-style MLA attention through the CPU. Both run in Vulkan compute shaders, chosen per layer at load time with no flags:
- **GPU routed MoE** (`shaders/generic_moe.comp`, `generic_mv.comp -DMOE_IDX`, `gemm/mxfp4_dp4a.comp -DMOE_IDX`): router logits → `softmax` / `sigmoid` → top-K (lowest index wins ties, like the CPU) → optional selection bias, weight renormalisation and scale → SwiGLU / GeGLU expert FFN → weighted sum, plus the shared expert (with its optional sigmoid gate). The expert matvecs index the fused `ffn_{gate,up,down}_exps` tensors through the GPU-resident expert ids, so there is no host round trip. Every quant type `generic_mv` decodes works, and `MXFP4` experts take the integer-exact DP4A kernel.
- **GPU MLA** (`shaders/generic_mla.comp`): `attn_q_a` → `attn_q_a_norm` → `attn_q_b` (or `attn_q`), `attn_kv_a_mqa`, RoPE on `qk_rope_hd`, `attn_kv_a_norm`, f16 latent KV cache, `attn_kv_b` expansion of each new token (cached once in f32), online-softmax attention, `attn_output`. It matches `gen_cpu_mla_attn`.
- **Automatic `MXFP4` DP4A:** if the GGUF holds any `.MXFP4` tensor (dense, MLA or expert), `--generic` initialises `core.gemm` on each stage's device and sends every `.MXFP4` matmul through `mxfp4_dp4a.comp` / `mxfp4_dp4a_mm.comp` (f32 `generic_mv` decode on GPUs without `dp4a`; force it with `--gemm mxfp4_generic`). Other quant types keep the `generic_mv` path.
- **Fit check and fallback:** a layer's experts (or MLA weights and caches) go to VRAM while they fit in the device budget (device-local heap − 1.5 GiB; `GOJO_GEN_VRAM_MIB=<n>` overrides the total, needed on GPUs shared with other jobs). A layer that does not fit keeps the CPU path, and `gojo` prints `generic: GPU MoE a/b layers, GPU MLA c/d layers`. `GOJO_GEN_CPU_MOE=1` / `GOJO_GEN_CPU_MLA=1` force the CPU reference for A/B parity runs.
- **`--devices`:** each pipeline stage plans and uploads only its own layer range's experts and MLA weights.
- **Limits:** up to 1024 experts and 64 active experts per token, fused `ffn_*_exps` tensors only (per-expert tensors stay on CPU), a 4-byte-aligned expert stride. MLA keeps a per-layer f32 expansion cache of `n_ctx × n_head × (qk_nope + v_hd)` floats, so very long contexts push MLA layers back to the CPU.
- **Parity** (`gojo generic-gpu-test [--device N] [--devices A,B]`, synthetic GGUFs, CPU reference vs GPU on RTX 3070 Ti and RX 7900 XT, single device and layer-split): exact quant types `relRMS` `1e-7` (MoE) to `1.6e-5` (MLA, the f16 latent cache flips a rounding on a few elements); `MXFP4` `3e-4` (MoE) to `2e-3` (MLA + MoE), which is the per-32 `INT8` activation quantization; with `--gemm mxfp4_generic` the `MXFP4` cases drop to `6e-8`.
- **Speed** (`GOJO_GGT_BENCH=1 gojo generic-gpu-test`, DeepSeek-V2-Lite-shaped synthetic model: 2048 hidden, 16 heads, MLA 512/128/64/128, 64 experts top-6 + 2×1408 shared; CPU vs GPU MoE + MLA): RTX 3070 Ti (4 layers) `Q4_K` experts decode `302 → 5.0 ms/token` (`60×`), prefill M=64 `3741 → 222 ms` (`17×`); `MXFP4` decode `335 → 2.4 ms/token` (`140×`), prefill `4727 → 82 ms` (`57×`). RX 7900 XT (2 layers) `Q4_K` decode `231 → 1.2 ms` (`198×`), `MXFP4` `248 → 0.68 ms` (`362×`).

### Shared-prefix multi-agent batching (`--parallel N`) + disk prompt-KV cache (`--kv-cache-dir`)
- **`--parallel N` (up to 16 agents):** the shared system-prompt KV is streamed **once** per decode step for all agents — `10.5×` attention throughput on an RX 7900 XT and `7.5×` on an RTX 3070 Ti, with output identical to independent decodes.
- **`--kv-cache-dir DIR`:** persistent SSD prompt-KV snapshots; a restart reloads the longest matching prefix and prefills only the suffix (`60.8×` faster cold-restart TTFT). Verify with `gojo batch-test [-m model.gguf]`.

### One-pass decisions and embeddings (Rubick-compatible, every backend with host logits / hidden states)
- **`POST /v1/decision`** `{state, question, options:{"A":"..","B":".."}}` → `{best_option, best_description, probabilities, usage}`. One prefill (chat-templated, thinking off), softmax over the option-label logits.
- **`POST /v1/decision/multi`** `{state, questions:[..1-5..]}` → `{results:{question: P(true)}, usage}`. One prefill over the `2^N` bitmask labels, marginalised per bit (HTTP 400 outside 1-5 questions).
- **`POST /v1/embeddings`** `{input: str|[str], pooling: last|mean|none, layer: -1|0..n_layer-1|"platonic", prompt_eol, normalize}` → OpenAI-style vectors. Default is the PromptEOL last-token state of the final layer. `layer` picks the residual after that layer (`"platonic"` = `n_layer/3`, the early-middle band of Platonic-Context); `pooling:"none"` returns every token state for ColBERT-style MaxSim (`prompt_eol` defaults off then). Vectors are L2-normalised unless `normalize:false`. Backends without hidden-state hooks answer HTTP 501.
- Behind llama-swap, call these through `/upstream/<model>/v1/...` (its router only knows the OpenAI paths).

### Also built in
- **Hybrid VRAM + pinned-RAM MoE offload with SDMA expert lookahead:** experts that do not fit in VRAM live in pinned RAM and are prefetched over the SDMA queue.
- **Speculative decoding:** native MTP (`--draft N`), DFlash 2 / DSpark (`-md draft.gguf`), and zero-weight N-gram lookup.
- **Vendor-recommended sampling defaults** per architecture, enforced in CI by `scripts/ci_check_sampling.py`.

---

## CLI Options Reference

| Option | Applies to | Meaning |
|---|---|---|
| `-m, --model FILE` | all | GGUF model |
| `-c N` | serve / gen / bench | context size |
| `--generic` | serve / gen / kld | force the generic reference backend (required for unsupported architectures, GPTQ / NanoQuant, HorizonKV) |
| `-ngl N` | generic | GPU layers (default: auto-fit VRAM) |
| `--devices LIST`, `--tensor-split W` | generic | multi-GPU layer-split: devices `0,1,..` / `all` (duplicates allowed), per-device layer weights (default: VRAM) |
| `--draft N`, `-md FILE` | gen / specgen | MTP depth / DFlash 2 draft model |
| `--parallel N` (`-np`) | serve | shared-prefix agent slots, 1..16 (default 1) |
| `--kv-cache-dir DIR` (`--slot-save-path`) | serve | disk-backed prompt-KV snapshots |
| `--no-overthink`, `--think-bias VAL`, `--think-bias-words LIST`, `--think-budget N`, `--think-loop-break` | serve | **OPT-IN, all OFF by default (exact `llama.cpp` KLD parity).** `--think-bias` lowers hesitation tokens (default words `Actually,Wait,Hmm,Maybe,Perhaps,Alternatively,reconsider,rethink,revisit`, resolved to single tokens per vocab) only inside the thinking block; `--think-budget` / `--think-loop-break` close the block cleanly by feeding `</think>` / `[/THINK]` through the model; `--no-overthink` = `--think-bias -4.0` + `--think-loop-break` |
| `--logit-bias SPEC` | serve | OPT-IN server-default token biases (`ID:VAL,...` or llama.cpp `ID-VAL`); a request `logit_bias` (even `{}`) replaces it |
| `--tune`, `--no-tune`, `--tune-refresh` | generic | per-GPU kernel auto-tuner and its cache |
| `--pulsar`, `--disable-pulsar` | all | Pulsar `MT12` lossless compression (default ON for `Q4_0`; `--pulsar` adds `Q4_K`) |
| `--disable-freehands` | all | turn off orthogonal subspace projection (or `GOJO_DISABLE_FREEHANDS=1`) |
| `doctor` / `--doctor`, `--url URL` | doctor | end-to-end soft-gateway smoke test (see below) |
| `--horizon-kv` | generic | **opt-in** constant-VRAM tiered KV cache (approximate attention) |
| `--horizon-kv-budget N` | generic | active GPU KV tokens per full-attention layer (default `1024`) |
| `--horizon-kv-refresh N` | generic | decode steps between cold-block recall refreshes (default `16`) |
| `--horizon-kv-dir DIR` | generic | spill cold `int8` blocks to NVMe instead of Host RAM |

Self-tests: `fw-test`, `draft-test`, `generic-test`, `generic-gpu-test`, `quant-test`, `tune-test`, `batch-test`, `hkv-test`, `pulsar-test`.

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

# 4. Soft-gateway smoke test: health, /v1/models, chat + clean EOS, thinking, forced tool call + tool-result round-trip, SSE
#    (spawns `gojo serve` on a free port and tears it down; exit 0 = all pass, 1 = any failure)
./build/gojo doctor -m /path/to/model.gguf                  # same as: gojo --doctor -m ...
./build/gojo doctor --url http://127.0.0.1:9090 -m my-model # test a running server (llama-swap, gojo serve)

# 5. Built-in verification & benchmark suites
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
