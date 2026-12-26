---
name: gojo-kernel-authoring
description: Bootstrap new GGUF model architectures on gojo's generic Vulkan driver and progressively author high-performance arch-specific Vulkan compute kernels while preserving exact llama.cpp KLD parity, always-on freeweights projection, vendor-recommended sampling, and multi-token/tree speculative verification.
---

# Authoring High-Performance Model Kernels in `gojo`

This skill guides contributors and coding agents through adding a new model architecture to `gojo` and optimizing it from a day-0 reference implementation (via `gojo`'s generic driver) into a flagship-speed specialized Vulkan backend that runs across both **AMD (RADV)** and **NVIDIA** GPUs.

---

## 1. Core Principles & Naming Conventions

1. **Architecture name = GGUF `general.architecture`** (matching Hugging Face `config.json` `model_type` / GGUF spec):
   - Examples: `qwen4exp`, `nemochonk`, `hy_v4_flash`, `inkling2`, `lfm3`, `lfm2moe`, `muse-glimmer`, `dory2`.
   - Inspect any GGUF's architecture string:
     ```bash
     python3 -c '
     import struct, sys
     with open(sys.argv[1], "rb") as f:
         assert f.read(4) == b"GGUF"
         ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
         for _ in range(nkv):
             k = f.read(struct.unpack("<Q", f.read(8))[0]).decode()
             vt = struct.unpack("<I", f.read(4))[0]
             if vt == 8:
                 v = f.read(struct.unpack("<Q", f.read(8))[0]).decode()
                 if k == "general.architecture": print(v); break
             elif vt in (0,1,7): f.read(1)
             elif vt in (2,3): f.read(2)
             elif vt in (4,5,6): f.read(4)
             elif vt in (10,11,12): f.read(8)
             else: break
     ' /path/to/model.gguf
     ```
2. **Repository & file naming for specialized backends:**
   - Shared runtime: `src/core/` (`package gojo_core`: `vkctx.odin`, `gguf.odin`, `generic.odin`, `drafter.odin`, `freeweights.odin`, `sampler.odin`, `serve.odin`, `common.odin`).
   - Arch host driver: `src/models/<arch>.odin` (`package gojo_models`) + optional CPU MoE worker pool `cpu/<arch>_cpu.c`.
   - Shaders: `shaders/<arch>_*.comp` (shared GLSL headers in `shaders/<arch>_*.glsl`).
   - Auto-dispatch in `src/main.odin` (`gguf_peek_arch` -> `switch arch`).
3. **Never break the generic oracle or existing architectures:**
   - `shaders/generic_mv.comp`, `shaders/generic_ops.comp`, `shaders/generic_attn.comp`, and `src/core/generic.odin` are the ground-truth reference path (`--generic`).
   - Every specialized kernel optimization must be validated against `--generic` and/or `llama.cpp` KLD.

---

## 2. The 4-Phase Workflow: Bootstrap -> Verify -> Profile -> Specialize

### Phase 1: Bootstrap on the Generic Driver (Day 0)

Test whether your GGUF already runs out of the box on `gojo`:

```bash
./build/gojo gen --generic -m /path/to/model.gguf --tokens 1,2,3 -n 32
```

- `src/core/generic.odin` reads raw GGUF bytes directly (zero weight repacking) and supports:
  - Quant types: `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ2_XXS`, `IQ1_S`, etc.
  - Ops: RMSNorm (pre-norm & post-norm), Q/K per-head RMSNorm, NeoX & GPT-J RoPE, GQA/MHA + optional SWA + optional logit softcap + optional attention output gate, ShortConv, SwiGLU & GeGLU, looped layers, MoE RAM offload, tied/untied LM head, and always-on `freeweights` orthogonal projection.
- **If the model has a novel op** (e.g., MLA, Gated DeltaNet, Hyper-Connections, MoE routing, custom norm):
  1. Add the minimal, readable, un-optimized FP32 reference op to `shaders/generic_ops.comp` (or a small `generic_<op>.comp`) and wire it into `src/core/generic.odin`.
  2. Do **not** optimize yet. Prioritize bit-clean math over speed.

### Phase 2: Lock Down KLD Parity

Before writing a single fast shader, prove the generic path matches `llama.cpp`:

```bash
./build/gojo kld --generic -m /path/to/model.gguf -f /path/to/base.kld --chunks 4
```

**Pass criteria:**
- Against a same-quant `llama.cpp` `.kld` file: `Mean KLD < 0.001`, `Same top > 99%`.
- Against a BF16/FP16 `.kld` file: `Mean KLD` matches `llama.cpp` Vulkan/CUDA on the same quant within noise.
- Save a deterministic prompt's greedy token output from `--generic` (or use `./build/gojo verify-arch`) as your golden regression test.

### Phase 3: Compute Bandwidth Floor & Profile Bottlenecks

Calculate the theoretical decode bandwidth floor:

$$\text{floor\_ms} = \frac{\text{active\_weight\_bytes\_per\_token}}{\text{GPU\_memory\_bandwidth\_GB/s} \times 10^6}$$

*(Note: on AMD RADV, practical achievable DRAM bandwidth is typically ~80% of theoretical peak, e.g. ~650 GB/s on an 800 GB/s RX 7900 XT.)*

Run with GPU timestamps enabled (`GOJO_PROF=1`, or `GOJO_PROF_T=T` for `T`-token verify):

```bash
GOJO_PROF=1 ./build/gojo gen -m /path/to/model.gguf -f prompt.ids -n 64 -r 1
```

Sort ops by total milliseconds per token/cycle. Typical breakdown when moving from `generic` (~5–8× slower than peak) to specialized (~1.2–1.5× practical bandwidth floor):
1. **Quantized MatVec / MatMul (`generic_mv.comp`)**: ~75–85% of time (reads raw unaligned bytes 1 byte at a time, 1 row/WG, no `x` caching).
2. **Attention (`generic_attn.comp`)**: ~10–15% of time (1 WG/head, no split-K across KV sequence).
3. **Elementwise / Norms / Barrier & Launch Overhead**: ~5–15% of time (especially dominant on small 1B–3B models where ~200+ barriers add ~400–600 µs of GPU drain bubbles).

### Phase 4: Progressive Kernel Specialization

Create `src/models/<arch>.odin` and `shaders/<arch>_*.comp`, register `<arch>` in `src/main.odin`, and replace bottlenecks in this order—verifying KLD & golden tokens after **each** step:

#### Step 4.1: Single-Descriptor Static Graph Replay
Follow `gojo`'s core Vulkan pattern (`src/core/vkctx.odin`):
- Bind all 5 buffers once via `vk_bind_buffers` (`weights`, `acts`, `kvbuf`, `params`, `io`).
- Put per-step mutable state (`p_pos`, `p_ntok`, `p_nkv`, `p_tokens[]`) in `params` (`Mem_Kind.Device_Host`).
- Pre-record the entire decode/verify forward pass into a reusable `vk.CommandBuffer` once at load time (`cmd_begin(ctx, cb, false)`).

#### Step 4.2: Repacked Coalesced MatVec (`<arch>_mv.comp`) & Cooperative Matrix (WMMA / MMA)
- Repack GGUF quant blocks at load time (`Packer` + `uploader_alloc`) so quant payloads are 16-byte aligned (`uvec4` loads in `w_u4[]`) and scales/mins are contiguous.
- Stage input vector `x` in shared memory (`shared float sx[]`) so all rows in a workgroup reuse `x` from SRAM instead of L2/DRAM.
- **Critical cross-vendor hardware gotchas (measured on RTX 3070 Ti + RX 7900 XT):**
  - **NVIDIA bank conflicts:** When striding shared memory by 16 floats per block, pad to **`XSTRIDE = 17`** (avoid `16`, which triggers 32-way bank conflicts and slows large matvecs by +70%).
  - **Lookup tables in shared memory:** Never index large constant arrays (e.g., `IQ4_XS` / `IQ4_NL` LUTs) from thread-divergent registers—stage them in `shared` memory once per workgroup (5× speedup on NVIDIA).
  - **Subgroup portability:** Support both **32-wide** (NVIDIA) and **64-wide** (AMD RADV) subgroups using `gl_SubgroupSize` and `uint n_sg = WG_X / gl_SubgroupSize;`.
  - **Cooperative Matrix (`VK_KHR_cooperative_matrix`) — NEVER share raw MMA fragment-packed weights across vendors:**
    - NVIDIA Ampere `mma.sync` (wave32) and AMD RDNA3 `WMMA` (`16×16×16` wave32) use **incompatible fragment lane layouts**. Pre-packing weights in NVIDIA `mma` fragment order will crash or produce garbage on RADV.
    - For portable RDNA3 WMMA (see `shaders/mmv_tcw.comp` and `shaders/lmh_tcw.comp`), dequantize into shared memory (LDS) and load via `coopMatLoad`, and **explicitly require subgroup size 32** (`VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT` + `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo{ requiredSubgroupSize = 32 }`) because RADV defaults to wave64.
  - **RDNA3 VGPR & LDS occupancy budgets:** Keep `coopmat` tile counts lean (`NT=1` B-tile per WG beats `NT=2` on RX 7900 XT because `FB xb[2][8]` spills 128 VGPRs and doubles `shared float red` to 48–64 KiB LDS, slashing CU occupancy).
  - **Small-N occupancy & narrow projections:** Never launch 30+ narrow `N=512` dispatches on an 84-CU GPU (only 32 workgroups → over half the GPU sits idle). Concatenate Q/K/V or gate/up projections into wide matmuls, or split `K` across workgroups so you launch at least `2 * num_CUs` workgroups.
  - **Tight `xcap` specialization:** Specialize shared-memory array size via Vulkan specialization constants (`256/512/2048/4096/8192`) so small-K kernels get higher SM/CU occupancy.
  - **Fused LM-head argmax (`shaders/lmh_tcw.comp`):** For large vocabularies (e.g., 128k–256k), fuse block-level argmax inside the LM head shader to avoid writing and re-reading 8+ MB of FP32 logits on greedy/speculative verify passes (hits ~626 GB/s on RX 7900 XT).

#### Step 4.3: Kernel Fusion, Compute-Only Barriers & Dispatch Pairing
- **Use compute-only barriers (`cmd_barrier_cs` in `src/core/vkctx.odin`):** Prefer `COMPUTE_SHADER -> COMPUTE_SHADER` (`SHADER_WRITE -> SHADER_READ`) barriers over full `ALL_COMMANDS` / `MEMORY_WRITE` barriers. On RDNA3, cutting barrier scope across 150–250 dispatches saves substantial pipeline-drain overhead.
- Fuse `RMSNorm` + `Residual Add` into MatVec prologues (`mv_norm`, `mv_res`), and `SwiGLU` / `ShortConv` into epilogues.
- Collapse chains of tiny glue dispatches (norm, RoPE, F16 cast, Q/K gather, tree scatter) into fused shaders (see `shaders/dflash2_qk.comp`, `shaders/dflash2_norm.comp`, `shaders/dflash2_ops.comp`).
- Pair independent dispatches (e.g., `Q|K|V`, `router | shared_gate_up`, `routed_down | shared_down`) with `bar = false` on the first dispatch so they overlap on the GPU and share one barrier.

#### Step 4.4: Split-K Flash Decode & Tree Verify Attention
- Split the KV sequence across `ATT_SPLITS` (e.g., 16) workgroups per KV head, writing `(m, l, acc)` partials to `act[]`, followed by a tiny combine dispatch (`attn_comb.comp`).
- For tree speculative decoding (e.g., 15-node candidate trees in `shaders/attn_vf.comp` and `shaders/lfm3_tree.glsl`), pass parent-pointer bitmasks so all `M=16` tree tokens are verified in a single WMMA forward pass (bandwidth-bound, often faster than 1-token scalar decode) with parent-walking short-conv / recurrent state updates.

#### Step 4.5: MoE Expert Offload (if model > VRAM)
Reuse the proven pattern from `src/models/qwen4exp.odin` + `cpu/qwen4exp_cpu.c` (and `nemochonk.odin`, `hy_v4_flash.odin`):
- Keep dense weights + active expert cache in VRAM; store full expert weights in pinned host RAM (`Mem_Kind.Host`).
- **Cache policy defaults:** `decay = 0.95`, `margin = 1.0`, `spare = 20` (clamped by `min(spare, nwant/8)`), one-pass swap planner, background async transfer queue (`ctx.xfer_queue`).
- **GPU↔CPU mailbox visibility:**
  - NVIDIA: CPU→GPU writes **must** use BAR (`Mem_Kind.Device_Host_Mb`) because L2 caches sysmem; GPU→CPU reads from host RAM work directly.
  - AMD RADV: requires `VK_AMD_device_coherent_memory` (`Host_Mb` / `Device_Host_Mb`) and `RADV_EXPERIMENTAL=transfer_queue` for ~28 GB/s SDMA staging.
- **CPU workers:** Group `(token, expert)` pairs by expert across all verify tokens `T` so each shared expert is read from RAM once.

#### Step 4.6: Multi-Token / Tree Verify & GPU-Driven Queued Speculative Loops
- Generalize your decode command buffer to `nt` tokens (`T = 1..4` for MTP, or `M=16` for DFlash2 trees) with token frame stride `fs`, keeping recurrent/conv/GDN state updates deferred until `commit(n_accepted)`.
- **Zero-bubble GPU-driven speculative cycles (see `shaders/lfm3_accept.comp` + `src/models/lfm3.odin` + `src/core/drafter.odin`):**
  - Move candidate tree selection, greedy acceptance (`spec_accept`), KV/conv compaction, and dynamic cycle state (`pos`, `accepted_count`, `draft_tokens`) onto the GPU.
  - Submit `draft + tree_build + verify + spec_accept` in a single command buffer and use **2-deep double-buffered fences** so the CPU queues cycle `N+1` while cycle `N` executes — eliminating the inter-cycle GPU drain bubble (`0.00 ms` draft host overhead).
- **Mandatory exactness gate:** Implement `GOJO_SPEC_CHECK=4,2,1,3,4,1,1,2,4,3` (compares multi-token verify logits against `T=1` decode). Must pass with **`mean KL 0.000000`** and **`100%` argmax match** before enabling `--draft` / `-md`.

#### Step 4.7: Always-On `freeweights` Projection Hook
Every specialized backend **must** integrate `FreeWeights` (`src/core/freeweights.odin`):
1. Add `fw: FreeWeights` to your model struct.
2. Call `freeweights_init(&m.fw, path, g, "<arch>", n_embd, n_layer)` before packing weights.
3. Call `freeweights_pack(&m.fw, &p, dry)` during weight packing and `freeweights_pipeline(&m.fw, ctx)` during pipeline creation.
4. Call `freeweights_apply(&m.fw, cb, ctx, il, residual_off, residual_stride, n_rows)` at the end of layer `il` in both decode/verify and prefill.
   - Emits **0 dispatches** when no `.gguf` direction map is present; applies exact FP64-orthonormalized subspace projection automatically when one is present.

#### Step 4.8: Vendor-Recommended Sampling Defaults & Chat Template
Every specialized backend **must** ship with verified vendor-recommended sampling defaults (and chat/tool-calling template support in `src/core/serve.odin`):
1. Wire `prefill_logits` and `decode_logits` on `ServeBackend` so `gojo serve` runs the full stochastic sampler (`src/core/sampler.odin`) rather than falling back to greedy argmax.
2. Document and wire the vendor's official recommended sampling defaults (both Thinking and Non-thinking profiles when the model supports a thinking toggle: `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repeat_penalty`) — falling back to GGUF `general.sampling.*` keys when present, and arch-specific vendor defaults when the GGUF omits them (never silently defaulting to `temperature = 0` for models that degrade at greedy).
3. Register the architecture's sampling defaults so `python3 scripts/ci_check_sampling.py` passes with `OK`.

---

## 3. Benchmarking & Community PR Standards

When submitting kernel optimizations or new architecture PRs:
1. **Always benchmark against external engines** (`llama.cpp`, `Strata`, `lfm3-metal`, etc.) — do **not** report plain-decode self-speedups as your headline baseline.
2. **Use interleaved A/B runs** (`old`, `new`, `old`, `new`, … for 5–9 iterations) on an idle GPU (no competing `gojo serve` / desktop load, laptop on AC power) and report median & peak throughput plus cycle latency.
3. **Check GPU-vs-wall drift:** Use `GOJO_PROF=1` / `GOJO_CYCLE_TS=1` to distinguish real shader wins from thermal clock drift or CPU fence bubbles.

---

## 4. Pre-Commit & CI/CD Verification Checklist

Before finalizing a new `<arch>` backend or optimization PR, run and record all of the following:

- [ ] `./build.sh` succeeds with zero shader/Odin errors (and `PORTABLE=1 ./build.sh` for portable x86-64-v3 builds).
- [ ] `python3 scripts/ci_check_sampling.py` passes (`OK` across all registered archs).
- [ ] `./build/gojo fw-test` passes (`orth_err < 1e-6`, `max_diff < 1e-5`).
- [ ] `./build/gojo draft-test` passes (if touching drafter or tree ops).
- [ ] `./build/gojo verify-arch -m <model> --tokens ... --max-kld 0.005` passes against `--generic`.
- [ ] `./build/gojo kld -m <model> -f <base.kld>` matches `--generic` and `llama.cpp` KLD (both prefill and decode via `GOJO_KLD_DECODE=1`).
- [ ] `GOJO_SPEC_CHECK=4,2,1,3,4,1,1,2,4,3` passes with `mean KL 0.000000` (and 512/512 exact greedy parity for speculative/tree drafter changes).
- [ ] Benchmark numbers recorded against external engines (`llama.cpp` / `Strata` / `lfm3-metal`) with exact hardware, quant, and commit hash.
