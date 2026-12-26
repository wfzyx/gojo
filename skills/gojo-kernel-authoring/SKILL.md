---
name: gojo-kernel-authoring
description: Bootstrap new GGUF model architectures on gojo's generic Vulkan driver and progressively author high-performance arch-specific Vulkan compute kernels while preserving exact llama.cpp KLD parity, always-on freeweights projection, and multi-token speculative verification.
---

# Authoring High-Performance Model Kernels in `gojo`

This skill guides you through adding a new model architecture to `gojo` and optimizing it from a day-0 reference implementation (via `gojo`'s generic driver) into a flagship-speed specialized Vulkan backend.

---

## 1. Core Principles & Naming Conventions

1. **Architecture name = GGUF `general.architecture`** (matching Hugging Face `config.json` `model_type` / GGUF spec):
   - Examples: `qwen4exp`, `lfm3`, `lfm2moe`, `llama`, `qwen3`, `gemma4`.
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
2. **File naming for specialized backends:**
   - Host driver: `src/<arch>.odin` (and optional `src/<arch>_prefill.odin`, `cpu/<arch>_cpu.c`).
   - Shaders: `shaders/<arch>_*.comp` (shared constants in `shaders/<arch>_common.glsl`).
   - Auto-dispatch in `src/main.odin` (`gguf_peek_arch` -> `switch arch`).
3. **Never break the generic oracle or existing architectures:**
   - `shaders/generic_mv.comp`, `shaders/generic_ops.comp`, `shaders/generic_attn.comp`, and `src/generic.odin` are the ground-truth reference path (`--generic`).
   - Every specialized kernel optimization must be validated against `--generic` and/or llama.cpp KLD.

---

## 2. The 4-Phase Workflow: Bootstrap -> Verify -> Profile -> Specialize

### Phase 1: Bootstrap on the Generic Driver (Day 0)

Test whether your GGUF already runs out of the box on `gojo`:

```bash
./build/gojo gen --generic -m /path/to/model.gguf --tokens 1,2,3 -n 32
```

- `src/generic.odin` reads raw GGUF bytes directly (zero weight repacking) and supports:
  - Quant types: `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`.
  - Ops: RMSNorm (pre-norm & post-norm), Q/K per-head RMSNorm, NeoX & GPT-J RoPE, GQA/MHA + optional SWA + optional logit softcap + optional attention output gate, ShortConv, SwiGLU & GeGLU, tied/untied LM head, and always-on `freeweights` orthogonal projection.
- **If the model has a novel op** (e.g., MLA, Gated DeltaNet, Hyper-Connections, MoE routing, custom norm):
  1. Add the minimal, readable, un-optimized FP32 reference op to `shaders/generic_ops.comp` (or a small `generic_<op>.comp`) and wire it into `src/generic.odin`.
  2. Do **not** optimize yet. Prioritize bit-clean math over speed.

### Phase 2: Lock Down KLD Parity

Before writing a single fast shader, prove the generic path matches `llama.cpp`:

```bash
./build/gojo kld --generic -m /path/to/model.gguf -f /path/to/base.kld --chunks 4
```

**Pass criteria:**
- Against a same-quant llama.cpp `.kld` file: `Mean KLD < 0.001`, `Same top > 99%`.
- Against a BF16/FP16 `.kld` file: `Mean KLD` matches llama.cpp Vulkan/CUDA on the same quant within noise.
- Save a deterministic prompt's greedy token output from `--generic` as your golden regression test.

### Phase 3: Compute Bandwidth Floor & Profile Bottlenecks

Calculate the theoretical decode bandwidth floor:

$$\text{floor\_ms} = \frac{\text{active\_weight\_bytes\_per\_token}}{\text{GPU\_memory\_bandwidth\_GB/s} \times 10^6}$$

Run with GPU timestamps enabled (`GOJO_PROF=1`):

```bash
GOJO_PROF=1 ./build/gojo gen -m /path/to/model.gguf -f prompt.ids -n 64 -r 1
```

Sort ops by total milliseconds per token. Typical breakdown when moving from `generic` (~5–8× slower than peak) to specialized (~1.2–1.6× bandwidth floor):
1. **Quantized MatVec (`generic_mv.comp`)**: ~75–85% of time (reads raw unaligned bytes 1 byte at a time, 1 row/WG, no `x` caching).
2. **Attention (`generic_attn.comp`)**: ~10–15% of time (1 WG/head, no split-K across KV sequence).
3. **Elementwise / Norms / Launch Overhead**: ~5–10% of time (separate dispatches and barriers for every norm, add, activation).

### Phase 4: Progressive Kernel Specialization

Create `src/<arch>.odin` and `shaders/<arch>_*.comp`, register `<arch>` in `src/main.odin`, and replace bottlenecks in this order—verifying KLD & golden tokens after **each** step:

#### Step 4.1: Single-Descriptor Static Graph Replay
Follow `gojo`'s core Vulkan pattern (`src/vkctx.odin`):
- Bind all 5 buffers once via `vk_bind_buffers` (`weights`, `acts`, `kvbuf`, `params`, `io`).
- Put per-step mutable state (`p_pos`, `p_ntok`, `p_nkv`, `p_tokens[]`) in `params` (`Mem_Kind.Device_Host`).
- Pre-record the entire `T=1` decode forward pass into a reusable `vk.CommandBuffer` once at load time (`cmd_begin(ctx, cb, false)`).

#### Step 4.2: Repacked Coalesced MatVec (`<arch>_mv.comp`)
- Repack GGUF quant blocks at load time (`Packer` + `uploader_alloc`) so quant payloads are 16-byte aligned (`uvec4` loads in `w_u4[]`) and scales/mins are contiguous.
- Stage input vector `x` in shared memory (`shared float sx[]`) so all rows in a workgroup reuse `x` from SRAM instead of L2/DRAM.
- **Critical hardware gotchas (measured on RTX 3070 Ti + RX 7900 XT):**
  - **NVIDIA bank conflicts:** When striding shared memory by 16 floats per block, pad to **`XSTRIDE = 17`** (avoid `16`, which triggers 32-way bank conflicts and slows large matvecs by +70%).
  - **Lookup tables in shared memory:** Never index large constant arrays (e.g., `IQ4_XS` / `IQ4_NL` LUTs) from thread-divergent registers—stage them in `shared` memory once per workgroup (gave a 5× speedup on NVIDIA).
  - **Subgroup portability:** Support both **32-wide** (NVIDIA) and **64-wide** (AMD RADV) subgroups using `gl_SubgroupSize` and `uint n_sg = WG_X / gl_SubgroupSize;`.
  - **Small-N occupancy:** If `N` is small (e.g., `N <= 512`), split `K` across workgroups or reduce rows-per-WG so you launch at least `2 * num_SMs` workgroups.
  - **Tight `xcap` specialization:** Specialize shared-memory array size via Vulkan specialization constants (`256/512/2048/4096/8192`) so small-K kernels get higher SM occupancy.

#### Step 4.3: Kernel Fusion & Barrier Pairing
- Fuse `RMSNorm` + `Residual Add` into MatVec prologues (`mv_norm`, `mv_res`), and `SwiGLU` / `ShortConv` into epilogues.
- Pair independent dispatches (e.g., `Q|K|V`, `router | shared_gate_up`, `routed_down | shared_down`) with `bar = false` on the first dispatch so they overlap on the GPU and share one `cmd_barrier(cb)`.

#### Step 4.4: Split-K Flash Decode Attention (`<arch>_attn.comp`)
- Split the KV sequence across `ATT_SPLITS` (e.g., 16) workgroups per KV head, writing `(m, l, acc)` partials to `act[]`, followed by a tiny combine dispatch (`<arch>_attn_comb.comp`).

#### Step 4.5: MoE Expert Offload (if model > VRAM)
Reuse the proven pattern from `src/qwen4exp.odin` + `cpu/qwen4exp_cpu.c`:
- Keep dense weights + active expert cache in VRAM; store full expert weights in pinned host RAM (`Mem_Kind.Host`).
- **Cache policy defaults:** `decay = 0.95`, `margin = 1.0`, `spare = 20` (clamped by `min(spare, nwant/8)`), one-pass swap planner, background async transfer queue (`ctx.xfer_queue`).
- **GPU↔CPU mailbox visibility:**
  - NVIDIA: CPU→GPU writes **must** use BAR (`Mem_Kind.Device_Host_Mb`) because L2 caches sysmem; GPU→CPU reads from host RAM work directly.
  - AMD RADV: requires `VK_AMD_device_coherent_memory` (`Host_Mb` / `Device_Host_Mb`) and `RADV_EXPERIMENTAL=transfer_queue` for 28 GB/s SDMA staging.
- **CPU workers:** Group `(token, expert)` pairs by expert across all verify tokens `T` so each shared expert is read from RAM once.

#### Step 4.6: Multi-Token Verify (`T >= 2`) & Speculative Decoding
- Generalize your decode command buffer to `nt` tokens (`T = 1..4`) with token frame stride `fs`, keeping recurrent/conv/GDN state updates deferred until `commit(n_accepted)`.
- **Mandatory exactness gate:** Implement `GOJO_SPEC_CHECK=4,2,1,3,4,1,1,2,4,3` (compares multi-token verify logits against `T=1` decode). Must pass with **`mean KL 0.000000`** and **`100%` argmax match** before enabling `--draft`.

#### Step 4.7: Always-On `freeweights` Projection Hook
Every specialized backend **must** integrate `FreeWeights` (`src/freeweights.odin`):
1. Add `fw: FreeWeights` to your model struct.
2. Call `freeweights_init(&m.fw, path, g, "<arch>", n_embd, n_layer)` before packing weights.
3. Call `freeweights_pack(&m.fw, &p, dry)` during weight packing and `freeweights_pipeline(&m.fw, ctx)` during pipeline creation.
4. Call `freeweights_apply(&m.fw, cb, ctx, il, residual_off, residual_stride, n_rows)` at the end of layer `il` in both decode/verify and prefill.
   - Emits **0 dispatches** when no `.gguf` direction map is present; applies exact FP64-orthonormalized subspace projection automatically when one is present.

#### Step 4.8: Vendor-Recommended Sampling Defaults & Chat Template
Every specialized backend **must** ship with verified vendor-recommended sampling defaults (and chat/tool-calling template support in `src/core/serve.odin`):
1. Wire `prefill_logits` and `decode_logits` on `ServeBackend` so `gojo serve` runs the full stochastic sampler (`src/core/sampler.odin`) rather than falling back to greedy argmax.
2. Document and wire the vendor's official recommended sampling defaults (both Thinking and Non-thinking profiles when the model supports a thinking toggle: `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repeat_penalty`) — falling back to GGUF `general.sampling.*` keys when present, and arch-specific vendor defaults when the GGUF omits them (never silently defaulting to `temperature = 0` for models that degrade at greedy).
3. Include a machine-readable sampling metadata entry (ready for CI validation) so publishing/CI can verify every registered architecture declares vendor-recommended sampling defaults.

---

## 3. Pre-Commit & CI/CD Verification Checklist

Before finalizing a new `<arch>` backend, run and record all of the following:

- [ ] `./build.sh` succeeds with zero shader/Odin errors (and `PORTABLE=1 ./build.sh` if targeting another x86-64-v3 machine).
- [ ] `./build/gojo fw-test` passes (`max_diff < 1e-5`, `resid_dot < 1e-5`).
- [ ] `./build/gojo gen -m <model> --tokens ...` matches `./build/gojo gen --generic -m <model> --tokens ...` on greedy tokens.
- [ ] `./build/gojo kld -m <model> -f <base.kld>` matches `--generic` and llama.cpp KLD (both prefill and decode).
- [ ] `GOJO_SPEC_CHECK` passes with `mean KL 0.000000` (for backends with multi-token verify).
- [ ] **Vendor-recommended sampling defaults** are wired (`prefill_logits`/`decode_logits` exposed on `ServeBackend`, GGUF `general.sampling.*` respected, and arch-specific Thinking/Non-thinking defaults documented and tested in CI).
- [ ] Performance measured on AC power (laptop) with no competing GPU processes (`nvidia-smi` clean), compared against bandwidth floor and `llama.cpp`.
