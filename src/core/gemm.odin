package gojo_core

// Capability-driven quantized GEMM kernel registry.
//
// Models call gemm_q4k / gemm_q8 without any GPU-vendor checks or shader #loads.
// Adding a vendor-specific fast path for a new GPU architecture only requires:
//   1. Drop a self-contained shader in shaders/gemm/vendor/<name>.comp (build.sh compiles it automatically).
//   2. Add one entry to Q4K_KERNELS or Q8_KERNELS below with its required GpuCaps and priority.
//   3. Verify with `gojo verify-arch` (and compare against `--gemm portable`).

import vk "vendor:vulkan"

SPV_Q4K_DP4A         :: #load("../../build/shaders/q4k_dp4a.spv")
SPV_Q4K_CM_F16       :: #load("../../build/shaders/q4k_cm_f16.spv")
SPV_Q4K_CM_F16_N32   :: #load("../../build/shaders/q4k_cm_f16_n32.spv")
SPV_Q4K_I8_RDNA3     :: #load("../../build/shaders/q4k_i8_rdna3.spv")
SPV_Q4K_I8_RDNA3_N32 :: #load("../../build/shaders/q4k_i8_rdna3_n32.spv")
SPV_Q4K_I8_RDNA3_N64 :: #load("../../build/shaders/q4k_i8_rdna3_n64.spv")
SPV_Q8_I8_RDNA3      :: #load("../../build/shaders/q8_i8_rdna3.spv")
SPV_QUANT_CM_F16     :: #load("../../build/shaders/quant_cm_f16.spv")
SPV_MXFP4_DP4A       :: #load("../../build/shaders/mxfp4_dp4a.spv")
SPV_MXFP4_DP4A_MM    :: #load("../../build/shaders/mxfp4_dp4a_mm.spv")

GemmKernelDesc :: struct {
	name:     string,
	spv:      []u8,
	min_m:    u32,
	bm_rows:  u32,
	bn_toks:  u32,
	k_align:  u32,
	req_sg:   u32,
	caps:     GpuCaps,
	priority: int,
	needs_q8: bool,
}

// Registered batched Q4_K GEMM kernels (M >= 4, BN=16; highest priority matching ctx.caps wins).
Q4K_KERNELS :: [?]GemmKernelDesc{
	{
		name = "q4k_i8_rdna3", spv = SPV_Q4K_I8_RDNA3,
		min_m = 4, bm_rows = 64, bn_toks = 16, k_align = 256, req_sg = 32,
		caps = {.CoopMat_I8, .SubgroupSizeControl, .AMD_RDNA3}, priority = 100, needs_q8 = true,
	},
	{
		name = "q4k_cm_f16", spv = SPV_Q4K_CM_F16,
		min_m = 4, bm_rows = 64, bn_toks = 16, k_align = 256, req_sg = 0,
		caps = {.CoopMat_F16}, priority = 50, needs_q8 = false,
	},
}

// Registered prefill Q4_K GEMM kernels (M >= 33 BN=64, M >= 17 BN=32; lower weight bandwidth during prefill).
Q4K_PREFILL64_KERNELS :: [?]GemmKernelDesc{
	{
		name = "q4k_i8_rdna3_n64", spv = SPV_Q4K_I8_RDNA3_N64,
		min_m = 33, bm_rows = 64, bn_toks = 64, k_align = 256, req_sg = 32,
		caps = {.CoopMat_I8, .SubgroupSizeControl, .AMD_RDNA3}, priority = 120, needs_q8 = true,
	},
}

Q4K_PREFILL_KERNELS :: [?]GemmKernelDesc{
	{
		name = "q4k_i8_rdna3_n32", spv = SPV_Q4K_I8_RDNA3_N32,
		min_m = 17, bm_rows = 64, bn_toks = 32, k_align = 256, req_sg = 32,
		caps = {.CoopMat_I8, .SubgroupSizeControl, .AMD_RDNA3}, priority = 100, needs_q8 = true,
	},
	{
		name = "q4k_cm_f16_n32", spv = SPV_Q4K_CM_F16_N32,
		min_m = 17, bm_rows = 32, bn_toks = 32, k_align = 256, req_sg = 0,
		caps = {.CoopMat_F16}, priority = 50, needs_q8 = false,
	},
}

// Registered batched Q8_0 GEMM kernels (universal dflash_q8_mm dp4a always available as fallback).
Q8_KERNELS :: [?]GemmKernelDesc{
	{
		name = "q8_i8_rdna3", spv = SPV_Q8_I8_RDNA3,
		min_m = 4, bm_rows = 64, bn_toks = 16, k_align = 128, req_sg = 32,
		caps = {.CoopMat_I8, .SubgroupSizeControl, .AMD_RDNA3}, priority = 100, needs_q8 = true,
	},
}

GemmCtx :: struct {
	ctx:             ^VkCtx,
	p_q4k_dp4a:      [17]Pipeline, // BM = 1, 2, 4, 8 (universal fallback + mode 4 Q8_1 quantizer)
	p_q4k_batch:     Pipeline,
	q4k_batch:       GemmKernelDesc,
	has_q4k_batch:   bool,
	p_q4k_prefill:     Pipeline,
	q4k_prefill:       GemmKernelDesc,
	has_q4k_prefill:   bool,
	p_q4k_prefill64:   Pipeline,
	q4k_prefill64:     GemmKernelDesc,
	has_q4k_prefill64: bool,

	p_q8_dp4a:       [17]Pipeline, // BM = 1, 2, 4, 8 (universal fallback + mode 4 Q8_1 quantizer)
	p_q8_batch:      Pipeline,
	q8_batch:        GemmKernelDesc,
	has_q8_batch:    bool,

	// Multi-quant (want_multi): portable KHR_cooperative_matrix GEMMs for Q5_K / Q6_K / IQ4_XS (quant_cm_f16.comp,
	// specialized on W_TYPE) plus the universal generic_mv fallback (any type, any M).
	p_q5k_cm:        Pipeline,
	p_q6k_cm:        Pipeline,
	p_iq4xs_cm:      Pipeline,
	p_q8_cm:         Pipeline,
	p_iq4nl_cm:      Pipeline,
	p_q3k_cm:        Pipeline,
	p_iq3s_cm:       Pipeline,
	p_q2k_cm:        Pipeline,
	p_q4_0_cm:       Pipeline,
	p_iq2xxs_cm:     Pipeline,
	p_iq2xs_cm:      Pipeline,
	p_iq2s_cm:       Pipeline,
	p_iq3xxs_cm:     Pipeline,
	p_bf16_cm:       Pipeline,
	has_quant_cm:    bool,
	p_mv:            Pipeline,
	has_mv:          bool,
	// Integer-exact MXFP4 -> INT8 dp4a (mxfp4_dp4a.comp matvec / M < 16, mxfp4_dp4a_mm.comp tiled prefill); needs .DP4A.
	p_mxfp4:         [9]Pipeline, // BM = 1, 2, 4, 8 (index 1 doubles as the f32 -> int8 activation quantizer, mode 4)
	p_mxfp4_mm:      Pipeline,
	has_mxfp4:       bool,
	// Pulsar MT12 packed-weight table (GenMat.mt12 != 0); populated by generic_load unless --disable-pulsar.
	mt12:            GemmMT12,
	// Magnitude Elastic EQ1..EQ8 (elastic.odin): RHT256 pass + trellis matmul, created by gemm_init want_elastic
	eq:              ElasticGpu,
	// exact: never quantize activations to Q8_1 (portable FP16 coopmat Q4_K kernels for every M, no dp4a / int8 paths).
	exact:           bool,
}

@(private = "file")
gemm_select :: proc(ctx: ^VkCtx, table: []GemmKernelDesc, fallback_name: string, exact := false) -> (best: GemmKernelDesc, found: bool) {
	mode := ctx.gemm_mode
	if mode == fallback_name && !exact do return {}, false
	portable := (mode == "portable") || exact
	explicit := (mode != "" && mode != "auto" && !portable)
	best_prio := -1
	for k in table {
		if (k.caps & ctx.caps) != k.caps do continue
		if portable && (k.caps & VENDOR_CAPS) != {} do continue
		if explicit && k.name != mode do continue
		if k.priority > best_prio {
			best = k
			best_prio = k.priority
			found = true
		}
	}
	return best, found
}

gemm_init :: proc(g: ^GemmCtx, ctx: ^VkCtx, want_q4k := true, want_q8 := false, want_multi := false, exact := false, want_mxfp4 := false, want_elastic := false) {
	g.ctx = ctx
	g.exact = exact
	if want_elastic do elastic_gpu_init(g)
	if (want_mxfp4 || want_multi) && .DP4A in ctx.caps && ctx.gemm_mode != "mxfp4_generic" {
		for bm in ([4]u32{1, 2, 4, 8}) {
			sp := [1]u32{bm}
			g.p_mxfp4[bm] = pipeline_create(ctx, "mxfp4_dp4a", SPV_MXFP4_DP4A, sp[:])
		}
		g.p_mxfp4_mm = pipeline_create(ctx, "mxfp4_dp4a_mm", SPV_MXFP4_DP4A_MM)
		g.has_mxfp4 = true
	}
	if want_q4k {
		for bm in ([4]u32{1, 2, 4, 8}) {
			sp := [1]u32{bm}
			g.p_q4k_dp4a[bm] = pipeline_create(ctx, "q4k_dp4a", SPV_Q4K_DP4A, sp[:])
		}
		q4k_tbl := Q4K_KERNELS
		if k, ok := gemm_select(ctx, q4k_tbl[:], "q4k_dp4a", exact); ok {
			g.q4k_batch = k
			g.p_q4k_batch = pipeline_create(ctx, k.name, k.spv, req_subgroup = k.req_sg)
			g.has_q4k_batch = true
		}
		q4k_pf_tbl := Q4K_PREFILL_KERNELS
		if k, ok := gemm_select(ctx, q4k_pf_tbl[:], "q4k_dp4a", exact); ok {
			g.q4k_prefill = k
			g.p_q4k_prefill = pipeline_create(ctx, k.name, k.spv, req_subgroup = k.req_sg)
			g.has_q4k_prefill = true
		}
		q4k_pf64_tbl := Q4K_PREFILL64_KERNELS
		if k, ok := gemm_select(ctx, q4k_pf64_tbl[:], "q4k_dp4a", exact); ok {
			g.q4k_prefill64 = k
			g.p_q4k_prefill64 = pipeline_create(ctx, k.name, k.spv, req_subgroup = k.req_sg)
			g.has_q4k_prefill64 = true
		}
	}
	if want_q8 {
		for bm in ([4]u32{1, 2, 4, 8}) {
			sp := [1]u32{bm}
			g.p_q8_dp4a[bm] = pipeline_create(ctx, "q8_dp4a", SPV_DFLASH_Q8_MM, sp[:])
		}
		q8_tbl := Q8_KERNELS
		if k, ok := gemm_select(ctx, q8_tbl[:], "q8_dp4a"); ok {
			g.q8_batch = k
			g.p_q8_batch = pipeline_create(ctx, k.name, k.spv, req_subgroup = k.req_sg)
			g.has_q8_batch = true
		}
	}
	if want_multi {
		if .CoopMat_F16 in ctx.caps && ctx.gemm_mode != "q4k_dp4a" {
			sp5 := [1]u32{u32(GGML_Type.Q5_K)}
			sp6 := [1]u32{u32(GGML_Type.Q6_K)}
			spx := [1]u32{u32(GGML_Type.IQ4_XS)}
			g.p_q5k_cm = pipeline_create(ctx, "q5k_cm_f16", SPV_QUANT_CM_F16, sp5[:])
			g.p_q6k_cm = pipeline_create(ctx, "q6k_cm_f16", SPV_QUANT_CM_F16, sp6[:])
			g.p_iq4xs_cm = pipeline_create(ctx, "iq4xs_cm_f16", SPV_QUANT_CM_F16, spx[:])
			sp8 := [1]u32{u32(GGML_Type.Q8_0)}
			spn := [1]u32{u32(GGML_Type.IQ4_NL)}
			sp3 := [1]u32{u32(GGML_Type.Q3_K)}
			sps := [1]u32{u32(GGML_Type.IQ3_S)}
			g.p_q8_cm = pipeline_create(ctx, "q8_cm_f16", SPV_QUANT_CM_F16, sp8[:])
			g.p_iq4nl_cm = pipeline_create(ctx, "iq4nl_cm_f16", SPV_QUANT_CM_F16, spn[:])
			g.p_q3k_cm = pipeline_create(ctx, "q3k_cm_f16", SPV_QUANT_CM_F16, sp3[:])
			g.p_iq3s_cm = pipeline_create(ctx, "iq3s_cm_f16", SPV_QUANT_CM_F16, sps[:])
			mk :: proc(ctx: ^VkCtx, name: string, t: GGML_Type) -> Pipeline {
				sp := [1]u32{u32(t)}
				return pipeline_create(ctx, name, SPV_QUANT_CM_F16, sp[:])
			}
			g.p_q2k_cm = mk(ctx, "q2k_cm_f16", .Q2_K)
			g.p_q4_0_cm = mk(ctx, "q4_0_cm_f16", .Q4_0)
			g.p_iq2xxs_cm = mk(ctx, "iq2xxs_cm_f16", .IQ2_XXS)
			g.p_iq2xs_cm = mk(ctx, "iq2xs_cm_f16", .IQ2_XS)
			g.p_iq2s_cm = mk(ctx, "iq2s_cm_f16", .IQ2_S)
			g.p_iq3xxs_cm = mk(ctx, "iq3xxs_cm_f16", .IQ3_XXS)
			g.p_bf16_cm = mk(ctx, "bf16_cm_f16", .BF16)
			g.has_quant_cm = true
		}
		g.p_mv = pipeline_create(ctx, "generic_mv", SPV_GEN_MV)
		g.has_mv = true
	}
}

gemm_q4k_name :: proc(g: ^GemmCtx) -> string {
	return g.has_q4k_batch ? g.q4k_batch.name : "q4k_dp4a"
}

gemm_q8_name :: proc(g: ^GemmCtx) -> string {
	return g.has_q8_batch ? g.q8_batch.name : "q8_dp4a"
}

@(private = "file")
gemm_q4k_pick :: proc(g: ^GemmCtx, K, M: u32) -> (k: GemmKernelDesc, p: Pipeline, ok: bool) {
	if g.has_q4k_prefill64 && M >= g.q4k_prefill64.min_m && (K % g.q4k_prefill64.k_align) == 0 {
		return g.q4k_prefill64, g.p_q4k_prefill64, true
	}
	if g.has_q4k_prefill && M >= g.q4k_prefill.min_m && (K % g.q4k_prefill.k_align) == 0 {
		return g.q4k_prefill, g.p_q4k_prefill, true
	}
	if g.has_q4k_batch && (M >= g.q4k_batch.min_m || g.exact) && (K % g.q4k_batch.k_align) == 0 {
		return g.q4k_batch, g.p_q4k_batch, true
	}
	return {}, {}, false
}

// Pre-quantize X[M, K] -> Q8_1 (xq, xd, xs) when the active Q4_K kernel requires it; no-op for FP16 kernels.
gemm_q4k_prep :: proc(g: ^GemmCtx, cb: vk.CommandBuffer, x_off, xq_off, xd_off, xs_off, K, M: u32) {
	if k, _, ok := gemm_q4k_pick(g, K, M); ok && !k.needs_q8 do return
	pc := [12]u32{0, 0, 0, K, M, x_off, xq_off, 0, 0, 4, xd_off, xs_off}
	cmd_dispatch(cb, g.ctx, g.p_q4k_dp4a[1], (K + 511) / 512, M, 1, pc[:])
	cmd_barrier(cb)
}

// Dispatch Y[M, N] = X[M, K] @ W^T for raw-GGUF Q4_K weights (64-bit BDA in W.byte_off).
gemm_q4k :: proc(g: ^GemmCtx, cb: vk.CommandBuffer, W: GenMat, x_off, xq_off, xd_off, xs_off, y_off, M: u32) {
	addr := W.byte_off
	if k, p, ok := gemm_q4k_pick(g, W.K, M); ok {
		if k.needs_q8 {
			pc := [12]u32{
				u32(addr), u32(addr >> 32), W.N, W.K, M,
				xq_off, y_off, 0, 0, 0, xd_off, xs_off,
			}
			cmd_dispatch(cb, g.ctx, p, (W.N + k.bm_rows - 1) / k.bm_rows, (M + k.bn_toks - 1) / k.bn_toks, 1, pc[:])
		} else {
			pc := [12]u32{
				u32(addr), u32(addr >> 32), W.N, W.K, M,
				x_off, y_off, 0, 0, 0, 0, 0,
			}
			cmd_dispatch(cb, g.ctx, p, (W.N + k.bm_rows - 1) / k.bm_rows, (M + k.bn_toks - 1) / k.bn_toks, 1, pc[:])
		}
		return
	}
	gx := (W.N + 3) / 4
	t0: u32 = 0
	for t0 < M {
		rem := M - t0
		bm: u32 = 1
		if rem >= 8 do bm = 8
		else if rem >= 4 do bm = 4
		else if rem >= 2 do bm = 2
		pc := [12]u32{
			u32(addr), u32(addr >> 32), W.N, W.K, bm,
			xq_off + t0 * (W.K / 4), y_off + t0 * W.N, 0, 0, 0,
			xd_off + t0 * (W.K / 32), xs_off + t0 * (W.K / 32),
		}
		cmd_dispatch(cb, g.ctx, g.p_q4k_dp4a[bm], gx, 1, 1, pc[:])
		t0 += bm
	}
}

// Pre-quantize X[M, K] -> Q8_1 (xq, xd) for repacked Q8_0 matrices.
gemm_q8_prep :: proc(g: ^GemmCtx, cb: vk.CommandBuffer, x_off, xq_off, xd_off, K, M: u32) {
	pc := [11]u32{0, 0, 0, K, M, x_off, xq_off, 0, 0, 4, xd_off}
	cmd_dispatch(cb, g.ctx, g.p_q8_dp4a[1], (K + 511) / 512, M, 1, pc[:])
	cmd_barrier(cb)
}

// Dispatch Y[M, N] = X[M, K] @ W^T for repacked Q8_0 weights (qs_off in w_u4, d_off in w_f16).
gemm_q8 :: proc(g: ^GemmCtx, cb: vk.CommandBuffer, qs_off, d_off, N, K, xq_off, xd_off, y_off, M: u32) {
	if g.has_q8_batch && M >= g.q8_batch.min_m && (K % g.q8_batch.k_align) == 0 {
		k := g.q8_batch
		pc := [11]u32{qs_off, d_off, N, K, M, xq_off, y_off, 0, 0, 0, xd_off}
		cmd_dispatch(cb, g.ctx, g.p_q8_batch, (N + k.bm_rows - 1) / k.bm_rows, (M + k.bn_toks - 1) / k.bn_toks, 1, pc[:])
		return
	}
	gx := (N + 3) / 4
	t0: u32 = 0
	for t0 < M {
		rem := M - t0
		bm: u32 = 1
		if rem >= 8 do bm = 8
		else if rem >= 4 do bm = 4
		else if rem >= 2 do bm = 2
		pc := [11]u32{
			qs_off, d_off, N, K, bm,
			xq_off + t0 * (K / 4), y_off + t0 * N, 0, 0, 0,
			xd_off + t0 * (K / 32),
		}
		cmd_dispatch(cb, g.ctx, g.p_q8_dp4a[bm], gx, 1, 1, pc[:])
		t0 += bm
	}
}

// True when gemm_mat serves this weight type (MXFP4 additionally needs .DP4A, otherwise it takes the generic_mv f32 decode).
gemm_can_handle :: proc(g: ^GemmCtx, t: GGML_Type) -> bool {
	#partial switch t {
	case .MXFP4: return g.has_mxfp4
	case .Q4_K: return true
	}
	return g.has_mv
}

// Quantize X[M, K] f32 -> int8 (per-32 scale max|x| / 127, symmetric) into xq (packed i8x4) / xd for the MXFP4 dp4a kernels.
gemm_mxfp4_prep :: proc(g: ^GemmCtx, cb: vk.CommandBuffer, x_off, xq_off, xd_off, K, M: u32) {
	pc := [12]u32{0, 0, 0, K, M, x_off, xq_off, 0, 0, 4, xd_off, 0}
	cmd_dispatch(cb, g.ctx, g.p_mxfp4[1], (K + 511) / 512, M, 1, pc[:])
	cmd_barrier(cb)
}

// Y[M, N] = X[M, K] @ W^T for raw GGUF MXFP4 (17 B / 32), activations pre-quantized by gemm_mxfp4_prep.
// M >= 16: 64x64 tiled kernel (compute-bound); otherwise the row-per-warp matvec kernel, up to 8 tokens per dispatch.
gemm_mxfp4 :: proc(g: ^GemmCtx, cb: vk.CommandBuffer, W: GenMat, xq_off, xd_off, y_off, M: u32, y_stride: u32 = 0) {
	addr := W.byte_off
	if M >= 16 {
		pc := [12]u32{u32(addr), u32(addr >> 32), W.N, W.K, M, xq_off, y_off, 0, y_stride, 0, xd_off, 0}
		cmd_dispatch(cb, g.ctx, g.p_mxfp4_mm, (W.N + 63) / 64, (M + 63) / 64, 1, pc[:])
		return
	}
	gx := (W.N + 3) / 4
	t0: u32 = 0
	for t0 < M {
		rem := M - t0
		bm: u32 = 1
		if rem >= 8 do bm = 8
		else if rem >= 4 do bm = 4
		else if rem >= 2 do bm = 2
		ys := y_stride != 0 ? y_stride : W.N
		pc := [12]u32{
			u32(addr), u32(addr >> 32), W.N, W.K, bm,
			xq_off + t0 * (W.K / 4), y_off + t0 * ys, 0, y_stride, 0,
			xd_off + t0 * (W.K / 32), 0,
		}
		cmd_dispatch(cb, g.ctx, g.p_mxfp4[bm], gx, 1, 1, pc[:])
		t0 += bm
	}
}

// Pre-quantize X[M, K] -> Q8_1 when the weight type's kernel needs it (Q4_K int8 kernels / dp4a fallback).
// No-op for every other type (they read FP32 X directly). Repacked Q8_0 weights use gemm_q8_prep / gemm_q8 directly.
gemm_mat_prep :: proc(g: ^GemmCtx, cb: vk.CommandBuffer, W: GenMat, x_off, xq_off, xd_off, xs_off, M: u32) {
	if W.mt12 != 0 || W.eq != 0 do return // Elastic: gemm_elastic rotates (and shares) the activations itself
	#partial switch W.type {
	case .Q4_K: gemm_q4k_prep(g, cb, x_off, xq_off, xd_off, xs_off, W.K, M)
	case .MXFP4: if g.has_mxfp4 && W.bias_off == 0xFFFFFFFF && (W.K % 32) == 0 do gemm_mxfp4_prep(g, cb, x_off, xq_off, xd_off, W.K, M)
	}
}

// Dispatch Y[M, N] = X[M, K] @ W^T for any supported GGUF weight type.
//   W.byte_off is the absolute 64-bit GPU address of the raw tensor (same convention as gemm_q4k). Raw-GGUF Q8_0 / Q4_0 / IQ4_NL / Q2_K / Q3_K / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S use the quant_cm_f16 pipelines (generic_mv fallback otherwise); repacked Q8_0 (DFlash 2) goes through gemm_q8 directly.
//   Q4_K requires contiguous X / Y (x_stride, y_stride must be 0 or K / N) and a prior gemm_mat_prep.
gemm_mat :: proc(g: ^GemmCtx, cb: vk.CommandBuffer, W: GenMat, x_off, xq_off, xd_off, xs_off, y_off, M: u32, x_stride: u32 = 0, y_stride: u32 = 0) {
	if W.eq != 0 { // Magnitude Elastic EQ1..EQ8 (any mix of planes a tensor): fused RHT256 + trellis kernels
		gemm_elastic(g, cb, W, x_off, y_off, M, x_stride, y_stride)
		return
	}
	if W.mt12 != 0 { // Pulsar MT12: fused decode+matmul straight from the packed buffers (contiguous X / Y)
		assert((x_stride == 0 || x_stride == W.K) && (y_stride == 0 || y_stride == W.N), "gemm_mat: MT12 needs contiguous X/Y")
		gemm_mt12_record(&g.mt12, cb, W, x_off, y_off, M)
		return
	}
	#partial switch W.type {
	case .MXFP4:
		// prep (gemm_mat_prep) quantized a contiguous X; strided X or a fused bias take the f32 generic_mv decode below
		if g.has_mxfp4 && W.bias_off == 0xFFFFFFFF && (W.K % 32) == 0 && (x_stride == 0 || x_stride == W.K) {
			gemm_mxfp4(g, cb, W, xq_off, xd_off, y_off, M, y_stride)
			return
		}
	case .Q4_K:
		assert((x_stride == 0 || x_stride == W.K) && (y_stride == 0 || y_stride == W.N), "gemm_mat: Q4_K needs contiguous X/Y")
		gemm_q4k(g, cb, W, x_off, xq_off, xd_off, xs_off, y_off, M)
		return
	case .Q5_K, .Q6_K, .IQ4_XS, .Q8_0, .IQ4_NL, .Q3_K, .IQ3_S, .Q2_K, .Q4_0, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .BF16:
		if g.has_quant_cm && M >= 1 && (W.K % 256) == 0 && W.bias_off == 0xFFFFFFFF {
			p: Pipeline
			#partial switch W.type {
			case .Q5_K:   p = g.p_q5k_cm
			case .Q6_K:   p = g.p_q6k_cm
			case .IQ4_XS: p = g.p_iq4xs_cm
			case .Q8_0:   p = g.p_q8_cm
			case .IQ4_NL: p = g.p_iq4nl_cm
			case .Q3_K:   p = g.p_q3k_cm
			case .IQ3_S:  p = g.p_iq3s_cm
			case .Q2_K:   p = g.p_q2k_cm
			case .Q4_0:   p = g.p_q4_0_cm
			case .IQ2_XXS: p = g.p_iq2xxs_cm
			case .IQ2_XS: p = g.p_iq2xs_cm
			case .IQ2_S:  p = g.p_iq2s_cm
			case .IQ3_XXS: p = g.p_iq3xxs_cm
			case .BF16:   p = g.p_bf16_cm
			}
			addr := W.byte_off
			pc := [12]u32{
				u32(addr), u32(addr >> 32), W.N, W.K, M,
				x_off, y_off, x_stride, y_stride, 0, 0, 0,
			}
			cmd_dispatch(cb, g.ctx, p, (W.N + 63) / 64, (M + 15) / 16, 1, pc[:])
			return
		}
	}
	assert(g.has_mv, "gemm_mat: generic_mv fallback not created (gemm_init want_multi = true)")
	addr := W.byte_off
	pc := [12]u32{
		u32(addr), u32(addr >> 32), u32(W.type), W.N, W.K,
		x_off, y_off, 0, x_stride, y_stride, f32w(1.0), W.bias_off,
	}
	cmd_dispatch(cb, g.ctx, g.p_mv, min(W.N, 65535), M, 1, pc[:])
}
