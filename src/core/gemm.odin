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
SPV_Q8_I8_RDNA3      :: #load("../../build/shaders/q8_i8_rdna3.spv")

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

// Registered prefill Q4_K GEMM kernels (M >= 17, BN=32; 2x lower weight bandwidth during prefill).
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
	p_q4k_prefill:   Pipeline,
	q4k_prefill:     GemmKernelDesc,
	has_q4k_prefill: bool,

	p_q8_dp4a:       [17]Pipeline, // BM = 1, 2, 4, 8 (universal fallback + mode 4 Q8_1 quantizer)
	p_q8_batch:      Pipeline,
	q8_batch:        GemmKernelDesc,
	has_q8_batch:    bool,
}

@(private = "file")
gemm_select :: proc(ctx: ^VkCtx, table: []GemmKernelDesc, fallback_name: string) -> (best: GemmKernelDesc, found: bool) {
	mode := ctx.gemm_mode
	if mode == fallback_name do return {}, false
	portable := (mode == "portable")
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

gemm_init :: proc(g: ^GemmCtx, ctx: ^VkCtx, want_q4k := true, want_q8 := false) {
	g.ctx = ctx
	if want_q4k {
		for bm in ([4]u32{1, 2, 4, 8}) {
			sp := [1]u32{bm}
			g.p_q4k_dp4a[bm] = pipeline_create(ctx, "q4k_dp4a", SPV_Q4K_DP4A, sp[:])
		}
		q4k_tbl := Q4K_KERNELS
		if k, ok := gemm_select(ctx, q4k_tbl[:], "q4k_dp4a"); ok {
			g.q4k_batch = k
			g.p_q4k_batch = pipeline_create(ctx, k.name, k.spv, req_subgroup = k.req_sg)
			g.has_q4k_batch = true
		}
		q4k_pf_tbl := Q4K_PREFILL_KERNELS
		if k, ok := gemm_select(ctx, q4k_pf_tbl[:], "q4k_dp4a"); ok {
			g.q4k_prefill = k
			g.p_q4k_prefill = pipeline_create(ctx, k.name, k.spv, req_subgroup = k.req_sg)
			g.has_q4k_prefill = true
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
}

gemm_q4k_name :: proc(g: ^GemmCtx) -> string {
	return g.has_q4k_batch ? g.q4k_batch.name : "q4k_dp4a"
}

gemm_q8_name :: proc(g: ^GemmCtx) -> string {
	return g.has_q8_batch ? g.q8_batch.name : "q8_dp4a"
}

@(private = "file")
gemm_q4k_pick :: proc(g: ^GemmCtx, K, M: u32) -> (k: GemmKernelDesc, p: Pipeline, ok: bool) {
	if g.has_q4k_prefill && M >= g.q4k_prefill.min_m && (K % g.q4k_prefill.k_align) == 0 {
		return g.q4k_prefill, g.p_q4k_prefill, true
	}
	if g.has_q4k_batch && M >= g.q4k_batch.min_m && (K % g.q4k_batch.k_align) == 0 {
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
