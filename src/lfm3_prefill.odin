package gojo

// Batched (prefill) forward pass: tensor-core GEMMs over ubatches of tokens.

import "core:os"
import "core:strings"
import vk "vendor:vulkan"

SPV_RMSNORM_B :: #load("../build/shaders/rmsnorm_b.spv")
SPV_MM_Q :: #load("../build/shaders/mm_q.spv")
SPV_MM_CM2 :: #load("../build/shaders/mm_cm2.spv")
SPV_MMV_Q4 :: #load("../build/shaders/mmv_q4.spv")
SPV_MMV_TC :: #load("../build/shaders/mmv_tc.spv")
SPV_ATTN_VF :: #load("../build/shaders/attn_vf.spv")
VF_ATTN := true // verify: split-K attention over the key range (instead of the prefill flash-attention kernel)
TC_MIN: u32 = 4 // verify passes of at least this many tokens use the tensor-core matvec (flat in the token count)
SPV_MMV_Q6A :: #load("../build/shaders/mmv_q6_argmax.spv")
SPV_ARGMAX :: #load("../build/shaders/argmax_final.spv")
LMH_WG :: 184 // persistent workgroups of the verify LM head
MMV_T :: 8 // max tokens per verify pass
MMV_KC: u32 = 2048
MMV_RPW: u32 = 2
NO_MMV := false
FUSE_CONV := true // verify: short conv fused into the in_proj epilogue
MMV_RPW_SQ: u32 = 1 // rows per warp for the small N=2048 projections (more workgroups in flight)
SPV_MM_CM2_DV :: #load("../build/shaders/mm_cm2_dv.spv")
USE_CM2 := true
CM2_WHICH: u32 = 3
CM2_BM: u32 = 128
CM2_BN: u32 = 128
CM2_NT: u32 = 256
CM2_UNROLL: u32 = 64
CM2S: [5]u32 = {128, 64, 128, 64, 32} // narrow-output variant: NT, BM, BN, UNROLL, BK
CM2S_MAXN: u32 = 6144
CM2_SW_SMALL := true
CM2_BK: u32 = 32

SPV_CONV_B :: #load("../build/shaders/conv_b.spv")
SPV_QKROPE_B :: #load("../build/shaders/qkrope_b.spv")
SPV_ATTN_PRE :: #load("../build/shaders/attn_pre.spv")
SPV_ATTN_CM2 :: #load("../build/shaders/attn_cm2.spv")
ATTN_CM2 := true
ATTN_CFG: [4]u32 = {128, 64, 16, 1}

GEMM_BM :: 128
GEMM_BN :: 128
FEAT_LAYERS :: [3]int{5, 13, 21} // drafter features: normed inputs of these layers
LM_ROWS :: 128 // rows per LM-head GEMM chunk when all logits are requested

Batched :: struct {
	norm1, norm2:                    Pipeline,
	mm_f32, mm_f16, mm_swiglu, mm6: Pipeline,
	mm_f32_s:                       Pipeline,
	cm2_f32, cm2_swiglu, cm2_f32_s, cm2_swiglu_s: Pipeline, // BM = 64 variant for narrow outputs
	conv, qkrope, attn, attn2:       Pipeline,
	mmv_f32, mmv_sw, lmh:            [MMV_T + 1]Pipeline, // indexed by token count
	mmv_dn, mmv_sq, mmv_conv:        [MMV_T + 1]Pipeline, // same kernel as mmv_f32, separate names for profiling: K=7680 down, N=2048 out-projections
	argmax:                          Pipeline,
	mmv_tc_f32, mmv_tc_sw, mmv_tc_conv: Pipeline,
	attn_vf:                         Pipeline,
}
bp: Batched

ACC16_PROMO: u32 = 4
MM_ACC16: u32 = 1
SMALL_BM_N: u32 = 2048 // use BM=64 tiles when N <= this

create_batched_pipelines :: proc(m: ^Model) {
	c := m.ctx
	if g := os.get_env("GOJO_NOCM2", context.temp_allocator); g != "" do USE_CM2 = false
	if g := os.get_env("GOJO_CM2W", context.temp_allocator); g != "" do CM2_WHICH = u32(atoi(g))
	if g := os.get_env("GOJO_CM2", context.temp_allocator); g != "" {
		f := strings.split(g, ",", context.temp_allocator)
		CM2_NT = u32(atoi(f[0])); CM2_BM = u32(atoi(f[1])); CM2_BN = u32(atoi(f[2])); CM2_UNROLL = u32(atoi(f[3])); if len(f) > 4 do CM2_BK = u32(atoi(f[4]))
	}
	bp.norm1 = pipeline_create(c, "rmsnorm_b1", SPV_RMSNORM_B, {1}, 32)
	bp.norm2 = pipeline_create(c, "rmsnorm_b2", SPV_RMSNORM_B, {2}, 32)
	// spec: EPI, ACC16, WARPS_M, WQ6, FM, NT, FN
	bp.mm_f32 = pipeline_create(c, "mm_f32", SPV_MM_Q, {0, MM_ACC16, 2, 0, 4, 128, 4}, 32)
	bp.mm_f32_s = pipeline_create(c, "mm_f32_s", SPV_MM_Q, {0, MM_ACC16, 2, 0, 2, 128, 4}, 32)
	bp.mm_f16 = pipeline_create(c, "mm_f16", SPV_MM_Q, {1, MM_ACC16, 2, 0, 4, 128, 4}, 32)
	bp.mm_swiglu = pipeline_create(c, "mm_swiglu", SPV_MM_Q, {2, MM_ACC16, 2, 0, 4, 128, 4}, 32)
	bp.mm6 = pipeline_create(c, "mm_q6", SPV_MM_Q, {0, MM_ACC16, 2, 1, 4, 128, 4}, 32)
	if c.coopmat2 && USE_CM2 {
		cm2_spv := c.coopmat2_dv && os.get_env("GOJO_NODV", context.temp_allocator) == "" ? SPV_MM_CM2_DV : SPV_MM_CM2
		bp.cm2_f32 = pipeline_create(c, "cm2_f32", cm2_spv, {CM2_NT, CM2_BM, CM2_BN, CM2_BK, 0, CM2_UNROLL}, 0)
		if g := os.get_env("GOJO_CM2S", context.temp_allocator); g != "" {
			f := strings.split(g, ",", context.temp_allocator)
			for i in 0 ..< 5 do CM2S[i] = u32(atoi(f[i]))
			if len(f) > 5 do CM2S_MAXN = u32(atoi(f[5]))
		}
		bp.cm2_f32_s = pipeline_create(c, "cm2_f32_s", cm2_spv, {CM2S[0], CM2S[1], CM2S[2], CM2S[4], 0, CM2S[3]}, 0)
		bp.cm2_swiglu_s = pipeline_create(c, "cm2_swiglu_s", cm2_spv, {CM2S[0], CM2S[1], CM2S[2], CM2S[4], 1, CM2S[3]}, 0)
		if os.get_env("GOJO_SWS", context.temp_allocator) != "" do CM2_SW_SMALL = true
		bp.cm2_swiglu = pipeline_create(c, "cm2_swiglu", cm2_spv, {CM2_NT, CM2_BM, CM2_BN, CM2_BK, 1, CM2_UNROLL}, 0)
	} else do USE_CM2 = false
	if g := os.get_env("GOJO_KC", context.temp_allocator); g != "" do MMV_KC = u32(atoi(g))
	if g := os.get_env("GOJO_MRPW", context.temp_allocator); g != "" do MMV_RPW = u32(atoi(g))
	if os.get_env("GOJO_NOMMV", context.temp_allocator) != "" do NO_MMV = true
	if os.get_env("GOJO_NOFUSECONV", context.temp_allocator) != "" do FUSE_CONV = false
	if os.get_env("GOJO_NOVFATTN", context.temp_allocator) != "" do VF_ATTN = false
	bp.attn_vf = pipeline_create(c, "attn_vf", SPV_ATTN_VF, nil, 32)
	if g := os.get_env("GOJO_SQRPW", context.temp_allocator); g != "" do MMV_RPW_SQ = u32(atoi(g))
	if g := os.get_env("GOJO_TCMIN", context.temp_allocator); g != "" do TC_MIN = u32(atoi(g))
	bp.mmv_tc_conv = pipeline_create(c, "mmv_tc_conv", SPV_MMV_TC, {2, 4}, 32)
	bp.mmv_tc_f32 = pipeline_create(c, "mmv_tc_f32", SPV_MMV_TC, {0, 4}, 32)
	bp.mmv_tc_sw = pipeline_create(c, "mmv_tc_sw", SPV_MMV_TC, {1, 4}, 32)
	for t in u32(1) ..= MMV_T {
		bp.mmv_f32[t] = pipeline_create(c, "mmv_f32", SPV_MMV_Q4, {t, 0, MMV_RPW}, 32)
		bp.mmv_dn[t] = pipeline_create(c, "mmv_down", SPV_MMV_Q4, {t, 0, MMV_RPW}, 32)
		bp.mmv_sq[t] = pipeline_create(c, "mmv_2048x2048", SPV_MMV_Q4, {t, 0, MMV_RPW_SQ}, 32)
		bp.mmv_conv[t] = pipeline_create(c, "mmv_conv", SPV_MMV_Q4, {t, 2, 1}, 32)
		bp.lmh[t] = pipeline_create(c, "lmh_argmax", SPV_MMV_Q6A, {t, t >= 7 ? 1 : 2}, 32) // RPW 2 spills at T >= 7
		bp.mmv_sw[t] = pipeline_create(c, "mmv_sw", SPV_MMV_Q4, {t, 1, max(MMV_RPW / 2, 1)}, 32)
	}
	bp.argmax = pipeline_create(c, "argmax", SPV_ARGMAX, nil, 32)
	bp.conv = pipeline_create(c, "conv_b", SPV_CONV_B, nil, 32)
	bp.qkrope = pipeline_create(c, "qkrope_b", SPV_QKROPE_B, nil, 32)
	bp.attn = pipeline_create(c, "attn_pre", SPV_ATTN_PRE, nil, 32)
	if os.get_env("GOJO_NOATTN2", context.temp_allocator) != "" do ATTN_CM2 = false
	if g := os.get_env("GOJO_ATTN2", context.temp_allocator); g != "" {
		f := strings.split(g, ",", context.temp_allocator)
		for i in 0 ..< 4 do ATTN_CFG[i] = u32(atoi(f[i]))
	}
	ATTN_CM2 = ATTN_CM2 && c.coopmat2
	if ATTN_CM2 do bp.attn2 = pipeline_create(c, "attn_cm2", SPV_ATTN_CM2, ATTN_CFG[:], 0)
}

gemm_q4 :: proc(m: ^Model, cb: vk.CommandBuffer, p: Pipeline, W: Q4Mat, n_logical: u32, M: u32, a_off, c_off, ldc: u32, pair := false) {
	if M <= MMV_T && !NO_MMV && M >= TC_MIN {
		sw := p.pipe == bp.mm_swiglu.pipe
		pc := [12]u32{M, n_logical, W.K, a_off, W.K, c_off, ldc, W.qs_off, W.d_off, 0, 0, 0}
		cmd_dispatch(cb, m.ctx, sw ? bp.mmv_tc_sw : bp.mmv_tc_f32, (n_logical + 15) / 16, 1, 1, pc[:])
		cmd_barrier(cb)
		return
	}
	if M <= MMV_T && !NO_MMV {
		sw := p.pipe == bp.mm_swiglu.pipe
		kc := W.K <= MMV_KC ? W.K : (W.K % MMV_KC == 0 ? MMV_KC : 1920)
		assert(W.K % kc == 0)
		pc := [16]u32{M, n_logical, W.K, a_off, W.K, c_off, ldc, W.qs_off, W.d_off, kc, 0, 0, 0, 0, 0, 0}
		rows_per_wg: u32 = 8 * (sw ? max(MMV_RPW / 2, 1) : MMV_RPW)
		sq := !sw && W.K <= 2048 && n_logical == 2048
		if sq do rows_per_wg = 8 * MMV_RPW_SQ
		pp := sw ? bp.mmv_sw[M] : (W.K > 2048 ? bp.mmv_dn[M] : (sq ? bp.mmv_sq[M] : bp.mmv_f32[M]))
		cmd_dispatch(cb, m.ctx, pp, (n_logical + rows_per_wg - 1) / rows_per_wg, 1, 1, pc[:])
		cmd_barrier(cb)
		return
	}
	if USE_CM2 && ((CM2_WHICH & 1 != 0 && p.pipe == bp.mm_f32.pipe) || (CM2_WHICH & 2 != 0 && p.pipe == bp.mm_swiglu.pipe)) {
		sw := p.pipe == bp.mm_swiglu.pipe
		pc := [12]u32{n_logical, M, W.K, W.qs_off, W.d_off, a_off, W.K, c_off, ldc, sw ? 2 * n_logical : n_logical, 0, 0}
		if (!sw && n_logical <= CM2S_MAXN) || (sw && CM2_SW_SMALL) {
			pp := sw ? bp.cm2_swiglu_s : bp.cm2_f32_s
			cmd_dispatch(cb, m.ctx, pp, (n_logical + CM2S[1] - 1) / CM2S[1], (M + CM2S[2] - 1) / CM2S[2], 1, pc[:])
		} else do cmd_dispatch(cb, m.ctx, sw ? bp.cm2_swiglu : bp.cm2_f32, (n_logical + CM2_BM - 1) / CM2_BM, (M + CM2_BN - 1) / CM2_BN, 1, pc[:])
		cmd_barrier(cb)
		return
	}
	push := [12]u32{M, n_logical, W.K, a_off, W.K, c_off, ldc, W.qs_off, W.d_off, 0, 0, 0}
	ncols := pair ? 2 * n_logical : n_logical
	pp := p
	bm: u32 = GEMM_BM
	if p.pipe == bp.mm_f32.pipe && ncols <= SMALL_BM_N {pp = bp.mm_f32_s; bm = 64}
	cmd_dispatch(cb, m.ctx, pp, (ncols + GEMM_BN - 1) / GEMM_BN, (M + bm - 1) / bm, 1, push[:])
	cmd_barrier(cb)
}

norm_b :: proc(m: ^Model, cb: vk.CommandBuffer, mode: int, M: u32, in_off, delta_off, postw, prew, res_out, x_off: u32) {
	push := [8]u32{in_off, delta_off, postw, prew, res_out, x_off, 0, f32w(m.eps)}
	cmd_dispatch(cb, m.ctx, mode == 1 ? bp.norm1 : bp.norm2, M, 1, 1, push[:])
	cmd_barrier(cb)
}

// Record the forward pass for `n` tokens (positions m.pos ..). Returns index of the residual buffer holding the
// last materialised residual (the final post-ffn delta is still pending in act.ffn_out).
record_batch :: proc(m: ^Model, cb: vk.CommandBuffer, n: u32) -> int {
	c := m.ctx
	a := &m.act
	// embeddings -> res[0]
	{
		E := m.tok_embd
		push := [7]u32{E.K, E.ql_off, E.qh_off, E.sc_off, E.d_off, a.res[0], 0}
		cmd_dispatch(cb, c, m.sh.embed, n, 1, 1, push[:])
		cmd_barrier(cb)
	}
	cur := 0
	for il in 0 ..< 24 {
		L := &m.layers[il]
		first := il == 0
		nxt := 1 - cur
		// operator input: x = norm(residual (+ pending ffn delta))
		if first {
			norm_b(m, cb, 1, n, a.res[cur], 0, 0, L.attn_norm, 0, a.xb * 2)
			nxt = cur
		} else {
			norm_b(m, cb, 2, n, a.res[cur], a.ffn_out, m.layers[il - 1].post_ffn_norm, L.attn_norm, a.res[nxt], a.xb * 2)
			if m.fw.loaded && m.fw.layers[il - 1].n_dir > 0 {
				freeweights_apply(&m.fw, cb, c, il - 1, a.res[nxt], N_EMBD, n)
				norm_b(m, cb, 1, n, a.res[nxt], 0, 0, L.attn_norm, 0, a.xb * 2)
			}
		}
		cur = nxt
		if m.feat_on {
			for fl, fi in FEAT_LAYERS do if fl == il {
				Mr := (m.ubatch + 127) / 128 * 128
				fc := vk.BufferCopy{srcOffset = vk.DeviceSize(a.xb) * 4, dstOffset = vk.DeviceSize(a.feat + u32(fi) * Mr * N_EMBD) * 2, size = vk.DeviceSize(n) * N_EMBD * 2}
				vk.CmdCopyBuffer(cb, m.acts.buf, m.acts.buf, 1, &fc)
				cmd_barrier(cb)
			}
		}
		if m.bd != nil {
			n_tap := u32(len(m.bd.target_layer_ids))
			for tl, ti in m.bd.target_layer_ids do if tl == il {
				regs := make([]vk.BufferCopy, n, context.temp_allocator)
				for t in 0 ..< n {
					regs[t] = vk.BufferCopy{
						srcOffset = vk.DeviceSize(a.res[cur] + t * N_EMBD) * 4,
						dstOffset = vk.DeviceSize(a.tap + (t * n_tap + u32(ti)) * N_EMBD) * 4,
						size = N_EMBD * 4,
					}
				}
				vk.CmdCopyBuffer(cb, m.acts.buf, m.acts.buf, n, raw_data(regs))
				cmd_barrier(cb)
			}
		}
		if !L.is_attn && m.verify && n <= MMV_T && !NO_MMV && FUSE_CONV {
			// in_proj with the short conv in its epilogue (writes y f16 and per-token conv history directly)
			W := L.in_proj
			pc := [16]u32{n, N_EMBD, W.K, a.xb * 2, W.K, a.mid * 2, N_EMBD, W.qs_off, W.d_off, W.K, 0, 0, L.conv_w, L.state_off, L.hist_off, 0}
			if n >= TC_MIN do cmd_dispatch(cb, c, bp.mmv_tc_conv, N_EMBD / 16, 1, 1, pc[:])
			else do cmd_dispatch(cb, c, bp.mmv_conv[n], N_EMBD / 8, 1, 1, pc[:])
			cmd_barrier(cb)
			gemm_q4(m, cb, bp.mm_f32, L.out_proj, N_EMBD, n, a.mid * 2, a.op_out, N_EMBD)
		} else if !L.is_attn {
			gemm_q4(m, cb, bp.mm_f32, L.in_proj, 3 * N_EMBD, n, a.xb * 2, a.big, 3 * N_EMBD)
			push := [6]u32{a.big, a.mid * 2, L.conv_w, L.state_off, n, m.verify ? L.hist_off : 0}
			cmd_dispatch(cb, c, bp.conv, n * N_EMBD / 256, 1, 1, push[:])
			cmd_barrier(cb)
			if !m.verify {
				sc := vk.BufferCopy{srcOffset = vk.DeviceSize(L.state_off + 6 * N_EMBD) * 4, dstOffset = vk.DeviceSize(L.state_off) * 4, size = 6 * N_EMBD * 4}
				vk.CmdCopyBuffer(cb, m.acts.buf, m.acts.buf, 1, &sc)
				cmd_barrier(cb)
			}
			gemm_q4(m, cb, bp.mm_f32, L.out_proj, N_EMBD, n, a.mid * 2, a.op_out, N_EMBD)
		} else {
			gemm_q4(m, cb, bp.mm_f32, L.qkvg, QKVG_N, n, a.xb * 2, a.big, QKVG_N)
			base: f32 = L.is_swa ? 10000.0 : 1000000.0
			ff: u32 = L.is_swa ? 0xFFFFFFFF : m.rope_freqs
			win: u32 = L.is_swa ? m.swa_window : 0
			{
				push := [12]u32{a.big, L.q_norm, L.k_norm, ff, L.k_off, L.v_off, L.cap, a.scratch * 2, f32w(base), f32w(m.eps), f32w(1.0 / 11.313708498984761), 0}
				cmd_dispatch(cb, c, bp.qkrope, n, 24, 1, push[:])
				cmd_barrier(cb)
			}
			if m.verify && n <= MMV_T && VF_ATTN {
				push := [8]u32{a.scratch * 2, L.k_off, L.v_off, L.cap, win, a.partv, ATT_SPLITS, N_HEAD * ATT_SPLITS * 132}
				cmd_dispatch(cb, c, bp.attn_vf, N_KV, ATT_SPLITS, n, push[:])
				cmd_barrier(cb)
				pc := [8]u32{a.partv, ATT_SPLITS, a.big + 3072, a.mid * 2, QKVG_N, N_HEAD * ATT_SPLITS * 132, N_EMBD, 1}
				cmd_dispatch(cb, c, m.sh.attn_comb, N_HEAD, n, 1, pc[:])
				cmd_barrier(cb)
			} else {
				push := [8]u32{a.scratch * 2, L.k_off, L.v_off, L.cap, win, a.mid * 2, a.big + 3072, n}
				if ATTN_CM2 do cmd_dispatch(cb, c, bp.attn2, (n + ATTN_CFG[1] / (ATTN_CFG[3] == 1 ? 4 : 1) - 1) / (ATTN_CFG[1] / (ATTN_CFG[3] == 1 ? 4 : 1)), ATTN_CFG[3] == 1 ? N_KV : N_HEAD, 1, push[:])
				else do cmd_dispatch(cb, c, bp.attn, (n + 15) / 16, N_KV, 1, push[:])
				cmd_barrier(cb)
			}
			gemm_q4(m, cb, bp.mm_f32, L.wo, N_EMBD, n, a.mid * 2, a.op_out, N_EMBD)
		}
		// FFN
		nxt = 1 - cur
		norm_b(m, cb, 2, n, a.res[cur], a.op_out, L.post_attn_norm, L.ffn_norm, a.res[nxt], a.xb * 2)
		cur = nxt
		gemm_q4(m, cb, bp.mm_swiglu, L.gateup, N_FF, n, a.xb * 2, a.ffn_h * 2, N_FF, pair = true)
		gemm_q4(m, cb, bp.mm_f32, L.down, N_EMBD, n, a.ffn_h * 2, a.ffn_out, N_EMBD)
	}
	return cur
}

// Process `toks` (any length) starting at m.pos. Returns logits of the last token, or of every token.
model_prefill :: proc(m: ^Model, toks: []i32, all_logits: bool) -> []f32 {
	c := m.ctx
	a := &m.act
	out: [dynamic]f32
	if all_logits do reserve(&out, len(toks) * N_VOCAB)
	for start := 0; start < len(toks); start += int(m.ubatch) {
		n := u32(min(int(m.ubatch), len(toks) - start))
		params_set(m, m.pos, toks[start:][:n])
		cb := m.work_cb
		cmd_begin(c, cb, true)
		if prof.enabled {
			vk.CmdResetQueryPool(cb, c.query_pool, 0, 1024)
			vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, c.query_pool, 0)
			prof.names[0] = "start"
			prof.n = 1
		}
		cur := record_batch(m, cb, n)
		E := m.tok_embd
		if !all_logits {
			// LM head on the last row only (fused residual update + final norm in the matvec prologue)
			push := [16]u32{E.K, E.N, E.ql_off, E.qh_off, a.res[cur] + (n - 1) * N_EMBD, a.ffn_out + (n - 1) * N_EMBD, m.layers[23].post_ffn_norm, m.output_norm, a.scratch, a.logits, E.sc_off, E.d_off, 0, 0, 0, f32w(m.eps)}
			cmd_dispatch(cb, c, m.sh.mv_q6_res, (E.N + 31) / 32, 1, 1, push[:])
			cmd_barrier(cb)
			region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.logits * 4), dstOffset = 0, size = N_VOCAB * 4}
			vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
		} else if m.dump_hidden {
			// final normed hidden state (f16 [n, 2048]) instead of logits: the PHOTON chunk latents for sidecar training
			norm_b(m, cb, 2, n, a.res[cur], a.ffn_out, m.layers[23].post_ffn_norm, m.output_norm, a.res[1 - cur], a.xb * 2)
			region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.xb * 4), dstOffset = 0, size = vk.DeviceSize(n) * N_EMBD * 2}
			vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
		} else {
			norm_b(m, cb, 2, n, a.res[cur], a.ffn_out, m.layers[23].post_ffn_norm, m.output_norm, a.res[1 - cur], a.xb * 2)
			for r0: u32 = 0; r0 < n; r0 += LM_ROWS {
				rows := min(LM_ROWS, n - r0)
				push := [12]u32{rows, E.N, E.K, a.xb * 2 + r0 * N_EMBD, E.K, a.logits, N_VOCAB, E.ql_off, E.d_off, E.qh_off, E.sc_off, 0}
				cmd_dispatch(cb, c, bp.mm6, (E.N + GEMM_BN - 1) / GEMM_BN, (rows + GEMM_BM - 1) / GEMM_BM, 1, push[:])
				cmd_barrier(cb)
				region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.logits * 4), dstOffset = vk.DeviceSize(r0) * N_VOCAB * 4, size = vk.DeviceSize(rows) * N_VOCAB * 4}
				vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
				cmd_barrier(cb)
			}
		}
		hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
		cmd_end(cb)
		submit_wait(c, cb)
		if m.bd != nil {
			dflash_inject_from(m.bd, m.acts.buf, a.tap, n, m.pos)
			vk_bind_buffers(c, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
		}
		m.pos += n
		if all_logits && m.dump_hidden do append(&out, ..([^]f32)(m.io.mapped)[:int(n) * N_EMBD / 2])
		else if all_logits do append(&out, ..([^]f32)(m.io.mapped)[:int(n) * N_VOCAB])
	}
	if all_logits do return out[:]
	return ([^]f32)(m.io.mapped)[:N_VOCAB]
}

// Chunk verification (speculative decode): run LFM3 over toks at positions m.pos.. without committing state.
// Returns per-row argmax; the normed latents of the rows stay in act.xb (f16 [n, 2048]).
// The caller then commits the accepted prefix with model_commit.
model_verify :: proc(m: ^Model, toks: []i32, argmax: []i32) {
	c := m.ctx
	a := &m.act
	n := u32(len(toks))
	assert(m.spec && n <= MMV_T)
	params_set(m, m.pos, toks)
	cb := m.work_cb
	cmd_begin(c, cb, true)
	if prof.enabled {
		vk.CmdResetQueryPool(cb, c.query_pool, 0, 1024)
		vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, c.query_pool, 0)
		prof.names[0] = "start"
		prof.n = 1
	}
	m.verify = true
	cur := record_batch(m, cb, n)
	m.verify = false
	E := m.tok_embd
	norm_b(m, cb, 2, n, a.res[cur], a.ffn_out, m.layers[23].post_ffn_norm, m.output_norm, a.res[1 - cur], a.xb * 2)
	push := [12]u32{E.K, E.N, E.ql_off, E.qh_off, E.sc_off, E.d_off, a.xb * 2, a.cand, 0, n, 0, 0}
	cmd_dispatch(cb, c, bp.lmh[n], LMH_WG, 1, 1, push[:])
	cmd_barrier(cb)
	pa := [4]u32{a.cand, LMH_WG, n, 0}
	cmd_dispatch(cb, c, bp.argmax, n, 1, 1, pa[:])
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.SHADER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.COMPUTE_SHADER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	cmd_end(cb)
	submit_wait(c, cb)
	res := ([^]i32)(m.io.mapped)
	for r in 0 ..< int(n) do argmax[r] = res[r]
}

// Keep the first n_keep verified tokens: conv states roll to the history entry of token n_keep-1.
model_commit :: proc(m: ^Model, n_keep: u32) {
	c := m.ctx
	cb := m.work_cb
	cmd_begin(c, cb, true)
	regions: [24]vk.BufferCopy
	nr := 0
	for &L in m.layers {
		if L.is_attn do continue
		regions[nr] = {srcOffset = vk.DeviceSize(L.hist_off + (n_keep - 1) * 6 * N_EMBD) * 4, dstOffset = vk.DeviceSize(L.state_off) * 4, size = 6 * N_EMBD * 4}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.acts.buf, 1, &regions[nr])
		nr += 1
	}
	cmd_end(cb)
	submit_wait(c, cb)
	m.pos += n_keep
}
