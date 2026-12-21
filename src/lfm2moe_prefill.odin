package gojo

// Batched prefill for LFM2-MoE: ubatches of tokens through tensor-core GEMMs.
//
// Dense operators run as GEMMs over the ubatch. Each MoE layer routes every token, then groups the selections per
// expert: a token's normed input is gathered into its expert's segment of a packed matrix, both expert GEMMs run
// once per (expert, row tile), and a combine step scatters the weighted outputs back to the tokens. The expert
// GEMMs read each expert through a 64-bit address from the prefill table: its VRAM cache slot if resident,
// otherwise its pinned host record directly (zero-copy over PCIe, measured at the full ~10.4 GB/s of the link on
// the laptop, the same as the copy engine). Each non-resident expert used in the ubatch then crosses the bus once
// per row tile, so large ubatches amortize it.

import "core:fmt"
import "core:math"
import "core:os"
import vk "vendor:vulkan"

SPV_CONV3_B :: #load("../build/shaders/conv3_b.spv")
SPV_QKROPE64_B :: #load("../build/shaders/qkrope64_b.spv")
SPV_ATTN_PRE64 :: #load("../build/shaders/attn_pre64.spv")
SPV_ROUTER_B :: #load("../build/shaders/router_b.spv")
SPV_MOE_GATHER :: #load("../build/shaders/lfm2moe_gather.spv")
SPV_MOE_COMBINE_B :: #load("../build/shaders/lfm2moe_combine_b.spv")
SPV_MM_EXP :: #load("../build/shaders/mm_exp.spv")

PF_MIN := -1 // >= 0: prompts shorter than this go through the decode path; -1: decide per prompt from measured rates
PF_TOK_S :: 1.0 / 3000 // batched compute per token (s), a rough floor: the staging copies dominate when offloading
PF_EXP_FM: u32 = 2 // expert GEMM row tile = 32 * FM
PF_LM_ROWS :: 32 // LM-head rows per GEMM when every row's logits are requested

M2Batch :: struct {
	ub, rows:     u32, // max tokens per ubatch; rows allocated (padded to the GEMM tiles)
	g_rows:       u32, // rows of the gathered expert matrices
	res, x, big, mid, q, op, ffh, ffo, sel, cnt, xg, hg, yg, lm: u32, // f32 units
	ptbl:         u32, // u64 index of the prefill address table inside params
	io_cnt:       u32, // u32 index of the routing counts copied to io
	store_addr:   []u64,
	norm1, norm3, mm_f32, mm_sw, mm6: Pipeline,
	conv, conv_state, qkrope, attn, router, gather, combine, exp_gu, exp_dn: Pipeline,
	all_out:      Buffer, // host: every row's logits (allocated on first use)
	stage:        Buffer, // VRAM ring of staging slots for non-resident experts, filled by the transfer queue
	n_stage:      int,
	stage_addr:   u64,
	ring_start:   []int,  // per MoE layer: ring position of its first staged expert (within the ubatch)
	ring_n:       []int,  // per MoE layer: experts staged
	ring_wait:    []int,  // per MoE layer: MoE layer whose expert GEMMs must finish before the copy (-1: none)
	ccb:          []vk.CommandBuffer, // compute segments
	tcb:          []vk.CommandBuffer, // transfer segments, one per MoE layer
	csem, tsem:   vk.Semaphore,       // timelines: compute segments done / layer copies done
	cval, tval:   u64,
}

// VRAM staging slots (allocated before the expert cache, which takes what is left)
PF_STAGE := 48

m2_batch_stage :: proc(m: ^MoeModel) {
	b := &m.pf
	ctx := m.ctx
	if v := os.get_env("GOJO_STAGE", context.temp_allocator); v != "" do PF_STAGE = atoi(v)
	b.n_stage = PF_STAGE
	b.ring_start = make([]int, m.n_moe)
	b.ring_n = make([]int, m.n_moe)
	b.ring_wait = make([]int, m.n_moe)
	b.ccb = make([]vk.CommandBuffer, 2 * m.n_moe + 2)
	b.tcb = make([]vk.CommandBuffer, m.n_moe)
	for &cb in b.ccb do cb = cmd_alloc(ctx)
	cbai := vk.CommandBufferAllocateInfo{sType = .COMMAND_BUFFER_ALLOCATE_INFO, commandPool = ctx.xfer_pool, level = .PRIMARY, commandBufferCount = u32(m.n_moe)}
	_ = vk.AllocateCommandBuffers(ctx.device, &cbai, raw_data(b.tcb))
	for sem in ([]^vk.Semaphore{&b.csem, &b.tsem}) {
		sti := vk.SemaphoreTypeCreateInfo{sType = .SEMAPHORE_TYPE_CREATE_INFO, semaphoreType = .TIMELINE, initialValue = 0}
		sci := vk.SemaphoreCreateInfo{sType = .SEMAPHORE_CREATE_INFO, pNext = &sti}
		_ = vk.CreateSemaphore(ctx.device, &sci, nil, sem)
	}
	if b.n_stage == 0 do return
	b.stage = buffer_create(ctx, b.n_stage * EXP_BYTES, .Device, true, true)
	b.stage_addr = buffer_address(ctx, b.stage)
}

// Plan the staging ring for the current residency and point the prefill table at it: each MoE layer stages up
// to n_stage of its non-resident experts at consecutive ring positions (any further ones are read zero-copy);
// a layer's copies may start once the expert GEMMs of every layer that last used those slots are done.
@(private = "file")
pf_plan :: proc(m: ^MoeModel) {
	b := &m.pf
	R := b.n_stage
	pos := 0
	for li in 0 ..< m.n_moe {
		b.ring_start[li] = pos
		k := 0
		for e in 0 ..< M2_NE {
			w := li * M2_NE + e
			addr := m.tbl[w]
			if addr == 0 && k < R {addr = b.stage_addr + u64(((pos + k) % R) * EXP_BYTES); k += 1}
			if addr == 0 do addr = b.store_addr[li] + u64(e * EXP_BYTES)
			m.tbl_gpu[int(b.ptbl) - TBL_BYTE / 8 + w] = addr
		}
		b.ring_n[li] = k
		// positions [pos + k - R, ...) were last held by earlier layers: wait for the last one holding any of
		// positions < pos + k - R... i.e. the latest layer j whose range starts below pos + k - R
		b.ring_wait[li] = -1
		for j := li - 1; j >= 0; j -= 1 do if b.ring_n[j] > 0 && b.ring_start[j] < pos + k - R {b.ring_wait[li] = j; break}
		pos += k
	}
}

// Reserve the batch activations (called from moe_load while laying out the activation buffer).
m2_batch_layout :: proc(m: ^MoeModel, o: ^u32, ub: u32) {
	b := &m.pf
	A :: proc(o: ^u32, n: u32) -> u32 {r := o^; o^ += (n + 63) &~ 63; return r}
	b.ub = ub
	b.rows = (ub + 127) / 128 * 128
	R := b.rows
	max_ff: u32 = 0
	for L in m.layers do max_ff = max(max_ff, L.n_ff)
	b.g_rows = 4 * R + M2_NE * 16 + 128
	b.res = A(o, R * M2_EMBD)
	b.x = A(o, R * M2_EMBD / 2)
	b.mid = A(o, R * M2_EMBD / 2)
	b.q = A(o, R * M2_EMBD / 2)
	b.op = A(o, R * M2_EMBD)
	b.ffo = A(o, R * M2_EMBD)
	b.sel = A(o, R * 12)
	b.cnt = A(o, u32(m.n_moe) * 128)
	// big (in_proj / qkv output) and yg (expert outputs) are never live at the same time; nor are ffh (dense FFN
	// hidden) and xg + hg (expert inputs / hidden)
	u1 := max(R * 3 * M2_EMBD, b.g_rows * M2_EMBD)
	b.big = A(o, u1)
	b.yg = b.big
	u2 := max(R * max_ff / 2, b.g_rows * M2_EMBD / 2 + b.g_rows * M2_FE / 2)
	b.ffh = A(o, u2)
	b.xg = b.ffh
	b.hg = b.xg + b.g_rows * M2_EMBD / 2
	b.lm = A(o, PF_LM_ROWS * N_VOCAB)
}

m2_batch_pipelines :: proc(m: ^MoeModel) {
	c := m.ctx
	b := &m.pf
	if v := os.get_env("GOJO_PF_MIN", context.temp_allocator); v != "" do PF_MIN = atoi(v)
	if v := os.get_env("GOJO_PF_FM", context.temp_allocator); v != "" do PF_EXP_FM = u32(atoi(v))
	b.norm1 = pipeline_create(c, "pf_norm", SPV_RMSNORM_B, {1}, 32)
	b.norm3 = pipeline_create(c, "pf_norm", SPV_RMSNORM_B, {3}, 32)
	// mm_q spec: EPI, ACC16, WARPS_M, WQ6, FM, NT, FN
	b.mm_f32 = pipeline_create(c, "pf_mm", SPV_MM_Q, {0, 1, 2, 0, 4, 128, 4}, 32)
	b.mm_sw = pipeline_create(c, "pf_mm_swiglu", SPV_MM_Q, {2, 1, 2, 0, 4, 128, 4}, 32)
	b.mm6 = pipeline_create(c, "pf_lm_head", SPV_MM_Q, {0, 1, 2, 1, 1, 128, 4}, 32)
	b.conv = pipeline_create(c, "pf_conv", SPV_CONV3_B, {0}, 32)
	b.conv_state = pipeline_create(c, "pf_conv", SPV_CONV3_B, {1}, 32)
	b.qkrope = pipeline_create(c, "pf_qkrope", SPV_QKROPE64_B, nil, 32)
	b.attn = pipeline_create(c, "pf_attn", SPV_ATTN_PRE64, nil, 32)
	b.router = pipeline_create(c, "pf_router", SPV_ROUTER_B, nil, 32)
	b.gather = pipeline_create(c, "pf_gather", SPV_MOE_GATHER, nil, 32)
	b.combine = pipeline_create(c, "pf_combine", SPV_MOE_COMBINE_B, nil, 32)
	b.exp_gu = pipeline_create(c, "pf_exp_gateup", SPV_MM_EXP, {2, 0, 2, 0, PF_EXP_FM, 128, 4}, 32)
	b.exp_dn = pipeline_create(c, "pf_exp_down", SPV_MM_EXP, {0, 0, 2, 0, PF_EXP_FM, 128, 4}, 32)
	b.store_addr = make([]u64, m.n_moe)
	for li in 0 ..< m.n_moe do b.store_addr[li] = buffer_address(m.ctx, m.store[li])
}

@(private = "file")
pf_gemm :: proc(m: ^MoeModel, cb: vk.CommandBuffer, p: Pipeline, W: Q4Mat, n_logical, M: u32, a_off_h, lda, c_off, ldc: u32, pair := false) {
	push := [12]u32{M, n_logical, W.K, a_off_h, lda, c_off, ldc, W.qs_off, W.d_off, 0, 0, 0}
	ncols := pair ? 2 * n_logical : n_logical
	cmd_dispatch(cb, m.ctx, p, (ncols + 127) / 128, (M + 127) / 128, 1, push[:])
	cmd_barrier(cb)
}

@(private = "file")
pf_norm :: proc(m: ^MoeModel, cb: vk.CommandBuffer, p: Pipeline, n: u32, in_off, delta_off, prew, res_out, x_off_h: u32) {
	push := [8]u32{in_off, delta_off, 0, prew, res_out, x_off_h, 0, f32w(m.eps)}
	cmd_dispatch(cb, m.ctx, p, n, 1, 1, push[:])
	cmd_barrier(cb)
}

Seg :: struct {
	cb:      vk.CommandBuffer,
	wait_t:  u64, // transfer timeline value to wait for (0: none)
	sig_c:   u64, // compute timeline value to signal (0: none)
}

// Record one ubatch of n tokens (ids already in params, positions m.pos ..) as compute segments: before each MoE
// layer's expert GEMMs a new segment starts that waits for that layer's staging copies; it signals when the
// layer's expert GEMMs are done (the ring slots can be refilled). Transfer segments are recorded alongside.
@(private = "file")
m2_record_batch :: proc(m: ^MoeModel, n: u32, all_logits: bool, segs: ^[dynamic]Seg) {
	c := m.ctx
	b := &m.pf
	a := &m.act
	nseg := 0
	cb := b.ccb[0]
	cmd_begin(c, cb, true)
	if prof.enabled {
		vk.CmdResetQueryPool(cb, c.query_pool, 0, 1024)
		vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, c.query_pool, 0)
		prof.names[0] = "start"
		prof.n = 1
	}
	split :: proc(b: ^M2Batch, segs: ^[dynamic]Seg, cb: ^vk.CommandBuffer, nseg: ^int, wait_t, sig_c_next: u64, ctx: ^VkCtx) {
		// close the current segment (its signal was set when opened), open the next one
		cmd_end(cb^)
		nseg^ += 1
		cb^ = b.ccb[nseg^]
		cmd_begin(ctx, cb^, true)
		append(segs, Seg{cb = cb^, wait_t = wait_t})
	}
	append(segs, Seg{cb = cb})
	vk.CmdFillBuffer(cb, m.acts.buf, vk.DeviceSize(b.cnt) * 4, vk.DeviceSize(m.n_moe * 128 * 4), 0)
	cmd_barrier(cb)
	{
		E := m.tok_embd
		push := [7]u32{E.K, E.ql_off, E.qh_off, E.sc_off, E.d_off, b.res, 0}
		cmd_dispatch(cb, c, m.sh.embed, n, 1, 1, push[:])
		cmd_barrier(cb)
	}
	ytiles := (n + 32 * PF_EXP_FM - 1) / (32 * PF_EXP_FM)
	for il in 0 ..< m.n_layer {
		L := &m.layers[il]
		if il == 0 do pf_norm(m, cb, b.norm1, n, b.res, 0, L.attn_norm, 0, b.x * 2)
		else do pf_norm(m, cb, b.norm3, n, b.res, b.ffo, L.attn_norm, b.res, b.x * 2)
		if !L.is_attn {
			pf_gemm(m, cb, b.mm_f32, L.in_proj, 3 * M2_EMBD, n, b.x * 2, M2_EMBD, b.big, 3 * M2_EMBD)
			push := [5]u32{b.big, b.mid * 2, L.conv_w, L.state_off, n}
			cmd_dispatch(cb, c, b.conv, n * M2_EMBD / 256, 1, 1, push[:])
			cmd_barrier(cb)
			cmd_dispatch(cb, c, b.conv_state, M2_EMBD / 256, 1, 1, push[:])
			cmd_barrier(cb)
			pf_gemm(m, cb, b.mm_f32, L.out_proj, M2_EMBD, n, b.mid * 2, M2_EMBD, b.op, M2_EMBD)
		} else {
			pf_gemm(m, cb, b.mm_f32, L.qkv, M2_QKV, n, b.x * 2, M2_EMBD, b.big, M2_QKV)
			qp := [12]u32{b.big, L.q_norm, L.k_norm, L.k_off, L.v_off, L.cap, b.q * 2, 0, f32w(m.rope_base), f32w(m.eps), f32w(1.0 / math.sqrt(f32(M2_HD))), 0}
			cmd_dispatch(cb, c, b.qkrope, n, 48, 1, qp[:])
			cmd_barrier(cb)
			ap := [8]u32{b.q * 2, L.k_off, L.v_off, L.cap, b.mid * 2, n, 0, 0}
			cmd_dispatch(cb, c, b.attn, (n + 15) / 16, M2_KV, 1, ap[:])
			cmd_barrier(cb)
			pf_gemm(m, cb, b.mm_f32, L.wo, M2_EMBD, n, b.mid * 2, M2_EMBD, b.op, M2_EMBD)
		}
		pf_norm(m, cb, b.norm3, n, b.res, b.op, L.ffn_norm, b.res, b.x * 2)
		if !L.is_moe {
			pf_gemm(m, cb, b.mm_sw, L.gateup, L.n_ff, n, b.x * 2, M2_EMBD, b.ffh * 2, L.n_ff, pair = true)
			pf_gemm(m, cb, b.mm_f32, L.down, M2_EMBD, n, b.ffh * 2, L.n_ff, b.ffo, M2_EMBD)
		} else {
			li := int(L.li)
			if b.ring_n[li] > 0 {
				// transfer segment: this layer's staged experts into their ring slots
				tc := b.tcb[li]
				cmd_begin(c, tc, true)
				k := 0
				for e in 0 ..< M2_NE {
					w := li * M2_NE + e
					if m.tbl[w] != 0 || k >= b.ring_n[li] do continue
					slot := (b.ring_start[li] + k) % b.n_stage
					region := vk.BufferCopy{srcOffset = vk.DeviceSize(e * EXP_BYTES), dstOffset = vk.DeviceSize(slot * EXP_BYTES), size = EXP_BYTES}
					vk.CmdCopyBuffer(tc, m.store[li].buf, b.stage.buf, 1, &region)
					k += 1
				}
				cmd_end(tc)
			}
			cnt := b.cnt + L.li * 128
			rp := [9]u32{M2_EMBD, M2_NE, L.router_w, L.router_b, b.res, L.ffn_norm, b.sel, cnt, f32w(m.eps)}
			cmd_dispatch(cb, c, b.router, n, 1, 1, rp[:])
			cmd_barrier(cb)
			gp := [4]u32{b.x * 2, b.xg * 2, b.sel, cnt}
			cmd_dispatch(cb, c, b.gather, n, 1, 1, gp[:])
			cmd_barrier(cb)
			if b.ring_n[li] > 0 do split(b, segs, &cb, &nseg, b.tval + u64(li) + 1, 0, c)
			segs[len(segs) - 1].sig_c = b.cval + u64(li) + 1
			tbl := b.ptbl + L.li * M2_NE
			up := [12]u32{M2_FE, M2_EMBD, b.xg * 2, b.hg * 2, M2_EMBD, M2_FE, cnt, tbl, 0, EXP_GU_D, 0, 0}
			cmd_dispatch(cb, c, b.exp_gu, 2 * M2_FE / 128, ytiles, M2_NE, up[:])
			cmd_barrier(cb)
			dp := [12]u32{M2_EMBD, M2_FE, b.hg * 2, b.yg, M2_FE, M2_EMBD, cnt, tbl, EXP_DN_QS, EXP_DN_D, 0, 0}
			cmd_dispatch(cb, c, b.exp_dn, M2_EMBD / 128, ytiles, M2_NE, dp[:])
			cmd_barrier(cb)
			// the ring slots are free once the expert GEMMs are done: end the segment here (it signals)
			split(b, segs, &cb, &nseg, 0, 0, c)
			cp := [4]u32{b.yg, b.ffo, b.sel, cnt}
			cmd_dispatch(cb, c, b.combine, n, 1, 1, cp[:])
			cmd_barrier(cb)
		}
	}
	E := m.tok_embd
	if !all_logits {
		push := [16]u32{E.K, E.N, E.ql_off, E.qh_off, b.res + (n - 1) * M2_EMBD, b.ffo + (n - 1) * M2_EMBD, 0, m.output_norm, a.scratch, a.logits, E.sc_off, E.d_off, 0, 0, 0, f32w(m.eps)}
		cmd_dispatch(cb, c, m.sh.head, (E.N + 31) / 32, 1, 1, push[:])
		cmd_barrier(cb)
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.logits * 4), dstOffset = 0, size = N_VOCAB * 4}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
	} else {
		pf_norm(m, cb, b.norm3, n, b.res, b.ffo, m.output_norm, b.res, b.x * 2)
		for r0: u32 = 0; r0 < n; r0 += PF_LM_ROWS {
			rows := min(PF_LM_ROWS, n - r0)
			push := [12]u32{rows, E.N, E.K, b.x * 2 + r0 * M2_EMBD, E.K, b.lm, N_VOCAB, E.ql_off, E.d_off, E.qh_off, E.sc_off, 0}
			cmd_dispatch(cb, c, b.mm6, (E.N + 127) / 128, 1, 1, push[:])
			cmd_barrier(cb)
			region := vk.BufferCopy{srcOffset = vk.DeviceSize(b.lm) * 4, dstOffset = vk.DeviceSize(r0) * N_VOCAB * 4, size = vk.DeviceSize(rows) * N_VOCAB * 4}
			vk.CmdCopyBuffer(cb, m.acts.buf, b.all_out.buf, 1, &region)
			cmd_barrier(cb)
		}
	}
	region := vk.BufferCopy{srcOffset = vk.DeviceSize(b.cnt) * 4, dstOffset = vk.DeviceSize(b.io_cnt) * 4, size = vk.DeviceSize(m.n_moe * 128 * 4)}
	vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE, .SHADER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER, .COMPUTE_SHADER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	cmd_end(cb)
}

// Prefill `toks` at m.pos. Returns the last token's logits, or (all_logits) every token's logits, row-major.
moe_prefill :: proc(m: ^MoeModel, toks: []i32, all_logits := false) -> []f32 {
	b := &m.pf
	pf_plan(m)
	use_decode := false
	if PF_MIN >= 0 {
		use_decode = len(toks) < PF_MIN
	} else {
		// batched: every ubatch stages the layers' non-resident experts (zero-copy overflow at ~1/4 the rate);
		// decode: one step per token. The crossover was ~80 tokens on the laptop (PCIe 4.0 x8), ~25 on the tower (x16).
		staged, over := 0, 0
		for li in 0 ..< m.n_moe {
			staged += b.ring_n[li]
			for e in 0 ..< M2_NE do if m.tbl[li * M2_NE + e] == 0 do over += 1
		}
		over -= staged
		bw := m.xfer_bw > 0 ? m.xfer_bw : 8e9
		n_ub := (len(toks) + int(b.ub) - 1) / int(b.ub)
		est_b := f64(n_ub) * f64((staged + 4 * over) * EXP_BYTES) / bw + f64(len(toks)) * PF_TOK_S
		est_d := f64(len(toks)) * (m.step_s > 0 ? m.step_s : 0.012)
		use_decode = est_d < est_b
	}
	if use_decode && !all_logits {
		logits: []f32
		for t in toks do logits = moe_decode(m, t)
		return logits
	}
	ctx := m.ctx
	assert(int(m.pos) + len(toks) <= int(m.n_ctx), "prompt exceeds the context")
	if all_logits && b.all_out.buf == 0 do b.all_out = buffer_create(ctx, int(b.ub) * N_VOCAB * 4, .Host)
	out: [dynamic]f32
	if all_logits do reserve(&out, len(toks) * N_VOCAB)
	io := ([^]u32)(m.io.mapped)
	for start := 0; start < len(toks); start += int(b.ub) {
		n := u32(min(int(b.ub), len(toks) - start))
		p := m.params.mapped
		(cast(^u32)&p[0])^ = m.pos
		(cast(^u32)&p[4])^ = n
		(cast(^u32)&p[8])^ = m.pos + n
		for i in 0 ..< int(n) do (cast(^i32)&p[16 + 4 * i])^ = toks[start + i]
		segs := make([dynamic]Seg, context.temp_allocator)
		m2_record_batch(m, n, all_logits, &segs)
		pf_submit(m, segs[:])
		m.pos += n
		// routing counts feed the cache scores and the profile
		for li in 0 ..< m.n_moe do for e in 0 ..< M2_NE {
			cn := io[int(b.io_cnt) + li * 128 + e]
			w := li * M2_NE + e
			m.counts[w] += u64(cn)
			if m.adapt do m.score[w] += f32(cn)
		}
		if all_logits do append(&out, ..([^]f32)(b.all_out.mapped)[:int(n) * N_VOCAB])
	}
	moe_cache_update(m)
	if all_logits do return out[:]
	return ([^]f32)(m.io.mapped)[:N_VOCAB]
}

// Submit one ubatch: the layers' staging copies on the transfer queue, the compute segments on the compute queue,
// ordered by the two timelines; wait for the last segment.
@(private = "file")
pf_submit :: proc(m: ^MoeModel, segs: []Seg) {
	b := &m.pf
	ctx := m.ctx
	n_moe := m.n_moe
	// transfer: copy li signals tval + li + 1, after the expert GEMMs of ring_wait[li] (cval + j + 1)
	tsis := make([]vk.SubmitInfo, n_moe, context.temp_allocator)
	ttis := make([]vk.TimelineSemaphoreSubmitInfo, n_moe, context.temp_allocator)
	twv := make([]u64, n_moe, context.temp_allocator)
	tsv := make([]u64, n_moe, context.temp_allocator)
	tstage := make([]vk.PipelineStageFlags, n_moe, context.temp_allocator)
	nt := 0
	for li in 0 ..< n_moe {
		if b.ring_n[li] == 0 do continue
		tsv[nt] = b.tval + u64(li) + 1
		ttis[nt] = {sType = .TIMELINE_SEMAPHORE_SUBMIT_INFO, signalSemaphoreValueCount = 1, pSignalSemaphoreValues = &tsv[nt]}
		tsis[nt] = {sType = .SUBMIT_INFO, pNext = &ttis[nt], commandBufferCount = 1, pCommandBuffers = &b.tcb[li], signalSemaphoreCount = 1, pSignalSemaphores = &b.tsem}
		if j := b.ring_wait[li]; j >= 0 {
			twv[nt] = b.cval + u64(j) + 1
			tstage[nt] = {.TRANSFER}
			ttis[nt].waitSemaphoreValueCount = 1
			ttis[nt].pWaitSemaphoreValues = &twv[nt]
			tsis[nt].waitSemaphoreCount = 1
			tsis[nt].pWaitSemaphores = &b.csem
			tsis[nt].pWaitDstStageMask = &tstage[nt]
		}
		nt += 1
	}
	if nt > 0 do if r := vk.QueueSubmit(ctx.xfer_queue, u32(nt), raw_data(tsis), 0); r != .SUCCESS {fmt.eprintln("staging submit failed:", r); os.exit(1)}
	// compute segments
	ns := len(segs)
	csis := make([]vk.SubmitInfo, ns, context.temp_allocator)
	ctis := make([]vk.TimelineSemaphoreSubmitInfo, ns, context.temp_allocator)
	cwv := make([]u64, 2 * ns, context.temp_allocator)
	cws := make([]vk.Semaphore, 2 * ns, context.temp_allocator)
	cst := make([]vk.PipelineStageFlags, 2 * ns, context.temp_allocator)
	csv := make([]u64, ns, context.temp_allocator)
	cbs := make([]vk.CommandBuffer, ns, context.temp_allocator)
	for sg, i in segs {
		cbs[i] = sg.cb
		csis[i] = {sType = .SUBMIT_INFO, pNext = &ctis[i], commandBufferCount = 1, pCommandBuffers = &cbs[i]}
		ctis[i] = {sType = .TIMELINE_SEMAPHORE_SUBMIT_INFO}
		nw := 0
		if sg.wait_t > 0 {cws[2 * i] = b.tsem; cwv[2 * i] = sg.wait_t; cst[2 * i] = {.COMPUTE_SHADER}; nw += 1}
		if i == 0 && m.wait_value > 0 {cws[2 * i + nw] = m.xfer_sem; cwv[2 * i + nw] = m.wait_value; cst[2 * i + nw] = {.COMPUTE_SHADER}; nw += 1}
		if nw > 0 {
			csis[i].waitSemaphoreCount = u32(nw)
			csis[i].pWaitSemaphores = &cws[2 * i]
			csis[i].pWaitDstStageMask = &cst[2 * i]
			ctis[i].waitSemaphoreValueCount = u32(nw)
			ctis[i].pWaitSemaphoreValues = &cwv[2 * i]
		}
		if sg.sig_c > 0 {
			csv[i] = sg.sig_c
			csis[i].signalSemaphoreCount = 1
			csis[i].pSignalSemaphores = &b.csem
			ctis[i].signalSemaphoreValueCount = 1
			ctis[i].pSignalSemaphoreValues = &csv[i]
		}
	}
	r := vk.QueueSubmit(ctx.queue, u32(ns), raw_data(csis), ctx.fence)
	if r == .SUCCESS do r = vk.WaitForFences(ctx.device, 1, &ctx.fence, true, 60_000_000_000)
	if r != .SUCCESS {fmt.eprintln("prefill submission failed:", r); os.exit(1)}
	_ = vk.ResetFences(ctx.device, 1, &ctx.fence)
	b.cval += u64(n_moe)
	b.tval += u64(n_moe)
}

// Submit a command buffer on the compute queue (waiting for published cache copies) and wait for it.
moe_submit :: proc(m: ^MoeModel, cb: vk.CommandBuffer) {
	ctx := m.ctx
	cbv := cb
	si := vk.SubmitInfo{sType = .SUBMIT_INFO, commandBufferCount = 1, pCommandBuffers = &cbv}
	wstage := vk.PipelineStageFlags{.COMPUTE_SHADER}
	tsi := vk.TimelineSemaphoreSubmitInfo{sType = .TIMELINE_SEMAPHORE_SUBMIT_INFO, waitSemaphoreValueCount = 1, pWaitSemaphoreValues = &m.wait_value}
	if m.wait_value > 0 {
		si.pNext = &tsi
		si.waitSemaphoreCount = 1
		si.pWaitSemaphores = &m.xfer_sem
		si.pWaitDstStageMask = &wstage
	}
	r := vk.QueueSubmit(ctx.queue, 1, &si, ctx.fence)
	if r == .SUCCESS do r = vk.WaitForFences(ctx.device, 1, &ctx.fence, true, 60_000_000_000)
	if r != .SUCCESS {fmt.eprintln("prefill submission failed:", r); os.exit(1)}
	_ = vk.ResetFences(ctx.device, 1, &ctx.fence)
}
