package gojo

// Speculative verification & generation for LFM3 using DFlash / DFlash 2 / DSpark (-md draft.gguf)
// and Context N-gram Lookup. All verified tokens match plain greedy decoding bit-for-bit.

import "core:time"
import vk "vendor:vulkan"

SPV_COMMIT :: #load("../build/shaders/commit.spv")

// verify pass body: LFM3 over params.p_tokens[0..n) at params.p_pos, per-row argmax -> io u32 [n]
record_verify :: proc(m: ^Model, cb: vk.CommandBuffer, n: u32) {
	c := m.ctx
	a := &m.act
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
}

DSparkStats :: struct {
	n_dspark, n_lookup, n_single: int,
	acc_dspark, acc_lookup:       int,
	draft_s, verify_s:            f64,
}

// Greedy generation for LFM3 with DSpark/DFlash drafter (m.bd != nil) and optional Context N-gram Lookup.
lfm3_dspark_generate :: proc(m: ^Model, prompt: []i32, G: int, C: u32, use_lookup: bool = true) -> (out: [dynamic]i32, cycles: int, decode_s: f64, st: DSparkStats) {
	assert(m.bd != nil && len(prompt) >= 2)
	bd := m.bd
	commit_p := pipeline_create(m.ctx, "commit", SPV_COMMIT, nil, 32)

	model_reset(m)
	dflash_reset(bd)
	vk_bind_buffers(m.ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
	model_prefill(m, prompt[:len(prompt) - 1], false)

	// Last prompt token: 1-token verify produces its target features (m.act.tap row 0) + first token
	am: [MMV_T]i32
	tk := [1]i32{prompt[len(prompt) - 1]}
	model_verify(m, tk[:], am[:1])
	model_commit(m, 1)
	last := am[0]
	append(&out, last)

	// Pre-record verify command buffers (commit previous conv state + verify n tokens) for n = 1..MMV_T
	vf_cbs: [MMV_T + 1]vk.CommandBuffer
	for n in u32(1) ..= MMV_T {
		vf_cbs[n] = cmd_alloc(m.ctx)
		cmd_begin(m.ctx, vf_cbs[n], false)
		push: [27]u32
		nl: u32 = 0
		for &L in m.layers {
			if L.is_attn do continue
			push[1 + nl] = L.state_off
			push[14 + nl] = L.hist_off
			nl += 1
		}
		push[0] = nl
		cmd_dispatch(vf_cbs[n], m.ctx, commit_p, 6 * N_EMBD / 256, nl, 1, push[:])
		cmd_barrier(vf_cbs[n])
		record_verify(m, vf_cbs[n], n)
		cmd_end(vf_cbs[n])
	}

	keep_row: u32 = 0
	pending_inj_n: u32 = 1
	pending_inj_pos: u32 = m.pos - 1
	p := m.params.mapped
	ctx_toks: [dynamic]i32
	append(&ctx_toks, ..prompt)
	append(&ctx_toks, last)

	// Adaptive throughput estimators (EMA) between DSpark and Context N-gram Lookup
	ds_tok, ds_sec := 3.5, 0.0065
	lk_tok, lk_sec := f64(C + 1), 0.0042

	block_toks: [16]i32
	ds_drafts: [16]i32
	ds_confs: [16]f32
	B := int(bd.block_size)
	for i in 1 ..< B do block_toks[i] = bd.mask_token_id

	t_dec := time.tick_now()
	for len(out) < G {
		// 1. Check Context N-gram lookup
		lk := false
		lookup: [MMV_T]i32
		if use_lookup && len(ctx_toks) > 4 {
			L := len(ctx_toks)
			for j := L - 2; j >= 2; j -= 1 {
				if ctx_toks[j] == ctx_toks[L - 1] && ctx_toks[j - 1] == ctx_toks[L - 2] && ctx_toks[j - 2] == ctx_toks[L - 3] && j + int(C) < L {
					for i in 0 ..< int(C) do lookup[i] = ctx_toks[j + 1 + i]
					lk = true
					break
				}
			}
		}

		// 2. Choose drafter kind: 0=LOOKUP, 1=DSPARK
		mode := (lk && lk_tok / lk_sec > ds_tok / ds_sec) ? 0 : 1

		tc := time.tick_now()
		Cc: u32 = 0
		switch mode {
		case 0: // LOOKUP
			if pending_inj_n > 0 {
				dflash_inject_from(bd, m.acts.buf, m.act.tap, pending_inj_n, pending_inj_pos)
				pending_inj_n = 0
				vk_bind_buffers(m.ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
			}
			Cc = C
			for i in 0 ..< int(C) do (cast(^i32)&p[20 + 4 * i])^ = lookup[i]
			(cast(^u32)&p[0])^ = m.pos
			(cast(^u32)&p[4])^ = Cc + 1
			(cast(^u32)&p[8])^ = m.pos + Cc + 1
			(cast(^u32)&p[12])^ = keep_row
			(cast(^i32)&p[16])^ = last
			tv := time.tick_now()
			submit_wait(m.ctx, vf_cbs[Cc + 1])
			st.verify_s += time.duration_seconds(time.tick_since(tv))
			st.n_lookup += 1

		case 1: // DSPARK
			td := time.tick_now()
			block_toks[0] = last
			model_embed_tokens(m, block_toks[:B])
			dflash_draft_step(bd, last, m.pos, m.acts.buf, m.act.tap, pending_inj_n, pending_inj_pos, m.acts.buf, m.act.res[0], ds_drafts[:min(int(C), B)], ds_confs[:min(int(C), B)])
			pending_inj_n = 0
			st.draft_s += time.duration_seconds(time.tick_since(td))

			n_cand := B - (bd.sample_from_anchor ? 0 : 1)
			n_keep_draft := n_cand
			if bd.has_conf && bd.p_min > 0 {
				n_keep_draft = dspark_truncate_prefix(ds_confs[:n_cand], bd.p_min)
			}
			Cc = u32(min(int(C), n_keep_draft))
			vk_bind_buffers(m.ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
			for i in 0 ..< int(Cc) do (cast(^i32)&p[20 + 4 * i])^ = ds_drafts[i]
			(cast(^u32)&p[0])^ = m.pos
			(cast(^u32)&p[4])^ = Cc + 1
			(cast(^u32)&p[8])^ = m.pos + Cc + 1
			(cast(^u32)&p[12])^ = keep_row
			(cast(^i32)&p[16])^ = last
			tv := time.tick_now()
			submit_wait(m.ctx, vf_cbs[Cc + 1])
			st.verify_s += time.duration_seconds(time.tick_since(tv))
			st.n_dspark += 1
		}

		dt := time.duration_seconds(time.tick_since(tc))
		drafts := ([^]i32)(&p[20])[:max(Cc, 1)]
		res := ([^]i32)(m.io.mapped)[:Cc + 1]
		n: u32 = 0
		for n < Cc && drafts[n] == res[n] do n += 1

		if mode == 0 {
			st.acc_lookup += int(n)
			lk_tok = 0.9 * lk_tok + 0.1 * f64(n + 1)
			lk_sec = 0.9 * lk_sec + 0.1 * dt
		} else {
			st.acc_dspark += int(n)
			ds_tok = 0.9 * ds_tok + 0.1 * f64(n + 1)
			ds_sec = 0.9 * ds_sec + 0.1 * dt
		}

		for i in 0 ..< n do append(&out, drafts[i])
		append(&out, res[n])
		for i in 0 ..< n do append(&ctx_toks, drafts[i])
		append(&ctx_toks, res[n])
		pending_inj_pos = m.pos
		pending_inj_n = n + 1
		last = res[n]
		keep_row = n
		m.pos += n + 1
		cycles += 1
	}

	// Commit final chunk's conv states
	(cast(^u32)&p[12])^ = keep_row
	cb := m.work_cb
	cmd_begin(m.ctx, cb, true)
	push: [27]u32
	nl: u32 = 0
	for &L in m.layers {
		if L.is_attn do continue
		push[1 + nl] = L.state_off
		push[14 + nl] = L.hist_off
		nl += 1
	}
	push[0] = nl
	cmd_dispatch(cb, m.ctx, commit_p, 6 * N_EMBD / 256, nl, 1, push[:])
	cmd_barrier(cb)
	cmd_end(cb)
	submit_wait(m.ctx, cb)
	decode_s = time.duration_seconds(time.tick_since(t_dec))
	resize(&out, G)
	return
}
