package gojo

// PHOTON sidecar: a small chunk drafter shipped next to the GGUF (model.photon).
// LFM3's final normed hidden state is the chunk latent; the sidecar's local decoder drafts the next tokens of the
// chunk from it (one persistent megakernel dispatch), and LFM3 verifies the whole chunk in one batched pass. Only
// tokens LFM3 itself would emit are kept, so outputs are exactly LFM3's greedy outputs.

import "core:encoding/json"
import "core:fmt"
import "core:os"
import "core:slice"
import "core:time"
import vk "vendor:vulkan"

SPV_DRAFT :: #load("../build/shaders/draft_mega.spv")
SPV_COMMIT :: #load("../build/shaders/commit.spv")
DRAFT_WG :: 46 // one workgroup per SM (all must be co-resident for the grid barrier)
SC_RING :: 64

Sidecar :: struct {
	data:     []u8,
	base:     int, // byte offset of the sidecar region in the weights buffer
	tensors:  map[string][2]int,
	d, ff, heads, win, vocab: u32,
	cfg_off:  u32, // u32 index of the config table in weights
	// act regions (f32 units unless noted)
	dx0, t1, t2, dqkv, dh, dout, cand, ring, sync: u32,
	draft_p, commit_p: Pipeline,
	cycle_cbs: [MMV_T]vk.CommandBuffer, // draft-and-verify cycle per draft length C = 1..
	acc_draft, acc_lookup: int,          // emitted tokens that came from accepted drafts / lookups
	lookup_cb: vk.CommandBuffer, // same cycle without the drafter: drafts come from context n-gram lookup
	single_cb: vk.CommandBuffer, // 1-token verify cycle (plain-decode speed): used when drafting does not pay
	n_single:  int,
	adaptive:  bool,
	use_lookup: bool,
	n_lookup, n_draft: int,       // cycles of each kind (stats)
	C:        u32,
}

Sidecar_Header :: struct {
	d, ff, heads, win, vocab: u32,
	tensors: map[string][]json.Value,
}

sidecar_open :: proc(path: string) -> (sc: ^Sidecar, ok: bool) {
	data, err := os.read_entire_file_from_path(path, context.allocator)
	if err != nil {fmt.eprintln("cannot read sidecar", path); return}
	if len(data) < 12 || string(data[:8]) != "GOJOPHO1" {fmt.eprintln("not a gojo sidecar:", path); return}
	hl := int((cast(^u32)&data[8])^)
	h: Sidecar_Header
	if json.unmarshal(data[12:12 + hl], &h) != nil {fmt.eprintln("bad sidecar header"); return}
	sc = new(Sidecar)
	sc.data = data[12 + hl:]
	sc.d, sc.ff, sc.heads, sc.win, sc.vocab = h.d, h.ff, h.heads, h.win, h.vocab
	for k, v in h.tensors do sc.tensors[k] = {int(v[0].(json.Integer)), int(v[1].(json.Integer))}
	return sc, true
}

sidecar_bytes :: proc(sc: ^Sidecar) -> int {return align_up(len(sc.data), 256) + 256}

// called from load_weights (both passes): place the sidecar blob + config table in the weights buffer
sidecar_pack :: proc(m: ^Model, p: ^Packer, dry: bool) {
	sc := m.sc
	sc.base = pk_alloc(p, sidecar_bytes(sc))
	if dry do return
	for o := 0; o < len(sc.data); o += 32 << 20 {
		n := min(32 << 20, len(sc.data) - o)
		dst := uploader_alloc(p.ctx, &p.up, p.dst, sc.base + o, n)
		copy(dst, sc.data[o:][:n])
	}
	T :: proc(sc: ^Sidecar, name: string) -> int {return sc.base + sc.tensors[name][0]}
	cfg: [32]u32
	cfg[0], cfg[1], cfg[2], cfg[3], cfg[4] = sc.d, sc.ff, N_EMBD, sc.vocab, sc.win
	if g := os.get_env("GOJO_DRAFTV", context.temp_allocator); g != "" do cfg[3] = u32(atoi(g)) // timing experiments only
	mats := [7]string{"fc", "qkv", "o", "gu", "down", "out", "head"}
	for name, i in mats {
		cfg[5 + 2 * i] = u32(T(sc, fmt.tprintf("%s.qs", name)) / 16)
		cfg[6 + 2 * i] = u32(T(sc, fmt.tprintf("%s.d", name)) / 2)
	}
	norms := [6]string{"in_norm_h", "in_norm_e", "n1", "n2", "n3", "out_norm"}
	for name, i in norms do cfg[19 + i] = u32(T(sc, name) / 4)
	cfg[25] = u32(T(sc, "vocab") / 4)
	E := m.tok_embd
	cfg[26], cfg[27], cfg[28], cfg[29] = E.ql_off, E.qh_off, E.sc_off, E.d_off
	cfg_byte := sc.base + align_up(len(sc.data), 256)
	sc.cfg_off = u32(cfg_byte / 4)
	dst := uploader_alloc(p.ctx, &p.up, p.dst, cfg_byte, size_of(cfg))
	copy(dst, slice.to_bytes(cfg[:]))
}

// activation regions for the drafter (called from the activation plan)
sidecar_plan :: proc(m: ^Model, o: ^u32) {
	sc := m.sc
	A :: proc(o: ^u32, n: u32) -> u32 {r := o^; o^ += (n + 63) &~ 63; return r}
	sc.dx0 = A(o, sc.d)
	sc.t1 = A(o, sc.d)
	sc.t2 = A(o, sc.d)
	sc.dqkv = A(o, 3 * sc.d)
	sc.dh = A(o, sc.ff) * 2
	sc.dout = A(o, N_EMBD)
	sc.cand = A(o, DRAFT_WG * 2)
	sc.ring = A(o, SC_RING * 2 * sc.d / 2) * 2
	sc.sync = A(o, 64)
}

sidecar_pipelines :: proc(m: ^Model) {
	sc := m.sc
	sc.draft_p = pipeline_create(m.ctx, "draft_mega", SPV_DRAFT, nil, 32)
	sc.commit_p = pipeline_create(m.ctx, "commit", SPV_COMMIT, nil, 32)
}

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

record_commit :: proc(m: ^Model, cb: vk.CommandBuffer) {
	push: [27]u32
	nl: u32 = 0
	for &L in m.layers {
		if L.is_attn do continue
		push[1 + nl] = L.state_off
		push[14 + nl] = L.hist_off
		nl += 1
	}
	push[0] = nl
	cmd_dispatch(cb, m.ctx, m.sc.commit_p, 6 * N_EMBD / 256, nl, 1, push[:])
	cmd_barrier(cb)
}

// one spec-decode cycle, recorded once: commit previous chunk -> draft C tokens -> verify C+1 tokens
CYCLE_TS := false // GOJO_CYCLETS=C: timestamp the draft dispatch of the C-step cycle
CYCLE_TS_C: u32 = 1
record_cycle :: proc(m: ^Model, cb: vk.CommandBuffer, C: u32, with_draft := true) {
	sc := m.sc
	c := m.ctx
	cmd_begin(c, cb, false)
	record_commit(m, cb)
	if !with_draft {
		record_verify(m, cb, C + 1)
		cmd_end(cb)
		return
	}
	vk.CmdFillBuffer(cb, m.acts.buf, vk.DeviceSize(sc.sync) * 4, 256, 0)
	cmd_barrier(cb)
	ts := CYCLE_TS && C == CYCLE_TS_C
	if ts {
		vk.CmdResetQueryPool(cb, c.query_pool, 0, 2)
		vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, c.query_pool, 0)
	}
	push := [16]u32{sc.cfg_off, sc.dx0, sc.t1, sc.t2, sc.dqkv, sc.dh, sc.dout, sc.cand, sc.ring, sc.sync, m.act.xb * 2, C, m.sc_gstart, 0, 0, 0}
	cmd_dispatch(cb, c, sc.draft_p, DRAFT_WG, 1, 1, push[:])
	cmd_barrier(cb)
	if ts do vk.CmdWriteTimestamp(cb, {.BOTTOM_OF_PIPE}, c.query_pool, 1)
	record_verify(m, cb, C + 1)
	cmd_end(cb)
}

// greedy generation with sidecar drafting; returns the tokens and the number of verify cycles
// decode_s: seconds spent after the first generated token (same scope as llama.cpp's "eval time")
spec_generate :: proc(m: ^Model, prompt: []i32, G: int, C: u32) -> (out: [dynamic]i32, cycles: int, decode_s: f64) {
	assert(m.sc != nil && len(prompt) >= 2)
	model_reset(m)
	model_prefill(m, prompt[:len(prompt) - 1], false)
	// last prompt token: a 1-token verify provides its latent (row 0) and the first generated token
	am: [MMV_T]i32
	tk := [1]i32{prompt[len(prompt) - 1]}
	model_verify(m, tk[:], am[:1])
	model_commit(m, 1)
	last := am[0]
	append(&out, last)
	if m.sc_gstart != m.pos - 1 || m.sc.C != C {
		m.sc_gstart = m.pos - 1
		m.sc.C = C
		for k in 1 ..= C {
			if m.sc.cycle_cbs[k] == nil do m.sc.cycle_cbs[k] = cmd_alloc(m.ctx)
			record_cycle(m, m.sc.cycle_cbs[k], k)
		}
		if m.sc.lookup_cb == nil do m.sc.lookup_cb = cmd_alloc(m.ctx)
		if m.sc.single_cb == nil do m.sc.single_cb = cmd_alloc(m.ctx)
		record_cycle(m, m.sc.lookup_cb, C, false)
		record_cycle(m, m.sc.single_cb, 0, false)
	}
	keep_row: u32 = 0
	p := m.params.mapped
	ctx_toks: [dynamic]i32
	append(&ctx_toks, ..prompt)
	append(&ctx_toks, last)
	m.sc.n_lookup, m.sc.n_draft, m.sc.n_single, m.sc.acc_draft, m.sc.acc_lookup = 0, 0, 0, 0, 0
	t_dec := time.tick_now()
	// cycle kinds: 1..C draft-and-verify with that draft length, LOOKUP (context n-gram drafts, length C), SINGLE.
	// Policy: per-position draft acceptance a_k (decayed counts) and measured cycle time per kind give the expected
	// throughput of each draft length, (1 + sum_k a_1..a_k) / time(C); the best of that, single steps and (when the
	// context offers a match) lookup is used. Every 32 cycles a full-length draft refreshes the deeper a_k.
	LOOKUP :: 0
	SINGLE :: MMV_T
	t_kind: [MMV_T + 1]f64
	for k in 0 ..= SINGLE do t_kind[k] = 0.0038 + 0.0004 * f64(k == SINGLE ? 0 : k)
	acc_n, acc_d: [MMV_T + 1]f64
	lk_tok, lk_sec := f64(C + 1), 0.004
	for len(out) < G {
		// prompt-lookup: the most recent earlier occurrence of the last 3 tokens proposes the next C tokens
		lk := false
		lookup: [MMV_T]i32
		if m.sc.use_lookup && len(ctx_toks) > 4 {
			L := len(ctx_toks)
			for j := L - 2; j >= 2; j -= 1 {
				if ctx_toks[j] == ctx_toks[L - 1] && ctx_toks[j - 1] == ctx_toks[L - 2] && ctx_toks[j - 2] == ctx_toks[L - 3] && j + int(C) < L {
					for i in 0 ..< int(C) do lookup[i] = ctx_toks[j + 1 + i]
					lk = true
					break
				}
			}
		}
		kind := lk ? LOOKUP : int(C)
		if m.sc.adaptive {
			best := 1.0 / t_kind[SINGLE]
			kind = SINGLE
			expect, run := 1.0, 1.0
			for k in 1 ..= int(C) {
				run *= (acc_n[k] + 1) / (acc_d[k] + 2)
				expect += run
				if expect / t_kind[k] > best {best = expect / t_kind[k]; kind = k}
			}
			if lk && lk_tok / lk_sec > best do kind = LOOKUP
			if cycles % 32 == 31 do kind = int(C)
		}
		Cc: u32 = kind == SINGLE ? 0 : (kind == LOOKUP ? C : u32(kind))
		if kind == LOOKUP do for i in 0 ..< int(C) do (cast(^i32)&p[20 + 4 * i])^ = lookup[i]
		(cast(^u32)&p[0])^ = m.pos
		(cast(^u32)&p[4])^ = Cc + 1
		(cast(^u32)&p[8])^ = m.pos + Cc + 1
		(cast(^u32)&p[12])^ = keep_row
		(cast(^i32)&p[16])^ = last
		tc := time.tick_now()
		switch kind {
		case LOOKUP: submit_wait(m.ctx, m.sc.lookup_cb); m.sc.n_lookup += 1
		case SINGLE: submit_wait(m.ctx, m.sc.single_cb); m.sc.n_single += 1
		case: submit_wait(m.ctx, m.sc.cycle_cbs[kind]); m.sc.n_draft += 1
		}
		dt := time.duration_seconds(time.tick_since(tc))
		drafts := ([^]i32)(&p[20])[:max(Cc, 1)]
		res := ([^]i32)(m.io.mapped)[:Cc + 1]
		n: u32 = 0
		for n < Cc && drafts[n] == res[n] do n += 1
		if kind == LOOKUP {
			m.sc.acc_lookup += int(n)
			lk_tok = 0.9 * lk_tok + 0.1 * f64(n + 1)
			lk_sec = 0.9 * lk_sec + 0.1 * dt
		} else {
			t_kind[kind] = 0.9 * t_kind[kind] + 0.1 * dt
			if kind != SINGLE {
				m.sc.acc_draft += int(n)
				for k in 1 ..= int(C) {acc_n[k] *= 0.98; acc_d[k] *= 0.98}
				for k in 1 ..= min(int(n) + 1, int(Cc)) do acc_d[k] += 1
				for k in 1 ..= int(n) do acc_n[k] += 1
			}
		}
		for i in 0 ..< n do append(&out, drafts[i])
		append(&out, res[n])
		for i in 0 ..< n do append(&ctx_toks, drafts[i])
		append(&ctx_toks, res[n])
		last = res[n]
		keep_row = n
		m.pos += n + 1
		cycles += 1
	}
	if CYCLE_TS {
		tsv: [2]u64
		qr := vk.GetQueryPoolResults(m.ctx.device, m.ctx.query_pool, 0, 2, 16, &tsv[0], 8, {._64})
		if qr != .SUCCESS do fmt.eprintfln("draft kernel (C=%d): no cycle of that length ran", CYCLE_TS_C)
		else do fmt.eprintfln("draft kernel (C=%d, last cycle of that length): %.3f ms", CYCLE_TS_C, f64(tsv[1] - tsv[0]) * m.ctx.timestamp_ns * 1e-6)
	}
	if os.get_env("GOJO_SPECSTATS", context.temp_allocator) != "" {
		fmt.eprintf("cycle ms: single %.2f", t_kind[SINGLE] * 1e3)
		for k in 1 ..= int(C) do fmt.eprintf(" | C=%d %.2f (a_%d %.2f)", k, t_kind[k] * 1e3, k, (acc_n[k] + 1) / (acc_d[k] + 2))
		fmt.eprintln()
	}
	// the final chunk's conv states are committed at the start of the next cycle; do it now
	(cast(^u32)&p[12])^ = keep_row
	cb := m.work_cb
	cmd_begin(m.ctx, cb, true)
	record_commit(m, cb)
	cmd_end(cb)
	submit_wait(m.ctx, cb)
	decode_s = time.duration_seconds(time.tick_since(t_dec))
	resize(&out, G)
	return
}

DSparkStats :: struct {
	n_dspark, n_photon, n_lookup, n_single: int,
	acc_dspark, acc_photon, acc_lookup:     int,
	draft_s, verify_s:                      f64,
}

// Greedy generation for LFM3 with DSpark/DFlash drafter (m.bd != nil) and optional PHOTON sidecar (m.sc != nil).
// When both m.bd and m.sc are loaded, adaptively routes each cycle between Context N-gram Lookup,
// DSpark, PHOTON sidecar, and Single-token verify based on rolling throughput (accepted_tokens / cycle_s).
lfm3_dspark_generate :: proc(m: ^Model, prompt: []i32, G: int, C: u32, use_lookup: bool = true) -> (out: [dynamic]i32, cycles: int, decode_s: f64, st: DSparkStats) {
	assert(m.bd != nil && len(prompt) >= 2)
	bd := m.bd
	has_sc := m.sc != nil
	commit_p := has_sc ? m.sc.commit_p : pipeline_create(m.ctx, "commit", SPV_COMMIT, nil, 32)

	model_reset(m)
	dflash_reset(bd)
	vk_bind_buffers(m.ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
	model_prefill(m, prompt[:len(prompt) - 1], false)

	// Last prompt token: 1-token verify produces its target features (m.act.tap row 0) + final latent (m.act.xb row 0) + first token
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
		// record commit using commit_p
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
	if has_sc {
		m.sc_gstart = m.pos - 1
		m.sc.C = C
		for k in 1 ..= C {
			if m.sc.cycle_cbs[k] == nil do m.sc.cycle_cbs[k] = cmd_alloc(m.ctx)
			record_cycle(m, m.sc.cycle_cbs[k], k)
		}
	}

	keep_row: u32 = 0
	pending_inj_n: u32 = 1
	pending_inj_pos: u32 = m.pos - 1
	p := m.params.mapped
	ctx_toks: [dynamic]i32
	append(&ctx_toks, ..prompt)
	append(&ctx_toks, last)

	// Adaptive throughput estimators (EMA)
	ds_tok, ds_sec := 3.5, 0.0065
	ph_tok, ph_sec := 2.4, 0.0046
	lk_tok, lk_sec := f64(C + 1), 0.0042
	sg_sec := 0.0040
	ph_acc_n, ph_acc_d: [MMV_T + 1]f64
	ph_t: [MMV_T + 1]f64
	for k in 1 ..= MMV_T do ph_t[k] = 0.0038 + 0.0004 * f64(k)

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

		// 2. Choose drafter kind: 0=LOOKUP, 1=DSPARK, 2=PHOTON, 3=SINGLE
		mode := 1 // DSPARK
		ph_k := int(C)
		if !has_sc {
			if lk && lk_tok / lk_sec > ds_tok / ds_sec do mode = 0
		} else {
			best := ds_tok / ds_sec
			mode = 1
			// Best PHOTON length
			expect, run := 1.0, 1.0
			for k in 1 ..= int(C) {
				run *= (ph_acc_n[k] + 1) / (ph_acc_d[k] + 2)
				expect += run
				if expect / ph_t[k] > best {
					best = expect / ph_t[k]
					mode = 2
					ph_k = k
				}
			}
			if 1.0 / sg_sec > best {best = 1.0 / sg_sec; mode = 3}
			if lk && lk_tok / lk_sec > best do mode = 0
			// Periodic exploration so adaptive mode tracks regime shifts
			if cycles % 24 == 11 do mode = 1
			else if cycles % 24 == 23 {mode = 2; ph_k = int(C)}
		}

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

		case 2: // PHOTON sidecar
			if pending_inj_n > 0 {
				dflash_inject_from(bd, m.acts.buf, m.act.tap, pending_inj_n, pending_inj_pos)
				pending_inj_n = 0
				vk_bind_buffers(m.ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
			}
			Cc = u32(ph_k)
			(cast(^u32)&p[0])^ = m.pos
			(cast(^u32)&p[4])^ = Cc + 1
			(cast(^u32)&p[8])^ = m.pos + Cc + 1
			(cast(^u32)&p[12])^ = keep_row
			(cast(^i32)&p[16])^ = last
			tv := time.tick_now()
			submit_wait(m.ctx, m.sc.cycle_cbs[ph_k])
			st.verify_s += time.duration_seconds(time.tick_since(tv))
			st.n_photon += 1

		case 3: // SINGLE
			if pending_inj_n > 0 {
				dflash_inject_from(bd, m.acts.buf, m.act.tap, pending_inj_n, pending_inj_pos)
				pending_inj_n = 0
				vk_bind_buffers(m.ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
			}
			Cc = 0
			(cast(^u32)&p[0])^ = m.pos
			(cast(^u32)&p[4])^ = 1
			(cast(^u32)&p[8])^ = m.pos + 1
			(cast(^u32)&p[12])^ = keep_row
			(cast(^i32)&p[16])^ = last
			tv := time.tick_now()
			submit_wait(m.ctx, vf_cbs[1])
			st.verify_s += time.duration_seconds(time.tick_since(tv))
			st.n_single += 1
		}

		dt := time.duration_seconds(time.tick_since(tc))
		drafts := ([^]i32)(&p[20])[:max(Cc, 1)]
		res := ([^]i32)(m.io.mapped)[:Cc + 1]
		n: u32 = 0
		for n < Cc && drafts[n] == res[n] do n += 1

		switch mode {
		case 0:
			st.acc_lookup += int(n)
			lk_tok = 0.9 * lk_tok + 0.1 * f64(n + 1)
			lk_sec = 0.9 * lk_sec + 0.1 * dt
		case 1:
			st.acc_dspark += int(n)
			ds_tok = 0.9 * ds_tok + 0.1 * f64(n + 1)
			ds_sec = 0.9 * ds_sec + 0.1 * dt
		case 2:
			st.acc_photon += int(n)
			ph_t[ph_k] = 0.9 * ph_t[ph_k] + 0.1 * dt
			ph_tok = 0.9 * ph_tok + 0.1 * f64(n + 1)
			ph_sec = 0.9 * ph_sec + 0.1 * dt
			for k in 1 ..= int(C) {ph_acc_n[k] *= 0.98; ph_acc_d[k] *= 0.98}
			for k in 1 ..= min(int(n) + 1, int(Cc)) do ph_acc_d[k] += 1
			for k in 1 ..= int(n) do ph_acc_n[k] += 1
		case 3:
			sg_sec = 0.9 * sg_sec + 0.1 * dt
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
