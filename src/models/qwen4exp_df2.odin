package gojo_models

// DFlash 2 speculative decoding for qwen4exp (-md dflash2-*.gguf; both `gojo gen` and `gojo serve`).
//
// The drafter (a MuseDFlash2: 5 small layers, a dynamic 2-tap conv around each sublayer, a pairwise path selector)
// reads the target's hidden states at dflash.target_layers. qwen4exp's residual is 4 hyper-connection streams: a tap
// is the mean of the 4 streams after the layer (shaders/qwen4exp_tap.comp, recorded by the trunk step and the batched
// prefill only when a drafter is loaded). A draft cycle is one submit on the drafter's own descriptor set (desc_set2):
// inject the accepted taps, run the 8-token block (anchor + 7 masks, embeddings from the target's token table), then
// the TARGET's output head over rows 1 .. 7 (qx_mv on the target's set), then the GPU selector walk -> up to 7 draft ids.
// One trunk step of T = 1 + drafts tokens verifies them (greedy: lossless).

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strings"
import "core:time"
import vk "vendor:vulkan"
import core "../core"

SPV_DFLASH_ATTN_CAUSAL :: #load("../../build/shaders/dflash_attn_causal.spv")

QX_DF2_EMB_OFF :: 64 // f32 offset of the staged block embeddings inside df.io (words 0 .. B hold the selector's answer)
QX_DF2_INJ_ROWS :: 128 // taps one inject submit takes
QX_DF2_SKIP_MAX :: 16
QX_DF2_PMIN_DEFAULT :: 0.9 // a verify token costs ~40% of a plain step on this engine: only confident drafts pay
QX_DF2_VOCAB_DEFAULT :: 32768 // token ids the drafter's head scores (lossless: drafts are verified; GOJO_DF2_VOCAB=0: all)

QxDF2 :: struct {
	df:           MuseDFlash2,
	cb:           vk.CommandBuffer, // draft (+ fused inject) / inject command buffer
	p_attn_c:     core.Pipeline,
	causal:       bool,
	mask_row:     []f32, // embedding of the mask token
	pending:      int, // accepted rows of the last verify step whose taps the drafter has not seen
	stash:        int, // older rows whose taps wait in the drafter's tap buffer (cycles that skipped the drafter)
	miss, skip_left: int, // consecutive cycles that drafted nothing; cycles left before the drafter runs again
	no_gate:      bool, // GOJO_DF2_GATE=0: run the drafter every cycle
	draft_limit:  int,
	// serve: tokens already verified but not yet returned
	q_toks:       [32]i32,
	q_head, q_len: int,
	q_expect_in:  i32,
	snap_pos:     u32,
	dbg:          int,
	prof_at, prof_calls: int, // GOJO_PROF_DRAFT
	uniq_sum, pick_sum: int, // routed experts: unique / picked over the multi-token verify steps
	dvocab:       u32, // token ids the drafter's output head scores (GOJO_DF2_VOCAB; 0 / >= n_vocab: all)
	// stats
	t_draft, t_verify, t_step, t_argmax: f64,
	steps, drafted, accepted: int,
	acc_pos:      [QX_TMAX]int,
}

// Target-layer taps of a DFlash 2 GGUF (nil when `path` is not a dflash drafter).
qx_df2_peek :: proc(path: string) -> (taps: [dynamic]int, size: int, ok: bool) {
	if path == "" do return
	g, gok := core.gguf_open(path)
	if !gok do return
	defer core.gguf_close(&g)
	arch, is_s := g.kv["general.architecture"].(string)
	if !is_s || arch != "dflash" do return
	if tv, has := g.kv["dflash.target_layers"]; has {
		if arr, is_arr := tv.([]core.GGUF_Value); is_arr do for v in arr do append(&taps, int(core.gv_int(v)))
	}
	if fi, err := os.stat(path, context.temp_allocator); err == nil do size = int(fi.size)
	ok = len(taps) > 0
	return
}

// Load the drafter once the trunk is up (the trunk reserved m.reserve for it).
qx_df2_attach :: proc(m: ^QxModel, path: string, p_min_arg: f32, limit: int) -> bool {
	p_min := p_min_arg < 0 ? QX_DF2_PMIN_DEFAULT : p_min_arg
	q := new(QxDF2)
	df := &q.df
	if !muse_dflash2_load(df, m.ctx, path, m.n_ctx, u32(m.n_vocab), p_min, QX_DF2_INJ_ROWS) {free(q); return false}
	fail :: proc(q: ^QxDF2, msg: string) -> bool {
		fmt.eprintln("dflash2:", msg)
		muse_dflash2_destroy(&q.df)
		free(q)
		return false
	}
	if int(df.n_embd) != QX_E do return fail(q, "embedding width differs from the target's")
	if !df.use_gpu_sel do return fail(q, "needs the GPU selector (Q8_0 / BF16 selector tables, top-k <= 32)")
	if df.block_size > QX_TMAX do return fail(q, fmt.tprintf("block size %d exceeds %d verify rows", df.block_size, QX_TMAX))
	if len(df.target_layers) != len(m.tap_after) do return fail(q, "tap layers differ from the loaded trunk's")
	if t := core.gguf_tensor(&df.gguf, "selector_predecessor.weight"); t == nil || int(t.dims[1]) != m.n_vocab {
		return fail(q, "selector vocabulary differs from the target's")
	}
	q.causal = true
	if v, has := df.gguf.kv["dflash.attention.causal"]; has {
		if b, is_b := v.(bool); is_b do q.causal = b
	}
	if v := os.get_env("GOJO_DF2_CAUSAL", context.temp_allocator); v != "" do q.causal = v != "0"
	if q.causal do q.p_attn_c = core.pipeline_create(m.ctx, "df2_attn_causal", SPV_DFLASH_ATTN_CAUSAL)
	core.vk_bind_buffers_set(m.ctx, m.ctx.desc_set2, {&df.weights, &df.acts, &df.kvbuf, &df.params, &df.io})
	q.cb = core.cmd_alloc(m.ctx)
	q.mask_row = make([]f32, QX_E)
	qx_emb_row(m, df.mask_token_id, raw_data(q.mask_row))
	q.dvocab = u32(m.n_vocab)
	dv := QX_DF2_VOCAB_DEFAULT
	if v := os.get_env("GOJO_DF2_VOCAB", context.temp_allocator); v != "" do dv = core.atoi(v)
	if dv >= 4096 && dv < m.n_vocab do q.dvocab = u32(dv) &~ 63
	q.no_gate = os.get_env("GOJO_DF2_GATE", context.temp_allocator) == "0"
	if v := os.get_env("GOJO_PROF_DRAFT", context.temp_allocator); v != "" do q.prof_at = core.atoi(v)
	q.draft_limit = limit > 0 ? min(limit, int(df.block_size) - 1) : int(df.block_size) - 1
	m.df = q
	if os.get_env("GOJO_DF2_SELFTEST", context.temp_allocator) != "" do qx_df2_selftest(m)
	if os.get_env("GOJO_DF2_DBG", context.temp_allocator) != "" {
		fmt.eprintfln("dflash2 dbg: mask %d rope_base %.0f eps %g hd %d heads %d/%d ff %d kv_cap %d conv_group %d rank %d topk %d mask_row[0..3] %v", df.mask_token_id, df.rope_base, df.eps, df.hd, df.n_head, df.n_kv, df.n_ff, df.kv_cap, df.conv_group_size, df.selector_rank, df.selector_top_k, q.mask_row[:4])
	}
	fmt.eprintfln("dflash2: block %d, taps after layers %v (tap mode %d), %s block attention, window %d, p_min %.2f", df.block_size, m.tap_after[:], m.tap_mode, q.causal ? "causal" : "non-causal", df.swa_win, p_min)
	return true
}

qx_df2_destroy :: proc(m: ^QxModel) {
	if m.df == nil do return
	muse_dflash2_destroy(&m.df.df)
	delete(m.df.mask_row)
	free(m.df)
	m.df = nil
}

qx_df2_reset :: proc(m: ^QxModel) {
	if m.df == nil do return
	m.df.df.ctx_pos = 0
	m.df.pending = 0
	m.df.stash, m.df.miss, m.df.skip_left = 0, 0, 0
	m.df.q_head, m.df.q_len = 0, 0
}

// Copy M tap rows (from row r0 of the target's tap region) into the drafter's tap buffer.
@(private = "file")
qx_df2_copy_taps :: proc(m: ^QxModel, cb: vk.CommandBuffer, r0, M: u32, d0: u32 = 0) {
	df := &m.df.df
	if os.get_env("GOJO_DF2_ABL", context.temp_allocator) == "1" {
		vk.CmdFillBuffer(cb, df.acts.buf, vk.DeviceSize(df.a_tap + d0 * u32(len(m.tap_after) * QX_E)) * 4, vk.DeviceSize(M * u32(len(m.tap_after) * QX_E)) * 4, 0)
		return
	}
	w := u32(len(m.tap_after) * QX_E)
	reg := vk.BufferCopy{srcOffset = vk.DeviceSize(m.act.tap + r0 * w) * 4, dstOffset = vk.DeviceSize(df.a_tap + d0 * w) * 4, size = vk.DeviceSize(M * w) * 4}
	vk.CmdCopyBuffer(cb, m.acts.buf, df.acts.buf, 1, &reg)
}

@(private = "file")
qx_df2_xfer_barrier :: proc(cb: vk.CommandBuffer) {
	b := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.SHADER_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &b, 0, nil, 0, nil)
}

// The tap rows 0 .. n - 1 of the last trunk step / prefill ubatch hold the hidden states of positions abs0 .. abs0 + n - 1;
// feed those inside the drafter's attention window (ending at end_abs) to it.
qx_df2_inject :: proc(m: ^QxModel, abs0, n, end_abs: u32) {
	q := m.df
	df := &q.df
	W := df.swa_win > 0 ? df.swa_win + df.block_size : max(u32)
	lo := end_abs > W ? end_abs - W : 0
	t0 := lo > abs0 ? lo - abs0 : 0
	if t0 >= n do return
	df.ctx_pos = abs0 + t0
	c := m.ctx
	for r := t0; r < n; r += df.inj_rows {
		M := min(df.inj_rows, n - r)
		pw := ([^]u32)(df.params.mapped)
		pw[0], pw[1], pw[2], pw[3] = df.ctx_pos, M, df.ctx_pos + M, 0
		cb := q.cb
		core.cmd_begin(c, cb, true)
		vk.CmdBindDescriptorSets(cb, .COMPUTE, c.pipe_layout, 0, 1, &c.desc_set2, 0, nil)
		qx_df2_copy_taps(m, cb, r, M)
		qx_df2_xfer_barrier(cb)
		df2_record_inject_body(df, cb, M)
		core.cmd_end(cb)
		core.submit_wait(c, cb)
		if os.get_env("GOJO_DF2_DBG", context.temp_allocator) != "" && r == t0 {
			// debug: tap statistics of the rows just injected (the staging copy stays in df.acts[a_tap ..])
			core.cmd_begin(c, cb, true)
			w := len(m.tap_after) * QX_E
			reg := vk.BufferCopy{srcOffset = vk.DeviceSize(df.a_tap) * 4, dstOffset = 0, size = vk.DeviceSize(min(int(M), 4) * w * 4)}
			vk.CmdCopyBuffer(cb, df.acts.buf, df.io.buf, 1, &reg)
			hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
			vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
			core.cmd_end(cb)
			core.submit_wait(c, cb)
			f := ([^]f32)(df.io.mapped)
			for row in 0 ..< min(int(M), 4) do for k in 0 ..< len(m.tap_after) {
				sa, mx := 0.0, 0.0
				for i in 0 ..< QX_E {v := f64(f[row * w + k * QX_E + i]); sa += abs(v); mx = max(mx, abs(v))}
				fmt.eprintfln("tap row %d k %d (layer %d): mean|x| %.4f max|x| %.2f first %.3f %.3f %.3f", row, k, m.tap_after[k], sa / f64(QX_E), mx, f[row * w + k * QX_E], f[row * w + k * QX_E + 1], f[row * w + k * QX_E + 2])
			}
		}
		df.ctx_pos += M
	}
}


// Cycles that skip the drafter keep its inputs: copy the `rows` tap rows of the last trunk step into the drafter's tap
// buffer behind the rows already stashed (the next draft cycle injects them all in one pass).
@(private = "file")
qx_df2_stash_rows :: proc(m: ^QxModel, rows: int) {
	q := m.df
	if rows <= 0 do return
	c := m.ctx
	cb := q.cb
	core.cmd_begin(c, cb, true)
	qx_df2_copy_taps(m, cb, 0, u32(rows), u32(q.stash))
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.TRANSFER_READ, .SHADER_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.TRANSFER, .COMPUTE_SHADER}, {}, 1, &hb, 0, nil, 0, nil)
	core.cmd_end(cb)
	core.submit_wait(c, cb)
	q.stash += rows
}

// Drafts for the next verify step after `anchor`: runs the drafter unless the last cycles drafted nothing (a skipped
// cycle is a plain T = 1 step; its taps wait in the stash). The first empty cycle skips nothing; the retry gap then grows by one per empty cycle, up to QX_DF2_SKIP_MAX.
qx_df2_next_drafts :: proc(m: ^QxModel, anchor: i32, buf: []i32) -> int {
	q := m.df
	if !q.no_gate && q.skip_left > 0 && q.stash + q.pending < QX_DF2_INJ_ROWS - 16 {
		q.skip_left -= 1
		qx_df2_stash_rows(m, q.pending)
		q.pending = 0
		return 0
	}
	td := time.tick_now()
	k := qx_df2_draft(m, q.pending, anchor, buf)
	q.t_draft += time.duration_seconds(time.tick_since(td))
	q.pending, q.stash = 0, 0
	if k == 0 {
		q.miss += 1
		q.skip_left = min(q.miss - 1, QX_DF2_SKIP_MAX)
	} else {
		q.miss, q.skip_left = 0, 0
	}
	return k
}

// One draft cycle: inject the n_inj pending taps (rows 0 .. n_inj - 1), draft after `anchor`. Returns the draft count.
qx_df2_draft :: proc(m: ^QxModel, n_cur: int, anchor: i32, out: []i32) -> (n_out: int) {
	q := m.df
	n_inj := q.stash + n_cur // the stashed rows first, then the last step's accepted rows (still in the trunk's tap region)
	df := &q.df
	c := m.ctx
	a := &m.act
	fs := m.fs
	B := df.block_size
	V := q.dvocab // the drafter's head covers the first dvocab (most frequent) token ids: drafts only need likely candidates
	M_lm := B - 1
	E := df.n_embd
	if df.ctx_pos + u32(n_inj) != m.pos do fmt.eprintfln("dflash2: drafter context %d + %d pending rows != target position %d", df.ctx_pos, n_inj, m.pos)

	// block embeddings: anchor, then the mask token, staged in df.io (host) and copied in the command buffer
	emb := ([^]f32)(df.io.mapped)[QX_DF2_EMB_OFF:]
	qx_emb_row(m, anchor, emb)
	for r in 1 ..< int(B) do copy(emb[r * int(E):][:E], q.mask_row)

	pw := ([^]u32)(df.params.mapped)
	if n_inj > 0 {
		pw[0], pw[1], pw[2], pw[3] = df.ctx_pos, u32(n_inj), df.ctx_pos + u32(n_inj), 0
	} else {
		pw[0], pw[1], pw[2], pw[3] = df.ctx_pos, B, df.ctx_pos + B, 0
	}

	cb := q.cb
	// GOJO_PROF_DRAFT=N: per-dispatch GPU timestamps of the N-th draft cycle (the shared profiler, reported after the submit)
	q.prof_calls += 1
	prof_now := q.prof_at > 0 && q.prof_calls == q.prof_at
	prof_saved := core.prof.enabled
	core.prof.enabled = false
	defer core.prof.enabled = prof_saved
	core.cmd_begin(c, cb, true)
	if prof_now {
		vk.CmdResetQueryPool(cb, c.query_pool, 0, 1024)
		vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, c.query_pool, 0)
		core.prof.names[0] = "start"
		core.prof.n = 1
		core.prof.enabled = true
	}
	vk.CmdBindDescriptorSets(cb, .COMPUTE, c.pipe_layout, 0, 1, &c.desc_set2, 0, nil)
	eb := vk.BufferCopy{srcOffset = vk.DeviceSize(QX_DF2_EMB_OFF) * 4, dstOffset = vk.DeviceSize(df.a_x) * 4, size = vk.DeviceSize(B * E) * 4}
	vk.CmdCopyBuffer(cb, df.io.buf, df.acts.buf, 1, &eb)
	if n_cur > 0 do qx_df2_copy_taps(m, cb, 0, u32(n_cur), u32(q.stash))
	qx_df2_xfer_barrier(cb)
	if n_inj > 0 {
		df2_record_inject_body(df, cb, u32(n_inj))
		df.ctx_pos += u32(n_inj)
		// the block's header (position / counts) replaces the inject's, on the GPU: one submit
		hdr := [4]u32{df.ctx_pos, B, df.ctx_pos + B, 0}
		b1 := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.SHADER_READ, .SHADER_WRITE}, dstAccessMask = {.TRANSFER_WRITE}}
		vk.CmdPipelineBarrier(cb, {.COMPUTE_SHADER}, {.TRANSFER}, {}, 1, &b1, 0, nil, 0, nil)
		vk.CmdUpdateBuffer(cb, df.params.buf, 0, 16, &hdr[0])
		qx_df2_xfer_barrier(cb)
	}

	// 5 layers: dynamic grouped conv + block attention (context window + the block)
	s_start: u32 = (df.swa_win > 0 && df.ctx_pos > df.swa_win) ? (df.ctx_pos - df.swa_win) : 0
	attn := q.causal ? q.p_attn_c : df.p_dattn
	for il in 0 ..< st_nl(int(df.n_layer)) {
		L := &df.layers[il]
		df2_rmsnorm(df, cb, df.a_x, df.a_xn, L.attn_norm, E, B)
		df2_mat_prep(df, cb, df.a_xn, E, B, L.attn_conv_proj)
		df2_mat(df, cb, L.attn_conv_proj, df.a_xn, df.a_dyn, B)
		core.cmd_barrier(cb)
		df2_dyn_conv(df, cb, df.a_xn, df.a_op, L.attn_conv_base, df.a_dyn, B, 0)

		df2_mat_prep(df, cb, df.a_op, E, B, L.wq, L.wk, L.wv)
		df2_mat(df, cb, L.wq, df.a_op, df.a_q, B)
		df2_mat(df, cb, L.wk, df.a_op, df.a_bk, B)
		df2_mat(df, cb, L.wv, df.a_op, df.a_bv, B)
		core.cmd_barrier(cb)

		pq := [12]u32{4, df.a_q, 0, 0, L.q_norm, 0xFFFFFFFF, df.n_head, 0, df.hd, 1, core.f32w(df.rope_base), core.f32w(df.eps)}
		core.cmd_dispatch(cb, c, df.p_gops, df.n_head, B, 1, pq[:])
		pk := [12]u32{4, df.a_bk, 0, 0, L.k_norm, 0xFFFFFFFF, df.n_kv, 0, df.hd, 1, core.f32w(df.rope_base), core.f32w(df.eps)}
		core.cmd_dispatch(cb, c, df.p_gops, df.n_kv, B, 1, pk[:])
		core.cmd_barrier(cb)

		pa := [14]u32{
			df.a_q, df.a_bk, df.a_bv, L.ck_off, L.cv_off, df.a_mid,
			df.n_head, df.n_kv, df.hd, df.ctx_pos, B, df.kv_cap,
			core.f32w(1.0 / math.sqrt(f32(df.hd))), s_start,
		}
		core.cmd_dispatch(cb, c, attn, df.n_head, (B + 3) / 4, 1, pa[:])
		core.cmd_barrier(cb)

		df2_mat_prep(df, cb, df.a_mid, df.n_head * df.hd, B, L.wo)
		df2_mat(df, cb, L.wo, df.a_mid, df.a_op, B)
		core.cmd_barrier(cb)
		df2_dyn_conv(df, cb, df.a_op, df.a_xn, L.attn_conv_base, df.a_dyn, B, 1)
		padd := [12]u32{1, df.a_x, df.a_xn, df.a_x, 0xFFFFFFFF, 0xFFFFFFFF, B * E, 0, 0, 0, core.f32w(1.0), 0}
		core.cmd_dispatch(cb, c, df.p_gops, (B * E + 255) / 256, 1, 1, padd[:])
		core.cmd_barrier(cb)

		df2_rmsnorm(df, cb, df.a_x, df.a_xn, L.ffn_norm, E, B)
		df2_mat_prep(df, cb, df.a_xn, E, B, L.ffn_conv_proj)
		df2_mat(df, cb, L.ffn_conv_proj, df.a_xn, df.a_dyn, B)
		core.cmd_barrier(cb)
		df2_dyn_conv(df, cb, df.a_xn, df.a_op, L.ffn_conv_base, df.a_dyn, B, 0)

		df2_mat_prep(df, cb, df.a_op, E, B, L.ffn_gate, L.ffn_up)
		df2_mat(df, cb, L.ffn_gate, df.a_op, df.a_fg, B)
		df2_mat(df, cb, L.ffn_up, df.a_op, df.a_fu, B)
		core.cmd_barrier(cb)
		pact := [12]u32{2, df.a_fg, df.a_fu, df.a_fh, 0xFFFFFFFF, 0xFFFFFFFF, df.n_ff, 0, 0, 0, 0, 0}
		core.cmd_dispatch(cb, c, df.p_gops, (df.n_ff + 255) / 256, B, 1, pact[:])
		core.cmd_barrier(cb)

		df2_mat_prep(df, cb, df.a_fh, df.n_ff, B, L.ffn_down)
		df2_mat(df, cb, L.ffn_down, df.a_fh, df.a_op, B)
		core.cmd_barrier(cb)
		df2_dyn_conv(df, cb, df.a_op, df.a_xn, L.ffn_conv_base, df.a_dyn, B, 1)
		core.cmd_dispatch(cb, c, df.p_gops, (B * E + 255) / 256, 1, 1, padd[:])
		core.cmd_barrier(cb)
	}

	// final norm, selector hidden state
	df2_rmsnorm(df, cb, df.a_x, df.a_xn, df.output_norm, E, B)
	df2_mat_prep(df, cb, df.a_xn, E, B, df.sel_hidden)
	df2_mat(df, cb, df.sel_hidden, df.a_xn, df.a_gate, B)
	core.cmd_barrier(cb)

	// the TARGET's output head over rows 1 .. B - 1: rows -> the trunk's activation frames, qx_mv, logits back
	{
		regs: [QX_TMAX]vk.BufferCopy
		for t in 0 ..< M_lm do regs[t] = {srcOffset = vk.DeviceSize(df.a_xn + (t + 1) * E) * 4, dstOffset = vk.DeviceSize(a.mixed + t * fs) * 4, size = vk.DeviceSize(E) * 4}
		vk.CmdCopyBuffer(cb, df.acts.buf, m.acts.buf, M_lm, &regs[0])
		qx_df2_xfer_barrier(cb)
		vk.CmdBindDescriptorSets(cb, .COMPUTE, c.pipe_layout, 0, 1, &c.desc_set, 0, nil)
		Wd := m.output
		Wd.N = V
		qx_mv(m, cb, Wd, QX_MV_MODE_DENSE, a.mixed, a.logits, nt = M_lm, in_cs = fs, out_cs = fs)
		core.cmd_barrier(cb)
		for t in 0 ..< M_lm do regs[t] = {srcOffset = vk.DeviceSize(a.logits + t * fs) * 4, dstOffset = vk.DeviceSize(df.a_logits + t * V) * 4, size = vk.DeviceSize(V) * 4}
		vk.CmdCopyBuffer(cb, m.acts.buf, df.acts.buf, M_lm, &regs[0])
		qx_df2_xfer_barrier(cb)
		vk.CmdBindDescriptorSets(cb, .COMPUTE, c.pipe_layout, 0, 1, &c.desc_set2, 0, nil)
	}

	// GPU selector walk
	pc_s := [17]u32{
		df.sel_type == .BF16 ? 0x100 : 0, df.a_logits, df.a_gate, df.a_sel_cand,
		V, B, df.selector_rank, df.selector_top_k,
		u32(df.sel_prev_bda), u32(df.sel_prev_bda >> 32),
		u32(df.sel_next_bda), u32(df.sel_next_bda >> 32),
		u32(anchor),
		core.f32w(df.logit_scale), core.f32w(df.final_softcap), core.f32w(df.p_min),
		df.sel_slices,
	}
	core.cmd_dispatch(cb, c, df.p_sel, df.sel_slices, M_lm, 1, pc_s[:])
	core.cmd_barrier(cb)
	pc_s[0] |= 1
	core.cmd_dispatch(cb, c, df.p_sel, 1, 1, 1, pc_s[:])
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.SHADER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.COMPUTE_SHADER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	core.cmd_end(cb)
	core.submit_wait(c, cb)
	if prof_now {
		core.prof.enabled = false
		fmt.eprintln("draft cycle profile:")
		qx_prof_report(m)
	}
	if q.dbg > 0 {
		// debug: top-1 / top-3 of the first drafter logits rows (the target head over the drafter's block output)
		core.cmd_begin(c, cb, true)
		reg := vk.BufferCopy{srcOffset = vk.DeviceSize(df.a_logits) * 4, dstOffset = 4096 * 4, size = vk.DeviceSize(M_lm * V) * 4 / 7 * 3}
		vk.CmdCopyBuffer(cb, df.acts.buf, df.io.buf, 1, &reg)
		hb2 := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb2, 0, nil, 0, nil)
		core.cmd_end(cb)
		raw0 := slice.reinterpret([]u32, df.io.mapped[:int(B) * 4])
		sel := [8]u32{}
		copy(sel[:], raw0)
		core.submit_wait(c, cb)
		lg := ([^]f32)(df.io.mapped)[4096:]
		fmt.eprint("drafter logits top3 rows 1..3:")
		for r in 0 ..< 3 {
			row := lg[r * int(V):][:V]
			t0, t1, t2 := 0, 0, 0
			for i in 0 ..< int(V) {
				if row[i] > row[t0] {t2 = t1; t1 = t0; t0 = i} else if t1 == t0 || row[i] > row[t1] {t2 = t1; t1 = i} else if t2 == t0 || t2 == t1 || row[i] > row[t2] {t2 = i}
			}
			fmt.eprintf(" [%d %.1f | %d %.1f | %d %.1f]", t0, row[t0], t1, row[t1], t2, row[t2])
		}
		fmt.eprintln()
		raw0w := slice.reinterpret([]u32, df.io.mapped[:int(B) * 4])
		copy(raw0w, sel[:B])
	}
	raw := slice.reinterpret([]u32, df.io.mapped[:int(B) * 4])
	n_out = min(int(raw[0]), int(M_lm), len(out))
	for i in 0 ..< n_out do out[i] = i32(raw[1 + i])
	return
}

// One verified cycle: draft after x, verify with one trunk step, commit. Returns (tokens accepted incl. the bonus: the
// drafts that matched, then the target's own next token), via `out`.
@(private = "file")
qx_df2_cycle :: proc(m: ^QxModel, x: i32, drafts: []i32, accepted: ^[dynamic]i32) -> (bonus: i32) {
	q := m.df
	toks: [QX_TMAX]i32
	toks[0] = x
	n := 1
	for d in drafts {
		if int(m.pos) + n >= int(m.n_ctx) do break
		toks[n] = d
		n += 1
	}
	T := n
	ts0 := time.tick_now()
	L := qx_step(m, toks[:T])
	q.t_step += time.duration_seconds(time.tick_since(ts0))
	if T >= 2 {
		// routed-expert overlap of the verify tokens (what an expert-grouped kernel could share): unique ids / picks
		io := ([^]u32)(m.io.mapped)
		for li in 0 ..< m.n_layer {
			seen: [64]u32
			ns := 0
			for t in 0 ..< T do for k in 0 ..< QX_TOPK {
				id := io[int(qx_mb_req(m, li)) + t * QX_MB + 2 + k]
				dup := false
				for j in 0 ..< ns do if seen[j] == id {dup = true; break}
				if !dup {seen[ns] = id; ns += 1}
			}
			q.uniq_sum += ns
			q.pick_sum += T * QX_TOPK
		}
	}
	ta0 := time.tick_now()
	defer q.t_argmax += time.duration_seconds(time.tick_since(ta0))
	nv := m.n_vocab
	acc := 0
	for acc < T - 1 && i32(slice.max_index(L[acc * nv:][:nv])) == toks[acc + 1] do acc += 1
	bonus = i32(slice.max_index(L[acc * nv:][:nv]))
	if q.dbg > 0 {
		q.dbg -= 1
		fmt.eprint("cycle: x", x, "| drafts", drafts, "| target argmax")
		for r in 0 ..< T do fmt.eprint("", slice.max_index(L[r * nv:][:nv]))
		fmt.eprintln()
	}
	for i in 0 ..< acc do append(accepted, toks[i + 1])
	q.steps += 1
	q.drafted += T - 1
	q.accepted += acc
	for i in 0 ..< acc do q.acc_pos[i] += 1
	qx_accept(m, T, acc + 1)
	q.pending = acc + 1
	return
}

// `gojo gen -md dflash2.gguf`: greedy speculative decoding after prefill (logits: the last prompt row's).
qx_df2_gen :: proc(m: ^QxModel, logits: []f32, n_gen: int, out: ^[dynamic]i32) {
	q := m.df
	q.steps, q.drafted, q.accepted = 0, 0, 0
	if v := os.get_env("GOJO_DF2_DBG", context.temp_allocator); v != "" do q.dbg = core.atoi(v)
	q.acc_pos = {}
	q.t_draft, q.t_verify, q.t_step, q.t_argmax = 0, 0, 0, 0
	q.uniq_sum, q.pick_sum = 0, 0
	x := i32(slice.max_index(logits))
	append(out, x)
	draft_buf: [QX_TMAX]i32
	for len(out) < n_gen && int(m.pos) + 1 < int(m.n_ctx) {
		k := qx_df2_next_drafts(m, x, draft_buf[:q.draft_limit])
		k = min(k, n_gen - len(out)) // never verify more than the tokens still wanted
		tv := time.tick_now()
		x = qx_df2_cycle(m, x, draft_buf[:k], out)
		q.t_verify += time.duration_seconds(time.tick_since(tv))
		append(out, x)
	}
	resize(out, min(len(out), n_gen))
	if core.prof.enabled && m.prof_t >= 2 && int(m.pos) + int(m.prof_t) < int(m.n_ctx) {
		// GOJO_PROF + GOJO_PROF_T=T: GPU timestamps of one T-token verify step (T drafts of the last x)
		pt: [QX_TMAX]i32
		for i in 0 ..< int(m.prof_t) do pt[i] = x
		qx_record_step(m, m.step_cb[m.prof_t], m.prof_t) // re-record with the profiler on
		qx_step(m, pt[:m.prof_t])
		fmt.eprintfln("verify T=%d profile:", m.prof_t)
		qx_prof_report(m)
	}
	st := f64(max(q.steps, 1))
	fmt.eprintfln("spec: %d steps, %d/%d drafts accepted (%.1f%%), %.2f tokens/step", q.steps, q.accepted, q.drafted, 100 * f64(q.accepted) / f64(max(q.drafted, 1)), f64(q.accepted + q.steps) / st)
	fmt.eprintfln("spec: accepted by draft position %v", q.acc_pos[:q.draft_limit])
	fmt.eprintfln("spec: routed experts a verify step reads: %d unique of %d picks (%.0f%%)", q.uniq_sum, q.pick_sum, 100 * f64(q.uniq_sum) / f64(max(q.pick_sum, 1)))
	fmt.eprintfln("spec: trunk step %.2f ms, argmax+commit %.2f ms", 1e3 * q.t_step / st, 1e3 * q.t_argmax / st)
	fmt.eprintfln("spec: verify %.2f ms/step, drafting %.2f ms/step", 1e3 * q.t_verify / st, 1e3 * q.t_draft / st)
}

// ---------------------------------------------------------------- serve hooks

// Undo the verified-but-unreturned tokens (a request ended mid-queue): their KV rows are rewritten later, the recurrent
// commit shrinks (m.pend counts the rows the next step commits).
qx_df2_unwind :: proc(m: ^QxModel) {
	q := m.df
	if q == nil || q.q_len == 0 do return
	n := q.q_len
	m.pos -= u32(n)
	m.pend -= u32(n)
	resize(&m.hist, len(m.hist) - n)
	if n > q.pending do q.stash = max(q.stash - (n - q.pending), 0)
	q.pending = max(q.pending - n, 0)
	q.q_head, q.q_len = 0, 0
}

// Serve decode hook: the next token after `id`.
qx_df2_decode :: proc(m: ^QxModel, id: i32) -> i32 {
	q := m.df
	if q.q_len > 0 && id == q.q_expect_in {
		next := q.q_toks[q.q_head]
		q.q_head += 1
		q.q_len -= 1
		q.q_expect_in = next
		return next
	}
	qx_df2_unwind(m)
	if int(m.pos) + 2 >= int(m.n_ctx) do return i32(slice.max_index(qx_decode(m, id)))
	draft_buf: [QX_TMAX]i32
	k := qx_df2_next_drafts(m, id, draft_buf[:q.draft_limit])
	acc := make([dynamic]i32, context.temp_allocator)
	tv := time.tick_now()
	bonus := qx_df2_cycle(m, id, draft_buf[:k], &acc)
	q.t_verify += time.duration_seconds(time.tick_since(tv))
	if len(acc) == 0 do return bonus
	// return the first accepted draft now; queue the rest, then the bonus
	n := 0
	for i in 1 ..< len(acc) {q.q_toks[n] = acc[i]; n += 1}
	q.q_toks[n] = bonus
	n += 1
	q.q_head, q.q_len = 0, n
	q.q_expect_in = acc[0]
	return acc[0]
}

qx_df2_snap_save :: proc(m: ^QxModel) {
	if m.df != nil do m.df.snap_pos = m.df.df.ctx_pos
}

qx_df2_snap_restore :: proc(m: ^QxModel) {
	if m.df == nil do return
	m.df.df.ctx_pos = m.df.snap_pos
	m.df.pending = 0
	m.df.stash, m.df.miss, m.df.skip_left = 0, 0, 0
	m.df.q_head, m.df.q_len = 0, 0
}

_ :: strings

// Serve: before a prefill, drop the verified-but-unreturned tokens and give the drafter the taps still waiting.
qx_df2_serve_pre :: proc(m: ^QxModel) {
	q := m.df
	if q == nil do return
	qx_df2_unwind(m)
	if q.stash > 0 {
		// taps of skipped cycles already sit in the drafter's tap buffer
		df := &q.df
		pw := ([^]u32)(df.params.mapped)
		pw[0], pw[1], pw[2], pw[3] = df.ctx_pos, u32(q.stash), df.ctx_pos + u32(q.stash), 0
		cb := q.cb
		core.cmd_begin(m.ctx, cb, true)
		vk.CmdBindDescriptorSets(cb, .COMPUTE, m.ctx.pipe_layout, 0, 1, &m.ctx.desc_set2, 0, nil)
		df2_record_inject_body(df, cb, u32(q.stash))
		core.cmd_end(cb)
		core.submit_wait(m.ctx, cb)
		df.ctx_pos += u32(q.stash)
		q.stash = 0
	}
	q.miss, q.skip_left = 0, 0
	if q.pending > 0 {
		qx_df2_inject(m, m.pos - u32(q.pending), u32(q.pending), m.pos)
		q.pending = 0
	}
}

// ---------------------------------------------------------------- self-test (GOJO_DF2_SELFTEST=1)

@(private = "file")
st_deq :: proc(t: ^core.GGUF_Tensor, row: int, dst: []f32) {
	K := int(t.dims[0])
	nb := K / 32
	for b in 0 ..< nb {
		bp := t.data[(row * nb + b) * 34:]
		d := f32((cast(^f16)&bp[0])^)
		for j in 0 ..< 32 do dst[b * 32 + j] = d * f32(i8(bp[2 + j]))
	}
}

@(private = "file")
st_mv :: proc(t: ^core.GGUF_Tensor, x: []f32, y: []f32) {
	K := int(t.dims[0])
	N := int(t.dims[1])
	row := make([]f32, K, context.temp_allocator)
	for n in 0 ..< N {
		st_deq(t, n, row)
		s: f64 = 0
		for k in 0 ..< K do s += f64(row[k]) * f64(x[k])
		y[n] = f32(s)
	}
}

@(private = "file")
st_rms :: proc(x: []f32, w: []f32, eps: f32) {
	ss: f64 = 0
	for v in x do ss += f64(v) * f64(v)
	sc := f32(1 / math.sqrt(ss / f64(len(x)) + f64(eps)))
	for i in 0 ..< len(x) do x[i] = x[i] * sc * (w != nil ? w[i] : 1)
}

// Inject M synthetic tap rows and compare layer 0's cached K / V against a float reference.
qx_df2_selftest :: proc(m: ^QxModel) {
	q := m.df
	df := &q.df
	c := m.ctx
	g := &df.gguf
	M := u32(5)
	if v := os.get_env("GOJO_DF2_ST_M", context.temp_allocator); v != "" do M = u32(core.atoi(v))
	NT := len(m.tap_after)
	E := QX_E
	// synthetic taps: deterministic pseudo-random, scale ~0.5
	taps := make([]f32, int(M) * NT * E, context.temp_allocator)
	seed: u32 = 12345
	for i in 0 ..< len(taps) {
		seed = seed * 1664525 + 1013904223
		taps[i] = (f32(seed >> 8) / f32(1 << 24) - 0.5) * 1.5
	}
	copy(slice.reinterpret([]f32, df.io.mapped[:len(taps) * 4]), taps)
	pw := ([^]u32)(df.params.mapped)
	pw[0], pw[1], pw[2], pw[3] = 0, M, M, 0
	cb := q.cb
	core.cmd_begin(c, cb, true)
	vk.CmdBindDescriptorSets(cb, .COMPUTE, c.pipe_layout, 0, 1, &c.desc_set2, 0, nil)
	reg := vk.BufferCopy{srcOffset = 0, dstOffset = vk.DeviceSize(df.a_tap) * 4, size = vk.DeviceSize(len(taps) * 4)}
	vk.CmdCopyBuffer(cb, df.io.buf, df.acts.buf, 1, &reg)
	qx_df2_xfer_barrier(cb)
	df2_record_inject_body(df, cb, M)
	core.cmd_end(cb)
	core.submit_wait(c, cb)
	// read back the layer-0 K / V rows and a_ctx
	L0 := &df.layers[0]
	nkv := int(df.n_kv * df.hd)
	core.cmd_begin(c, cb, true)
	r1 := vk.BufferCopy{srcOffset = vk.DeviceSize(L0.ck_off) * 2, dstOffset = 0, size = vk.DeviceSize(int(M) * nkv * 2)}
	r2 := vk.BufferCopy{srcOffset = vk.DeviceSize(L0.cv_off) * 2, dstOffset = vk.DeviceSize(int(M) * nkv * 2), size = vk.DeviceSize(int(M) * nkv * 2)}
	vk.CmdCopyBuffer(cb, df.kvbuf.buf, df.io.buf, 1, &r1)
	vk.CmdCopyBuffer(cb, df.kvbuf.buf, df.io.buf, 1, &r2)
	r3 := vk.BufferCopy{srcOffset = vk.DeviceSize(df.a_ctx) * 4, dstOffset = vk.DeviceSize(4 * int(M) * nkv * 2), size = vk.DeviceSize(int(M) * E * 4)}
	vk.CmdCopyBuffer(cb, df.acts.buf, df.io.buf, 1, &r3)
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	core.cmd_end(cb)
	core.submit_wait(c, cb)
	gk := ([^]f16)(df.io.mapped)[:int(M) * nkv]
	gv := ([^]f16)(df.io.mapped)[int(M) * nkv:][:int(M) * nkv]
	gctx := ([^]f32)(&df.io.mapped[4 * int(M) * nkv * 2])[:int(M) * E]
	// reference
	fc := core.gguf_tensor(g, "fc.weight")
	encw := slice.reinterpret([]f32, core.gguf_tensor(g, "enc.output_norm.weight").data)
	wk := core.gguf_tensor(g, "blk.0.attn_k.weight")
	wv := core.gguf_tensor(g, "blk.0.attn_v.weight")
	knorm := slice.reinterpret([]f32, core.gguf_tensor(g, "blk.0.attn_k_norm.weight").data)
	worst_ctx, worst_k, worst_v := 0.0, 0.0, 0.0
	for r in 0 ..< int(M) {
		x := make([]f32, E, context.temp_allocator)
		st_mv(fc, taps[r * NT * E:][:NT * E], x)
		st_rms(x, encw, df.eps)
		for i in 0 ..< E do worst_ctx = max(worst_ctx, abs(f64(x[i] - gctx[r * E + i])))
		kk := make([]f32, nkv, context.temp_allocator)
		vv := make([]f32, nkv, context.temp_allocator)
		st_mv(wk, x, kk)
		st_mv(wv, x, vv)
		hd := int(df.hd)
		for h in 0 ..< int(df.n_kv) {
			hk := kk[h * hd:][:hd]
			st_rms(hk, knorm, df.eps)
			// neox rope at position r
			for i in 0 ..< hd / 2 {
				freq := math.pow(f64(df.rope_base), -f64(2 * i) / f64(hd))
				ang := f64(r) * freq
				cs, sn := f32(math.cos(ang)), f32(math.sin(ang))
				x0, x1 := hk[i], hk[i + hd / 2]
				hk[i] = x0 * cs - x1 * sn
				hk[i + hd / 2] = x0 * sn + x1 * cs
			}
		}
		for i in 0 ..< nkv {
			worst_k = max(worst_k, abs(f64(kk[i]) - f64(gk[r * nkv + i])))
			worst_v = max(worst_v, abs(f64(vv[i]) - f64(gv[r * nkv + i])))
		}
		if r == 0 do fmt.eprintfln("selftest row 0: ctx gpu %v | cpu %v; k gpu %v | cpu %v", gctx[:3], x[:3], gk[:3], kk[:3])
	}
	fmt.eprintfln("selftest inject: max |ctx diff| %.5f, |K diff| %.5f, |V diff| %.5f", worst_ctx, worst_k, worst_v)
	qx_df2_selftest_block(m, taps, int(M))
	df.ctx_pos = 0
}

// Y[R][N] = X[R][K] @ W^T (every weight row dequantised once)
@(private = "file")
st_mm :: proc(t: ^core.GGUF_Tensor, X: []f32, R: int, Y: []f32) {
	K := int(t.dims[0])
	N := int(t.dims[1])
	row := make([]f32, K, context.temp_allocator)
	for n in 0 ..< N {
		st_deq(t, n, row)
		for r in 0 ..< R {
			s: f64 = 0
			x := X[r * K:][:K]
			for k in 0 ..< K do s += f64(row[k]) * f64(x[k])
			Y[r * N + n] = f32(s)
		}
	}
}

@(private = "file")
st_f32 :: proc(g: ^core.GGUF_File, name: string) -> []f32 {return slice.reinterpret([]f32, core.gguf_tensor(g, name).data)}

@(private = "file")
st_rope :: proc(h: []f32, pos: int, base: f32) {
	hd := len(h)
	for i in 0 ..< hd / 2 {
		freq := math.pow(f64(base), -f64(2 * i) / f64(hd))
		ang := f64(pos) * freq
		cs, sn := f32(math.cos(ang)), f32(math.sin(ang))
		x0, x1 := h[i], h[i + hd / 2]
		h[i] = x0 * cs - x1 * sn
		h[i + hd / 2] = x0 * sn + x1 * cs
	}
}

@(private = "file")
st_conv :: proc(x: []f32, dyn: []f32, base: []f32, B, D, ng, gs, side: int, y: []f32) {
	for b in 0 ..< B {
		for d in 0 ..< D {
			g := d / gs
			dbase := b * 4 * ng + side * 2 * ng + g
			wb := side * 2 * D + d
			v := (base[wb] + dyn[dbase]) * x[b * D + d]
			if b > 0 do v += (base[wb + D] + dyn[dbase + ng]) * x[(b - 1) * D + d]
			y[b * D + d] = v
		}
	}
}

st_dbg_q, st_dbg_k, st_dbg_ao, st_dbg_cin: []f32

st_nl :: proc(n: int) -> int {
	if v, ok := os.lookup_env("GOJO_DF2_NL", context.temp_allocator); ok {
		x := 0
		for ch in v do x = x * 10 + int(ch - '0')
		return min(x, n)
	}
	return n
}

// Float reference of one block pass (the context rows `ctx` = the already injected taps) -> final normed hidden [B][E].
@(private = "file")
st_block :: proc(df: ^MuseDFlash2, taps: []f32, NT, M, ctx_len: int, emb: []f32, causal: bool) -> []f32 {
	g := &df.gguf
	E := int(df.n_embd)
	B := int(df.block_size)
	hd := int(df.hd)
	nh, nkv := int(df.n_head), int(df.n_kv)
	ng := E / int(df.conv_group_size)
	gs := int(df.conv_group_size)
	// context rows
	ctx := make([]f32, M * E, context.temp_allocator)
	for r in 0 ..< M {
		st_mv(core.gguf_tensor(g, "fc.weight"), taps[r * NT * E:][:NT * E], ctx[r * E:][:E])
		st_rms(ctx[r * E:][:E], st_f32(g, "enc.output_norm.weight"), df.eps)
	}
	x := make([]f32, B * E, context.temp_allocator)
	copy(x, emb[:B * E])
	tn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}
	for il in 0 ..< st_nl(int(df.n_layer)) {
		// context K / V of this layer
		ck := make([]f32, M * nkv * hd, context.temp_allocator)
		cv := make([]f32, M * nkv * hd, context.temp_allocator)
		st_mm(core.gguf_tensor(g, tn(il, "attn_k.weight")), ctx, M, ck)
		st_mm(core.gguf_tensor(g, tn(il, "attn_v.weight")), ctx, M, cv)
		for r in 0 ..< M do for h in 0 ..< nkv {
			hk := ck[(r * nkv + h) * hd:][:hd]
			st_rms(hk, st_f32(g, tn(il, "attn_k_norm.weight")), df.eps)
			st_rope(hk, r, df.rope_base)
		}
		xn := make([]f32, B * E, context.temp_allocator)
		for b in 0 ..< B {
			copy(xn[b * E:][:E], x[b * E:][:E])
			st_rms(xn[b * E:][:E], st_f32(g, tn(il, "attn_norm.weight")), df.eps)
		}
		dyn := make([]f32, B * 4 * ng, context.temp_allocator)
		st_mm(core.gguf_tensor(g, tn(il, "attn_conv_proj.weight")), xn, B, dyn)
		cin := make([]f32, B * E, context.temp_allocator)
		st_conv(xn, dyn, st_f32(g, tn(il, "attn_conv_base")), B, E, ng, gs, 0, cin)
		q := make([]f32, B * nh * hd, context.temp_allocator)
		k := make([]f32, B * nkv * hd, context.temp_allocator)
		v := make([]f32, B * nkv * hd, context.temp_allocator)
		st_mm(core.gguf_tensor(g, tn(il, "attn_q.weight")), cin, B, q)
		st_mm(core.gguf_tensor(g, tn(il, "attn_k.weight")), cin, B, k)
		st_mm(core.gguf_tensor(g, tn(il, "attn_v.weight")), cin, B, v)
		for b in 0 ..< B {
			for h in 0 ..< nh {
				hq := q[(b * nh + h) * hd:][:hd]
				st_rms(hq, st_f32(g, tn(il, "attn_q_norm.weight")), df.eps)
				st_rope(hq, ctx_len + b, df.rope_base)
			}
			for h in 0 ..< nkv {
				hk := k[(b * nkv + h) * hd:][:hd]
				st_rms(hk, st_f32(g, tn(il, "attn_k_norm.weight")), df.eps)
				st_rope(hk, ctx_len + b, df.rope_base)
			}
		}
		ao := make([]f32, B * nh * hd, context.temp_allocator)
		scale := f32(1 / math.sqrt(f64(hd)))
		for b in 0 ..< B do for h in 0 ..< nh {
			kvh := h * nkv / nh
			qh := q[(b * nh + h) * hd:][:hd]
			nk := M + (causal ? b + 1 : B)
			sc := make([]f32, nk, context.temp_allocator)
			mx := f32(-1e30)
			for s in 0 ..< nk {
				kh := s < M ? ck[(s * nkv + kvh) * hd:][:hd] : k[((s - M) * nkv + kvh) * hd:][:hd]
				d: f32 = 0
				for i in 0 ..< hd do d += qh[i] * kh[i]
				sc[s] = d * scale
				mx = max(mx, sc[s])
			}
			z: f32 = 0
			for s in 0 ..< nk {sc[s] = f32(math.exp(f64(sc[s] - mx))); z += sc[s]}
			out := ao[(b * nh + h) * hd:][:hd]
			for s in 0 ..< nk {
				vh := s < M ? cv[(s * nkv + kvh) * hd:][:hd] : v[((s - M) * nkv + kvh) * hd:][:hd]
				for i in 0 ..< hd do out[i] += sc[s] / z * vh[i]
			}
		}
		if il == 0 {st_dbg_q, st_dbg_k, st_dbg_ao, st_dbg_cin = slice.clone(q), slice.clone(k), slice.clone(ao), slice.clone(cin)}
		o := make([]f32, B * E, context.temp_allocator)
		st_mm(core.gguf_tensor(g, tn(il, "attn_output.weight")), ao, B, o)
		o1 := make([]f32, B * E, context.temp_allocator)
		st_conv(o, dyn, st_f32(g, tn(il, "attn_conv_base")), B, E, ng, gs, 1, o1)
		for i in 0 ..< B * E do x[i] += o1[i]
		// FFN
		for b in 0 ..< B {
			copy(xn[b * E:][:E], x[b * E:][:E])
			st_rms(xn[b * E:][:E], st_f32(g, tn(il, "ffn_norm.weight")), df.eps)
		}
		dyn2 := make([]f32, B * 4 * ng, context.temp_allocator)
		st_mm(core.gguf_tensor(g, tn(il, "ffn_conv_proj.weight")), xn, B, dyn2)
		fin := make([]f32, B * E, context.temp_allocator)
		st_conv(xn, dyn2, st_f32(g, tn(il, "ffn_conv_base")), B, E, ng, gs, 0, fin)
		nf := int(df.n_ff)
		ga := make([]f32, B * nf, context.temp_allocator)
		up := make([]f32, B * nf, context.temp_allocator)
		st_mm(core.gguf_tensor(g, tn(il, "ffn_gate.weight")), fin, B, ga)
		st_mm(core.gguf_tensor(g, tn(il, "ffn_up.weight")), fin, B, up)
		for i in 0 ..< B * nf do ga[i] = ga[i] / (1 + f32(math.exp(f64(-ga[i])))) * up[i]
		dn := make([]f32, B * E, context.temp_allocator)
		st_mm(core.gguf_tensor(g, tn(il, "ffn_down.weight")), ga, B, dn)
		d1 := make([]f32, B * E, context.temp_allocator)
		st_conv(dn, dyn2, st_f32(g, tn(il, "ffn_conv_base")), B, E, ng, gs, 1, d1)
		for i in 0 ..< B * E do x[i] += d1[i]
		// per-layer progress compare handled by the caller (final only)
	}
	for b in 0 ..< B do st_rms(x[b * E:][:E], st_f32(g, "output_norm.weight"), df.eps)
	return x
}

// Block pass on the injected synthetic taps (selftest) vs the float reference.
qx_df2_selftest_block :: proc(m: ^QxModel, taps: []f32, M: int) {
	q := m.df
	df := &q.df
	c := m.ctx
	E := QX_E
	B := int(df.block_size)
	emb := make([]f32, B * E, context.temp_allocator)
	anchor := i32(256)
	qx_emb_row(m, anchor, raw_data(emb))
	for r in 1 ..< B do copy(emb[r * E:][:E], q.mask_row)
	df.ctx_pos = u32(M)
	out: [QX_TMAX]i32
	_ = qx_df2_draft(m, 0, anchor, out[:])
	cb := q.cb
	core.cmd_begin(c, cb, true)
	reg := vk.BufferCopy{srcOffset = vk.DeviceSize(df.a_xn) * 4, dstOffset = 8192 * 4, size = vk.DeviceSize(B * E) * 4}
	vk.CmdCopyBuffer(cb, df.acts.buf, df.io.buf, 1, &reg)
	dq := int(df.n_head * df.hd) * int(B)
	dk := int(df.n_kv * df.hd) * int(B)
	regs3 := [4]vk.BufferCopy{
		{srcOffset = vk.DeviceSize(df.a_q) * 4, dstOffset = vk.DeviceSize(40000) * 4, size = vk.DeviceSize(dq) * 4},
		{srcOffset = vk.DeviceSize(df.a_bk) * 4, dstOffset = vk.DeviceSize(40000 + dq) * 4, size = vk.DeviceSize(dk) * 4},
		{srcOffset = vk.DeviceSize(df.a_mid) * 4, dstOffset = vk.DeviceSize(40000 + dq + dk) * 4, size = vk.DeviceSize(dq) * 4},
		{srcOffset = vk.DeviceSize(df.a_op) * 4, dstOffset = vk.DeviceSize(40000 + 2 * dq + dk) * 4, size = vk.DeviceSize(B * E) * 4},
	}
	vk.CmdCopyBuffer(cb, df.acts.buf, df.io.buf, 4, &regs3[0])
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	core.cmd_end(cb)
	core.submit_wait(c, cb)
	gpu := ([^]f32)(df.io.mapped)[8192:][:B * E]
	ref := st_block(df, taps, len(m.tap_after), M, M, emb, q.causal)
	if st_nl(int(df.n_layer)) == 1 {
		io := ([^]f32)(df.io.mapped)[40000:]
		cmp :: proc(nm: string, g, r: []f32, rows: int) {
			n := len(r) / rows
			for b in 0 ..< rows {
				sd, sa := 0.0, 0.0
				for i in 0 ..< n {sd += abs(f64(g[b * n + i] - r[b * n + i])); sa += abs(f64(r[b * n + i]))}
				fmt.eprintfln("  stage %s row %d: mean|ref| %.4f mean|diff| %.4f", nm, b, sa / f64(n), sd / f64(n))
			}
		}
		cmp("q", io[:dq], st_dbg_q, int(B))
		cmp("k", io[dq:][:dk], st_dbg_k, int(B))
		cmp("attn_out", io[dq + dk:][:dq], st_dbg_ao, int(B))
		cmp("cin", io[2 * dq + dk:][:int(B) * E], st_dbg_cin, int(B))
	}
	for b in 0 ..< B {
		mx, sa, sd := 0.0, 0.0, 0.0
		for i in 0 ..< E {
			mx = max(mx, abs(f64(gpu[b * E + i] - ref[b * E + i])))
			sa += abs(f64(ref[b * E + i]))
			sd += abs(f64(gpu[b * E + i] - ref[b * E + i]))
		}
		fmt.eprintfln("selftest block row %d: mean|ref| %.4f mean|diff| %.4f max|diff| %.4f | gpu %v ref %v", b, sa / f64(E), sd / f64(E), mx, gpu[b * E:][:2], ref[b * E:][:2])
	}
}
