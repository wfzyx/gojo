package gojo_models

// LFM3 model: weight repacking/upload, device memory plan, and graph recording.
//
// Memory layout follows the PHOTON principle of keeping only the coarse/global
// stream's cache growing with context, every other state bounded:
//   * short-conv layers   : 6 x n_embd fp32 rolling state (bounded)
//   * sliding-window attn : ring buffer of (window + ubatch) slots (bounded)
//   * global attention    : the only cache that grows with n_ctx

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:time"
import vk "vendor:vulkan"
import "core:strings"
import core "../core"
import "core:math/rand"
import "core:slice"

N_EMBD :: 2048
N_FF :: 7680
N_HEAD :: 16
N_KV :: 4
HD :: 128
N_VOCAB :: 128000
QKVG_N :: N_EMBD + 2 * N_KV * HD + N_HEAD // 3088
ATT_SPLITS :: 16
MV_GRID: u32 = 92
RPW_SWIGLU: u32 = 1
RPW_DOWN: u32 = 2

Layer :: struct {
	is_attn, is_swa: bool,
	attn_norm, ffn_norm, post_attn_norm, post_ffn_norm: u32, // f32 units
	in_proj, out_proj: core.Q4Mat,
	conv_w: u32,
	qkvg, wo: core.Q4Mat,
	q_norm, k_norm: u32,
	gateup, down: core.Q4Mat,
	// state
	k_off, v_off, cap: u32, // kv f16 units
	state_off: u32,         // act f32 units (conv)
	hist_off:  u32,         // spec: per-token conv state history [MMV_T][2048][6] f32 (0 = none)
}

Shaders :: struct {
	mv_q4_norm_conv, mv_q4_res_conv: core.Pipeline,
	mv_q4_norm, mv_q4_res, mv_q4_copy: core.Pipeline,
	mv_q4_res_swiglu: core.Pipeline,
	mv_q4_copy_k7680: core.Pipeline,
	mv_q6_res: core.Pipeline,
	embed: core.Pipeline,
	attn_dec, attn_comb: core.Pipeline,
	// batched (prefill)
	rmsnorm_b, mm_q4, mm_q4_f16out, conv_b, qk_rope_b, attn_pre, swiglu_b, mm_q6: core.Pipeline,
}

Act :: struct {
	res:      [2]u32,
	op_out:   u32,
	mid:      u32, // conv y / attention output
	qkvg:     u32,
	ffn_h:    u32,
	ffn_out:  u32,
	part:     u32,
	partv:    u32, // verify attention partials [MMV_T][16 heads][ATT_SPLITS][132]
	logits:   u32,
	scratch:  u32,
	// batched
	xb:       u32, // normalised input rows [M, 2048]
	big:      u32, // [M, 15360] (gate|up) or [M, 6144] (bcx) or [M, 3088]
	cand:     u32, // spec: LM-head argmax candidates [LMH_WG][MMV_T][2]
	tap:      u32, // DFlash/DSpark target-layer taps f32 [M][n_tap * 2048]
	total:    u32,
}

Model :: struct {
	ctx:          ^core.VkCtx,
	gguf:         core.GGUF_File,
	layers:       [24]Layer,
	tok_embd:     core.Q6Mat,
	lmh_frag:     Q6Frag, // spec: the embedding in tensor-core fragment order for the verify LM head (lmh_tc)
	output_norm:  u32,
	rope_freqs:   u32,
	eps:          f32,
	n_ctx:        u32,
	ubatch:       u32,
	swa_window:   u32,
	weights, acts, kvbuf, params, io: core.Buffer,
	snap:         core.SnapBuf, // serve prefix checkpoint (native path): conv state + SWA rings
	act:          Act,
	sh:           Shaders,
	decode_cb:    vk.CommandBuffer,
	work_cb:      vk.CommandBuffer,
	pos:          u32,
	debug:        bool,
	spec:        bool, // chunk verification support (conv state history)
	bd:          ^core.BlockDrafter,
	fw:          core.FreeWeights,
	verify:      bool, // record_batch in verify mode: keep per-token conv history, defer the state commit
	tree:        bool, // record_batch in tree-verify mode: rows are a draft tree (tables in params)
	all_logits:   bool,
	dbg:          core.Buffer,
	// Universal-quant mode (any non-Q4_0 GGUF): the f32 core graph with every weight matmul routed through
	// core.gemm_mat (coopmat / dp4a / generic_mv per type). nil = the Q4_0-repacked specialized graph in this file.
	gen:          ^core.GenModel,
}

// ---------------------------------------------------------------- loading

@(private = "file")
load_weights :: proc(m: ^Model, p: ^core.Packer, dry: bool) {
	g := &m.gguf
	T :: proc(g: ^core.GGUF_File, name: string) -> ^core.GGUF_Tensor {return core.gguf_tensor(g, name)}
	m.output_norm = core.pk_f32(p, T(g, "output_norm.weight"), dry)
	m.rope_freqs = core.pk_f32(p, T(g, "rope_freqs.weight"), dry)
	for il in 0 ..< 24 {
		L := &m.layers[il]
		b := fmt.tprintf("blk.%d.", il)
		n :: proc(b, s: string) -> string {return fmt.tprintf("%s%s", b, s)}
		L.attn_norm = core.pk_f32(p, T(g, n(b, "attn_norm.weight")), dry)
		L.ffn_norm = core.pk_f32(p, T(g, n(b, "ffn_norm.weight")), dry)
		L.post_attn_norm = core.pk_f32(p, T(g, n(b, "post_attention_norm.weight")), dry)
		L.post_ffn_norm = core.pk_f32(p, T(g, n(b, "post_ffw_norm.weight")), dry)
		if L.is_attn {
			L.q_norm = core.pk_f32(p, T(g, n(b, "attn_q_norm.weight")), dry)
			L.k_norm = core.pk_f32(p, T(g, n(b, "attn_k_norm.weight")), dry)
			L.qkvg = pk_q4x(m, p, {T(g, n(b, "attn_q.weight")), T(g, n(b, "attn_k.weight")), T(g, n(b, "attn_v.weight")), T(g, n(b, "attn_gate.weight"))}, dry)
			L.wo = pk_q4x(m, p, {T(g, n(b, "attn_output.weight"))}, dry)
		} else {
			L.conv_w = core.pk_f32(p, T(g, n(b, "shortconv.conv.weight")), dry)
			L.in_proj = pk_q4x(m, p, {T(g, n(b, "shortconv.in_proj.weight"))}, dry)
			L.out_proj = pk_q4x(m, p, {T(g, n(b, "shortconv.out_proj.weight"))}, dry)
		}
		L.gateup = pk_q4x(m, p, {T(g, n(b, "ffn_gate.weight")), T(g, n(b, "ffn_up.weight"))}, dry)
		L.down = pk_q4x(m, p, {T(g, n(b, "ffn_down.weight"))}, dry)
		if !dry {
			// release the mmap pages of this layer as soon as they are uploaded
			core.uploader_flush(m.ctx, &p.up)
		}
	}
	m.tok_embd = core.pk_q6(p, T(g, "token_embd.weight"), dry)
	if m.spec && os.get_env("GOJO_NOLMHTC", context.temp_allocator) == "" do m.lmh_frag = pk_q6_frag(p, T(g, "token_embd.weight"), dry)
	core.freeweights_pack(&m.fw, p, dry)
}

model_load :: proc(m: ^Model, ctx: ^core.VkCtx, path: string, n_ctx: u32, ubatch: u32) -> bool {
	m.ctx = ctx
	ok: bool
	m.gguf, ok = core.gguf_open(path)
	if !ok do return false
	g := &m.gguf
	arch := g.kv["general.architecture"].(string)
	if arch != "lfm3" {
		fmt.eprintln("unsupported architecture", arch)
		return false
	}
	assert(core.gguf_u(g, "lfm3.embedding_length") == N_EMBD)
	assert(core.gguf_u(g, "lfm3.block_count") == 24)
	m.eps = f32(core.gguf_f(g, "lfm3.attention.layer_norm_rms_epsilon"))
	m.swa_window = u32(core.gguf_u(g, "lfm3.attention.sliding_window"))
	assert(core.gguf_u(g, "lfm3.shortconv.l_cache") == 7)
	kvh := core.gguf_arr(g, "lfm3.attention.head_count_kv")
	swa := core.gguf_arr(g, "lfm3.attention.sliding_window_pattern")
	for il in 0 ..< 24 {
		m.layers[il].is_attn = core.gv_int(kvh[il]) != 0
		m.layers[il].is_swa = swa[il].(bool)
	}
	m.n_ctx = n_ctx
	m.ubatch = ubatch
	// Pulsar MT12 (default ON, opt-out via --disable-pulsar): Q4_0 models take the core.gemm path so their projections
	// are lossless-packed (no raw Q4_0 copy in VRAM). Speculative decoding / DFlash need the repacked Q4_0 graph.
	q4_0_pulsar := false
	if t := core.gguf_tensor(g, "blk.0.ffn_down.weight"); t != nil && t.type == .Q4_0 {
		q4_0_pulsar = core.pulsar_enabled() && !m.spec && m.bd == nil
	}
	if t := core.gguf_tensor(g, "blk.0.ffn_down.weight"); t != nil && (t.type != .Q4_0 || q4_0_pulsar) {
		// Universal quantization: raw GGUF weights (Q4_K / Q5_K / Q6_K / IQ* / ...) via core.gemm_mat.
		if m.spec || m.bd != nil {
			fmt.eprintfln("lfm3: speculative decoding / DFlash require Q4_0 weights (got %v)", t.type)
			core.gguf_close(&m.gguf)
			return false
		}
		core.gguf_close(&m.gguf)
		gm := new(core.GenModel)
		gm.use_gemm = true
		gm.ubatch_cap = 256
		if !core.generic_load(gm, ctx, path, n_ctx, ubatch, 24) {free(gm); return false}
		m.gen = gm
		m.pos = 0
		m.ubatch = gm.ubatch
		return true
	}
	core.freeweights_init(&m.fw, path, g, "lfm3", N_EMBD, 24)

	// pass 1: size the weight buffer
	p := core.Packer{ctx = ctx, dst = &m.weights}
	load_weights(m, &p, true)
	wsize := core.align_up(p.off, 256)
	m.weights = core.buffer_create(ctx, wsize, .Device)

	// pass 2: repack + upload
	t0 := time.now()
	p.off = 0
	core.uploader_init(ctx, &p.up, 64 << 20)
	load_weights(m, &p, false)
	core.uploader_destroy(ctx, &p.up)
	// all data is on the device now: drop the mapping entirely
	core.gguf_close(&m.gguf)
	fmt.eprintfln("weights: %.1f MiB uploaded in %.2fs", f64(wsize) / (1 << 20), time.duration_seconds(time.since(t0)))

	// KV cache plan (f16 units)
	kvo: u32 = 0
	conv_states: u32 = 0
	for &L in m.layers {
		if L.is_attn {
			L.cap = L.is_swa ? min((m.swa_window + ubatch + 63) / 64 * 64, n_ctx) : n_ctx // ring multiple of 64: attention key blocks never wrap
			L.k_off = kvo; kvo += L.cap * N_KV * HD
			L.v_off = kvo; kvo += L.cap * N_KV * HD
		} else {
			conv_states += 1
		}
	}
	m.kvbuf = core.buffer_create(ctx, int(kvo) * 2, .Device)

	// activation plan (f32 units); rows padded to the GEMM tile so tensor-core tiles never read out of bounds
	M := (ubatch + 127) / 128 * 128
	a := &m.act
	o: u32 = 0
	A :: proc(o: ^u32, n: u32) -> u32 {r := o^; o^ += (n + 63) &~ 63; return r}
	a.res[0] = A(&o, M * N_EMBD)
	a.res[1] = A(&o, M * N_EMBD)
	a.op_out = A(&o, M * N_EMBD)
	a.mid = A(&o, M * N_EMBD / 2 + N_EMBD)      // f16 [M, 2048] (decode uses it as f32 [2048])
	a.qkvg = A(&o, QKVG_N)
	a.ffn_h = A(&o, max(M * N_FF / 2, N_FF))      // f16 [M, 7680] (decode: f32 [7680])
	a.ffn_out = A(&o, M * N_EMBD)
	a.part = A(&o, N_HEAD * ATT_SPLITS * 132)
	if m.spec do a.partv = A(&o, MMV_T * N_HEAD * ATT_SPLITS * 132)
	a.logits = A(&o, N_VOCAB * (m.all_logits ? LM_ROWS : 1))
	a.scratch = A(&o, max(M * N_EMBD / 2, N_EMBD)) // f16 q [M, 16, 128]
	a.xb = A(&o, M * N_EMBD / 2)                  // f16 normalised rows
	a.big = A(&o, M * 3 * N_EMBD)                 // f32 [M, 6144] / [M, 3088]
	if m.spec do a.cand = A(&o, LMH_WG * MMV_T * 2)
	if m.bd != nil do a.tap = A(&o, M * u32(len(m.bd.target_layer_ids)) * N_EMBD)
	ci: u32 = 0
	for &L in m.layers {
		if !L.is_attn {
			L.state_off = A(&o, N_EMBD * 6 * 2); ci += 1
			if m.spec do L.hist_off = A(&o, MMV_T * N_EMBD * 6)
		}
	}
	a.total = o
	m.acts = core.buffer_create(ctx, int(o) * 4, .Device)
	m.params = core.buffer_create(ctx, 16 + (TREE_TB + 1024) * 4 + int(ubatch) * 4 + 4096, .Device_Host)
	m.io = core.buffer_create(ctx, N_VOCAB * 4 * (m.all_logits ? int(ubatch) : 1), .Host)
	core.vk_bind_buffers(ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
	create_pipelines(m)
	core.freeweights_pipeline(&m.fw, ctx)
	if m.debug do m.dbg = core.buffer_create(ctx, 24 * N_EMBD * 4, .Host)
	m.decode_cb = core.cmd_alloc(ctx)
	m.work_cb = core.cmd_alloc(ctx)
	record_decode(m, m.decode_cb)
	model_reset(m)
	return true
}

model_reset :: proc(m: ^Model) {
	core.snap_invalidate(&m.snap)
	if m.gen != nil {
		core.generic_reset(m.gen)
		m.pos = 0
		return
	}
	core.vk_bind_buffers(m.ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
	// zero conv states and caches
	cb := m.work_cb
	core.cmd_begin(m.ctx, cb, true)
	vk.CmdFillBuffer(cb, m.acts.buf, 0, vk.DeviceSize(vk.WHOLE_SIZE), 0)
	vk.CmdFillBuffer(cb, m.kvbuf.buf, 0, vk.DeviceSize(vk.WHOLE_SIZE), 0)
	core.cmd_end(cb)
	core.submit_wait(m.ctx, cb)
	m.pos = 0
}

// Serve prefix checkpoint. Full-attention KV is flat per position; SWA layers are rings (a long decode overwrites old rows)
// and the short-conv layers carry rolling state, so both are copied. m.gen != nil delegates to the generic backend.
model_snap_save :: proc(m: ^Model) -> bool {
	if m.gen != nil do return core.generic_snap_save(m.gen)
	if len(m.snap.regions) == 0 {
		for L in m.layers {
			if L.is_attn {
				if L.is_swa {
					core.snap_add_kv_f16(&m.snap, u64(L.k_off), u64(L.cap) * N_KV * HD)
					core.snap_add_kv_f16(&m.snap, u64(L.v_off), u64(L.cap) * N_KV * HD)
				}
			} else do core.snap_add_acts(&m.snap, L.state_off, N_EMBD * 6 * 2)
		}
	}
	return core.snap_save_regions(m.ctx, m.work_cb, &m.snap, &m.acts, &m.kvbuf, m.pos)
}

model_snap_restore :: proc(m: ^Model) -> bool {
	if m.gen != nil {
		if !core.generic_snap_restore(m.gen) do return false
		m.pos = m.gen.pos
		return true
	}
	pos, ok := core.snap_restore_regions(m.ctx, m.work_cb, &m.snap, &m.acts, &m.kvbuf)
	if ok do m.pos = pos
	return ok
}

model_vram_bytes :: proc(m: ^Model) -> int {
	if g := m.gen; g != nil do return g.weights.size + g.acts.size + g.kvbuf.size + g.params.size
	return m.weights.size + m.acts.size + m.kvbuf.size + m.params.size
}

// ---------------------------------------------------------------- pipelines

SPV_MV_Q4_F32 :: #load("../../build/shaders/matvec_q4.spv")
SPV_MV_Q4_H :: #load("../../build/shaders/matvec_q4h.spv") // packed-f16 dot (default)
MV_HALF := true
SPV_MV_Q6 :: #load("../../build/shaders/matvec_q6k.spv")
SPV_EMBED :: #load("../../build/shaders/embed_q6k.spv")
SPV_ATTN_DEC :: #load("../../build/shaders/attn_dec.spv")
SPV_ATTN_COMB :: #load("../../build/shaders/attn_comb.spv")

@(private = "file")
create_pipelines :: proc(m: ^Model) {
	c := m.ctx
	s := &m.sh
	if os.get_env("GOJO_MVF32", context.temp_allocator) != "" do MV_HALF = false
	SPV_MV_Q4 := MV_HALF ? SPV_MV_Q4_H : SPV_MV_Q4_F32
	// spec: PRO, EPI, KMAX, RPW, KSPLIT  (rows per WG = (8 / KSPLIT) * RPW)
	s.mv_q4_norm_conv = core.pipeline_create(c, "mv_q4_norm_conv", SPV_MV_Q4, {1, 2, 2048, 1, 1}, 32)
	s.mv_q4_res_conv = core.pipeline_create(c, "mv_q4_res_conv", SPV_MV_Q4, {2, 2, 2048, 1, 1}, 32)
	s.mv_q4_norm = core.pipeline_create(c, "mv_q4_norm", SPV_MV_Q4, {1, 0, 2048, 2, 1}, 32)
	s.mv_q4_res = core.pipeline_create(c, "mv_q4_res", SPV_MV_Q4, {2, 0, 2048, 2, 1}, 32)
	s.mv_q4_copy = core.pipeline_create(c, "mv_q4_copy", SPV_MV_Q4, {0, 0, 2048, 2, 1}, 32)
	s.mv_q4_res_swiglu = core.pipeline_create(c, "mv_q4_res_swiglu", SPV_MV_Q4, {2, 1, 2048, RPW_SWIGLU, 1}, 32)
	s.mv_q4_copy_k7680 = core.pipeline_create(c, "mv_q4_copy_k7680", SPV_MV_Q4, {0, 0, 7680, RPW_DOWN, 4}, 32)
	s.mv_q6_res = core.pipeline_create(c, "mv_q6_res", SPV_MV_Q6, {2, 0, 2048, 4}, 32)
	s.embed = core.pipeline_create(c, "embed", SPV_EMBED, nil, 32)
	s.attn_dec = core.pipeline_create(c, "attn_dec", SPV_ATTN_DEC, nil, 32)
	s.attn_comb = core.pipeline_create(c, "attn_comb", SPV_ATTN_COMB, nil, 32)
	create_batched_pipelines(m)
}

// ---------------------------------------------------------------- decode graph


@(private = "file")
mv_q4 :: proc(m: ^Model, cb: vk.CommandBuffer, p: core.Pipeline, W: core.Q4Mat, logical_n: u32, rows_per_wg: u32, in_off, delta_off, postw, prew, res_out, out_off: u32, convw: u32 = 0, state: u32 = 0) {
	push := [16]u32{W.K, logical_n, W.qs_off, W.d_off, in_off, delta_off, postw, prew, res_out, out_off, convw, state, 0, 0, 0, core.f32w(m.eps)}
	tiles := (logical_n + rows_per_wg - 1) / rows_per_wg
	core.cmd_dispatch(cb, m.ctx, p, min(tiles, MV_GRID), 1, 1, push[:])
	core.cmd_barrier_cs(cb)
}

@(private = "file")
record_decode :: proc(m: ^Model, cb: vk.CommandBuffer) {
	c := m.ctx
	a := &m.act
	core.cmd_begin(c, cb, false)
	if core.prof.enabled {
		vk.CmdResetQueryPool(cb, c.query_pool, 0, 1024)
		vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, c.query_pool, 0)
		core.prof.names[0] = "start"
		core.prof.n = 1
	}
	// embedding -> res[0]
	{
		E := m.tok_embd
		push := [7]u32{E.K, E.ql_off, E.qh_off, E.sc_off, E.d_off, a.res[0], 0}
		core.cmd_dispatch(cb, c, m.sh.embed, 1, 1, 1, push[:])
		core.cmd_barrier_cs(cb)
	}
	cur := 0 // index into a.res of the materialised residual
	for il in 0 ..< 24 {
		L := &m.layers[il]
		first := il == 0
		prev_post: u32 = first ? 0 : m.layers[il - 1].post_ffn_norm
		// ---- operator (conv / attention), input = residual (+ pending ffn delta)
		nxt := 1 - cur
		fw_hit := m.fw.loaded && !first && m.fw.layers[il - 1].n_dir > 0
		if fw_hit {
			norm_b(m, cb, 2, 1, a.res[cur], a.ffn_out, prev_post, L.attn_norm, a.res[nxt], a.xb * 2)
			core.freeweights_apply(&m.fw, cb, c, il - 1, a.res[nxt], N_EMBD, 1)
			cur = nxt
		}
		if !L.is_attn {
			p := (first || fw_hit) ? m.sh.mv_q4_norm_conv : m.sh.mv_q4_res_conv
			mv_q4(m, cb, p, L.in_proj, N_EMBD, 8, a.res[cur], fw_hit ? 0 : a.ffn_out, fw_hit ? 0 : prev_post, L.attn_norm, fw_hit ? 0 : a.res[nxt], a.mid, L.conv_w, L.state_off)
			mv_q4(m, cb, m.sh.mv_q4_copy, L.out_proj, N_EMBD, 16, a.mid, 0, 0, 0, 0, a.op_out)
		} else {
			p := (first || fw_hit) ? m.sh.mv_q4_norm : m.sh.mv_q4_res
			mv_q4(m, cb, p, L.qkvg, QKVG_N, 16, a.res[cur], fw_hit ? 0 : a.ffn_out, fw_hit ? 0 : prev_post, L.attn_norm, fw_hit ? 0 : a.res[nxt], a.qkvg)
			base: f32 = L.is_swa ? 10000.0 : 1000000.0
			ff: u32 = L.is_swa ? 0xFFFFFFFF : m.rope_freqs
			win: u32 = L.is_swa ? m.swa_window : 0
			push := [16]u32{a.qkvg, L.q_norm, L.k_norm, ff, L.k_off, L.v_off, L.cap, win, a.part, ATT_SPLITS, 0, 0, core.f32w(base), core.f32w(m.eps), core.f32w(1.0 / math.sqrt(f32(HD))), 0}
			core.cmd_dispatch(cb, c, m.sh.attn_dec, N_KV, ATT_SPLITS, 1, push[:])
			core.cmd_barrier_cs(cb)
			pc := [8]u32{a.part, ATT_SPLITS, a.qkvg + 3072, a.mid, 0, 0, 0, 0}
			core.cmd_dispatch(cb, c, m.sh.attn_comb, N_HEAD, 1, 1, pc[:])
			core.cmd_barrier_cs(cb)
			mv_q4(m, cb, m.sh.mv_q4_copy, L.wo, N_EMBD, 16, a.mid, 0, 0, 0, 0, a.op_out)
		}
		if m.debug && !first do dbg_copy(m, cb, a.res[nxt], u32(il - 1))
		if first || fw_hit {
			// layer 0 (or fw-projected) prologue did not materialise a new residual: res[cur] is already current
			nxt = cur
		}
		cur = nxt
		// ---- FFN: residual += post_attn_norm(op_out); h = silu(gate)*up
		nxt = 1 - cur
		mv_q4(m, cb, m.sh.mv_q4_res_swiglu, L.gateup, N_FF, 8 * RPW_SWIGLU, a.res[cur], a.op_out, L.post_attn_norm, L.ffn_norm, a.res[nxt], a.ffn_h)
		cur = nxt
		mv_q4(m, cb, m.sh.mv_q4_copy_k7680, L.down, N_EMBD, 2 * RPW_DOWN, a.ffn_h, 0, 0, 0, 0, a.ffn_out)
	}
	// LM head: residual += post_ffn_norm(ffn_out); logits = W_emb . rmsnorm(residual)
	{
		E := m.tok_embd
		push := [16]u32{E.K, E.N, E.ql_off, E.qh_off, a.res[cur], a.ffn_out, m.layers[23].post_ffn_norm, m.output_norm, a.scratch, a.logits, E.sc_off, E.d_off, 0, 0, 0, core.f32w(m.eps)}
		core.cmd_dispatch(cb, c, m.sh.mv_q6_res, (E.N + 31) / 32, 1, 1, push[:])
		core.cmd_barrier_cs(cb)
		if m.debug do dbg_copy(m, cb, a.scratch, 23)
	}
	region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.logits * 4), dstOffset = 0, size = N_VOCAB * 4}
	vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	core.cmd_end(cb)
}

dbg_copy :: proc(m: ^Model, cb: vk.CommandBuffer, src: u32, slot: u32) {
	r := vk.BufferCopy{srcOffset = vk.DeviceSize(src * 4), dstOffset = vk.DeviceSize(slot * N_EMBD * 4), size = N_EMBD * 4}
	vk.CmdCopyBuffer(cb, m.acts.buf, m.dbg.buf, 1, &r)
	core.cmd_barrier(cb)
}

params_set :: proc(m: ^Model, pos: u32, tokens: []i32) {
	p := m.params.mapped
	(cast(^u32)&p[0])^ = pos
	(cast(^u32)&p[4])^ = u32(len(tokens))
	(cast(^u32)&p[8])^ = pos + u32(len(tokens))
	mem.copy(&p[16], raw_data(tokens), len(tokens) * 4)
}

// Embed `toks` using LFM3's token_embd into m.acts[m.act.res[0]] ([len(toks), N_EMBD] f32).
model_embed_tokens :: proc(m: ^Model, toks: []i32) {
	c := m.ctx
	core.vk_bind_buffers(c, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
	params_set(m, m.pos, toks)
	cb := m.work_cb
	core.cmd_begin(c, cb, true)
	E := m.tok_embd
	push := [7]u32{E.K, E.ql_off, E.qh_off, E.sc_off, E.d_off, m.act.res[0], 0}
	core.cmd_dispatch(cb, c, m.sh.embed, u32(len(toks)), 1, 1, push[:])
	core.cmd_barrier_cs(cb)
	core.cmd_end(cb)
	core.submit_wait(c, cb)
}

// Decode one token; logits land in m.io (host).
model_decode :: proc(m: ^Model, tok: i32) -> []f32 {
	if m.gen != nil {
		t := [1]i32{tok}
		l := core.generic_forward(m.gen, t[:], false)
		m.pos += 1
		return l[:N_VOCAB]
	}
	t := [1]i32{tok}
	params_set(m, m.pos, t[:])
	core.submit_wait(m.ctx, m.decode_cb)
	m.pos += 1
	return ([^]f32)(m.io.mapped)[:N_VOCAB]
}

prof_report :: proc(m: ^Model) {
	n := core.prof.n
	ts := make([]u64, n, context.temp_allocator)
	vk.GetQueryPoolResults(m.ctx.device, m.ctx.query_pool, 0, n, int(n) * 8, raw_data(ts), 8, {._64, .WAIT})
	totals: map[string]f64
	counts: map[string]int
	defer delete(totals)
	defer delete(counts)
	for i in 1 ..< n {
		dt := f64(ts[i] - ts[i - 1]) * m.ctx.timestamp_ns / 1000.0
		totals[core.prof.names[i]] += dt
		counts[core.prof.names[i]] += 1
	}
	total := f64(ts[n - 1] - ts[0]) * m.ctx.timestamp_ns / 1000.0
	fmt.printfln("GPU time per token: %.1f us over %d dispatches", total, n - 1)
	for k, v in totals do fmt.printfln("  %-22s %8.1f us  (%d)", k, v, counts[k])
}

// ============================================================================
// Merged from lfm3_prefill.odin
// ============================================================================

// Batched (prefill) forward pass: tensor-core GEMMs over ubatches of tokens.


SPV_RMSNORM_B :: #load("../../build/shaders/rmsnorm_b.spv")
SPV_MM_Q :: #load("../../build/shaders/mm_q.spv")
SPV_MM_CM2 :: #load("../../build/shaders/mm_cm2.spv")
SPV_MMV_Q4 :: #load("../../build/shaders/mmv_q4.spv")
SPV_MMV_TC :: #load("../../build/shaders/mmv_tc.spv")
SPV_MMV_TCF :: #load("../../build/shaders/mmv_tcf.spv")
SPV_ATTN_VF :: #load("../../build/shaders/attn_vf.spv")
VF_ATTN := true // verify: split-K attention over the key range (instead of the prefill flash-attention kernel)
TC_MIN: u32 = 4 // verify passes of at least this many tokens use the tensor-core matvec (flat in the token count)
SPV_MMV_Q6A :: #load("../../build/shaders/mmv_q6_argmax.spv")
SPV_ARGMAX :: #load("../../build/shaders/argmax_final.spv")
SPV_LMH_TC :: #load("../../build/shaders/lmh_tc.spv")
SPV_LMH_TCW :: #load("../../build/shaders/lmh_tcw.spv")
SPV_MMV_TCW :: #load("../../build/shaders/mmv_tcw.spv")
LMH_WG :: 184 // persistent workgroups of the verify LM head
MMV_T :: 32 // capacity (scratch sizing) for verify rows; the RDNA3 WMMA kernels run up to 32 rows (NT = 2 token tiles)
MMV_T_CHAIN :: 16 // chain verify / n-gram lookup cycles: at most this many rows
VERIFY_MAX: u32 = 16 // max rows per verify pass on this GPU (32 on RDNA3, set in create_batched_pipelines)
tc_idx :: proc(n: u32) -> int {return n > 16 ? 2 : (n > 8 ? 1 : 0)} // mmv_tc* pipeline index
TREE_TB :: 2048 // word offset of the draft-tree tables in the params buffer (shaders/lfm3_tree.glsl)
MMV_T_SMALL :: 8 // the CUDA-core verify kernels (mmv_q4, lmh_argmax) handle up to this many tokens per dispatch
MMV_KC: u32 = 2048
MMV_RPW: u32 = 2
NO_MMV := false
FUSE_CONV := true // verify: short conv fused into the in_proj epilogue
MMV_RPW_SQ: u32 = 1 // rows per warp for the small N=2048 projections (more workgroups in flight)
SPV_MM_CM2_DV :: #load("../../build/shaders/mm_cm2_dv.spv")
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

SPV_CONV_B :: #load("../../build/shaders/conv_b.spv")
SPV_QKROPE_B :: #load("../../build/shaders/qkrope_b.spv")
SPV_ATTN_PRE :: #load("../../build/shaders/attn_pre.spv")
SPV_ATTN_CM2 :: #load("../../build/shaders/attn_cm2.spv")
ATTN_CM2 := true
ATTN_CFG: [4]u32 = {128, 64, 16, 1}

GEMM_BM :: 128
GEMM_BN :: 128
LM_ROWS :: 128 // rows per LM-head GEMM chunk when all logits are requested

Batched :: struct {
	norm1, norm2:                    core.Pipeline,
	mm_f32, mm_f16, mm_swiglu, mm6: core.Pipeline,
	mm_f32_s:                       core.Pipeline,
	cm2_f32, cm2_swiglu, cm2_f32_s, cm2_swiglu_s: core.Pipeline, // BM = 64 variant for narrow outputs
	conv, qkrope, attn, attn2:       core.Pipeline,
	mmv_f32, mmv_sw, lmh:            [MMV_T + 1]core.Pipeline, // indexed by token count
	mmv_dn, mmv_sq, mmv_conv:        [MMV_T + 1]core.Pipeline, // same kernel as mmv_f32, separate names for profiling: K=7680 down, N=2048 out-projections
	argmax:                          core.Pipeline,
	lmh_tc, lmh_tc2:                 core.Pipeline, // lmh_tc2: 17 .. 32 rows (RDNA3 only)
	mmv_tc_f32, mmv_tc_sw, mmv_tc_conv: [2]core.Pipeline, // [0]: <= 8 tokens, [1]: 9 .. 16 tokens
	mmv_tcf_f32, mmv_tcf_sw, mmv_tcf_conv: [3]core.Pipeline, // same, fragment-order weights (Q4Mat.fq_off); [2]: 17 .. 32 tokens (RDNA3 only)
	mmv_tcf_f32w, mmv_tcf_f32w1:     [3]core.Pipeline, // f32w1: RT=1 variant for K <= 2048 (RDNA3: more workgroups) // TCF_NW warps per row tile (narrow outputs: more parallelism)
	attn_vf:                         core.Pipeline,
}
bp: Batched

ACC16_PROMO: u32 = 4
MM_ACC16: u32 = 1
SMALL_BM_N: u32 = 2048 // use BM=64 tiles when N <= this

create_batched_pipelines :: proc(m: ^Model) {
	c := m.ctx
	if g := os.get_env("GOJO_NOCM2", context.temp_allocator); g != "" do USE_CM2 = false
	if g := os.get_env("GOJO_CM2W", context.temp_allocator); g != "" do CM2_WHICH = u32(core.atoi(g))
	if g := os.get_env("GOJO_CM2", context.temp_allocator); g != "" {
		f := strings.split(g, ",", context.temp_allocator)
		CM2_NT = u32(core.atoi(f[0])); CM2_BM = u32(core.atoi(f[1])); CM2_BN = u32(core.atoi(f[2])); CM2_UNROLL = u32(core.atoi(f[3])); if len(f) > 4 do CM2_BK = u32(core.atoi(f[4]))
	}
	bp.norm1 = core.pipeline_create(c, "rmsnorm_b1", SPV_RMSNORM_B, {1}, 32)
	bp.norm2 = core.pipeline_create(c, "rmsnorm_b2", SPV_RMSNORM_B, {2}, 32)
	// spec: EPI, ACC16, WARPS_M, WQ6, FM, NT, FN
	bp.mm_f32 = core.pipeline_create(c, "mm_f32", SPV_MM_Q, {0, MM_ACC16, 2, 0, 4, 128, 4}, 32)
	bp.mm_f32_s = core.pipeline_create(c, "mm_f32_s", SPV_MM_Q, {0, MM_ACC16, 2, 0, 2, 128, 4}, 32)
	bp.mm_f16 = core.pipeline_create(c, "mm_f16", SPV_MM_Q, {1, MM_ACC16, 2, 0, 4, 128, 4}, 32)
	bp.mm_swiglu = core.pipeline_create(c, "mm_swiglu", SPV_MM_Q, {2, MM_ACC16, 2, 0, 4, 128, 4}, 32)
	bp.mm6 = core.pipeline_create(c, "mm_q6", SPV_MM_Q, {0, MM_ACC16, 2, 1, 4, 128, 4}, 32)
	if c.coopmat2 && USE_CM2 {
		cm2_spv := c.coopmat2_dv && os.get_env("GOJO_NODV", context.temp_allocator) == "" ? SPV_MM_CM2_DV : SPV_MM_CM2
		bp.cm2_f32 = core.pipeline_create(c, "cm2_f32", cm2_spv, {CM2_NT, CM2_BM, CM2_BN, CM2_BK, 0, CM2_UNROLL}, 0)
		if g := os.get_env("GOJO_CM2S", context.temp_allocator); g != "" {
			f := strings.split(g, ",", context.temp_allocator)
			for i in 0 ..< 5 do CM2S[i] = u32(core.atoi(f[i]))
			if len(f) > 5 do CM2S_MAXN = u32(core.atoi(f[5]))
		}
		bp.cm2_f32_s = core.pipeline_create(c, "cm2_f32_s", cm2_spv, {CM2S[0], CM2S[1], CM2S[2], CM2S[4], 0, CM2S[3]}, 0)
		bp.cm2_swiglu_s = core.pipeline_create(c, "cm2_swiglu_s", cm2_spv, {CM2S[0], CM2S[1], CM2S[2], CM2S[4], 1, CM2S[3]}, 0)
		if os.get_env("GOJO_SWS", context.temp_allocator) != "" do CM2_SW_SMALL = true
		bp.cm2_swiglu = core.pipeline_create(c, "cm2_swiglu", cm2_spv, {CM2_NT, CM2_BM, CM2_BN, CM2_BK, 1, CM2_UNROLL}, 0)
	} else do USE_CM2 = false
	if g := os.get_env("GOJO_KC", context.temp_allocator); g != "" do MMV_KC = u32(core.atoi(g))
	if g := os.get_env("GOJO_MRPW", context.temp_allocator); g != "" do MMV_RPW = u32(core.atoi(g))
	if os.get_env("GOJO_NOMMV", context.temp_allocator) != "" do NO_MMV = true
	if os.get_env("GOJO_NOFUSECONV", context.temp_allocator) != "" do FUSE_CONV = false
	if os.get_env("GOJO_NOVFATTN", context.temp_allocator) != "" do VF_ATTN = false
	bp.attn_vf = core.pipeline_create(c, "attn_vf", SPV_ATTN_VF, nil, 32)
	if g := os.get_env("GOJO_SQRPW", context.temp_allocator); g != "" do MMV_RPW_SQ = u32(core.atoi(g))
	if g := os.get_env("GOJO_TCMIN", context.temp_allocator); g != "" do TC_MIN = u32(core.atoi(g))
	if core.WMMA16 do TCF_RT_SW = 1 // RDNA3: 84 CUs want more, smaller swiglu tiles
	CONV_SERIAL = os.get_env("GOJO_CONVSER", context.temp_allocator) != ""
	if g := os.get_env("GOJO_TCFGU", context.temp_allocator); g != "" do TCF_GU = u32(core.atoi(g))
	if g := os.get_env("GOJO_NWSW", context.temp_allocator); g != "" do TCF_NW_SW = u32(core.atoi(g))
	if g := os.get_env("GOJO_NWF", context.temp_allocator); g != "" do TCF_NW_F = u32(core.atoi(g))
	if g := os.get_env("GOJO_NWC", context.temp_allocator); g != "" do TCF_NW_C = u32(core.atoi(g))
	if core.WMMA16 do TCF_RT_F, TCF_RT_N, TCF_RT_SW = 1, 1, 1 // RDNA3: more, smaller workgroups (measured on the RX 7900 XT)
	if g := os.get_env("GOJO_TCFNW", context.temp_allocator); g != "" do TCF_NW = u32(core.atoi(g))
	if g := os.get_env("GOJO_TCFRT", context.temp_allocator); g != "" {
		f := strings.split(g, ",", context.temp_allocator)
		TCF_RT_F = u32(core.atoi(f[0])); TCF_RT_N = u32(core.atoi(f[1])); TCF_RT_SW = u32(core.atoi(f[2]))
	}
	if g := os.get_env("GOJO_TCFWN", context.temp_allocator); g != "" do TCF_WIDE_N = u32(core.atoi(g))
	if core.WMMA16 && os.get_env("GOJO_VMAX16", context.temp_allocator) == "" do VERIFY_MAX = 32
	for nt in u32(1) ..= 2 {
		bp.mmv_tc_conv[nt - 1] = core.pipeline_create(c, "mmv_tc_conv", SPV_MMV_TC, {2, 4, nt}, 32)
		bp.mmv_tc_f32[nt - 1] = core.pipeline_create(c, "mmv_tc_f32", SPV_MMV_TC, {0, 4, nt}, 32)
		bp.mmv_tc_sw[nt - 1] = core.pipeline_create(c, "mmv_tc_sw", SPV_MMV_TC, {1, 4, nt}, 32)
		if core.WMMA16 {
			// RDNA3: one 16-token tile covers both token groups (spec: EPI, _, _, NW, workgroup, RT, weight bits)
			bp.mmv_tcf_conv[nt - 1] = core.pipeline_create(c, "mmv_tcw_conv", SPV_MMV_TCW, {2, 0, 0, TCF_NW_C, TCF_NW_C * 32, 1, 4, 1, TCF_GU}, 32)
			bp.mmv_tcf_f32[nt - 1] = core.pipeline_create(c, "mmv_tcw_f32", SPV_MMV_TCW, {0, 0, 0, TCF_NW_F, TCF_NW_F * 32, TCF_RT_F, 4, 1, TCF_GU}, 32)
			bp.mmv_tcf_f32w[nt - 1] = core.pipeline_create(c, "mmv_tcw_f32w", SPV_MMV_TCW, {0, 0, 0, TCF_NW, TCF_NW * 32, TCF_RT_N, 4, 1, TCF_GU}, 32)
			bp.mmv_tcf_f32w1[nt - 1] = core.pipeline_create(c, "mmv_tcw_f32w", SPV_MMV_TCW, {0, 0, 0, TCF_NW, TCF_NW * 32, 1, 4, 1, TCF_GU}, 32)
			bp.mmv_tcf_sw[nt - 1] = core.pipeline_create(c, "mmv_tcw_sw", SPV_MMV_TCW, {1, 0, 0, TCF_NW_SW, TCF_NW_SW * 32, TCF_RT_SW, 4, 1, TCF_GU}, 32)
			if nt == 2 && VERIFY_MAX > 16 {
				// 17 .. 32 rows: two 16-token B tiles per dequantized weight tile (spec constant 7 = NT)
				bp.mmv_tcf_conv[2] = core.pipeline_create(c, "mmv_tcw2_conv", SPV_MMV_TCW, {2, 0, 0, TCF_NW_C, TCF_NW_C * 32, 1, 4, 2, TCF_GU}, 32)
				bp.mmv_tcf_f32[2] = core.pipeline_create(c, "mmv_tcw2_f32", SPV_MMV_TCW, {0, 0, 0, TCF_NW_F, TCF_NW_F * 32, TCF_RT_F, 4, 2, TCF_GU}, 32)
				bp.mmv_tcf_f32w[2] = core.pipeline_create(c, "mmv_tcw2_f32w", SPV_MMV_TCW, {0, 0, 0, TCF_NW, TCF_NW * 32, TCF_RT_N, 4, 2, TCF_GU}, 32)
				bp.mmv_tcf_f32w1[2] = core.pipeline_create(c, "mmv_tcw2_f32w", SPV_MMV_TCW, {0, 0, 0, TCF_NW, TCF_NW * 32, 1, 4, 2, TCF_GU}, 32)
				bp.mmv_tcf_sw[2] = core.pipeline_create(c, "mmv_tcw2_sw", SPV_MMV_TCW, {1, 0, 0, TCF_NW_SW, TCF_NW_SW * 32, TCF_RT_SW, 4, 2, TCF_GU}, 32)
			}
			continue
		}
		bp.mmv_tcf_conv[nt - 1] = core.pipeline_create(c, "mmv_tcf_conv", SPV_MMV_TCF, {2, 4, nt, 8, 256, 1}, 32)
		bp.mmv_tcf_f32[nt - 1] = core.pipeline_create(c, "mmv_tcf_f32", SPV_MMV_TCF, {0, 4, nt, 8, 256, TCF_RT_F}, 32)
		bp.mmv_tcf_f32w[nt - 1] = core.pipeline_create(c, "mmv_tcf_f32w", SPV_MMV_TCF, {0, 4, nt, TCF_NW, TCF_NW * 32, TCF_RT_N}, 32)
		bp.mmv_tcf_f32w1[nt - 1] = bp.mmv_tcf_f32w[nt - 1]
		bp.mmv_tcf_sw[nt - 1] = core.pipeline_create(c, "mmv_tcf_sw", SPV_MMV_TCF, {1, 4, nt, 8, 256, TCF_RT_SW}, 32)
	}
	for t in u32(1) ..= MMV_T_SMALL {
		bp.mmv_f32[t] = core.pipeline_create(c, "mmv_f32", SPV_MMV_Q4, {t, 0, MMV_RPW}, 32)
		bp.mmv_dn[t] = core.pipeline_create(c, "mmv_down", SPV_MMV_Q4, {t, 0, MMV_RPW}, 32)
		bp.mmv_sq[t] = core.pipeline_create(c, "mmv_2048x2048", SPV_MMV_Q4, {t, 0, MMV_RPW_SQ}, 32)
		bp.mmv_conv[t] = core.pipeline_create(c, "mmv_conv", SPV_MMV_Q4, {t, 2, 1}, 32)
		bp.lmh[t] = core.pipeline_create(c, "lmh_argmax", SPV_MMV_Q6A, {t, t >= 7 ? 1 : 2}, 32) // RPW 2 spills at T >= 7
		bp.mmv_sw[t] = core.pipeline_create(c, "mmv_sw", SPV_MMV_Q4, {t, 1, max(MMV_RPW / 2, 1)}, 32)
	}
	bp.argmax = core.pipeline_create(c, "argmax", SPV_ARGMAX, nil, 32)
	if m.lmh_frag.N > 0 {
		rt: u32 = 4
		if g := os.get_env("GOJO_LMH_RT", context.temp_allocator); g != "" do rt = u32(core.atoi(g))
		if core.WMMA16 do LMH_TC_WG = LMH_WG // RDNA3 (84 CUs): fill every CU; 125 workgroups only suit the 46-SM RTX 3070 Ti
		if g := os.get_env("GOJO_LMH_WG", context.temp_allocator); g != "" do LMH_TC_WG = min(u32(core.atoi(g)), LMH_WG)
		if g := os.get_env("GOJO_LMH_MIN", context.temp_allocator); g != "" do LMH_TC_MIN = u32(core.atoi(g))
		bp.lmh_tc = core.pipeline_create(c, "lmh_tc", core.WMMA16 ? SPV_LMH_TCW : SPV_LMH_TC, {rt}, 32)
		if core.WMMA16 && VERIFY_MAX > 16 do bp.lmh_tc2 = core.pipeline_create(c, "lmh_tc2", SPV_LMH_TCW, {min(rt, 2), 2}, 32)
	}
	bp.conv = core.pipeline_create(c, "conv_b", SPV_CONV_B, nil, 32)
	bp.qkrope = core.pipeline_create(c, "qkrope_b", SPV_QKROPE_B, nil, 32)
	bp.attn = core.pipeline_create(c, "attn_pre", SPV_ATTN_PRE, nil, 32)
	if os.get_env("GOJO_NOATTN2", context.temp_allocator) != "" do ATTN_CM2 = false
	if g := os.get_env("GOJO_ATTN2", context.temp_allocator); g != "" {
		f := strings.split(g, ",", context.temp_allocator)
		for i in 0 ..< 4 do ATTN_CFG[i] = u32(core.atoi(f[i]))
	}
	ATTN_CM2 = ATTN_CM2 && c.coopmat2
	if ATTN_CM2 do bp.attn2 = core.pipeline_create(c, "attn_cm2", SPV_ATTN_CM2, ATTN_CFG[:], 0)
}

gemm_q4 :: proc(m: ^Model, cb: vk.CommandBuffer, p: core.Pipeline, W: core.Q4Mat, n_logical: u32, M: u32, a_off, c_off, ldc: u32, pair := false) {
	if M <= VERIFY_MAX && ((!NO_MMV && M >= TC_MIN) || M > MMV_T_SMALL) {
		sw := p.pipe == bp.mm_swiglu.pipe
		nt := tc_idx(M)
		if M > 16 && W.fq_off == 0 do panic("verify of more than 16 rows needs fragment-order weights")
		if W.fq_off != 0 {
			pc := [12]u32{M, n_logical, W.K, a_off, W.K, c_off, ldc, W.fq_off, W.fd_off, 0, 0, 0}
			rt1 := core.WMMA16 && W.K <= 2048 && n_logical <= TCF_WIDE_N && !sw
			pp := sw ? bp.mmv_tcf_sw[nt] : (n_logical <= TCF_WIDE_N ? (rt1 ? bp.mmv_tcf_f32w1[nt] : bp.mmv_tcf_f32w[nt]) : bp.mmv_tcf_f32[nt])
			if core.prof.enabled do pp.name = fmt.tprintf("%s N=%d K=%d", pp.name, n_logical, W.K)
			rows := 16 * (sw ? TCF_RT_SW : (n_logical <= TCF_WIDE_N ? (rt1 ? 1 : TCF_RT_N) : TCF_RT_F))
			core.cmd_dispatch(cb, m.ctx, pp, (n_logical + rows - 1) / rows, 1, 1, pc[:])
		} else {
			pc := [12]u32{M, n_logical, W.K, a_off, W.K, c_off, ldc, W.qs_off, W.d_off, 0, 0, 0}
			core.cmd_dispatch(cb, m.ctx, sw ? bp.mmv_tc_sw[min(nt, 1)] : bp.mmv_tc_f32[min(nt, 1)], (n_logical + 15) / 16, 1, 1, pc[:])
		}
		core.cmd_barrier_cs(cb)
		return
	}
	if M <= min(VERIFY_MAX, MMV_T_SMALL) && !NO_MMV {
		sw := p.pipe == bp.mm_swiglu.pipe
		kc := W.K <= MMV_KC ? W.K : (W.K % MMV_KC == 0 ? MMV_KC : 1920)
		assert(W.K % kc == 0)
		pc := [16]u32{M, n_logical, W.K, a_off, W.K, c_off, ldc, W.qs_off, W.d_off, kc, 0, 0, 0, 0, 0, 0}
		rows_per_wg: u32 = 8 * (sw ? max(MMV_RPW / 2, 1) : MMV_RPW)
		sq := !sw && W.K <= 2048 && n_logical == 2048
		if sq do rows_per_wg = 8 * MMV_RPW_SQ
		pp := sw ? bp.mmv_sw[M] : (W.K > 2048 ? bp.mmv_dn[M] : (sq ? bp.mmv_sq[M] : bp.mmv_f32[M]))
		core.cmd_dispatch(cb, m.ctx, pp, (n_logical + rows_per_wg - 1) / rows_per_wg, 1, 1, pc[:])
		core.cmd_barrier_cs(cb)
		return
	}
	if USE_CM2 && ((CM2_WHICH & 1 != 0 && p.pipe == bp.mm_f32.pipe) || (CM2_WHICH & 2 != 0 && p.pipe == bp.mm_swiglu.pipe)) {
		sw := p.pipe == bp.mm_swiglu.pipe
		pc := [12]u32{n_logical, M, W.K, W.qs_off, W.d_off, a_off, W.K, c_off, ldc, sw ? 2 * n_logical : n_logical, 0, 0}
		if (!sw && n_logical <= CM2S_MAXN) || (sw && CM2_SW_SMALL) {
			pp := sw ? bp.cm2_swiglu_s : bp.cm2_f32_s
			core.cmd_dispatch(cb, m.ctx, pp, (n_logical + CM2S[1] - 1) / CM2S[1], (M + CM2S[2] - 1) / CM2S[2], 1, pc[:])
		} else do core.cmd_dispatch(cb, m.ctx, sw ? bp.cm2_swiglu : bp.cm2_f32, (n_logical + CM2_BM - 1) / CM2_BM, (M + CM2_BN - 1) / CM2_BN, 1, pc[:])
		core.cmd_barrier_cs(cb)
		return
	}
	push := [12]u32{M, n_logical, W.K, a_off, W.K, c_off, ldc, W.qs_off, W.d_off, 0, 0, 0}
	ncols := pair ? 2 * n_logical : n_logical
	pp := p
	bm: u32 = GEMM_BM
	if p.pipe == bp.mm_f32.pipe && ncols <= SMALL_BM_N {pp = bp.mm_f32_s; bm = 64}
	core.cmd_dispatch(cb, m.ctx, pp, (ncols + GEMM_BN - 1) / GEMM_BN, (M + bm - 1) / bm, 1, push[:])
	core.cmd_barrier_cs(cb)
}

norm_b :: proc(m: ^Model, cb: vk.CommandBuffer, mode: int, M: u32, in_off, delta_off, postw, prew, res_out, x_off: u32, tap_layer := -1) {
	push := [10]u32{in_off, delta_off, postw, prew, res_out, x_off, 0, core.f32w(m.eps), 0xFFFFFFFF, 0}
	if tap_layer >= 0 && m.bd != nil {
		// the drafter tap of this layer's residual is written by the norm kernel itself (no copy + barrier)
		n_tap := u32(len(m.bd.target_layer_ids))
		for tl, ti in m.bd.target_layer_ids do if tl == tap_layer {
			push[8] = m.act.tap + u32(ti) * N_EMBD
			push[9] = n_tap * N_EMBD
		}
	}
	core.cmd_dispatch(cb, m.ctx, mode == 1 ? bp.norm1 : bp.norm2, M, 1, 1, push[:])
	core.cmd_barrier_cs(cb)
}

// Drafter taps: the GGUF's target_layers count the layer AFTER the tap, i.e. id L = the residual entering layer L
// (= output of layer L - 1; lfm3-metal's converter subtracts 1). Copy rows 0..n-1 of the residual `res_off`
// (= input of `layer`, 24 = the final residual) into act.tap.
record_taps :: proc(m: ^Model, cb: vk.CommandBuffer, n: u32, layer: int, res_off: u32) {
	if m.bd == nil do return
	a := &m.act
	n_tap := u32(len(m.bd.target_layer_ids))
	for tl, ti in m.bd.target_layer_ids do if tl == layer {
		regs := make([]vk.BufferCopy, n, context.temp_allocator)
		for t in 0 ..< n {
			regs[t] = vk.BufferCopy{
				srcOffset = vk.DeviceSize(res_off + t * N_EMBD) * 4,
				dstOffset = vk.DeviceSize(a.tap + (t * n_tap + u32(ti)) * N_EMBD) * 4,
				size = N_EMBD * 4,
			}
		}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.acts.buf, n, raw_data(regs))
		core.cmd_barrier(cb)
	}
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
		core.cmd_dispatch(cb, c, m.sh.embed, n, 1, 1, push[:])
		core.cmd_barrier_cs(cb)
	}
	cur := 0
	for il in 0 ..< 24 {
		L := &m.layers[il]
		first := il == 0
		nxt := 1 - cur
		// operator input: x = norm(residual (+ pending ffn delta))
		if first {
			norm_b(m, cb, 1, n, a.res[cur], 0, 0, L.attn_norm, 0, a.xb * 2, m.fw.loaded ? -1 : il)
			nxt = cur
		} else {
			norm_b(m, cb, 2, n, a.res[cur], a.ffn_out, m.layers[il - 1].post_ffn_norm, L.attn_norm, a.res[nxt], a.xb * 2, m.fw.loaded ? -1 : il)
			if m.fw.loaded && m.fw.layers[il - 1].n_dir > 0 {
				core.freeweights_apply(&m.fw, cb, c, il - 1, a.res[nxt], N_EMBD, n)
				norm_b(m, cb, 1, n, a.res[nxt], 0, 0, L.attn_norm, 0, a.xb * 2)
			}
		}
		cur = nxt
		if m.fw.loaded do record_taps(m, cb, n, il, a.res[cur]) // res[cur] is now layer il's input (else the norm kernel wrote the tap)
		if !L.is_attn && m.verify && n <= VERIFY_MAX && !NO_MMV && FUSE_CONV {
			// in_proj with the short conv in its epilogue (writes y f16 and per-token conv history directly)
			W := L.in_proj
			pc := [16]u32{n, N_EMBD, W.K, a.xb * 2, W.K, a.mid * 2, N_EMBD, W.qs_off, W.d_off, W.K, 0, 0, L.conv_w, L.state_off, L.hist_off, m.tree ? (CONV_SERIAL ? 3 : 1) : 0}
			if (n >= TC_MIN || n > MMV_T_SMALL) && W.fq_off != 0 {
				pc[7] = W.fq_off
				pc[8] = W.fd_off
				core.cmd_dispatch(cb, c, bp.mmv_tcf_conv[tc_idx(n)], N_EMBD / 16, 1, 1, pc[:])
			} else if m.tree {
				panic("tree verify needs the fragment-order conv kernel (mmv_tcf_conv)")
			} else if n >= TC_MIN || n > MMV_T_SMALL do core.cmd_dispatch(cb, c, bp.mmv_tc_conv[n > 8 ? 1 : 0], N_EMBD / 16, 1, 1, pc[:])
			else do core.cmd_dispatch(cb, c, bp.mmv_conv[n], N_EMBD / 8, 1, 1, pc[:])
			core.cmd_barrier_cs(cb)
			gemm_q4(m, cb, bp.mm_f32, L.out_proj, N_EMBD, n, a.mid * 2, a.op_out, N_EMBD)
		} else if !L.is_attn {
			gemm_q4(m, cb, bp.mm_f32, L.in_proj, 3 * N_EMBD, n, a.xb * 2, a.big, 3 * N_EMBD)
			push := [6]u32{a.big, a.mid * 2, L.conv_w, L.state_off, n, m.verify ? L.hist_off : 0}
			core.cmd_dispatch(cb, c, bp.conv, n * N_EMBD / 256, 1, 1, push[:])
			core.cmd_barrier_cs(cb)
			if !m.verify {
				sc := vk.BufferCopy{srcOffset = vk.DeviceSize(L.state_off + 6 * N_EMBD) * 4, dstOffset = vk.DeviceSize(L.state_off) * 4, size = 6 * N_EMBD * 4}
				vk.CmdCopyBuffer(cb, m.acts.buf, m.acts.buf, 1, &sc)
				core.cmd_barrier(cb)
			}
			gemm_q4(m, cb, bp.mm_f32, L.out_proj, N_EMBD, n, a.mid * 2, a.op_out, N_EMBD)
		} else {
			gemm_q4(m, cb, bp.mm_f32, L.qkvg, QKVG_N, n, a.xb * 2, a.big, QKVG_N)
			base: f32 = L.is_swa ? 10000.0 : 1000000.0
			ff: u32 = L.is_swa ? 0xFFFFFFFF : m.rope_freqs
			win: u32 = L.is_swa ? m.swa_window : 0
			{
				push := [12]u32{a.big, L.q_norm, L.k_norm, ff, L.k_off, L.v_off, L.cap, a.scratch * 2, core.f32w(base), core.f32w(m.eps), core.f32w(1.0 / 11.313708498984761), m.tree ? 1 : 0}
				core.cmd_dispatch(cb, c, bp.qkrope, n, 24, 1, push[:])
				core.cmd_barrier_cs(cb)
			}
			if m.verify && n <= VERIFY_MAX && VF_ATTN {
				push := [9]u32{a.scratch * 2, L.k_off, L.v_off, L.cap, win, a.partv, ATT_SPLITS, N_HEAD * ATT_SPLITS * 132, m.tree ? 1 : 0}
				core.cmd_dispatch(cb, c, bp.attn_vf, N_KV, ATT_SPLITS, n, push[:])
				core.cmd_barrier_cs(cb)
				pc := [8]u32{a.partv, ATT_SPLITS, a.big + 3072, a.mid * 2, QKVG_N, N_HEAD * ATT_SPLITS * 132, N_EMBD, 1}
				core.cmd_dispatch(cb, c, m.sh.attn_comb, N_HEAD, n, 1, pc[:])
				core.cmd_barrier_cs(cb)
			} else {
				push := [8]u32{a.scratch * 2, L.k_off, L.v_off, L.cap, win, a.mid * 2, a.big + 3072, n}
				if ATTN_CM2 do core.cmd_dispatch(cb, c, bp.attn2, (n + ATTN_CFG[1] / (ATTN_CFG[3] == 1 ? 4 : 1) - 1) / (ATTN_CFG[1] / (ATTN_CFG[3] == 1 ? 4 : 1)), ATTN_CFG[3] == 1 ? N_KV : N_HEAD, 1, push[:])
				else do core.cmd_dispatch(cb, c, bp.attn, (n + 15) / 16, N_KV, 1, push[:])
				core.cmd_barrier_cs(cb)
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
	if m.gen != nil {
		out: [dynamic]f32
		last: []f32
		for start := 0; start < len(toks); start += int(m.ubatch) {
			n := min(int(m.ubatch), len(toks) - start)
			last = core.generic_forward(m.gen, toks[start:][:n], all_logits)
			if all_logits do append(&out, ..last)
		}
		m.pos += u32(len(toks))
		return all_logits ? out[:] : last[:N_VOCAB]
	}
	c := m.ctx
	a := &m.act
	out: [dynamic]f32
	if all_logits do reserve(&out, len(toks) * N_VOCAB)
	for start := 0; start < len(toks); start += int(m.ubatch) {
		n := u32(min(int(m.ubatch), len(toks) - start))
		params_set(m, m.pos, toks[start:][:n])
		cb := m.work_cb
		core.cmd_begin(c, cb, true)
		if core.prof.enabled {
			vk.CmdResetQueryPool(cb, c.query_pool, 0, 1024)
			vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, c.query_pool, 0)
			core.prof.names[0] = "start"
			core.prof.n = 1
		}
		cur := record_batch(m, cb, n)
		E := m.tok_embd
		if !all_logits {
			if m.bd != nil && slice.contains(m.bd.target_layer_ids[:], 24) {
				// materialize the last layer's output rows for the drafter tap (the head below fuses it for the last row only)
				norm_b(m, cb, 2, n, a.res[cur], a.ffn_out, m.layers[23].post_ffn_norm, m.output_norm, a.res[1 - cur], a.xb * 2)
				record_taps(m, cb, n, 24, a.res[1 - cur])
			}
			// LM head on the last row only (fused residual update + final norm in the matvec prologue)
			push := [16]u32{E.K, E.N, E.ql_off, E.qh_off, a.res[cur] + (n - 1) * N_EMBD, a.ffn_out + (n - 1) * N_EMBD, m.layers[23].post_ffn_norm, m.output_norm, a.scratch, a.logits, E.sc_off, E.d_off, 0, 0, 0, core.f32w(m.eps)}
			core.cmd_dispatch(cb, c, m.sh.mv_q6_res, (E.N + 31) / 32, 1, 1, push[:])
			core.cmd_barrier_cs(cb)
			region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.logits * 4), dstOffset = 0, size = N_VOCAB * 4}
			vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
		} else {
			norm_b(m, cb, 2, n, a.res[cur], a.ffn_out, m.layers[23].post_ffn_norm, m.output_norm, a.res[1 - cur], a.xb * 2)
			record_taps(m, cb, n, 24, a.res[1 - cur])
			for r0: u32 = 0; r0 < n; r0 += LM_ROWS {
				rows := min(LM_ROWS, n - r0)
				push := [12]u32{rows, E.N, E.K, a.xb * 2 + r0 * N_EMBD, E.K, a.logits, N_VOCAB, E.ql_off, E.d_off, E.qh_off, E.sc_off, 0}
				core.cmd_dispatch(cb, c, bp.mm6, (E.N + GEMM_BN - 1) / GEMM_BN, (rows + GEMM_BM - 1) / GEMM_BM, 1, push[:])
				core.cmd_barrier_cs(cb)
				region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.logits * 4), dstOffset = vk.DeviceSize(r0) * N_VOCAB * 4, size = vk.DeviceSize(rows) * N_VOCAB * 4}
				vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
				core.cmd_barrier(cb)
			}
		}
		hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
		core.cmd_end(cb)
		core.submit_wait(c, cb)
		if m.bd != nil {
			core.dflash_inject_from(m.bd, m.acts.buf, a.tap, n, m.pos)
			core.vk_bind_buffers(c, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
		}
		m.pos += n
		if all_logits do append(&out, ..([^]f32)(m.io.mapped)[:int(n) * N_VOCAB])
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
	assert(m.spec && n <= VERIFY_MAX)
	params_set(m, m.pos, toks)
	cb := m.work_cb
	core.cmd_begin(c, cb, true)
	if core.prof.enabled {
		vk.CmdResetQueryPool(cb, c.query_pool, 0, 1024)
		vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, c.query_pool, 0)
		core.prof.names[0] = "start"
		core.prof.n = 1
	}
	m.verify = true
	cur := record_batch(m, cb, n)
	m.verify = false
	norm_b(m, cb, 2, n, a.res[cur], a.ffn_out, m.layers[23].post_ffn_norm, m.output_norm, a.res[1 - cur], a.xb * 2, m.fw.loaded ? -1 : 24)
	if m.fw.loaded do record_taps(m, cb, n, 24, a.res[1 - cur])
	record_lmh_argmax(m, cb, n)
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.SHADER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.COMPUTE_SHADER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	core.cmd_end(cb)
	core.submit_wait(c, cb)
	res := ([^]i32)(m.io.mapped)
	for r in 0 ..< int(n) do argmax[r] = res[r]
}

// Keep the first n_keep verified tokens: conv states roll to the history entry of token n_keep-1.
model_commit :: proc(m: ^Model, n_keep: u32) {
	c := m.ctx
	cb := m.work_cb
	core.cmd_begin(c, cb, true)
	regions: [24]vk.BufferCopy
	nr := 0
	for &L in m.layers {
		if L.is_attn do continue
		regions[nr] = {srcOffset = vk.DeviceSize(L.hist_off + (n_keep - 1) * 6 * N_EMBD) * 4, dstOffset = vk.DeviceSize(L.state_off) * 4, size = 6 * N_EMBD * 4}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.acts.buf, 1, &regions[nr])
		nr += 1
	}
	core.cmd_end(cb)
	core.submit_wait(c, cb)
	m.pos += n_keep
}

// ============================================================================
// Merged from lfm3_spec.odin
// ============================================================================

// Speculative verification & generation for LFM3 using DFlash / DFlash 2 / DSpark (-md draft.gguf)
// and Context N-gram Lookup. All verified tokens match plain greedy decoding bit-for-bit.


SPV_COMMIT :: #load("../../build/shaders/commit.spv")
SPV_KV_COMPACT :: #load("../../build/shaders/kv_compact.spv")
SPV_LFM3_ACCEPT :: #load("../../build/shaders/lfm3_accept.spv")
Q_TS: u32 // GOJO_Q_TS=1: GPU timestamps of queued cycles (query base of the slot being recorded)
Q_CT :: TREE_TB + 800 // queued cycles: control words in params (shaders/lfm3_accept.comp)

// Q4_0 matrix packed as usual, plus (spec builds) a copy in mmv_tcf's fragment order.
pk_q4x :: proc(m: ^Model, p: ^core.Packer, ts: []^core.GGUF_Tensor, dry: bool) -> core.Q4Mat {
	W := core.pk_q4(p, ts, dry)
	if m.spec && Q4_FRAG && os.get_env("GOJO_NOQ4FRAG", context.temp_allocator) == "" {
		K := int(W.K)
		N := int(W.N)
		assert(K % 128 == 0 && N % 16 == 0)
		NG := K / 128
		nrt := N / 16
		q_o := core.pk_alloc(p, nrt * NG * 32 * 32)
		s_o := core.pk_alloc(p, nrt * NG * 8 * 16)
		if !dry {
			rows := make([][]u8, N, context.temp_allocator)
			r := 0
			for t in ts {
				rb := K / 32 * 18
				for i in 0 ..< int(t.dims[1]) {rows[r] = t.data[i * rb:][:rb]; r += 1}
			}
			CH :: 64
			for t0 := 0; t0 < nrt; t0 += CH {
				ntl := min(CH, nrt - t0)
				core.uploader_reserve(p.ctx, &p.up, p.dst, ntl * NG * (32 * 32 + 128) + 64)
				qd := slice.reinterpret([]u32, core.uploader_alloc(p.ctx, &p.up, p.dst, q_o + t0 * NG * 1024, ntl * NG * 1024))
				sd := slice.reinterpret([]f16, core.uploader_alloc(p.ctx, &p.up, p.dst, s_o + t0 * NG * 128, ntl * NG * 128))
				for tl in 0 ..< ntl {
					rt := t0 + tl
					for grp in 0 ..< NG {
						tb := tl * NG + grp
						if core.WMMA16 {
							// RDNA3 (mmv_tcw.comp): per row 8 slices x 2 words (element 2p at bit 4p, 2p + 1 at bit 16 + 4p), 4 scales
							for row in 0 ..< 16 {
								// uvec4 [j = slice / 2][row]: word of (slice s, wi) = ((tb * 4 + s / 2) * 16 + row) * 4 + (s & 1) * 2 + wi
								w := qd[tb * 256:][:256]
								if row == 0 do for &x in w do x = 0
								for b in 0 ..< 4 {
									blk := rows[rt * 16 + row][(grp * 4 + b) * 18:]
									sd[(tb * 16 + row) * 4 + b] = (^f16)(&blk[0])^
									for half in 0 ..< 2 {
										s := b * 2 + half
										for e in 0 ..< 16 {
											q := half == 0 ? blk[2 + e] & 15 : blk[2 + e] >> 4
											wi := e >> 3; el := e & 7
											w[((s >> 1) * 16 + row) * 4 + (s & 1) * 2 + wi] |= u32(q) << u32((el & 1) * 16 + 4 * (el >> 1))
										}
									}
								}
							}
							continue
						}
						for gg in 0 ..< 8 do for h in 0 ..< 2 do for b in 0 ..< 4 {
							blk := rows[rt * 16 + gg + h * 8][(grp * 4 + b) * 18:]
							sd[(tb * 8 + gg) * 8 + h * 4 + b] = (^f16)(&blk[0])^
						}
						for lane in 0 ..< 32 {
							gg := lane >> 2; c := lane & 3
							w := qd[(tb * 32 + lane) * 8:][:8]
							for s in 0 ..< 8 {
								x: u32 = 0
								for e in 0 ..< 8 {
									row := rt * 16 + gg + FRAG_ROW[e]
									k := grp * 128 + s * 16 + 2 * c + FRAG_COL[e]
									blk := rows[row][(k / 32) * 18:]
									j := k % 32
									q := j < 16 ? blk[2 + j] & 15 : blk[2 + j - 16] >> 4
									x |= u32(q) << (4 * u32(e))
								}
								w[s] = x
							}
						}
					}
				}
			}
		}
		W.fq_off = u32(q_o / 16)
		W.fd_off = u32(s_o / 16)
	}
	return W
}

TCF_RT_F: u32 = 1  // 16-row tiles per workgroup: wide f32 outputs / narrow f32 outputs / swiglu (GOJO_TCFRT=f,n,sw)
TCF_RT_N: u32 = 2
TCF_RT_SW: u32 = 2
TCF_NW_SW: u32 = 8
CONV_SERIAL := false // GOJO_CONVSER: the original one-thread-per-channel tree conv epilogue (A/B)
TCF_GU: u32 = 1 // K groups whose weight loads mmv_tcw issues together (GOJO_TCFGU)
TCF_NW_F: u32 = 8
TCF_NW_C: u32 = 8
TCF_NW: u32 = 8     // warps per row tile for outputs of at most TCF_WIDE_N rows (GOJO_TCFNW)
TCF_WIDE_N: u32 = 3088
Q4_FRAG := true // GOJO_NOQ4FRAG=1: verify reads the regular Q4 layout (mmv_tc)

Q6Frag :: struct {
	q_off, s_off: u32, // uvec4 units
	N:            u32,
}

LMH_TC_MIN: u32 = 2 // rows from which the tensor-core verify LM head is used
LMH_TC_WG: u32 = 125
// fragment element e of lane (g, c) -> (row offset, column offset from 2c) within a 16 x 16 k-slice (see mmv_tc.comp)
FRAG_ROW := [8]int{0, 0, 0, 0, 8, 8, 8, 8}
FRAG_COL := [8]int{0, 1, 8, 9, 0, 1, 8, 9}

// Repack a Q6_K [N, 2048] matrix into lmh_tc's fragment order (see shaders/lmh_tc.comp).
pk_q6_frag :: proc(p: ^core.Packer, t: ^core.GGUF_Tensor, dry: bool) -> Q6Frag {
	assert(t.type == .Q6_K && t.dims[0] == 2048 && t.dims[1] % 16 == 0)
	K :: 2048
	NG :: K / 128
	N := int(t.dims[1])
	nrt := N / 16
	q_o := core.pk_alloc(p, nrt * NG * 32 * 48)
	s_o := core.pk_alloc(p, nrt * NG * 256)
	if !dry {
		CH :: 128 // row tiles per upload chunk
		for t0 := 0; t0 < nrt; t0 += CH {
			ntl := min(CH, nrt - t0)
			core.uploader_reserve(p.ctx, &p.up, p.dst, ntl * NG * (32 * 48 + 256) + 64)
			qd := slice.reinterpret([]u32, core.uploader_alloc(p.ctx, &p.up, p.dst, q_o + t0 * NG * 32 * 48, ntl * NG * 32 * 48))
			sd := slice.reinterpret([]f16, core.uploader_alloc(p.ctx, &p.up, p.dst, s_o + t0 * NG * 256, ntl * NG * 256))
			for tl in 0 ..< ntl {
				rt := t0 + tl
				for grp in 0 ..< NG {
					tb := tl * NG + grp
					for row in 0 ..< 16 {
						blk := t.data[((rt * 16 + row) * (K / 256) + grp / 2) * 210:][:210]
						d := f32((^f16)(&blk[208])^)
						for s in 0 ..< 8 {
							idx := (grp & 1) * 128 + s * 16
							n := idx / 128; j := (idx % 128) / 32; l := idx % 32
							sc := f32(i8(blk[192 + n * 8 + l / 16 + 2 * j]))
							sd[tb * 128 + row * 8 + s] = f16(d * sc)
						}
						if core.WMMA16 {
							// RDNA3 (lmh_tcw.comp): per row 12 words: lows 2 per slice (element 2p at bit 4p, 2p + 1 at bit 16 + 4p),
							// then highs 1 per slice (element 2p at bit 2p, 2p + 1 at bit 16 + 2p)
							w := qd[tb * 384:][:384] // uvec4 [k][row]: lows slice s -> k = s / 2, comp (s & 1) * 2 + wi; highs slice s -> k = 4 + s / 4, comp s & 3
							if row == 0 do for &x in w do x = 0
							for s in 0 ..< 8 {
								for e in 0 ..< 16 {
									idx := (grp & 1) * 128 + s * 16 + e
									n := idx / 128; j := (idx % 128) / 32; l := idx % 32
									ql := blk[n * 64 + l + (j & 1) * 32]
									qh := blk[128 + n * 32 + l]
									q := u32((ql >> (u8(j >> 1) * 4)) & 15) | (u32((qh >> (2 * u8(j))) & 3) << 4)
									wi := e >> 3; el := e & 7
									w[((s >> 1) * 16 + row) * 4 + (s & 1) * 2 + wi] |= (q & 15) << u32((el & 1) * 16 + 4 * (el >> 1))
									w[((4 + (s >> 2)) * 16 + row) * 4 + (s & 3)] |= (q >> 4) << u32((e & 1) * 16 + 2 * (e >> 1))
								}
							}
						}
					}
					if core.WMMA16 do continue
					for lane in 0 ..< 32 {
						gg := lane >> 2; c := lane & 3
						w := qd[(tb * 32 + lane) * 12:][:12]
						for &x in w do x = 0
						for s in 0 ..< 8 {
							for e in 0 ..< 8 {
								row := rt * 16 + gg + FRAG_ROW[e]
								idx := (grp & 1) * 128 + s * 16 + 2 * c + FRAG_COL[e]
								blk := t.data[(row * (K / 256) + grp / 2) * 210:][:210]
								n := idx / 128; j := (idx % 128) / 32; l := idx % 32
								ql := blk[n * 64 + l + (j & 1) * 32]
								qh := blk[128 + n * 32 + l]
								q := u32((ql >> (u8(j >> 1) * 4)) & 15) | (u32((qh >> (2 * u8(j))) & 3) << 4)
								w[s] |= (q & 15) << (4 * u32(e))
								w[8 + s / 2] |= (q >> 4) << (u32((s & 1) * 8 + e) * 2)
							}
						}
					}
				}
			}
		}
	}
	return {q_off = u32(q_o / 16), s_off = u32(s_o / 16), N = u32(N)}
}

// Verify LM head over the n normed rows in act.xb (f16) with fused argmax -> io u32 [n]; groups of <= 8 rows.
record_lmh_argmax :: proc(m: ^Model, cb: vk.CommandBuffer, n: u32) {
	c := m.ctx
	a := &m.act
	E := m.tok_embd
	if m.lmh_frag.N > 0 && n >= LMH_TC_MIN {
		F := m.lmh_frag
		push := [8]u32{F.q_off, F.s_off, F.N, a.xb * 2, a.cand, 0, 0, 0}
		wide := n > 16
		core.cmd_dispatch(cb, c, wide ? bp.lmh_tc2 : bp.lmh_tc, LMH_TC_WG, 1, 1, push[:])
		core.cmd_barrier_cs(cb)
		pa := [4]u32{a.cand, LMH_TC_WG, wide ? 32 : 16, 0}
		core.cmd_dispatch(cb, c, bp.argmax, n, 1, 1, pa[:])
		return
	}
	for r0: u32 = 0; r0 < n; r0 += MMV_T_SMALL {
		k := min(MMV_T_SMALL, n - r0)
		push := [12]u32{E.K, E.N, E.ql_off, E.qh_off, E.sc_off, E.d_off, a.xb * 2 + r0 * N_EMBD, a.cand + r0 * LMH_WG * 2, 0, k, 0, 0}
		core.cmd_dispatch(cb, c, bp.lmh[k], LMH_WG, 1, 1, push[:])
	}
	core.cmd_barrier(cb)
	for r0: u32 = 0; r0 < n; r0 += MMV_T_SMALL {
		k := min(MMV_T_SMALL, n - r0)
		pa := [4]u32{a.cand + r0 * LMH_WG * 2, LMH_WG, k, r0}
		core.cmd_dispatch(cb, c, bp.argmax, k, 1, 1, pa[:])
	}
}

// verify pass body: LFM3 over params.p_tokens[0..n) at params.p_pos, per-row argmax -> io u32 [n]
record_verify :: proc(m: ^Model, cb: vk.CommandBuffer, n: u32) {
	c := m.ctx
	a := &m.act
	m.verify = true
	cur := record_batch(m, cb, n)
	m.verify = false
	norm_b(m, cb, 2, n, a.res[cur], a.ffn_out, m.layers[23].post_ffn_norm, m.output_norm, a.res[1 - cur], a.xb * 2, m.fw.loaded ? -1 : 24)
	if m.fw.loaded do record_taps(m, cb, n, 24, a.res[1 - cur])
	record_lmh_argmax(m, cb, n)
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.SHADER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.COMPUTE_SHADER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
}

// Pre-recorded verify cycle for n rows: commit the previous conv state, move the previous tree's accepted K / V
// rows into place (no-op unless the host set a move count), then the (chain or tree) verify.
cycle_ts_read :: proc(m: ^Model) {
	ts: [2]u64
	vk.GetQueryPoolResults(m.ctx.device, m.ctx.query_pool, 1020, 2, 16, &ts[0], 8, {._64, .WAIT})
	t0: u64
	vk.GetQueryPoolResults(m.ctx.device, m.ctx.query_pool, 1018, 1, 8, &t0, 8, {._64, .WAIT})
	if os.get_env("GOJO_CYCLE_TS", context.temp_allocator) == "2" do fmt.eprintfln("cyc %d pos %d verify %.0f draft %.0f", CYCLE_N, m.pos, f64(ts[1] - ts[0]) * m.ctx.timestamp_ns / 1000.0, f64(ts[0] - t0) * m.ctx.timestamp_ns / 1000.0)
	CYCLE_GPU_US += f64(ts[1] - ts[0]) * m.ctx.timestamp_ns / 1000.0
	CYCLE_TOT_US += f64(ts[1] - t0) * m.ctx.timestamp_ns / 1000.0
	CYCLE_N += 1
}
CYCLE_TS := false // GOJO_CYCLE_TS=1: report the GPU time of each pre-recorded verify cycle
CYCLE_GPU_US: f64
CYCLE_TOT_US: f64
CYCLE_N: int
TREE_CMP := false // GOJO_TREE_CMP=1: check the GPU-built tree against the host builder every cycle
HOST_LAST_DONE: time.Tick
HOST_GAP_S, HOST_SUB_S: f64
HOST_GAP_N: int
record_cycle_cb :: proc(m: ^Model, commit_p, kvc_p: core.Pipeline, n: u32, tree: bool) -> vk.CommandBuffer {
	cb := core.cmd_alloc(m.ctx)
	record_cycle_cb_into(m, cb, commit_p, kvc_p, n, tree)
	return cb
}

record_cycle_cb_into :: proc(m: ^Model, cb: vk.CommandBuffer, commit_p, kvc_p: core.Pipeline, n: u32, tree: bool, acc_p: core.Pipeline = {}) {
	core.cmd_begin(m.ctx, cb, false)
	if CYCLE_TS {
		vk.CmdResetQueryPool(cb, m.ctx.query_pool, 1020, 2)
		vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, m.ctx.query_pool, 1020)
	}
	push: [27]u32
	nl: u32 = 0
	nattn: u32 = 0
	for &L in m.layers {
		if L.is_attn {nattn += 1; continue}
		push[1 + nl] = L.state_off
		push[14 + nl] = L.hist_off
		nl += 1
	}
	push[0] = nl
	core.cmd_dispatch(cb, m.ctx, commit_p, 6 * N_EMBD / 256, nl, 1, push[:])
	core.cmd_dispatch(cb, m.ctx, kvc_p, N_KV, nattn, 1, nil)
	core.cmd_barrier_cs(cb)
	m.tree = tree
	record_verify(m, cb, n)
	m.tree = false
	if acc_p.pipe != 0 {
		// queued cycle: the greedy tree walk, the tap-row gather and the next cycle's state, on the GPU
		core.cmd_barrier_cs(cb)
		apc := [2]u32{m.act.tap, u32(len(m.bd.target_layer_ids)) * N_EMBD}
		core.cmd_dispatch(cb, m.ctx, acc_p, (apc[1] + 255) / 256, 1, 1, apc[:])
		hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.SHADER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.COMPUTE_SHADER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	}
	if CYCLE_TS do vk.CmdWriteTimestamp(cb, {.BOTTOM_OF_PIPE}, m.ctx.query_pool, 1021)
	if Q_TS != 0 && acc_p.pipe != 0 do vk.CmdWriteTimestamp(cb, {.BOTTOM_OF_PIPE}, m.ctx.query_pool, Q_TS + 2)
	core.cmd_end(cb)
}

// Host side of the tree tables (shaders/lfm3_tree.glsl): depth and root->row path of each verify row.
tree_params_set :: proc(m: ^Model, tr: ^core.DraftTree) {
	pw := ([^]i32)(m.params.mapped)[4:] // p_tokens
	for t in 0 ..< tr.n {
		pw[t] = tr.tok[t]
		dp := int(tr.depth[t])
		pw[TREE_TB + 1 + t] = i32(dp)
		node := t
		for d := dp; d >= 0; d -= 1 {
			pw[TREE_TB + 33 + t * 16 + d] = i32(node)
			node = int(tr.parent[node])
		}
	}
}

DSparkStats :: struct {
	n_dspark, n_lookup, n_single: int,
	acc_dspark, acc_lookup:       int,
	hist_dspark:                  [MMV_T + 1]int, // accepted drafts per drafter cycle (0 .. MMV_T-1)
	diag_prefix:                  [17]int,        // GOJO_DRAFT_DIAG: matching-prefix length of the full drafted block vs the plain reference
	diag_n:                       int,
	draft_s, verify_s:            f64,
}

// Greedy generation for LFM3 with DSpark/DFlash drafter (m.bd != nil) and optional Context N-gram Lookup.
lfm3_dspark_generate :: proc(m: ^Model, prompt: []i32, G: int, C: u32, use_lookup: bool = true, diag_ref: []i32 = nil, use_tree: bool = true) -> (out: [dynamic]i32, cycles: int, decode_s: f64, st: DSparkStats) {
	assert(m.bd != nil && len(prompt) >= 2)
	bd := m.bd
	commit_p := core.pipeline_create(m.ctx, "commit", SPV_COMMIT, nil, 32)

	model_reset(m)
	core.dflash_reset(bd)
	core.vk_bind_buffers(m.ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
	model_prefill(m, prompt[:len(prompt) - 1], false)

	// Last prompt token: 1-token verify produces its target features (m.act.tap row 0) + first token
	am: [MMV_T]i32
	tk := [1]i32{prompt[len(prompt) - 1]}
	model_verify(m, tk[:], am[:1])
	model_commit(m, 1)
	last := am[0]
	append(&out, last)

	kvc_p := core.pipeline_create(m.ctx, "kv_compact", SPV_KV_COMPACT, nil, 32)
	pw := ([^]i32)(m.params.mapped)[4:] // p_tokens (tree tables: shaders/lfm3_tree.glsl)
	{
		na: i32 = 0
		for &L in m.layers do if L.is_attn {
			pw[TREE_TB + 701 + 3 * na] = i32(L.k_off)
			pw[TREE_TB + 702 + 3 * na] = i32(L.v_off)
			pw[TREE_TB + 703 + 3 * na] = i32(L.cap)
			na += 1
		}
		pw[TREE_TB + 700] = na
		pw[TREE_TB + 601] = 0
	}
	CYCLE_TS = os.get_env("GOJO_CYCLE_TS", context.temp_allocator) != ""
	TREE_CMP = os.get_env("GOJO_TREE_CMP", context.temp_allocator) != ""
	tree_on := use_tree && bd.variant == .DFlash2 && !NO_MMV && FUSE_CONV
	// tree cycles verify a fixed 16-row tree: the n-gram lookup's chain cycles cost a separate inject submit and accept less (GOJO_LOOKUP=1 re-enables)
	use_lookup := use_lookup && !(tree_on && os.get_env("GOJO_LOOKUP", context.temp_allocator) == "")
	tree_nodes := 15
	if v := os.get_env("GOJO_TREE_NODES", context.temp_allocator); v != "" do tree_nodes = clamp(core.atoi(v), 8, int(VERIFY_MAX) - 1)

	// Pre-record verify command buffers (commit previous conv state + move the tree's K / V + verify n tokens), n = 1..MMV_T
	vf_cbs: [MMV_T + 1]vk.CommandBuffer
	tr_cbs: [MMV_T + 1]vk.CommandBuffer
	for n in u32(1) ..= VERIFY_MAX {
		if n <= MMV_T_CHAIN do vf_cbs[n] = record_cycle_cb(m, commit_p, kvc_p, n, false)
		if tree_on && ((n >= 9 && n <= 16) || n == u32(tree_nodes + 1)) do tr_cbs[n] = record_cycle_cb(m, commit_p, kvc_p, n, true)
	}

	if os.get_env("GOJO_VERIFY_KPROF", context.temp_allocator) != "" {
		// one profiled MMV_T-token verify (row 0 = `last`, so the conv history it leaves for row 0 is the real one)
		kn := VERIFY_MAX
		if v := os.get_env("GOJO_KPROF_N", context.temp_allocator); v != "" do kn = clamp(u32(core.atoi(v)), 1, VERIFY_MAX)
		pp := m.params.mapped
		for i in 0 ..< int(kn) do (cast(^i32)&pp[16 + 4 * i])^ = last
		(cast(^u32)&pp[0])^ = m.pos
		(cast(^u32)&pp[4])^ = kn
		(cast(^u32)&pp[8])^ = m.pos + kn
		for rep in 0 ..< 2 {
			pcb := m.work_cb
			core.cmd_begin(m.ctx, pcb, true)
			core.prof.enabled = true
			vk.CmdResetQueryPool(pcb, m.ctx.query_pool, 0, 1024)
			vk.CmdWriteTimestamp(pcb, {.TOP_OF_PIPE}, m.ctx.query_pool, 0)
			core.prof.names[0] = "start"
			core.prof.n = 1
			m.tree = os.get_env("GOJO_KPROF_TREE", context.temp_allocator) != ""
			record_verify(m, pcb, kn)
			m.tree = false
			core.prof.enabled = false
			core.cmd_end(pcb)
			core.submit_wait(m.ctx, pcb)
			if rep == 1 do prof_report(m)
		}
	}

	keep_row: u32 = 0
	pending_inj_n: u32 = 1
	pending_inj_pos: u32 = m.pos - 1
	pending_rows: [MMV_T]u32 // tree: verify rows of the accepted path (rows[d] = tap row of depth d)
	pending_gather := false
	tr: core.DraftTree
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

	gpu_accept := tree_on && !use_lookup && diag_ref == nil && !TREE_CMP && !CYCLE_TS && bd.tied_embd && bd.block_size == 16 && tree_nodes <= 15 &&
		bd.p_attn_split.pipe != 0 && os.get_env("GOJO_NO_GPU_ACCEPT", context.temp_allocator) == ""
	acc_p: core.Pipeline
	vq, dq: [2]vk.CommandBuffer
	fences: [2]vk.Fence
	q_ts: bool
	ts_sum: [2]f64
	ts_n: int
	if gpu_accept {
		// GPU-driven cycles: the verify's tail walks the tree, gathers the accepted rows and writes the next cycle's state;
		// the draft + verify submit is pre-recorded, so the host queues the next cycle before it reads the previous one
		acc_p = core.pipeline_create(m.ctx, "lfm3_accept", SPV_LFM3_ACCEPT, nil, 32)
		fz := core.FusedTree{nodes = u32(tree_nodes), dst = m.params.buf, tb = TREE_TB, src_acts = m.acts.buf}
		core.vk_bind_buffers(m.ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
		q_ts = os.get_env("GOJO_Q_TS", context.temp_allocator) != ""
		for i in 0 ..< 2 {
			Q_TS = q_ts ? u32(1000 + 4 * i) : 0
			bd.q_ts = Q_TS
			vq[i] = core.cmd_alloc(m.ctx)
			record_cycle_cb_into(m, vq[i], commit_p, kvc_p, u32(tree_nodes + 1), true, acc_p)
			dq[i] = core.cmd_alloc(m.ctx)
			core.dflash2_record_queued(bd, dq[i], fz, m.params.buf, m.act.tap, {4 + Q_CT, 4, 4 + Q_CT + 2})
			fences[i] = core.fence_create(m.ctx)
		}
		Q_TS = 0
		bd.q_ts = 0
		(cast(^u32)&p[0])^ = m.pos
		(cast(^u32)&p[4])^ = u32(tree_nodes + 1)
		(cast(^u32)&p[8])^ = m.pos + u32(tree_nodes + 1)
		(cast(^u32)&p[12])^ = 0
		pw[0] = last
		pw[TREE_TB + 600] = 0
		pw[TREE_TB + 601] = 0
		pw[Q_CT + 0] = i32(m.pos) - 1
		pw[Q_CT + 1] = 1
		pw[Q_CT + 2] = i32(m.pos)
		pw[Q_CT + 3] = 0
	}
	t_dec := time.tick_now()
	CYCLE_GPU_US = 0; CYCLE_TOT_US = 0; CYCLE_N = 0
	defer if CYCLE_TS && HOST_GAP_N > 0 do fmt.eprintfln("host gap between fence return and next submit: %.1f us; submit->fence return %.1f us", HOST_GAP_S / f64(HOST_GAP_N) * 1e6, HOST_SUB_S / f64(HOST_GAP_N + 1) * 1e6)
	defer if CYCLE_TS && CYCLE_N > 0 do fmt.eprintfln("verify cycle GPU time: %.0f us (draft+verify %.0f us) avg over %d tree cycles", CYCLE_GPU_US / f64(CYCLE_N), CYCLE_TOT_US / f64(CYCLE_N), CYCLE_N)
	if gpu_accept {
		tq := time.tick_now()
		nsub, ndone := 0, 0
		L := len(out)
		for {
			for nsub - ndone < 2 {
				// with one cycle in flight (<= 16 tokens), a second is certain to be needed only while L + 16 < G
				if nsub - ndone == 1 && L + 16 >= G do break
				cbs := [2]vk.CommandBuffer{dq[nsub & 1], vq[nsub & 1]}
				core.submit_async(m.ctx, cbs[:], fences[nsub & 1])
				nsub += 1
			}
			core.fence_wait_reset(m.ctx, fences[ndone & 1])
			if q_ts {
				tsv: [3]u64
				vk.GetQueryPoolResults(m.ctx.device, m.ctx.query_pool, u32(1000 + 4 * (ndone & 1)), 3, 24, &tsv[0], 8, {._64, .WAIT})
				ts_sum[0] += f64(tsv[1] - tsv[0]) * m.ctx.timestamp_ns / 1000
				ts_sum[1] += f64(tsv[2] - tsv[1]) * m.ctx.timestamp_ns / 1000
				ts_n += 1
			}
			base := Q_CT + 16 + 20 * (ndone & 3)
			cnt := int(pw[base])
			for i in 1 ..< cnt + 1 do append(&out, pw[base + i])
			st.acc_dspark += cnt - 1
			st.hist_dspark[cnt - 1] += 1
			st.n_dspark += 1
			cycles += 1
			ndone += 1
			L = len(out)
			if L >= G do break
		}
		for ndone < nsub {
			core.fence_wait_reset(m.ctx, fences[ndone & 1])
			ndone += 1
		}
		st.verify_s += time.duration_seconds(time.tick_since(tq))
		if q_ts && ts_n > 0 do fmt.eprintfln("queued cycle GPU time: draft %.0f us, verify+accept %.0f us (avg over %d)", ts_sum[0] / f64(ts_n), ts_sum[1] / f64(ts_n), ts_n)
		keep_row = u32((cast(^u32)&p[12])^)
		m.pos = (cast(^u32)&p[0])^
	}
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
		tree_cycle := false
		switch mode {
		case 0: // LOOKUP
			if pending_inj_n > 0 {
				core.dflash_inject_from(bd, m.acts.buf, m.act.tap, pending_inj_n, pending_inj_pos, pending_gather ? pending_rows[:pending_inj_n] : nil)
				pending_gather = false
				pending_inj_n = 0
				core.vk_bind_buffers(m.ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
			}
			Cc = C
			for i in 0 ..< int(C) do (cast(^i32)&p[20 + 4 * i])^ = lookup[i]
			(cast(^u32)&p[0])^ = m.pos
			(cast(^u32)&p[4])^ = Cc + 1
			(cast(^u32)&p[8])^ = m.pos + Cc + 1
			(cast(^u32)&p[12])^ = keep_row
			(cast(^i32)&p[16])^ = last
			tv := time.tick_now()
			core.submit_wait(m.ctx, vf_cbs[Cc + 1])
			st.verify_s += time.duration_seconds(time.tick_since(tv))
			st.n_lookup += 1

		case 1: // DSPARK
			td := time.tick_now()
			block_toks[0] = last
			if !bd.tied_embd do model_embed_tokens(m, block_toks[:B])
			n_dr := min(int(C), B)
			if diag_ref != nil do n_dr = B - 1 // diagnostics: ask for the whole drafted block
			fz := core.FusedTree{nodes = u32(tree_nodes), dst = m.params.buf, tb = TREE_TB}
			core.dflash_draft_step(bd, last, m.pos, m.acts.buf, m.act.tap, pending_inj_n, pending_inj_pos, m.acts.buf, m.act.res[0], ds_drafts[:n_dr], ds_confs[:n_dr], pending_gather ? pending_rows[:pending_inj_n] : nil, tree_on ? &fz : nil)
			pending_gather = false
			if !tree_on && diag_ref != nil && len(out) + n_dr <= len(diag_ref) {
				k := 0
				for k < n_dr && ds_drafts[k] == diag_ref[len(out) + k] do k += 1
				st.diag_prefix[k] += 1
				st.diag_n += 1
			}
			pending_inj_n = 0
			st.draft_s += time.duration_seconds(time.tick_since(td))

			if tree_on {
				// 15-node best-first draft tree built on the GPU (op 6 of dflash2_ops) inside the draft CB, which
				// the one queue submit chains to the pre-recorded tree verify: no host round trip between them
				tree_cycle = true
				core.vk_bind_buffers(m.ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
				(cast(^i32)&p[16])^ = last
				(cast(^u32)&p[0])^ = m.pos
				(cast(^u32)&p[4])^ = u32(tree_nodes + 1)
				(cast(^u32)&p[8])^ = m.pos + u32(tree_nodes + 1)
				(cast(^u32)&p[12])^ = keep_row
				tv := time.tick_now()
				cbs := [2]vk.CommandBuffer{bd.work_cb, tr_cbs[tree_nodes + 1]}
				if CYCLE_TS && HOST_LAST_DONE._nsec != 0 {HOST_GAP_S += time.duration_seconds(time.tick_diff(HOST_LAST_DONE, tv)); HOST_GAP_N += 1}
				core.submit_wait_n(m.ctx, cbs[:])
				if CYCLE_TS {
					HOST_SUB_S += time.duration_seconds(time.tick_since(tv))
					cycle_ts_read(m)
					HOST_LAST_DONE = time.tick_now()
				}
				core.dflash2_read_tree(bd, tree_nodes, &tr)
				tr.tok[0] = last
				if TREE_CMP {
					t2: core.DraftTree
					core.dflash2_build_tree(bd, tree_nodes, &t2)
					t2.tok[0] = last
					if t2 != tr do fmt.eprintfln("TREE MISMATCH\n gpu %v\n cpu %v", tr, t2)
				}
				st.verify_s += time.duration_seconds(time.tick_since(tv))
				st.n_dspark += 1
				break
			}
			n_cand := B - (bd.sample_from_anchor ? 0 : 1)
			n_keep_draft := n_cand
			if (bd.has_conf || bd.variant == .DFlash2) && bd.p_min > 0 { // DFlash 2: conf = cumulative selector path probability
				n_keep_draft = core.dspark_truncate_prefix(ds_confs[:n_cand], bd.p_min)
			}
			Cc = u32(min(int(C), n_keep_draft))
			core.vk_bind_buffers(m.ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
			for i in 0 ..< int(Cc) do (cast(^i32)&p[20 + 4 * i])^ = ds_drafts[i]
			if os.get_env("GOJO_DRAFT_DEBUG", context.temp_allocator) != "" {
				fmt.eprintfln("cycle %d pos %d last %d drafts %v conf %.3v Cc %d", cycles, m.pos, last, ds_drafts[:7], ds_confs[:7], Cc)
			}
			(cast(^u32)&p[0])^ = m.pos
			(cast(^u32)&p[4])^ = Cc + 1
			(cast(^u32)&p[8])^ = m.pos + Cc + 1
			(cast(^u32)&p[12])^ = keep_row
			(cast(^i32)&p[16])^ = last
			tv := time.tick_now()
			core.submit_wait(m.ctx, vf_cbs[Cc + 1])
			st.verify_s += time.duration_seconds(time.tick_since(tv))
			st.n_dspark += 1
		}

		pw[TREE_TB + 601] = 0 // the move count applied at this cycle's start
		dt := time.duration_seconds(time.tick_since(tc))
		if tree_cycle {
			// greedy walk from the root: accept the child whose token is the target's argmax at the current row
			res := ([^]i32)(m.io.mapped)[:tr.n]
			path: [MMV_T]u32
			plen := 1
			cur := 0
			walk: for {
				for c in 1 ..< tr.n {
					if int(tr.parent[c]) == cur && tr.tok[c] == res[cur] {
						cur = c
						path[plen] = u32(c)
						plen += 1
						continue walk
					}
				}
				break
			}
			n := u32(plen - 1)
			st.acc_dspark += int(n)
			st.hist_dspark[n] += 1
			ds_tok = 0.9 * ds_tok + 0.1 * f64(n + 1)
			ds_sec = 0.9 * ds_sec + 0.1 * dt
			for i in 1 ..< plen {
				append(&out, tr.tok[path[i]])
				append(&ctx_toks, tr.tok[path[i]])
			}
			append(&out, res[cur])
			append(&ctx_toks, res[cur])
			// next cycle: gather the path's tap rows, move its K / V rows into consecutive slots, commit its conv state
			moved := false
			for d in 1 ..< plen do if path[d] != u32(d) do moved = true
			if moved {
				pw[TREE_TB + 600] = i32(m.pos)
				pw[TREE_TB + 601] = i32(plen - 1)
				for d in 1 ..< plen do pw[TREE_TB + 601 + d] = i32(path[d])
			}
			pending_rows = path
			pending_gather = true
			pending_inj_pos = m.pos
			pending_inj_n = n + 1
			last = res[cur]
			keep_row = u32(cur)
			m.pos += n + 1
			cycles += 1
			continue
		}
		drafts := ([^]i32)(&p[20])[:max(Cc, 1)]
		res := ([^]i32)(m.io.mapped)[:Cc + 1]
		if os.get_env("GOJO_DEBUG_NEG", context.temp_allocator) != "" {
			neg := false
			for r in 0 ..< int(Cc) + 1 do if res[r] < 0 do neg = true
			if neg {
				fmt.eprintfln("NEG verify result at cycle %d: pos %d last %d Cc %d keep_row %d mode %d res %v params(pos %d ntok %d nkv %d aux %d tok0 %d)", cycles, m.pos, last, Cc, keep_row, mode, res[:Cc+1],
					(cast(^u32)&p[0])^, (cast(^u32)&p[4])^, (cast(^u32)&p[8])^, (cast(^u32)&p[12])^, (cast(^i32)&p[16])^)
			}
		}
		n: u32 = 0
		for n < Cc && drafts[n] == res[n] do n += 1

		if mode == 0 {
			st.acc_lookup += int(n)
			lk_tok = 0.9 * lk_tok + 0.1 * f64(n + 1)
			lk_sec = 0.9 * lk_sec + 0.1 * dt
		} else {
			st.acc_dspark += int(n)
			st.hist_dspark[n] += 1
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
	core.cmd_begin(m.ctx, cb, true)
	push: [27]u32
	nl: u32 = 0
	for &L in m.layers {
		if L.is_attn do continue
		push[1 + nl] = L.state_off
		push[14 + nl] = L.hist_off
		nl += 1
	}
	push[0] = nl
	core.cmd_dispatch(cb, m.ctx, commit_p, 6 * N_EMBD / 256, nl, 1, push[:])
	core.cmd_barrier_cs(cb)
	core.cmd_end(cb)
	core.submit_wait(m.ctx, cb)
	decode_s = time.duration_seconds(time.tick_since(t_dec))
	resize(&out, G)
	return
}

// ============================================================================
// LFM3 CLI Commands
// ============================================================================

// Process `toks` starting at the model's current position. If all_logits, returns logits for every token.
prefill :: proc(m: ^Model, toks: []i32, all_logits: bool, decode_prefill: bool) -> []f32 {
	if decode_prefill {
		out: [dynamic]f32
		last: []f32
		for t in toks {
			last = model_decode(m, t)
			if all_logits do append(&out, ..last)
		}
		if all_logits do return out[:]
		return last
	}
	return model_prefill(m, toks, all_logits)
}

cmd_gen :: proc(ctx: ^core.VkCtx, a: core.Args) {
	m: Model
	n_ctx := a.n_ctx > 0 ? a.n_ctx : 4096
	if !model_load(&m, ctx, a.model, u32(n_ctx), u32(a.ubatch)) do return
	toks: [dynamic]i32
	for s in strings.split(a.tokens, ",") do append(&toks, i32(core.atoi(s)))
	logits := prefill(&m, toks[:], false, a.decode_prefill)
	out: [dynamic]i32
	for _ in 0 ..< a.n_gen {
		best := i32(slice.max_index(logits))
		append(&out, best)
		logits = model_decode(&m, best)
	}
	fmt.println(out[:])
}

cmd_bench :: proc(ctx: ^core.VkCtx, a: core.Args) {
	m: Model
	n_ctx := a.n_ctx > 0 ? a.n_ctx : a.n_prompt + a.n_gen
	if !model_load(&m, ctx, a.model, u32(n_ctx), u32(a.ubatch)) do return
	toks := make([]i32, a.n_prompt)
	for &t in toks do t = i32(rand.int_max(N_VOCAB))
	// warmup
	model_reset(&m)
	if a.n_prompt > 0 do prefill(&m, toks, false, a.decode_prefill)
	if a.n_gen > 0 do model_decode(&m, 1)
	pp: [dynamic]f64
	tg: [dynamic]f64
	for _ in 0 ..< a.reps {
		if a.n_prompt > 0 {
			model_reset(&m)
			t0 := time.tick_now()
			prefill(&m, toks, false, a.decode_prefill)
			dt := time.duration_seconds(time.tick_since(t0))
			append(&pp, f64(a.n_prompt) / dt)
		}
		if a.n_gen > 0 {
			model_reset(&m)
			t0 := time.tick_now()
			tok: i32 = 1
			for _ in 0 ..< a.n_gen {
				l := model_decode(&m, tok)
				tok = i32(rand.int_max(N_VOCAB)) // llama-bench feeds random tokens; logits are on host
				_ = l
			}
			dt := time.duration_seconds(time.tick_since(t0))
			append(&tg, f64(a.n_gen) / dt)
		}
	}
	report :: proc(label, name: string, v: []f64) {
		if len(v) == 0 do return
		mean := 0.0
		for x in v do mean += x
		mean /= f64(len(v))
		sd := 0.0
		for x in v do sd += (x - mean) * (x - mean)
		sd = len(v) > 1 ? math.sqrt(sd / f64(len(v) - 1)) : 0
		fmt.printfln("| gojo lfm3 %s | %14s | %10.2f ± %.2f t/s |", label, name, mean, sd)
	}
	label := m.gen != nil ? "raw+gemm" : "Q4_0"
	report(label, fmt.tprintf("pp%d", a.n_prompt), pp[:])
	report(label, fmt.tprintf("tg%d", a.n_gen), tg[:])
	fmt.printfln("device memory allocated: %.1f MiB (weights %.1f, act %.1f, kv %.1f)", f64(ctx.allocated) / (1 << 20), f64(m.weights.size) / (1 << 20), f64(m.acts.size) / (1 << 20), f64(m.kvbuf.size) / (1 << 20))
}

cmd_mem :: proc(ctx: ^core.VkCtx, a: core.Args) {
	m: Model
	n_ctx := a.n_ctx > 0 ? a.n_ctx : 4096
	if !model_load(&m, ctx, a.model, u32(n_ctx), u32(a.ubatch)) do return
	toks := make([]i32, min(a.n_prompt, n_ctx - 1))
	for &t in toks do t = 1
	prefill(&m, toks, false, false)
	model_decode(&m, 1)
	fmt.printfln("device memory allocated: %.1f MiB (weights %.1f, act %.1f, kv %.1f, params %.1f)", f64(ctx.allocated) / (1 << 20), f64(m.weights.size) / (1 << 20), f64(m.acts.size) / (1 << 20), f64(m.kvbuf.size) / (1 << 20), f64(m.params.size) / (1 << 20))
	fmt.println("READY")
	time.sleep(3 * time.Second)
}

cmd_kld :: proc(ctx: ^core.VkCtx, a: core.Args) {
	data, err := os.read_entire_file_from_path(a.file, context.allocator)
	if err != nil {fmt.eprintln("cannot read", a.file); return}
	if string(data[:8]) != "_logits_" {fmt.eprintln("not a logits file"); return}
	n_ctx := int((cast(^u32)&data[8])^)
	n_vocab := int((cast(^i32)&data[12])^)
	n_chunk := int((cast(^i32)&data[16])^)
	assert(n_vocab == N_VOCAB)
	tokens := ([^]i32)(&data[20])[:n_chunk * n_ctx]
	lp := ([^]u16)(&data[20 + n_chunk * n_ctx * 4])
	nv := 2 * ((n_vocab + 1) / 2) + 4
	first := n_ctx / 2
	per_chunk := (n_ctx - 1 - first) * nv
	if a.chunks >= 0 do n_chunk = min(n_chunk, a.chunks)
	m: Model
	m.all_logits = true
	if !model_load(&m, ctx, a.model, u32(n_ctx), u32(min(a.ubatch, n_ctx))) do return
	st: core.KLD_Stats
	t0 := time.tick_now()
	for c in 0 ..< n_chunk {
		model_reset(&m)
		toks := tokens[c * n_ctx:][:n_ctx]
		logits := prefill(&m, toks, true, a.decode_prefill)
		for i in first ..< n_ctx - 1 {
			core.kld_token(logits[i * N_VOCAB:][:N_VOCAB], lp[c * per_chunk + (i - first) * nv:][:nv], int(toks[i + 1]), &st)
			if os.get_env("GOJO_KLD_POS", context.temp_allocator) != "" do fmt.eprintfln("pos %d kld %.6f", i, st.klds[len(st.klds) - 1])
		}
		if c % 10 == 0 || c == n_chunk - 1 {
			fmt.eprintfln("chunk %d/%d  mean KLD %.6f  same top %.2f%%", c + 1, n_chunk, st.sum_kld / f64(st.count), 100 * f64(st.n_same_top) / f64(st.count))
		}
	}
	dt := time.duration_seconds(time.tick_since(t0))
	N := f64(st.count)
	mean_kld := st.sum_kld / N
	sd_kld := math.sqrt(max(st.sum_kld2 / N - mean_kld * mean_kld, 0) / (N - 1))
	ppl := math.exp(st.sum_nll / N)
	ppl_base := math.exp(st.sum_nll_base / N)
	slice.sort(st.klds[:])
	q :: proc(v: []f32, p: f64) -> f32 {return v[min(int(p * f64(len(v) - 1) + 0.5), len(v) - 1)]}
	rms_dp := math.sqrt(st.sum_p_diff2 / N)
	fmt.printfln("====== gojo KL divergence vs %s ======", a.file)
	fmt.printfln("chunks: %d  tokens scored: %d  time: %.1fs", n_chunk, st.count, dt)
	fmt.printfln("PPL(gojo)        : %.4f", ppl)
	fmt.printfln("PPL(base)        : %.4f", ppl_base)
	fmt.printfln("ln(PPL ratio)    : %.6f", st.sum_nll / N - st.sum_nll_base / N)
	fmt.printfln("Mean    KLD      : %.6f ± %.6f", mean_kld, sd_kld)
	fmt.printfln("Maximum KLD      : %.6f", st.klds[len(st.klds) - 1])
	fmt.printfln("99.9%%   KLD      : %.6f", q(st.klds[:], 0.999))
	fmt.printfln("99.0%%   KLD      : %.6f", q(st.klds[:], 0.99))
	fmt.printfln("Median  KLD      : %.6f", q(st.klds[:], 0.5))
	fmt.printfln("RMS Δp           : %.4f %%", 100 * rms_dp)
	fmt.printfln("Max Δp           : %.4f %%", 100 * f64(st.max_p_diff))
	fmt.printfln("Same top p       : %.3f %%", 100 * f64(st.n_same_top) / N)
	if m.gen != nil && m.gen.gemm.mt12.active {
		t := &m.gen.gemm.mt12
		fmt.printfln("pulsar MT12      : %d projections (%.3f BPW, %.1f%% of raw), %d fused matmul records", len(t.tensors), f64(t.packed_bytes) * 8 / f64(max(t.n_weights, 1)), 100 * f64(t.packed_bytes) / f64(max(t.raw_bytes, 1)), t.n_dispatch)
	}
}

cmd_dbg :: proc(ctx: ^core.VkCtx, a: core.Args) {
	m: Model
	m.debug = true
	if !model_load(&m, ctx, a.model, 512, u32(a.ubatch)) do return
	toks: [dynamic]i32
	for s in strings.split(a.tokens, ",") do append(&toks, i32(core.atoi(s)))
	dumps := make([][24][N_EMBD]f32, len(toks))
	for t, i in toks {
		model_decode(&m, t)
		core.mem_copy(&dumps[i], m.dbg.mapped, size_of(dumps[i]))
	}
	for l in 0 ..< 24 {
		fmt.printfln("l_out-%d", l)
		for i in 0 ..< len(toks) {
			d := &dumps[i][l]
			sum: f64 = 0
			for v in d do sum += f64(v)
			fmt.printfln("   [%10.4f %10.4f %10.4f ... %10.4f %10.4f %10.4f ] sum=%f", d[0], d[1], d[2], d[N_EMBD-3], d[N_EMBD-2], d[N_EMBD-1], sum)
		}
	}
}

// write raw f32 logits [T, vocab] for the given tokens to -f
cmd_logits :: proc(ctx: ^core.VkCtx, a: core.Args) {
	m: Model
	m.all_logits = true
	if !model_load(&m, ctx, a.model, 4096, u32(a.ubatch)) do return
	toks: [dynamic]i32
	for s in strings.split(a.tokens, ",") do append(&toks, i32(core.atoi(s)))
	logits := prefill(&m, toks[:], true, a.decode_prefill)
	_ = os.write_entire_file(a.file, slice.to_bytes(logits))
}

// Spec-decode exactness test with an oracle drafter: drafts = the reference greedy continuation with random
// corruptions. The chunk-verified output must equal plain one-token-at-a-time greedy decoding exactly.
spec_run :: proc(m: ^Model, prompt: []i32, G: int, C: int, ref: []i32, corrupt: f32) -> (out: [dynamic]i32, cycles: int) {
	model_reset(m)
	logits := model_prefill(m, prompt, false)
	last := i32(slice.max_index(logits))
	append(&out, last)
	toks: [MMV_T]i32
	am: [MMV_T]i32
	for len(out) < G {
		nd := min(C, G - len(out))
		toks[0] = last
		for i in 0 ..< nd {
			k := len(out) + i
			toks[1 + i] = k < len(ref) ? ref[k] : 0
			if rand.float32() < corrupt do toks[1 + i] = i32(rand.int_max(N_VOCAB))
		}
		model_verify(m, toks[:1 + nd], am[:1 + nd])
		n := 0
		for n < nd && toks[1 + n] == am[n] do n += 1
		model_commit(m, u32(n + 1))
		for i in 0 ..< n do append(&out, toks[1 + i])
		append(&out, am[n])
		last = am[n]
		cycles += 1
	}
	resize(&out, G)
	return
}

cmd_spectest :: proc(ctx: ^core.VkCtx, a: core.Args) {
	m: Model
	m.spec = true
	m.all_logits = true
	if !model_load(&m, ctx, a.model, 4096, u32(a.ubatch)) do return
	prompt: [dynamic]i32
	for s in strings.split(a.tokens, ",") do append(&prompt, i32(core.atoi(s)))
	G := a.n_gen
	ref, rc := spec_run(&m, prompt[:], G, 0, nil, 0)
	fmt.printfln("reference: %d tokens in %d single-token verify cycles", len(ref), rc)
	for corrupt in ([]f32{0.0, 0.2, 0.5, 1.0}) {
		out, cyc := spec_run(&m, prompt[:], G, MMV_T_CHAIN - 1, ref[:], corrupt)
		same := 0
		for i in 0 ..< G do if out[i] == ref[i] do same += 1; else do break

		fmt.printfln("corrupt %.1f: %d cycles (%.2f tok/cycle), identical prefix %d/%d", corrupt, cyc, f32(G) / f32(cyc), same, G)
	}
	// verify cost by chunk size (wall clock incl. submit + commit)
	for n in 1 ..= MMV_T_CHAIN {
		toks: [MMV_T]i32; am: [MMV_T]i32
		t0 := time.now()
		R :: 20
		for _ in 0 ..< R {
			model_verify(&m, toks[:n], am[:n])
			m.pos -= 0
		}
		fmt.printf("verify n=%d: %.2f ms  ", n, time.duration_milliseconds(time.since(t0)) / R)
	}
	fmt.println()
	// plain decode path for comparison (different kernels: may diverge at near-ties)
	model_reset(&m)
	logits := model_prefill(&m, prompt[:], false)
	dec: [dynamic]i32
	for len(dec) < G {
		b := i32(slice.max_index(logits)); append(&dec, b)
		logits = model_decode(&m, b)
	}
	same := 0
	for i in 0 ..< G do if dec[i] == ref[i] do same += 1; else do break
	fmt.printfln("decode path agrees with verify path for the first %d/%d tokens", same, G)
}

// Greedy generation with DSpark/DFlash (-md draft.gguf) + Context N-gram Lookup: exactness vs plain + throughput.
DEBUG_GAP := true
cmd_specgen :: proc(ctx: ^core.VkCtx, a: core.Args) {
	if a.draft_model == "" {
		fmt.eprintln("specgen requires -md <draft.gguf>")
		return
	}
	if a.generic {
		fmt.eprintln("specgen: the speculative lfm3 backend has no --generic mode (it needs the specialized Q4_0 kernels)")
		return
	}
	m: Model
	m.spec = true
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : 4096)
	use_lookup := os.get_env("GOJO_NOLOOKUP", context.temp_allocator) == ""
	bd: core.BlockDrafter
	core.DRAFT_VOCAB_PATH = a.draft_vocab
	if !core.dflash_load(&bd, ctx, a.draft_model, n_ctx, a.draft_p_min, a.model) do return
	m.bd = &bd
	if os.get_env("GOJO_NOSPIN", context.temp_allocator) != "" do core.SPIN_WAIT = false
	if !model_load(&m, ctx, a.model, n_ctx, u32(a.ubatch)) do return
	prompt: [dynamic]i32
	tok: core.Tokenizer
	have_tok := false
	if a.prompt != "" || a.prompt_file != "" {
		text := a.prompt
		if a.prompt_file != "" {
			data, err := os.read_entire_file_from_path(a.prompt_file, context.allocator)
			if err != nil {fmt.eprintln("cannot read", a.prompt_file); return}
			text = string(data)
		}
		if !core.tokenizer_load(&tok, a.model) {fmt.eprintln("specgen: cannot load tokenizer from", a.model); return}
		have_tok = true
		if a.chat do text = core.tok_format_chat(&tok, []core.ChatMessage{{role = "user", content = text}})
		enc := core.tok_encode(&tok, text, add_bos = !a.chat)
		append(&prompt, ..enc[:])
	} else {
		for s in strings.split(a.tokens, ",") do append(&prompt, i32(core.atoi(s)))
	}
	fmt.eprintfln("specgen: prompt = %d tokens", len(prompt))
	if os.get_env("GOJO_SHOW_IDS", context.temp_allocator) != "" {
		fmt.eprintf("specgen: ids = ")
		for t, i in prompt do fmt.eprintf("%s%d", i > 0 ? "," : "", t)
		fmt.eprintln()
	}
	G := a.n_gen
	C := u32(a.chunk > 0 ? a.chunk : MMV_T_CHAIN - 1)
	// plain greedy reference (single-token decode path)
	model_reset(&m)
	core.dflash_reset(m.bd)
	core.vk_bind_buffers(ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
	logits := model_prefill(&m, prompt[:], false)
	ref: [dynamic]i32
	gap: [dynamic]f32
	t0 := time.now()
	for len(ref) < G {
		b := i32(slice.max_index(logits)); append(&ref, b)
		if len(ref) == 1 do t0 = time.now()
		if DEBUG_GAP {
			s2: f32 = -1e30
			for v, j in logits do if i32(j) != b && v > s2 do s2 = v
			append(&gap, logits[b] - s2)
		}
		if len(ref) < G do logits = model_decode(&m, b)
	}
	t_ref := time.duration_seconds(time.since(t0))

	use_tree := !a.no_tree
	lfm3_dspark_generate(&m, prompt[:], 16, C, use_lookup, nil, use_tree) // warm-up
	diag := os.get_env("GOJO_DRAFT_DIAG", context.temp_allocator) != ""
	out, cyc, t_spec, st := lfm3_dspark_generate(&m, prompt[:], G, C, use_lookup, diag ? ref[:] : nil, use_tree)
	// second reference (run AFTER the timed speculative run): greedy through the batched verify path one token at
	// a time. It differs from the decode kernels only at arithmetic near-ties; the speculative output is compared to both.
	ref_v: [dynamic]i32
	if os.get_env("GOJO_NO_VREF", context.temp_allocator) == "" {
		model_reset(&m)
		core.dflash_reset(m.bd)
		core.vk_bind_buffers(ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
		lg := model_prefill(&m, prompt[:], false)
		lastv := i32(slice.max_index(lg))
		append(&ref_v, lastv)
		for len(ref_v) < G {
			tk := [1]i32{lastv}
			amv: [1]i32
			model_verify(&m, tk[:], amv[:])
			model_commit(&m, 1)
			lastv = amv[0]
			append(&ref_v, lastv)
		}
	}

	same := 0
	for i in 0 ..< G do if out[i] == ref[i] do same += 1; else do break
	same_v, dv := 0, 0
	if len(ref_v) == G {
		for i in 0 ..< G do if out[i] == ref_v[i] do same_v += 1; else do break
		for i in 0 ..< G do if ref[i] == ref_v[i] do dv += 1; else do break
	}
	if DEBUG_GAP && same < G {
		mg: f32 = 1e30
		for g in gap[:same] do mg = min(mg, g)
		fmt.printfln("first mismatch at %d: plain %d vs spec %d, plain top1-top2 gap there %.4f (smallest gap before it %.4f)", same, ref[same], out[same], gap[same], mg)
	}
	fmt.printfln("plain decode : %d tokens in %.3fs = %.1f t/s", G - 1, t_ref, f64(G - 1) / t_ref)
	fmt.printfln("dspark       : %d tokens in %.3fs = %.1f t/s, %d cycles, %.2f tokens/cycle (draft %.2fms/cyc, verify %.2fms/cyc)",
		G - 1, t_spec, f64(G - 1) / t_spec, cyc, f64(G) / f64(cyc),
		st.n_dspark > 0 ? st.draft_s * 1e3 / f64(st.n_dspark) : 0,
		cyc > 0 ? st.verify_s * 1e3 / f64(cyc) : 0)
	fmt.printfln("verify-path greedy (n=1 verify) vs decode-path greedy agree for the first %d/%d tokens; speculative output is identical to the verify-path greedy for the first %d/%d tokens",
		dv, G, same_v, G)
	fmt.printfln("identical to plain greedy for the first %d/%d tokens (cycles: dspark %d [acc %d], lookup %d [acc %d])",
		same, G, st.n_dspark, st.acc_dspark, st.n_lookup, st.acc_lookup)
	if st.diag_n > 0 {
		fmt.printf("drafted-block prefix match vs plain reference (uncapped):")
		sum := 0
		for n in 0 ..< 16 {
			fmt.printf(" %d:%d", n, st.diag_prefix[n])
			sum += n * st.diag_prefix[n]
		}
		fmt.printfln("   mean prefix %.2f over %d cycles", f64(sum) / f64(st.diag_n), st.diag_n)
	}
	if st.n_dspark > 0 {
		fmt.printf("accepted-drafts histogram (drafter cycles):")
		for n in 0 ..< int(C) + 1 do fmt.printf(" %d:%d", n, st.hist_dspark[n])
		fmt.printfln("   mean accepted %.2f (+1 bonus token) over %d cycles", f64(st.acc_dspark) / f64(st.n_dspark), st.n_dspark)
	}
	if have_tok && os.get_env("GOJO_SHOW_TEXT", context.temp_allocator) != "" {
		sb: strings.Builder
		for t in out do strings.write_string(&sb, core.tok_decode_piece(&tok, t))
		fmt.printfln("--- spec output ---\n%s\n-------------------", strings.to_string(sb))
	}
}

lfm3_verify_eval :: proc(ctx: ^core.VkCtx, a: core.Args, prompt, ref_toks: []i32, ref_logits: []f32, V: int) -> (r: core.VerifyResult) {
	m: Model
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : max(len(prompt) + len(ref_toks) + 16, 512))
	if !model_load(&m, ctx, a.model, n_ctx, u32(a.ubatch)) do return
	logits := model_prefill(&m, prompt, false)
	sum_kl, max_kl: f64 = 0, 0
	same := 0
	kl0, st0 := core.kl_divergence_logits(ref_logits[:V], logits[:V])
	sum_kl += kl0; max_kl = max(max_kl, kl0)
	if st0 do same += 1
	t0 := time.tick_now()
	for i in 1 ..< len(ref_toks) {
		logits = model_decode(&m, ref_toks[i - 1])
		kl, st := core.kl_divergence_logits(ref_logits[i * V:(i + 1) * V], logits[:V])
		sum_kl += kl; max_kl = max(max_kl, kl)
		if st do same += 1
	}
	dt := time.duration_seconds(time.tick_since(t0))
	n := len(ref_toks)
	r = {
		mean_kld     = sum_kl / f64(n),
		max_kld      = max_kl,
		same_top_pct = 100.0 * f64(same) / f64(n),
		tps          = n > 1 && dt > 0 ? f64(n - 1) / dt : 0,
		ok           = true,
	}
	return
}

cmd_lfm3_serve :: proc(ctx: ^core.VkCtx, a: core.Args) {
	tok: core.Tokenizer
	if !core.tokenizer_load(&tok, a.model) do return
	m: Model
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : 4096)
	if !model_load(&m, ctx, a.model, n_ctx, u32(a.ubatch)) do return
	be := core.ServeBackend{
		userdata = &m,
		reset    = proc(ud: rawptr) {model_reset((^Model)(ud))},
		prefill  = proc(ud: rawptr, toks: []i32) -> i32 {return i32(slice.max_index(model_prefill((^Model)(ud), toks, false)))},
		decode   = proc(ud: rawptr, id: i32) -> i32 {return i32(slice.max_index(model_decode((^Model)(ud), id)))},
		prefill_logits = proc(ud: rawptr, toks: []i32) -> []f32 {return model_prefill((^Model)(ud), toks, false)},
		decode_logits  = proc(ud: rawptr, id: i32) -> []f32 {return model_decode((^Model)(ud), id)},
		snap_save      = proc(ud: rawptr) -> bool {return model_snap_save((^Model)(ud))},
		snap_restore   = proc(ud: rawptr) -> bool {return model_snap_restore((^Model)(ud))},
	}
	core.serve_run(&tok, be, a.model, a.host, a.port, int(n_ctx), a.alias)
}

// gojo cmprobe: print which matrix element each lane holds in 16x16 cooperative matrices (A, B, accumulator).
SPV_CMPROBE :: #load("../../build/shaders/cmprobe.spv")
cmd_cmprobe :: proc(ctx: ^core.VkCtx) {
	req: u32 = 0
	if v := os.get_env("GOJO_PROBE_SG", context.temp_allocator); v != "" do req = u32(core.atoi(v))
	acts := core.buffer_create(ctx, 1 << 20, .Host)
	dummy := core.buffer_create(ctx, 1 << 12, .Host)
	core.vk_bind_buffers(ctx, {&dummy, &acts, &dummy, &dummy, &dummy})
	p := core.pipeline_create(ctx, "cmprobe", SPV_CMPROBE, nil, req)
	cb := core.cmd_alloc(ctx)
	core.cmd_begin(ctx, cb, true)
	core.cmd_dispatch(cb, ctx, p, 1, 1, 1, nil)
	core.cmd_end(cb)
	core.submit_wait(ctx, cb)
	f := ([^]f32)(acts.mapped)
	fmt.printfln("lengths A %v B %v C %v, subgroup %v", f[0], f[1], f[2], f[3])
	names := [3]string{"A", "B", "C"}
	for mi in 0 ..< 3 {
		fmt.printfln("-- %s: lane: element i -> value (row*16+col)", names[mi])
		for l in 0 ..< 32 {
			if l > 3 && l != 15 && l != 16 && l != 17 && l != 31 do continue
			fmt.printf("lane %2d:", l)
			n := int(f[mi])
			for i in 0 ..< n do fmt.printf(" %3d", int(f[64 + mi * 512 + l * 16 + i]))
			fmt.println()
		}
	}
}
