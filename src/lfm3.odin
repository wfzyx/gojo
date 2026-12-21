package gojo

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

Q4Mat :: struct {
	qs_off: u32, // uvec4 units
	d_off:  u32, // f16 units
	N, K:   u32,
}

Q6Mat :: struct {
	ql_off, qh_off, sc_off: u32, // u32 word units
	d_off:                  u32, // f16 units
	N, K:                   u32,
}

Layer :: struct {
	is_attn, is_swa: bool,
	attn_norm, ffn_norm, post_attn_norm, post_ffn_norm: u32, // f32 units
	in_proj, out_proj: Q4Mat,
	conv_w: u32,
	qkvg, wo: Q4Mat,
	q_norm, k_norm: u32,
	gateup, down: Q4Mat,
	// state
	k_off, v_off, cap: u32, // kv f16 units
	state_off: u32,         // act f32 units (conv)
	hist_off:  u32,         // spec: per-token conv state history [MMV_T][2048][6] f32 (0 = none)
}

Shaders :: struct {
	mv_q4_norm_conv, mv_q4_res_conv: Pipeline,
	mv_q4_norm, mv_q4_res, mv_q4_copy: Pipeline,
	mv_q4_res_swiglu: Pipeline,
	mv_q4_copy_k7680: Pipeline,
	mv_q6_res: Pipeline,
	embed: Pipeline,
	attn_dec, attn_comb: Pipeline,
	// batched (prefill)
	rmsnorm_b, mm_q4, mm_q4_f16out, conv_b, qk_rope_b, attn_pre, swiglu_b, mm_q6: Pipeline,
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
	feat:     u32, // multi-depth features f16 [3][M][2048] (normed inputs of FEAT_LAYERS)
	tap:      u32, // DFlash/DSpark target-layer taps f32 [M][n_tap * 2048]
	total:    u32,
}

Model :: struct {
	ctx:          ^VkCtx,
	gguf:         GGUF_File,
	layers:       [24]Layer,
	tok_embd:     Q6Mat,
	output_norm:  u32,
	rope_freqs:   u32,
	eps:          f32,
	n_ctx:        u32,
	ubatch:       u32,
	swa_window:   u32,
	weights, acts, kvbuf, params, io: Buffer,
	act:          Act,
	sh:           Shaders,
	decode_cb:    vk.CommandBuffer,
	work_cb:      vk.CommandBuffer,
	pos:          u32,
	debug:        bool,
	dump_hidden: bool,
	spec:        bool, // chunk verification support (conv state history)
	feat_on:     bool, // capture multi-depth features in batched passes
	sc:          ^Sidecar,
	bd:          ^BlockDrafter,
	fw:          FreeWeights,
	sc_gstart:   u32,
	verify:      bool, // record_batch in verify mode: keep per-token conv history, defer the state commit
	all_logits:   bool,
	dbg:          Buffer,
}

align_up :: proc(x, a: int) -> int {return (x + a - 1) / a * a}

// ---------------------------------------------------------------- loading

Packer :: struct {
	ctx: ^VkCtx,
	dst: ^Buffer, // device buffer the packed weights are uploaded to
	up:  Uploader,
	off: int, // bytes
}

pk_alloc :: proc(p: ^Packer, size: int) -> int {
	o := align_up(p.off, 256)
	p.off = o + size
	return o
}

pk_f32 :: proc(p: ^Packer, t: ^GGUF_Tensor, dry: bool) -> u32 {
	assert(t.type == .F32)
	o := pk_alloc(p, len(t.data))
	if !dry {
		dst := uploader_alloc(p.ctx, &p.up, p.dst, o, len(t.data))
		copy(dst, t.data)
	}
	return u32(o / 4)
}

// Concatenate Q4_0 tensors along the row (N) dimension and repack.
pk_q4 :: proc(p: ^Packer, ts: []^GGUF_Tensor, dry: bool) -> Q4Mat {
	K := int(ts[0].dims[0])
	N := 0
	for t in ts {
		assert(t.type == .Q4_0, fmt.tprintf("%s is %v, expected Q4_0", t.name, t.type))
		assert(int(t.dims[0]) == K)
		N += int(t.dims[1])
	}
	nb := K / 32
	qs_o := pk_alloc(p, N * nb * 16)
	d_o := pk_alloc(p, N * nb * 2)
	if !dry {
		row := 0
		for t in ts {
			rows := int(t.dims[1])
			// chunk rows so the staging buffer is never exceeded
			CH :: 1024
			for r0 := 0; r0 < rows; r0 += CH {
				nr := min(CH, rows - r0)
				uploader_reserve(p.ctx, &p.up, p.dst, nr * nb * 18 + 32)
				qs := uploader_alloc(p.ctx, &p.up, p.dst, qs_o + (row + r0) * nb * 16, nr * nb * 16)
				ds := uploader_alloc(p.ctx, &p.up, p.dst, d_o + (row + r0) * nb * 2, nr * nb * 2)
				for r in 0 ..< nr {
					for b in 0 ..< nb {
						src := t.data[((r0 + r) * nb + b) * 18:]
						copy(ds[(r * nb + b) * 2:][:2], src[0:2])
						copy(qs[(r * nb + b) * 16:][:16], src[2:18])
					}
				}
			}
			row += rows
		}
	}
	return {qs_off = u32(qs_o / 16), d_off = u32(d_o / 2), N = u32(N), K = u32(K)}
}

pk_q6 :: proc(p: ^Packer, t: ^GGUF_Tensor, dry: bool) -> Q6Mat {
	assert(t.type == .Q6_K)
	K := int(t.dims[0])
	N := int(t.dims[1])
	nsb := K / 256
	ql_o := pk_alloc(p, N * K / 2)
	qh_o := pk_alloc(p, N * K / 4)
	sc_o := pk_alloc(p, N * K / 16)
	d_o := pk_alloc(p, N * nsb * 2)
	if !dry {
		CH :: 4096
		for r0 := 0; r0 < N; r0 += CH {
			nr := min(CH, N - r0)
			uploader_reserve(p.ctx, &p.up, p.dst, nr * (K / 2 + K / 4 + K / 16 + nsb * 2) + 64)
			ql := uploader_alloc(p.ctx, &p.up, p.dst, ql_o + r0 * K / 2, nr * K / 2)
			qh := uploader_alloc(p.ctx, &p.up, p.dst, qh_o + r0 * K / 4, nr * K / 4)
			sc := uploader_alloc(p.ctx, &p.up, p.dst, sc_o + r0 * K / 16, nr * K / 16)
			ds := uploader_alloc(p.ctx, &p.up, p.dst, d_o + r0 * nsb * 2, nr * nsb * 2)
			for r in 0 ..< nr {
				for s in 0 ..< nsb {
					src := t.data[((r0 + r) * nsb + s) * 210:]
					bi := r * nsb + s
					copy(ql[bi * 128:][:128], src[0:128])
					copy(qh[bi * 64:][:64], src[128:192])
					copy(sc[bi * 16:][:16], src[192:208])
					copy(ds[bi * 2:][:2], src[208:210])
				}
			}
		}
	}
	return {ql_off = u32(ql_o / 4), qh_off = u32(qh_o / 4), sc_off = u32(sc_o / 4), d_off = u32(d_o / 2), N = u32(N), K = u32(K)}
}

@(private = "file")
load_weights :: proc(m: ^Model, p: ^Packer, dry: bool) {
	g := &m.gguf
	T :: proc(g: ^GGUF_File, name: string) -> ^GGUF_Tensor {return gguf_tensor(g, name)}
	m.output_norm = pk_f32(p, T(g, "output_norm.weight"), dry)
	m.rope_freqs = pk_f32(p, T(g, "rope_freqs.weight"), dry)
	for il in 0 ..< 24 {
		L := &m.layers[il]
		b := fmt.tprintf("blk.%d.", il)
		n :: proc(b, s: string) -> string {return fmt.tprintf("%s%s", b, s)}
		L.attn_norm = pk_f32(p, T(g, n(b, "attn_norm.weight")), dry)
		L.ffn_norm = pk_f32(p, T(g, n(b, "ffn_norm.weight")), dry)
		L.post_attn_norm = pk_f32(p, T(g, n(b, "post_attention_norm.weight")), dry)
		L.post_ffn_norm = pk_f32(p, T(g, n(b, "post_ffw_norm.weight")), dry)
		if L.is_attn {
			L.q_norm = pk_f32(p, T(g, n(b, "attn_q_norm.weight")), dry)
			L.k_norm = pk_f32(p, T(g, n(b, "attn_k_norm.weight")), dry)
			L.qkvg = pk_q4(p, {T(g, n(b, "attn_q.weight")), T(g, n(b, "attn_k.weight")), T(g, n(b, "attn_v.weight")), T(g, n(b, "attn_gate.weight"))}, dry)
			L.wo = pk_q4(p, {T(g, n(b, "attn_output.weight"))}, dry)
		} else {
			L.conv_w = pk_f32(p, T(g, n(b, "shortconv.conv.weight")), dry)
			L.in_proj = pk_q4(p, {T(g, n(b, "shortconv.in_proj.weight"))}, dry)
			L.out_proj = pk_q4(p, {T(g, n(b, "shortconv.out_proj.weight"))}, dry)
		}
		L.gateup = pk_q4(p, {T(g, n(b, "ffn_gate.weight")), T(g, n(b, "ffn_up.weight"))}, dry)
		L.down = pk_q4(p, {T(g, n(b, "ffn_down.weight"))}, dry)
		if !dry {
			// release the mmap pages of this layer as soon as they are uploaded
			uploader_flush(m.ctx, &p.up)
		}
	}
	m.tok_embd = pk_q6(p, T(g, "token_embd.weight"), dry)
	if m.sc != nil do sidecar_pack(m, p, dry)
	freeweights_pack(&m.fw, p, dry)
}

model_load :: proc(m: ^Model, ctx: ^VkCtx, path: string, n_ctx: u32, ubatch: u32) -> bool {
	m.ctx = ctx
	ok: bool
	m.gguf, ok = gguf_open(path)
	if !ok do return false
	g := &m.gguf
	arch := g.kv["general.architecture"].(string)
	if arch != "lfm3" {
		fmt.eprintln("unsupported architecture", arch)
		return false
	}
	assert(gguf_u(g, "lfm3.embedding_length") == N_EMBD)
	assert(gguf_u(g, "lfm3.block_count") == 24)
	m.eps = f32(gguf_f(g, "lfm3.attention.layer_norm_rms_epsilon"))
	m.swa_window = u32(gguf_u(g, "lfm3.attention.sliding_window"))
	assert(gguf_u(g, "lfm3.shortconv.l_cache") == 7)
	kvh := gguf_arr(g, "lfm3.attention.head_count_kv")
	swa := gguf_arr(g, "lfm3.attention.sliding_window_pattern")
	for il in 0 ..< 24 {
		m.layers[il].is_attn = gv_int(kvh[il]) != 0
		m.layers[il].is_swa = swa[il].(bool)
	}
	m.n_ctx = n_ctx
	m.ubatch = ubatch
	freeweights_init(&m.fw, path, g, "lfm3", N_EMBD, 24)

	// pass 1: size the weight buffer
	p := Packer{ctx = ctx, dst = &m.weights}
	load_weights(m, &p, true)
	wsize := align_up(p.off, 256)
	m.weights = buffer_create(ctx, wsize, .Device)

	// pass 2: repack + upload
	t0 := time.now()
	p.off = 0
	uploader_init(ctx, &p.up, 64 << 20)
	load_weights(m, &p, false)
	uploader_destroy(ctx, &p.up)
	// all data is on the device now: drop the mapping entirely
	gguf_close(&m.gguf)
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
	m.kvbuf = buffer_create(ctx, int(kvo) * 2, .Device)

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
	if m.spec || m.feat_on do a.feat = A(&o, 3 * M * N_EMBD / 2) * 2
	if m.bd != nil do a.tap = A(&o, M * u32(len(m.bd.target_layer_ids)) * N_EMBD)
	if m.sc != nil do sidecar_plan(m, &o)
	ci: u32 = 0
	for &L in m.layers {
		if !L.is_attn {
			L.state_off = A(&o, N_EMBD * 6 * 2); ci += 1
			if m.spec do L.hist_off = A(&o, MMV_T * N_EMBD * 6)
		}
	}
	a.total = o
	m.acts = buffer_create(ctx, int(o) * 4, .Device)
	m.params = buffer_create(ctx, 16 + int(ubatch) * 4 + 4096, .Device_Host)
	m.io = buffer_create(ctx, N_VOCAB * 4 * (m.all_logits ? int(ubatch) : 1), .Host)
	vk_bind_buffers(ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
	create_pipelines(m)
	freeweights_pipeline(&m.fw, ctx)
	if m.sc != nil do sidecar_pipelines(m)
	if m.debug do m.dbg = buffer_create(ctx, 24 * N_EMBD * 4, .Host)
	m.decode_cb = cmd_alloc(ctx)
	m.work_cb = cmd_alloc(ctx)
	record_decode(m, m.decode_cb)
	model_reset(m)
	return true
}

model_reset :: proc(m: ^Model) {
	vk_bind_buffers(m.ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
	// zero conv states and caches
	cb := m.work_cb
	cmd_begin(m.ctx, cb, true)
	vk.CmdFillBuffer(cb, m.acts.buf, 0, vk.DeviceSize(vk.WHOLE_SIZE), 0)
	vk.CmdFillBuffer(cb, m.kvbuf.buf, 0, vk.DeviceSize(vk.WHOLE_SIZE), 0)
	cmd_end(cb)
	submit_wait(m.ctx, cb)
	m.pos = 0
}

model_vram_bytes :: proc(m: ^Model) -> int {
	return m.weights.size + m.acts.size + m.kvbuf.size + m.params.size
}

// ---------------------------------------------------------------- pipelines

SPV_MV_Q4_F32 :: #load("../build/shaders/matvec_q4.spv")
SPV_MV_Q4_H :: #load("../build/shaders/matvec_q4h.spv") // packed-f16 dot (default)
MV_HALF := true
SPV_MV_Q6 :: #load("../build/shaders/matvec_q6k.spv")
SPV_EMBED :: #load("../build/shaders/embed_q6k.spv")
SPV_ATTN_DEC :: #load("../build/shaders/attn_dec.spv")
SPV_ATTN_COMB :: #load("../build/shaders/attn_comb.spv")

@(private = "file")
create_pipelines :: proc(m: ^Model) {
	c := m.ctx
	s := &m.sh
	if os.get_env("GOJO_MVF32", context.temp_allocator) != "" do MV_HALF = false
	SPV_MV_Q4 := MV_HALF ? SPV_MV_Q4_H : SPV_MV_Q4_F32
	// spec: PRO, EPI, KMAX, RPW, KSPLIT  (rows per WG = (8 / KSPLIT) * RPW)
	s.mv_q4_norm_conv = pipeline_create(c, "mv_q4_norm_conv", SPV_MV_Q4, {1, 2, 2048, 1, 1}, 32)
	s.mv_q4_res_conv = pipeline_create(c, "mv_q4_res_conv", SPV_MV_Q4, {2, 2, 2048, 1, 1}, 32)
	s.mv_q4_norm = pipeline_create(c, "mv_q4_norm", SPV_MV_Q4, {1, 0, 2048, 2, 1}, 32)
	s.mv_q4_res = pipeline_create(c, "mv_q4_res", SPV_MV_Q4, {2, 0, 2048, 2, 1}, 32)
	s.mv_q4_copy = pipeline_create(c, "mv_q4_copy", SPV_MV_Q4, {0, 0, 2048, 2, 1}, 32)
	s.mv_q4_res_swiglu = pipeline_create(c, "mv_q4_res_swiglu", SPV_MV_Q4, {2, 1, 2048, RPW_SWIGLU, 1}, 32)
	s.mv_q4_copy_k7680 = pipeline_create(c, "mv_q4_copy_k7680", SPV_MV_Q4, {0, 0, 7680, RPW_DOWN, 4}, 32)
	s.mv_q6_res = pipeline_create(c, "mv_q6_res", SPV_MV_Q6, {2, 0, 2048, 4}, 32)
	s.embed = pipeline_create(c, "embed", SPV_EMBED, nil, 32)
	s.attn_dec = pipeline_create(c, "attn_dec", SPV_ATTN_DEC, nil, 32)
	s.attn_comb = pipeline_create(c, "attn_comb", SPV_ATTN_COMB, nil, 32)
	create_batched_pipelines(m)
}

// ---------------------------------------------------------------- decode graph

f32w :: proc(f: f32) -> u32 {return transmute(u32)f}

@(private = "file")
mv_q4 :: proc(m: ^Model, cb: vk.CommandBuffer, p: Pipeline, W: Q4Mat, logical_n: u32, rows_per_wg: u32, in_off, delta_off, postw, prew, res_out, out_off: u32, convw: u32 = 0, state: u32 = 0) {
	push := [16]u32{W.K, logical_n, W.qs_off, W.d_off, in_off, delta_off, postw, prew, res_out, out_off, convw, state, 0, 0, 0, f32w(m.eps)}
	tiles := (logical_n + rows_per_wg - 1) / rows_per_wg
	cmd_dispatch(cb, m.ctx, p, min(tiles, MV_GRID), 1, 1, push[:])
	cmd_barrier(cb)
}

@(private = "file")
record_decode :: proc(m: ^Model, cb: vk.CommandBuffer) {
	c := m.ctx
	a := &m.act
	cmd_begin(c, cb, false)
	if prof.enabled {
		vk.CmdResetQueryPool(cb, c.query_pool, 0, 1024)
		vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, c.query_pool, 0)
		prof.names[0] = "start"
		prof.n = 1
	}
	// embedding -> res[0]
	{
		E := m.tok_embd
		push := [7]u32{E.K, E.ql_off, E.qh_off, E.sc_off, E.d_off, a.res[0], 0}
		cmd_dispatch(cb, c, m.sh.embed, 1, 1, 1, push[:])
		cmd_barrier(cb)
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
			freeweights_apply(&m.fw, cb, c, il - 1, a.res[nxt], N_EMBD, 1)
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
			push := [16]u32{a.qkvg, L.q_norm, L.k_norm, ff, L.k_off, L.v_off, L.cap, win, a.part, ATT_SPLITS, 0, 0, f32w(base), f32w(m.eps), f32w(1.0 / math.sqrt(f32(HD))), 0}
			cmd_dispatch(cb, c, m.sh.attn_dec, N_KV, ATT_SPLITS, 1, push[:])
			cmd_barrier(cb)
			pc := [8]u32{a.part, ATT_SPLITS, a.qkvg + 3072, a.mid, 0, 0, 0, 0}
			cmd_dispatch(cb, c, m.sh.attn_comb, N_HEAD, 1, 1, pc[:])
			cmd_barrier(cb)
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
		push := [16]u32{E.K, E.N, E.ql_off, E.qh_off, a.res[cur], a.ffn_out, m.layers[23].post_ffn_norm, m.output_norm, a.scratch, a.logits, E.sc_off, E.d_off, 0, 0, 0, f32w(m.eps)}
		cmd_dispatch(cb, c, m.sh.mv_q6_res, (E.N + 31) / 32, 1, 1, push[:])
		cmd_barrier(cb)
		if m.debug do dbg_copy(m, cb, a.scratch, 23)
	}
	region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.logits * 4), dstOffset = 0, size = N_VOCAB * 4}
	vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	cmd_end(cb)
}

dbg_copy :: proc(m: ^Model, cb: vk.CommandBuffer, src: u32, slot: u32) {
	r := vk.BufferCopy{srcOffset = vk.DeviceSize(src * 4), dstOffset = vk.DeviceSize(slot * N_EMBD * 4), size = N_EMBD * 4}
	vk.CmdCopyBuffer(cb, m.acts.buf, m.dbg.buf, 1, &r)
	cmd_barrier(cb)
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
	vk_bind_buffers(c, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
	params_set(m, m.pos, toks)
	cb := m.work_cb
	cmd_begin(c, cb, true)
	E := m.tok_embd
	push := [7]u32{E.K, E.ql_off, E.qh_off, E.sc_off, E.d_off, m.act.res[0], 0}
	cmd_dispatch(cb, c, m.sh.embed, u32(len(toks)), 1, 1, push[:])
	cmd_barrier(cb)
	cmd_end(cb)
	submit_wait(c, cb)
}

// Decode one token; logits land in m.io (host).
model_decode :: proc(m: ^Model, tok: i32) -> []f32 {
	t := [1]i32{tok}
	params_set(m, m.pos, t[:])
	submit_wait(m.ctx, m.decode_cb)
	m.pos += 1
	return ([^]f32)(m.io.mapped)[:N_VOCAB]
}

prof_report :: proc(m: ^Model) {
	n := prof.n
	ts := make([]u64, n, context.temp_allocator)
	vk.GetQueryPoolResults(m.ctx.device, m.ctx.query_pool, 0, n, int(n) * 8, raw_data(ts), 8, {._64, .WAIT})
	totals: map[string]f64
	counts: map[string]int
	defer delete(totals)
	defer delete(counts)
	for i in 1 ..< n {
		dt := f64(ts[i] - ts[i - 1]) * m.ctx.timestamp_ns / 1000.0
		totals[prof.names[i]] += dt
		counts[prof.names[i]] += 1
	}
	total := f64(ts[n - 1] - ts[0]) * m.ctx.timestamp_ns / 1000.0
	fmt.printfln("GPU time per token: %.1f us over %d dispatches", total, n - 1)
	for k, v in totals do fmt.printfln("  %-22s %8.1f us  (%d)", k, v, counts[k])
}
