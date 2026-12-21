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
import pulsar "../pulsar"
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
	output_norm:  u32,
	rope_freqs:   u32,
	eps:          f32,
	n_ctx:        u32,
	ubatch:       u32,
	swa_window:   u32,
	weights, acts, kvbuf, params, io: core.Buffer,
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
			L.qkvg = core.pk_q4(p, {T(g, n(b, "attn_q.weight")), T(g, n(b, "attn_k.weight")), T(g, n(b, "attn_v.weight")), T(g, n(b, "attn_gate.weight"))}, dry)
			L.wo = core.pk_q4(p, {T(g, n(b, "attn_output.weight"))}, dry)
		} else {
			L.conv_w = core.pk_f32(p, T(g, n(b, "shortconv.conv.weight")), dry)
			L.in_proj = core.pk_q4(p, {T(g, n(b, "shortconv.in_proj.weight"))}, dry)
			L.out_proj = core.pk_q4(p, {T(g, n(b, "shortconv.out_proj.weight"))}, dry)
		}
		L.gateup = core.pk_q4(p, {T(g, n(b, "ffn_gate.weight")), T(g, n(b, "ffn_up.weight"))}, dry)
		L.down = core.pk_q4(p, {T(g, n(b, "ffn_down.weight"))}, dry)
		if !dry {
			// release the mmap pages of this layer as soon as they are uploaded
			core.uploader_flush(m.ctx, &p.up)
		}
	}
	m.tok_embd = core.pk_q6(p, T(g, "token_embd.weight"), dry)
	core.freeweights_pack(&m.fw, p, dry)
}

// ---------------------------------------------------------------- --pulsar (MT12)

g_pulsar: bool // set by the CLI commands from Args.pulsar before model_load

@(private = "file")
Pulsar_State :: struct {
	gctx: pulsar.MT12_Gpu_Ctx,
	offs: map[u64]int, // GenMat.byte_off -> index in tensors
	tensors: [dynamic]pulsar.MT12_Gpu_Tensor,
	n_dispatch: int,   // matmul records served by the fused kernel
	n_fallback: int,   // Q4_K-typed or other matmuls that went through gemm_mat
}

@(private = "file")
pulsar_hook :: proc(data: rawptr, cb: vk.CommandBuffer, W: core.GenMat, x_addr, y_addr: u64, M: u32) -> bool {
	ps := cast(^Pulsar_State)data
	idx, ok := ps.offs[W.byte_off]
	if !ok {ps.n_fallback += 1; return false}
	pulsar.mt12_gpu_record(&ps.gctx, cb, &ps.tensors[idx], x_addr, y_addr, M)
	ps.n_dispatch += 1
	return true
}

// Compress every Q4_K layer projection into MT12 (lossless), upload the packed form, and route those matmuls to the
// fused pulsar_mt12_mv kernel. Must run before core.generic_load (acts need a device address).
@(private = "file")
pulsar_attach :: proc(gm: ^core.GenModel, ctx: ^core.VkCtx, path: string) {
	gm.acts_bda = true
	ps := new(Pulsar_State)
	ps.gctx = pulsar.mt12_gpu_init(ctx)
	gm.mat_hook = pulsar_hook
	gm.mat_hook_data = ps
	g_pulsar_state = ps
	g_pulsar_path = path
}

g_pulsar_state: ^Pulsar_State
g_pulsar_path: string

// After generic_load: map each Q4_K projection (by weight-buffer offset) to its MT12 packed tensor.
@(private = "file")
pulsar_compress :: proc(gm: ^core.GenModel) {
	ps := g_pulsar_state
	g, ok := core.gguf_open(g_pulsar_path)
	if !ok do return
	defer core.gguf_close(&g)
	t0 := time.now()
	raw_total, packed_total, n_w: int
	one :: proc(ps: ^Pulsar_State, g: ^core.GGUF_File, W: core.GenMat, name: string, raw_total, packed_total, n_w: ^int) {
		if W.N == 0 || W.type != .Q4_K || W.K % 256 != 0 do return
		t := core.gguf_tensor(g, name)
		if t == nil do return
		mt := pulsar.mt12_encode_q4k(t.data, int(W.N), int(W.K))
		defer pulsar.mt12_destroy(&mt)
		gt := pulsar.mt12_gpu_upload_graph(&ps.gctx, &mt)
		raw_total^ += mt.raw_bytes
		packed_total^ += mt.packed_bytes
		n_w^ += int(W.N) * int(W.K)
		ps.offs[W.byte_off] = len(ps.tensors)
		append(&ps.tensors, gt)
	}
	for &L, il in gm.layers {
		pre := fmt.tprintf("blk.%d.", il)
		nm :: proc(pre, s: string) -> string {return fmt.tprintf("%s%s", pre, s)}
		if L.is_attn {
			one(ps, &g, L.wq, nm(pre, "attn_q.weight"), &raw_total, &packed_total, &n_w)
			one(ps, &g, L.wk, nm(pre, "attn_k.weight"), &raw_total, &packed_total, &n_w)
			one(ps, &g, L.wv, nm(pre, "attn_v.weight"), &raw_total, &packed_total, &n_w)
			one(ps, &g, L.wo, nm(pre, "attn_output.weight"), &raw_total, &packed_total, &n_w)
		} else {
			one(ps, &g, L.in_proj, nm(pre, "shortconv.in_proj.weight"), &raw_total, &packed_total, &n_w)
			one(ps, &g, L.out_proj, nm(pre, "shortconv.out_proj.weight"), &raw_total, &packed_total, &n_w)
		}
		one(ps, &g, L.ffn_gate, nm(pre, "ffn_gate.weight"), &raw_total, &packed_total, &n_w)
		one(ps, &g, L.ffn_up, nm(pre, "ffn_up.weight"), &raw_total, &packed_total, &n_w)
		one(ps, &g, L.ffn_down, nm(pre, "ffn_down.weight"), &raw_total, &packed_total, &n_w)
	}
	fmt.eprintfln("pulsar MT12: %d Q4_K projections lossless-compressed: %.1f MiB -> %.1f MiB (%.3f -> %.3f BPW, %.1f%% of raw) in %.1fs",
		len(ps.tensors), f64(raw_total) / (1 << 20), f64(packed_total) / (1 << 20),
		f64(raw_total) * 8 / f64(max(n_w, 1)), f64(packed_total) * 8 / f64(max(n_w, 1)),
		100 * f64(packed_total) / f64(max(raw_total, 1)), time.duration_seconds(time.since(t0)))
	// the generic graph is recorded per forward, so the hook is live from the next generic_forward on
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
	if t := core.gguf_tensor(g, "blk.0.ffn_down.weight"); t != nil && t.type != .Q4_0 {
		// Universal quantization: raw GGUF weights (Q4_K / Q5_K / Q6_K / IQ* / ...) via core.gemm_mat.
		if m.spec || m.bd != nil {
			fmt.eprintfln("lfm3: speculative decoding / DFlash require Q4_0 weights (got %v)", t.type)
			core.gguf_close(&m.gguf)
			return false
		}
		core.gguf_close(&m.gguf)
		gm := new(core.GenModel)
		gm.use_gemm = true
		if g_pulsar do pulsar_attach(gm, ctx, path)
		gm.ubatch_cap = 256
		if !core.generic_load(gm, ctx, path, n_ctx, ubatch, 24) {free(gm); return false}
		m.gen = gm
		if g_pulsar do pulsar_compress(gm)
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
	m.params = core.buffer_create(ctx, 16 + int(ubatch) * 4 + 4096, .Device_Host)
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
	core.cmd_barrier(cb)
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
		core.cmd_barrier(cb)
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
			core.cmd_barrier(cb)
			pc := [8]u32{a.part, ATT_SPLITS, a.qkvg + 3072, a.mid, 0, 0, 0, 0}
			core.cmd_dispatch(cb, c, m.sh.attn_comb, N_HEAD, 1, 1, pc[:])
			core.cmd_barrier(cb)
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
		core.cmd_barrier(cb)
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
	core.cmd_barrier(cb)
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
SPV_ATTN_VF :: #load("../../build/shaders/attn_vf.spv")
VF_ATTN := true // verify: split-K attention over the key range (instead of the prefill flash-attention kernel)
TC_MIN: u32 = 4 // verify passes of at least this many tokens use the tensor-core matvec (flat in the token count)
SPV_MMV_Q6A :: #load("../../build/shaders/mmv_q6_argmax.spv")
SPV_ARGMAX :: #load("../../build/shaders/argmax_final.spv")
LMH_WG :: 184 // persistent workgroups of the verify LM head
MMV_T :: 8 // max tokens per verify pass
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
	mmv_tc_f32, mmv_tc_sw, mmv_tc_conv: core.Pipeline,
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
	bp.mmv_tc_conv = core.pipeline_create(c, "mmv_tc_conv", SPV_MMV_TC, {2, 4}, 32)
	bp.mmv_tc_f32 = core.pipeline_create(c, "mmv_tc_f32", SPV_MMV_TC, {0, 4}, 32)
	bp.mmv_tc_sw = core.pipeline_create(c, "mmv_tc_sw", SPV_MMV_TC, {1, 4}, 32)
	for t in u32(1) ..= MMV_T {
		bp.mmv_f32[t] = core.pipeline_create(c, "mmv_f32", SPV_MMV_Q4, {t, 0, MMV_RPW}, 32)
		bp.mmv_dn[t] = core.pipeline_create(c, "mmv_down", SPV_MMV_Q4, {t, 0, MMV_RPW}, 32)
		bp.mmv_sq[t] = core.pipeline_create(c, "mmv_2048x2048", SPV_MMV_Q4, {t, 0, MMV_RPW_SQ}, 32)
		bp.mmv_conv[t] = core.pipeline_create(c, "mmv_conv", SPV_MMV_Q4, {t, 2, 1}, 32)
		bp.lmh[t] = core.pipeline_create(c, "lmh_argmax", SPV_MMV_Q6A, {t, t >= 7 ? 1 : 2}, 32) // RPW 2 spills at T >= 7
		bp.mmv_sw[t] = core.pipeline_create(c, "mmv_sw", SPV_MMV_Q4, {t, 1, max(MMV_RPW / 2, 1)}, 32)
	}
	bp.argmax = core.pipeline_create(c, "argmax", SPV_ARGMAX, nil, 32)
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
	if M <= MMV_T && !NO_MMV && M >= TC_MIN {
		sw := p.pipe == bp.mm_swiglu.pipe
		pc := [12]u32{M, n_logical, W.K, a_off, W.K, c_off, ldc, W.qs_off, W.d_off, 0, 0, 0}
		core.cmd_dispatch(cb, m.ctx, sw ? bp.mmv_tc_sw : bp.mmv_tc_f32, (n_logical + 15) / 16, 1, 1, pc[:])
		core.cmd_barrier(cb)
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
		core.cmd_dispatch(cb, m.ctx, pp, (n_logical + rows_per_wg - 1) / rows_per_wg, 1, 1, pc[:])
		core.cmd_barrier(cb)
		return
	}
	if USE_CM2 && ((CM2_WHICH & 1 != 0 && p.pipe == bp.mm_f32.pipe) || (CM2_WHICH & 2 != 0 && p.pipe == bp.mm_swiglu.pipe)) {
		sw := p.pipe == bp.mm_swiglu.pipe
		pc := [12]u32{n_logical, M, W.K, W.qs_off, W.d_off, a_off, W.K, c_off, ldc, sw ? 2 * n_logical : n_logical, 0, 0}
		if (!sw && n_logical <= CM2S_MAXN) || (sw && CM2_SW_SMALL) {
			pp := sw ? bp.cm2_swiglu_s : bp.cm2_f32_s
			core.cmd_dispatch(cb, m.ctx, pp, (n_logical + CM2S[1] - 1) / CM2S[1], (M + CM2S[2] - 1) / CM2S[2], 1, pc[:])
		} else do core.cmd_dispatch(cb, m.ctx, sw ? bp.cm2_swiglu : bp.cm2_f32, (n_logical + CM2_BM - 1) / CM2_BM, (M + CM2_BN - 1) / CM2_BN, 1, pc[:])
		core.cmd_barrier(cb)
		return
	}
	push := [12]u32{M, n_logical, W.K, a_off, W.K, c_off, ldc, W.qs_off, W.d_off, 0, 0, 0}
	ncols := pair ? 2 * n_logical : n_logical
	pp := p
	bm: u32 = GEMM_BM
	if p.pipe == bp.mm_f32.pipe && ncols <= SMALL_BM_N {pp = bp.mm_f32_s; bm = 64}
	core.cmd_dispatch(cb, m.ctx, pp, (ncols + GEMM_BN - 1) / GEMM_BN, (M + bm - 1) / bm, 1, push[:])
	core.cmd_barrier(cb)
}

norm_b :: proc(m: ^Model, cb: vk.CommandBuffer, mode: int, M: u32, in_off, delta_off, postw, prew, res_out, x_off: u32) {
	push := [8]u32{in_off, delta_off, postw, prew, res_out, x_off, 0, core.f32w(m.eps)}
	core.cmd_dispatch(cb, m.ctx, mode == 1 ? bp.norm1 : bp.norm2, M, 1, 1, push[:])
	core.cmd_barrier(cb)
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
		core.cmd_barrier(cb)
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
				core.freeweights_apply(&m.fw, cb, c, il - 1, a.res[nxt], N_EMBD, n)
				norm_b(m, cb, 1, n, a.res[nxt], 0, 0, L.attn_norm, 0, a.xb * 2)
			}
		}
		cur = nxt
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
				core.cmd_barrier(cb)
			}
		}
		if !L.is_attn && m.verify && n <= MMV_T && !NO_MMV && FUSE_CONV {
			// in_proj with the short conv in its epilogue (writes y f16 and per-token conv history directly)
			W := L.in_proj
			pc := [16]u32{n, N_EMBD, W.K, a.xb * 2, W.K, a.mid * 2, N_EMBD, W.qs_off, W.d_off, W.K, 0, 0, L.conv_w, L.state_off, L.hist_off, 0}
			if n >= TC_MIN do core.cmd_dispatch(cb, c, bp.mmv_tc_conv, N_EMBD / 16, 1, 1, pc[:])
			else do core.cmd_dispatch(cb, c, bp.mmv_conv[n], N_EMBD / 8, 1, 1, pc[:])
			core.cmd_barrier(cb)
			gemm_q4(m, cb, bp.mm_f32, L.out_proj, N_EMBD, n, a.mid * 2, a.op_out, N_EMBD)
		} else if !L.is_attn {
			gemm_q4(m, cb, bp.mm_f32, L.in_proj, 3 * N_EMBD, n, a.xb * 2, a.big, 3 * N_EMBD)
			push := [6]u32{a.big, a.mid * 2, L.conv_w, L.state_off, n, m.verify ? L.hist_off : 0}
			core.cmd_dispatch(cb, c, bp.conv, n * N_EMBD / 256, 1, 1, push[:])
			core.cmd_barrier(cb)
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
				push := [12]u32{a.big, L.q_norm, L.k_norm, ff, L.k_off, L.v_off, L.cap, a.scratch * 2, core.f32w(base), core.f32w(m.eps), core.f32w(1.0 / 11.313708498984761), 0}
				core.cmd_dispatch(cb, c, bp.qkrope, n, 24, 1, push[:])
				core.cmd_barrier(cb)
			}
			if m.verify && n <= MMV_T && VF_ATTN {
				push := [8]u32{a.scratch * 2, L.k_off, L.v_off, L.cap, win, a.partv, ATT_SPLITS, N_HEAD * ATT_SPLITS * 132}
				core.cmd_dispatch(cb, c, bp.attn_vf, N_KV, ATT_SPLITS, n, push[:])
				core.cmd_barrier(cb)
				pc := [8]u32{a.partv, ATT_SPLITS, a.big + 3072, a.mid * 2, QKVG_N, N_HEAD * ATT_SPLITS * 132, N_EMBD, 1}
				core.cmd_dispatch(cb, c, m.sh.attn_comb, N_HEAD, n, 1, pc[:])
				core.cmd_barrier(cb)
			} else {
				push := [8]u32{a.scratch * 2, L.k_off, L.v_off, L.cap, win, a.mid * 2, a.big + 3072, n}
				if ATTN_CM2 do core.cmd_dispatch(cb, c, bp.attn2, (n + ATTN_CFG[1] / (ATTN_CFG[3] == 1 ? 4 : 1) - 1) / (ATTN_CFG[1] / (ATTN_CFG[3] == 1 ? 4 : 1)), ATTN_CFG[3] == 1 ? N_KV : N_HEAD, 1, push[:])
				else do core.cmd_dispatch(cb, c, bp.attn, (n + 15) / 16, N_KV, 1, push[:])
				core.cmd_barrier(cb)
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
			// LM head on the last row only (fused residual update + final norm in the matvec prologue)
			push := [16]u32{E.K, E.N, E.ql_off, E.qh_off, a.res[cur] + (n - 1) * N_EMBD, a.ffn_out + (n - 1) * N_EMBD, m.layers[23].post_ffn_norm, m.output_norm, a.scratch, a.logits, E.sc_off, E.d_off, 0, 0, 0, core.f32w(m.eps)}
			core.cmd_dispatch(cb, c, m.sh.mv_q6_res, (E.N + 31) / 32, 1, 1, push[:])
			core.cmd_barrier(cb)
			region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.logits * 4), dstOffset = 0, size = N_VOCAB * 4}
			vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
		} else {
			norm_b(m, cb, 2, n, a.res[cur], a.ffn_out, m.layers[23].post_ffn_norm, m.output_norm, a.res[1 - cur], a.xb * 2)
			for r0: u32 = 0; r0 < n; r0 += LM_ROWS {
				rows := min(LM_ROWS, n - r0)
				push := [12]u32{rows, E.N, E.K, a.xb * 2 + r0 * N_EMBD, E.K, a.logits, N_VOCAB, E.ql_off, E.d_off, E.qh_off, E.sc_off, 0}
				core.cmd_dispatch(cb, c, bp.mm6, (E.N + GEMM_BN - 1) / GEMM_BN, (rows + GEMM_BM - 1) / GEMM_BM, 1, push[:])
				core.cmd_barrier(cb)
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
	assert(m.spec && n <= MMV_T)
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
	E := m.tok_embd
	norm_b(m, cb, 2, n, a.res[cur], a.ffn_out, m.layers[23].post_ffn_norm, m.output_norm, a.res[1 - cur], a.xb * 2)
	push := [12]u32{E.K, E.N, E.ql_off, E.qh_off, E.sc_off, E.d_off, a.xb * 2, a.cand, 0, n, 0, 0}
	core.cmd_dispatch(cb, c, bp.lmh[n], LMH_WG, 1, 1, push[:])
	core.cmd_barrier(cb)
	pa := [4]u32{a.cand, LMH_WG, n, 0}
	core.cmd_dispatch(cb, c, bp.argmax, n, 1, 1, pa[:])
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
	core.cmd_dispatch(cb, c, bp.lmh[n], LMH_WG, 1, 1, push[:])
	core.cmd_barrier(cb)
	pa := [4]u32{a.cand, LMH_WG, n, 0}
	core.cmd_dispatch(cb, c, bp.argmax, n, 1, 1, pa[:])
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

	// Pre-record verify command buffers (commit previous conv state + verify n tokens) for n = 1..MMV_T
	vf_cbs: [MMV_T + 1]vk.CommandBuffer
	for n in u32(1) ..= MMV_T {
		vf_cbs[n] = core.cmd_alloc(m.ctx)
		core.cmd_begin(m.ctx, vf_cbs[n], false)
		push: [27]u32
		nl: u32 = 0
		for &L in m.layers {
			if L.is_attn do continue
			push[1 + nl] = L.state_off
			push[14 + nl] = L.hist_off
			nl += 1
		}
		push[0] = nl
		core.cmd_dispatch(vf_cbs[n], m.ctx, commit_p, 6 * N_EMBD / 256, nl, 1, push[:])
		core.cmd_barrier(vf_cbs[n])
		record_verify(m, vf_cbs[n], n)
		core.cmd_end(vf_cbs[n])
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
				core.dflash_inject_from(bd, m.acts.buf, m.act.tap, pending_inj_n, pending_inj_pos)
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
			model_embed_tokens(m, block_toks[:B])
			core.dflash_draft_step(bd, last, m.pos, m.acts.buf, m.act.tap, pending_inj_n, pending_inj_pos, m.acts.buf, m.act.res[0], ds_drafts[:min(int(C), B)], ds_confs[:min(int(C), B)])
			pending_inj_n = 0
			st.draft_s += time.duration_seconds(time.tick_since(td))

			n_cand := B - (bd.sample_from_anchor ? 0 : 1)
			n_keep_draft := n_cand
			if bd.has_conf && bd.p_min > 0 {
				n_keep_draft = core.dspark_truncate_prefix(ds_confs[:n_cand], bd.p_min)
			}
			Cc = u32(min(int(C), n_keep_draft))
			core.vk_bind_buffers(m.ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
			for i in 0 ..< int(Cc) do (cast(^i32)&p[20 + 4 * i])^ = ds_drafts[i]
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
	core.cmd_barrier(cb)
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
	g_pulsar = a.pulsar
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
	g_pulsar = a.pulsar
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
	g_pulsar = a.pulsar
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
	if g_pulsar && g_pulsar_state != nil do fmt.printfln("pulsar MT12      : %d projections, %d fused-kernel matmul records, %d gemm_mat fallbacks (non-Q4_K)", len(g_pulsar_state.tensors), g_pulsar_state.n_dispatch, g_pulsar_state.n_fallback)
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
	g_pulsar = a.pulsar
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
		out, cyc := spec_run(&m, prompt[:], G, MMV_T - 1, ref[:], corrupt)
		same := 0
		for i in 0 ..< G do if out[i] == ref[i] do same += 1; else do break

		fmt.printfln("corrupt %.1f: %d cycles (%.2f tok/cycle), identical prefix %d/%d", corrupt, cyc, f32(G) / f32(cyc), same, G)
	}
	// verify cost by chunk size (wall clock incl. submit + commit)
	for n in 1 ..= MMV_T {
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
	m: Model
	m.spec = true
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : 4096)
	use_lookup := os.get_env("GOJO_NOLOOKUP", context.temp_allocator) == ""
	bd: core.BlockDrafter
	if !core.dflash_load(&bd, ctx, a.draft_model, n_ctx, a.draft_p_min) do return
	m.bd = &bd
	if os.get_env("GOJO_NOSPIN", context.temp_allocator) != "" do core.SPIN_WAIT = false
	if !model_load(&m, ctx, a.model, n_ctx, u32(a.ubatch)) do return
	prompt: [dynamic]i32
	for s in strings.split(a.tokens, ",") do append(&prompt, i32(core.atoi(s)))
	G := a.n_gen
	C := u32(a.chunk > 0 ? a.chunk : MMV_T - 1)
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

	lfm3_dspark_generate(&m, prompt[:], 16, C, use_lookup) // warm-up
	out, cyc, t_spec, st := lfm3_dspark_generate(&m, prompt[:], G, C, use_lookup)
	same := 0
	for i in 0 ..< G do if out[i] == ref[i] do same += 1; else do break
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
	fmt.printfln("identical to plain greedy for the first %d/%d tokens (cycles: dspark %d [acc %d], lookup %d [acc %d])",
		same, G, st.n_dspark, st.acc_dspark, st.n_lookup, st.acc_lookup)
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
	}
	core.serve_run(&tok, be, a.model, a.host, a.port, int(n_ctx), a.alias)
}
