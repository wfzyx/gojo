package gojo_models

// Specialized Muse Glimmer 1.5 30B backend (dense GPU+CPU layer split + DFlash 2 ready).
//
// Key optimizations over --generic:
//   1. GPU layers + 202k LM head: hardware INT8 dp4a (muse_q4k_mm.comp) reading raw GGUF Q4_K
//      via 64-bit BDA (zero weight repacking, no 4 GiB VRAM cap, shared Q8_1 pre-quantization
//      and fused barriers across Q/K/V/gate and FFN gate/up).
//   2. CPU-offloaded layers: fused AVX2/F16C Q4_K x Q8_K batched matmul (cpu/muse_cpu.c)
//      with a persistent thread pool, reading each 144-byte Q4_K superblock ONCE across up to
//      M tokens simultaneously (critical for DFlash 2 block-16 verification on 8 GB GPUs).
//   3. Exact Muse Glimmer 1.5 graph: weightless embd_norm, 3:1 SWA (interleaved RoPE) / Global
//      (NoPE) with QK-norm, full-dim sigmoid attn_gate before wo, post-attn/post-FFN RMSNorm
//      (eps=1e-8), logit_scale, final_logit_softcapping, and always-on freeweights projection.

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strings"
import "core:time"
import vk "vendor:vulkan"
import core "../core"

foreign import muse_cpu "../../build/libmuse_cpu.a"
@(default_calling_convention = "c")
foreign muse_cpu {
	muse_cpu_q4k_mm :: proc(M, N, K: u32, W: [^]u8, X: [^]f32, Y: [^]f32, n_threads: i32) ---
}

SPV_MUSE_Q4K_MM :: #load("../../build/shaders/muse_q4k_mm.spv")

MuseLayer :: struct {
	on_gpu:         bool,
	is_swa:         bool,
	use_rope:       bool,
	// GPU F32 norm offsets (in first few MiB of weights)
	attn_norm:      u32,
	ffn_norm:       u32,
	post_attn_norm: u32,
	post_ffn_norm:  u32,
	q_norm, k_norm: u32,
	// GPU Q4_K weight byte offsets (addressed via w_bda + byte_off)
	wq, wk, wv, wo, wgate: core.GenMat,
	ffn_gate, ffn_up, ffn_down: core.GenMat,
	k_off, v_off:   u32,
	kv_cap:         u32,
	// CPU-resident zero-copy weights & host norms/KV
	h_attn_norm, h_ffn_norm, h_post_attn_norm, h_post_ffn_norm: []f32,
	h_q_norm, h_k_norm: []f32,
	h_k_cache, h_v_cache: []f16,
}

MuseAct :: struct {
	x, xn, q, k, v, agate, mid, op_out: u32,
	fgate, fup, fh, logits: u32,
	xq, xd, xs: u32, // pre-quantized Q8_1 (i8x4, f32 scale, f32 sum)
	total: u32,
}

MuseModel :: struct {
	ctx:           ^core.VkCtx,
	gguf:          core.GGUF_File,
	n_embd:        u32,
	n_layer:       u32,
	n_head:        u32,
	n_kv:          u32,
	hd:            u32,
	n_ff:          u32,
	n_vocab:       u32,
	n_ctx:         u32,
	ubatch:        u32,
	eps:           f32,
	post_norm_eps: f32,
	rope_base:     f32,
	logit_scale:   f32,
	final_softcap: f32,
	swa_window:    u32,
	n_gpu:         u32,
	cpu_threads:   i32,
	tok_embd:      core.GenMat,
	output_norm:   u32,
	output:        core.GenMat,
	layers:        []MuseLayer,
	// Host scratch for CPU layers
	hx, hxn, hq, hk, hv, hagate, hmid, hop, hfg, hfu, hfh: []f32,
	// Optional DFlash 2 hidden-state taps (pre-layer residual for target_layer_ids)
	tap_layers:    []int,
	tap_buf:       []f32, // [len(tap_layers), ubatch, n_embd] when active
	weights, acts, kvbuf, params, io: core.Buffer,
	w_bda:         u64,
	act:           MuseAct,
	p_mv:          core.Pipeline, // embed lookup fallback (generic_mv)
	p_ops:         core.Pipeline, // norms, RoPE, KV store, SwiGLU, sigmoid gate (generic_ops)
	p_attn:        core.Pipeline, // GQA SWA/global attention (generic_attn)
	p_q4k:         [9]core.Pipeline, // BM = 1, 2, 4, 8
	fw:            core.FreeWeights,
	work_cb:       vk.CommandBuffer,
	pos:           u32,
}

@(private = "file")
muse_f_opt :: proc(g: ^core.GGUF_File, key: string, def: f64) -> f64 {
	v, ok := g.kv[key]
	if !ok do return def
	#partial switch x in v {
	case f64: return x
	case u64: return f64(x)
	case i64: return f64(x)
	}
	return def
}

@(private = "file")
muse_pk_f32 :: proc(p: ^core.Packer, t: ^core.GGUF_Tensor, dry: bool) -> u32 {
	n := int(t.dims[0] * t.dims[1])
	off := core.pk_alloc(p, n * 4)
	if dry do return u32(off / 4)
	dst := slice.reinterpret([]f32, core.uploader_alloc(p.ctx, &p.up, p.dst, off, n * 4))
	#partial switch t.type {
	case .F32: copy(dst, slice.reinterpret([]f32, t.data)[:n])
	case .F16:
		src := slice.reinterpret([]f16, t.data)
		for i in 0 ..< n do dst[i] = f32(src[i])
	case .BF16:
		src := slice.reinterpret([]u16, t.data)
		for i in 0 ..< n do dst[i] = transmute(f32)(u32(src[i]) << 16)
	case:
		fmt.panicf("muse: unsupported norm type %v", t.type)
	}
	return u32(off / 4)
}

@(private = "file")
muse_pk_raw :: proc(p: ^core.Packer, t: ^core.GGUF_Tensor, dry: bool) -> core.GenMat {
	gm := core.GenMat{type = t.type, K = u32(t.dims[0]), N = u32(t.dims[1]), bias_off = 0xFFFFFFFF}
	off := core.pk_alloc(p, len(t.data))
	gm.byte_off = u64(off)
	if !dry {
		for o := 0; o < len(t.data); o += 32 << 20 {
			n := min(32 << 20, len(t.data) - o)
			dst := core.uploader_alloc(p.ctx, &p.up, p.dst, off + o, n)
			copy(dst, t.data[o:][:n])
		}
	}
	return gm
}

@(private = "file")
muse_pack_weights :: proc(m: ^MuseModel, p: ^core.Packer, dry: bool) {
	g := &m.gguf
	tn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}

	// Phase 1: Pack all small F32 norms + freeweights FIRST (< 4 MiB, always under 4 GiB)
	m.output_norm = muse_pk_f32(p, core.gguf_tensor(g, "output_norm.weight"), dry)
	for il in 0 ..< int(m.n_layer) {
		L := &m.layers[il]
		if !L.on_gpu do continue
		L.attn_norm = muse_pk_f32(p, core.gguf_tensor(g, tn(il, "attn_norm.weight")), dry)
		L.ffn_norm = muse_pk_f32(p, core.gguf_tensor(g, tn(il, "ffn_norm.weight")), dry)
		L.post_attn_norm = muse_pk_f32(p, core.gguf_tensor(g, tn(il, "post_attention_norm.weight")), dry)
		L.post_ffn_norm = muse_pk_f32(p, core.gguf_tensor(g, tn(il, "post_ffw_norm.weight")), dry)
		L.q_norm = muse_pk_f32(p, core.gguf_tensor(g, tn(il, "attn_q_norm.weight")), dry)
		L.k_norm = muse_pk_f32(p, core.gguf_tensor(g, tn(il, "attn_k_norm.weight")), dry)
	}
	core.freeweights_pack(&m.fw, p, dry)
	if !dry do core.uploader_flush(m.ctx, &p.up)

	// Phase 2: Pack large Q4_K matrices (64-bit BDA addressed, no 4 GiB cap)
	m.tok_embd = muse_pk_raw(p, core.gguf_tensor(g, "token_embd.weight"), dry)
	m.output = muse_pk_raw(p, core.gguf_tensor(g, "output.weight"), dry)
	for il in 0 ..< int(m.n_layer) {
		L := &m.layers[il]
		if L.on_gpu {
			L.wq = muse_pk_raw(p, core.gguf_tensor(g, tn(il, "attn_q.weight")), dry)
			L.wk = muse_pk_raw(p, core.gguf_tensor(g, tn(il, "attn_k.weight")), dry)
			L.wv = muse_pk_raw(p, core.gguf_tensor(g, tn(il, "attn_v.weight")), dry)
			L.wo = muse_pk_raw(p, core.gguf_tensor(g, tn(il, "attn_output.weight")), dry)
			L.wgate = muse_pk_raw(p, core.gguf_tensor(g, tn(il, "attn_gate.weight")), dry)
			L.ffn_gate = muse_pk_raw(p, core.gguf_tensor(g, tn(il, "ffn_gate.weight")), dry)
			L.ffn_up = muse_pk_raw(p, core.gguf_tensor(g, tn(il, "ffn_up.weight")), dry)
			L.ffn_down = muse_pk_raw(p, core.gguf_tensor(g, tn(il, "ffn_down.weight")), dry)
			if !dry do core.uploader_flush(m.ctx, &p.up)
		} else if !dry {
			L.h_attn_norm = core.gen_tensor_to_f32(core.gguf_tensor(g, tn(il, "attn_norm.weight")))
			L.h_ffn_norm = core.gen_tensor_to_f32(core.gguf_tensor(g, tn(il, "ffn_norm.weight")))
			L.h_post_attn_norm = core.gen_tensor_to_f32(core.gguf_tensor(g, tn(il, "post_attention_norm.weight")))
			L.h_post_ffn_norm = core.gen_tensor_to_f32(core.gguf_tensor(g, tn(il, "post_ffw_norm.weight")))
			L.h_q_norm = core.gen_tensor_to_f32(core.gguf_tensor(g, tn(il, "attn_q_norm.weight")))
			L.h_k_norm = core.gen_tensor_to_f32(core.gguf_tensor(g, tn(il, "attn_k_norm.weight")))
			L.wq = core.gen_host_mat(core.gguf_tensor(g, tn(il, "attn_q.weight")))
			L.wk = core.gen_host_mat(core.gguf_tensor(g, tn(il, "attn_k.weight")))
			L.wv = core.gen_host_mat(core.gguf_tensor(g, tn(il, "attn_v.weight")))
			L.wo = core.gen_host_mat(core.gguf_tensor(g, tn(il, "attn_output.weight")))
			L.wgate = core.gen_host_mat(core.gguf_tensor(g, tn(il, "attn_gate.weight")))
			L.ffn_gate = core.gen_host_mat(core.gguf_tensor(g, tn(il, "ffn_gate.weight")))
			L.ffn_up = core.gen_host_mat(core.gguf_tensor(g, tn(il, "ffn_up.weight")))
			L.ffn_down = core.gen_host_mat(core.gguf_tensor(g, tn(il, "ffn_down.weight")))
		}
	}
}

muse_load :: proc(m: ^MuseModel, ctx: ^core.VkCtx, path: string, n_ctx: u32, ubatch: u32, gpu_layers: int = -1, threads: int = 0) -> bool {
	m.ctx = ctx
	ok: bool
	m.gguf, ok = core.gguf_open(path)
	if !ok do return false
	g := &m.gguf

	m.n_embd = u32(core.gguf_u(g, "muse-glimmer.embedding_length"))
	m.n_layer = u32(core.gguf_u(g, "muse-glimmer.block_count"))
	m.n_head = u32(core.gguf_u(g, "muse-glimmer.attention.head_count"))
	m.n_kv = u32(core.gguf_u(g, "muse-glimmer.attention.head_count_kv"))
	m.hd = u32(core.gguf_u_opt(g, "muse-glimmer.attention.key_length", 128))
	m.n_ff = u32(core.gguf_u(g, "muse-glimmer.feed_forward_length"))
	m.n_vocab = u32(core.gguf_tensor(g, "token_embd.weight").dims[1])
	m.n_ctx = n_ctx
	m.ubatch = min(ubatch, 64)
	m.eps = f32(muse_f_opt(g, "muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5))
	m.post_norm_eps = 1e-8
	m.rope_base = f32(muse_f_opt(g, "muse-glimmer.rope.freq_base", 500000.0))
	m.logit_scale = f32(muse_f_opt(g, "muse-glimmer.logit_scale", 1.0))
	m.final_softcap = f32(muse_f_opt(g, "muse-glimmer.final_logit_softcapping", 0.0))
	m.swa_window = u32(core.gguf_u_opt(g, "muse-glimmer.attention.sliding_window", 2048))
	m.cpu_threads = i32(threads)

	m.layers = make([]MuseLayer, m.n_layer)
	if swa_v, has := g.kv["muse-glimmer.attention.sliding_window_pattern"]; has {
		if arr, is_arr := swa_v.([]core.GGUF_Value); is_arr {
			for il in 0 ..< min(len(arr), int(m.n_layer)) {
				m.layers[il].is_swa = arr[il].(bool)
				m.layers[il].use_rope = m.layers[il].is_swa
			}
		}
	} else {
		for il in 0 ..< int(m.n_layer) {
			m.layers[il].is_swa = (il % 4) != 3
			m.layers[il].use_rope = m.layers[il].is_swa
		}
	}

	// Auto GPU/CPU dense layer split if gpu_layers < 0
	if gpu_layers >= 0 {
		m.n_gpu = u32(min(gpu_layers, int(m.n_layer)))
	} else {
		vram := 0
		for i in 0 ..< int(ctx.mem_props.memoryHeapCount) {
			h := ctx.mem_props.memoryHeaps[i]
			if .DEVICE_LOCAL in h.flags do vram = max(vram, int(h.size))
		}
		budget := max(vram - (1536 << 20), 0)
		used := len(core.gguf_tensor(g, "token_embd.weight").data) + len(core.gguf_tensor(g, "output.weight").data)
		ng: u32 = 0
		for il in 0 ..< int(m.n_layer) {
			lb := 0
			for s in ([8]string{"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_gate.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
				if t := core.gen_opt_t(g, fmt.tprintf("blk.%d.%s", il, s)); t != nil do lb += len(t.data)
			}
			if used + lb + (1 << 20) <= budget {used += lb + (1 << 20); ng += 1} else do break
		}
		m.n_gpu = ng
	}
	for il in 0 ..< int(m.n_layer) do m.layers[il].on_gpu = u32(il) < m.n_gpu

	core.freeweights_init(&m.fw, path, g, "muse-glimmer", m.n_embd, m.n_layer)

	p := core.Packer{ctx = ctx, dst = &m.weights}
	muse_pack_weights(m, &p, true)
	wsize := core.align_up(p.off, 256)
	m.weights = core.buffer_create(ctx, max(wsize, 256), .Device, bda = true)
	m.w_bda = core.buffer_address(ctx, m.weights)
	t0 := time.now()
	p.off = 0
	core.uploader_init(ctx, &p.up, 64 << 20)
	muse_pack_weights(m, &p, false)
	core.uploader_destroy(ctx, &p.up)
	if m.n_gpu == m.n_layer do core.gguf_close(&m.gguf)
	fmt.eprintfln("muse-glimmer: %dL (%d GPU + %d CPU) d=%d h=%d/%d hd=%d ff=%d V=%d | %.1f MiB VRAM in %.2fs",
		m.n_layer, m.n_gpu, m.n_layer - m.n_gpu, m.n_embd, m.n_head, m.n_kv, m.hd, m.n_ff, m.n_vocab,
		f64(wsize) / (1 << 20), time.duration_seconds(time.since(t0)))

	// KV cache (f16)
	kvo: u32 = 0
	for &L in m.layers {
		L.kv_cap = (L.is_swa && m.swa_window > 0) ? min(m.swa_window + m.ubatch, n_ctx) : n_ctx
		if L.on_gpu {
			L.k_off = kvo; kvo += L.kv_cap * m.n_kv * m.hd
			L.v_off = kvo; kvo += L.kv_cap * m.n_kv * m.hd
		} else {
			L.h_k_cache = make([]f16, L.kv_cap * m.n_kv * m.hd)
			L.h_v_cache = make([]f16, L.kv_cap * m.n_kv * m.hd)
		}
	}
	m.kvbuf = core.buffer_create(ctx, max(int(kvo) * 2, 256), .Device)

	if m.n_gpu < m.n_layer {
		M := int(m.ubatch)
		m.hx = make([]f32, M * int(m.n_embd))
		m.hxn = make([]f32, M * int(m.n_embd))
		m.hq = make([]f32, M * int(m.n_head * m.hd))
		m.hk = make([]f32, M * int(m.n_kv * m.hd))
		m.hv = make([]f32, M * int(m.n_kv * m.hd))
		m.hagate = make([]f32, M * int(m.n_head * m.hd))
		m.hmid = make([]f32, M * int(m.n_head * m.hd))
		m.hop = make([]f32, M * int(m.n_embd))
		m.hfg = make([]f32, M * int(m.n_ff))
		m.hfu = make([]f32, M * int(m.n_ff))
		m.hfh = make([]f32, M * int(m.n_ff))
	}

	M := m.ubatch
	a := &m.act
	o: u32 = 0
	A :: proc(o: ^u32, n: u32) -> u32 {r := o^; o^ += (n + 63) &~ 63; return r}
	a.x = A(&o, M * m.n_embd)
	a.xn = A(&o, M * m.n_embd)
	a.q = A(&o, M * m.n_head * m.hd)
	a.k = A(&o, M * m.n_kv * m.hd)
	a.v = A(&o, M * m.n_kv * m.hd)
	a.agate = A(&o, M * m.n_head * m.hd)
	a.mid = A(&o, M * m.n_head * m.hd)
	a.op_out = A(&o, M * m.n_embd)
	a.fgate = A(&o, M * m.n_ff)
	a.fup = A(&o, M * m.n_ff)
	a.fh = A(&o, M * m.n_ff)
	a.logits = A(&o, M * m.n_vocab)
	max_k := max(m.n_ff, max(m.n_embd, m.n_head * m.hd))
	a.xq = A(&o, M * (max_k / 4))
	a.xd = A(&o, M * (max_k / 32))
	a.xs = A(&o, M * (max_k / 32))
	a.total = o

	m.acts = core.buffer_create(ctx, int(o) * 4, .Device)
	m.params = core.buffer_create(ctx, 16 + int(M) * 4 + 256, .Device_Host)
	m.io = core.buffer_create(ctx, int(M * m.n_vocab) * 4, .Host)
	core.vk_bind_buffers(ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})

	m.p_mv = core.pipeline_create(ctx, "muse_mv", core.SPV_GEN_MV)
	m.p_ops = core.pipeline_create(ctx, "muse_ops", core.SPV_GEN_OPS)
	m.p_attn = core.pipeline_create(ctx, "muse_attn", core.SPV_GEN_ATTN)
	for bm in ([4]u32{1, 2, 4, 8}) {
		sp := [1]u32{bm}
		m.p_q4k[bm] = core.pipeline_create(ctx, "muse_q4k_mm", SPV_MUSE_Q4K_MM, sp[:])
	}
	core.freeweights_pipeline(&m.fw, ctx)
	m.work_cb = core.cmd_alloc(ctx)
	muse_reset(m)
	return true
}

muse_reset :: proc(m: ^MuseModel) {
	m.pos = 0
	cb := m.work_cb
	core.cmd_begin(m.ctx, cb, true)
	vk.CmdFillBuffer(cb, m.acts.buf, 0, vk.DeviceSize(m.acts.size), 0)
	vk.CmdFillBuffer(cb, m.kvbuf.buf, 0, vk.DeviceSize(m.kvbuf.size), 0)
	core.cmd_end(cb)
	core.submit_wait(m.ctx, cb)
	for &L in m.layers {
		if !L.on_gpu {
			if len(L.h_k_cache) > 0 do slice.zero(L.h_k_cache)
			if len(L.h_v_cache) > 0 do slice.zero(L.h_v_cache)
		}
	}
}

muse_destroy :: proc(m: ^MuseModel) {
	core.buffer_destroy(m.ctx, &m.weights)
	core.buffer_destroy(m.ctx, &m.acts)
	core.buffer_destroy(m.ctx, &m.kvbuf)
	core.buffer_destroy(m.ctx, &m.params)
	core.buffer_destroy(m.ctx, &m.io)
	if m.n_gpu < m.n_layer do core.gguf_close(&m.gguf)
}

@(private = "file")
muse_quant_x :: proc(m: ^MuseModel, cb: vk.CommandBuffer, x_off, K, M: u32) {
	a := &m.act
	pc := [12]u32{0, 0, 0, K, M, x_off, a.xq, 0, 0, 4, a.xd, a.xs}
	core.cmd_dispatch(cb, m.ctx, m.p_q4k[1], (K + 511) / 512, M, 1, pc[:])
	core.cmd_barrier(cb)
}

@(private = "file")
muse_q4k_mm :: proc(m: ^MuseModel, cb: vk.CommandBuffer, W: core.GenMat, y_off, M: u32) {
	a := &m.act
	addr := m.w_bda + W.byte_off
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
			a.xq + t0 * (W.K / 4), y_off + t0 * W.N, 0, 0, 0,
			a.xd + t0 * (W.K / 32), a.xs + t0 * (W.K / 32),
		}
		core.cmd_dispatch(cb, m.ctx, m.p_q4k[bm], gx, 1, 1, pc[:])
		t0 += bm
	}
}

@(private = "file")
muse_rmsnorm :: proc(m: ^MuseModel, cb: vk.CommandBuffer, x_off, y_off, w_off, D, M: u32, add_off: u32 = 0, post_add: bool = false, eps: f32 = -1) {
	e := eps > 0 ? eps : m.eps
	pc := [12]u32{0, x_off, add_off, y_off, w_off, 0xFFFFFFFF, D, 0, 0, post_add ? 1 : 0, core.f32w(e), 0}
	core.cmd_dispatch(cb, m.ctx, m.p_ops, 1, M, 1, pc[:])
	core.cmd_barrier(cb)
}

@(private = "file")
muse_cpu_layer :: proc(m: ^MuseModel, il: int, M: int) {
	L := &m.layers[il]
	D := int(m.n_embd)
	nh, nkv, hd := int(m.n_head), int(m.n_kv), int(m.hd)

	core.cpu_rmsnorm(m.hx, m.hxn, L.h_attn_norm, D, M, m.eps)
	muse_cpu_q4k_mm(u32(M), L.wq.N, L.wq.K, L.wq.host_w, raw_data(m.hxn), raw_data(m.hq), m.cpu_threads)
	muse_cpu_q4k_mm(u32(M), L.wk.N, L.wk.K, L.wk.host_w, raw_data(m.hxn), raw_data(m.hk), m.cpu_threads)
	muse_cpu_q4k_mm(u32(M), L.wv.N, L.wv.K, L.wv.host_w, raw_data(m.hxn), raw_data(m.hv), m.cpu_threads)
	muse_cpu_q4k_mm(u32(M), L.wgate.N, L.wgate.K, L.wgate.host_w, raw_data(m.hxn), raw_data(m.hagate), m.cpu_threads)

	core.cpu_rope(m.hq, L.h_q_norm, nil, nh, hd, M, int(m.pos), false, L.use_rope, m.rope_base, m.eps)
	core.cpu_rope(m.hk, L.h_k_norm, nil, nkv, hd, M, int(m.pos), false, L.use_rope, m.rope_base, m.eps)

	kv_row := nkv * hd
	kv_cap := int(L.kv_cap)
	for t in 0 ..< M {
		slot := (int(m.pos) + t) % kv_cap
		for i in 0 ..< kv_row {
			L.h_k_cache[slot * kv_row + i] = f16(m.hk[t * kv_row + i])
			L.h_v_cache[slot * kv_row + i] = f16(m.hv[t * kv_row + i])
		}
	}

	scale := f32(1.0 / math.sqrt(f64(hd)))
	swa := L.is_swa ? int(m.swa_window) : 0
	acc := make([]f32, hd, context.temp_allocator)
	for t in 0 ..< M {
		end_pos := int(m.pos) + t
		start := (swa > 0 && end_pos >= swa) ? (end_pos - swa + 1) : 0
		for h in 0 ..< nh {
			kvh := h * nkv / nh
			qrow := m.hq[(t * nh + h) * hd:(t * nh + h + 1) * hd]
			mv: f32 = -1e30
			lv: f32 = 0
			slice.zero(acc)
			for s in start ..= end_pos {
				slot := s % kv_cap
				krow := L.h_k_cache[slot * kv_row + kvh * hd:slot * kv_row + (kvh + 1) * hd]
				vrow := L.h_v_cache[slot * kv_row + kvh * hd:slot * kv_row + (kvh + 1) * hd]
				dot: f32 = 0
				for i in 0 ..< hd do dot += qrow[i] * f32(krow[i])
				sc := dot * scale
				m_new := max(mv, sc)
				alpha := math.exp(mv - m_new)
				pv := math.exp(sc - m_new)
				lv = lv * alpha + pv
				mv = m_new
				for i in 0 ..< hd do acc[i] = acc[i] * alpha + pv * f32(vrow[i])
			}
			inv_l: f32 = lv > 0 ? 1.0 / lv : 0
			orow := m.hmid[(t * nh + h) * hd:(t * nh + h + 1) * hd]
			grow := m.hagate[(t * nh + h) * hd:(t * nh + h + 1) * hd]
			for i in 0 ..< hd do orow[i] = acc[i] * inv_l / (1.0 + math.exp(-grow[i]))
		}
	}

	muse_cpu_q4k_mm(u32(M), L.wo.N, L.wo.K, L.wo.host_w, raw_data(m.hmid), raw_data(m.hop), m.cpu_threads)
	core.cpu_rmsnorm(m.hop, m.hx, L.h_post_attn_norm, D, M, m.post_norm_eps, m.hx)

	core.cpu_rmsnorm(m.hx, m.hxn, L.h_ffn_norm, D, M, m.eps)
	muse_cpu_q4k_mm(u32(M), L.ffn_gate.N, L.ffn_gate.K, L.ffn_gate.host_w, raw_data(m.hxn), raw_data(m.hfg), m.cpu_threads)
	muse_cpu_q4k_mm(u32(M), L.ffn_up.N, L.ffn_up.K, L.ffn_up.host_w, raw_data(m.hxn), raw_data(m.hfu), m.cpu_threads)
	nff := int(m.n_ff)
	for i in 0 ..< M * nff {
		g := m.hfg[i]
		m.hfh[i] = (g / (1.0 + math.exp(-g))) * m.hfu[i]
	}
	muse_cpu_q4k_mm(u32(M), L.ffn_down.N, L.ffn_down.K, L.ffn_down.host_w, raw_data(m.hfh), raw_data(m.hop), m.cpu_threads)
	core.cpu_rmsnorm(m.hop, m.hx, L.h_post_ffn_norm, D, M, m.post_norm_eps, m.hx)

	if m.fw.loaded && il < len(m.fw.layers) && m.fw.layers[il].n_dir > 0 {
		fwl := &m.fw.layers[il]
		nd := int(fwl.n_dir)
		for t in 0 ..< M {
			xr := m.hx[t * D:(t + 1) * D]
			for j in 0 ..< nd {
				dj := fwl.vecs[j * D:(j + 1) * D]
				dot: f64 = 0
				for i in 0 ..< D do dot += f64(xr[i]) * f64(dj[i])
				if m.fw.pos_only && dot < 0 do dot = 0
				c := f32(f64(m.fw.scale) * dot)
				for i in 0 ..< D do xr[i] -= c * dj[i]
			}
		}
	}
}

muse_forward :: proc(m: ^MuseModel, toks: []i32, all_logits: bool) -> []f32 {
	M := u32(len(toks))
	assert(M >= 1 && M <= m.ubatch)
	pw := ([^]u32)(m.params.mapped)
	pw[0] = m.pos
	pw[1] = M
	pw[2] = m.pos + M
	pw[3] = 0
	pt := ([^]i32)(&pw[4])
	for tok, i in toks do pt[i] = tok

	c := m.ctx
	a := &m.act
	cb := m.work_cb
	core.cmd_begin(c, cb, true)

	// 1. Token embeddings + weightless embd_norm
	emb_addr := m.w_bda + m.tok_embd.byte_off
	pe := [12]u32{u32(emb_addr), u32(emb_addr >> 32), u32(m.tok_embd.type), m.tok_embd.N, m.tok_embd.K, 0, a.x, 1, 0, 0, core.f32w(1.0), 0xFFFFFFFF}
	core.cmd_dispatch(cb, c, m.p_mv, 1, M, 1, pe[:])
	core.cmd_barrier(cb)
	muse_rmsnorm(m, cb, a.x, a.x, 0xFFFFFFFF, m.n_embd, M)

	// 2a. GPU layers [0 .. n_gpu - 1]
	for il in 0 ..< int(m.n_gpu) {
		L := &m.layers[il]
		muse_rmsnorm(m, cb, a.x, a.xn, L.attn_norm, m.n_embd, M)
		// Single Q8_1 pre-quantize shared by Q, K, V, and attn_gate!
		muse_quant_x(m, cb, a.xn, m.n_embd, M)
		muse_q4k_mm(m, cb, L.wq, a.q, M)
		muse_q4k_mm(m, cb, L.wk, a.k, M)
		muse_q4k_mm(m, cb, L.wv, a.v, M)
		muse_q4k_mm(m, cb, L.wgate, a.agate, M)
		core.cmd_barrier(cb)

		rflags: u32 = L.use_rope ? 0 : 2 // interleaved NORM RoPE on SWA, NoPE on global
		pq := [12]u32{4, a.q, 0, 0, L.q_norm, 0xFFFFFFFF, m.n_head, 0, m.hd, rflags, core.f32w(m.rope_base), core.f32w(m.eps)}
		core.cmd_dispatch(cb, c, m.p_ops, m.n_head, M, 1, pq[:])
		pk := [12]u32{4, a.k, 0, 0, L.k_norm, 0xFFFFFFFF, m.n_kv, 0, m.hd, rflags, core.f32w(m.rope_base), core.f32w(m.eps)}
		core.cmd_dispatch(cb, c, m.p_ops, m.n_kv, M, 1, pk[:])
		core.cmd_barrier(cb)

		pkv := [12]u32{5, a.k, a.v, L.k_off, L.v_off, 0xFFFFFFFF, m.n_kv * m.hd, 0, L.kv_cap, 0, 0, 0}
		core.cmd_dispatch(cb, c, m.p_ops, (m.n_kv * m.hd + 255) / 256, M, 1, pkv[:])
		core.cmd_barrier(cb)

		swa_arg := L.is_swa ? m.swa_window : 0
		pa := [14]u32{
			a.q, m.n_head * m.hd, L.k_off, L.v_off, a.mid, 0xFFFFFFFF, m.n_head,
			m.n_head, m.n_kv, m.hd, L.kv_cap, swa_arg,
			core.f32w(1.0 / math.sqrt(f32(m.hd))), 0,
		}
		core.cmd_dispatch(cb, c, m.p_attn, m.n_head, M, 1, pa[:])
		core.cmd_barrier(cb)

		pg := [12]u32{7, a.mid, a.agate, a.mid, 0xFFFFFFFF, 0xFFFFFFFF, M * m.n_head * m.hd, 0, 0, 0, 0, 0}
		core.cmd_dispatch(cb, c, m.p_ops, (M * m.n_head * m.hd + 255) / 256, 1, 1, pg[:])
		core.cmd_barrier(cb)

		muse_quant_x(m, cb, a.mid, m.n_head * m.hd, M)
		muse_q4k_mm(m, cb, L.wo, a.op_out, M)
		core.cmd_barrier(cb)
		muse_rmsnorm(m, cb, a.op_out, a.x, L.post_attn_norm, m.n_embd, M, add_off = a.x, post_add = true, eps = m.post_norm_eps)

		// FFN: single Q8_1 pre-quantize shared by gate and up!
		muse_rmsnorm(m, cb, a.x, a.xn, L.ffn_norm, m.n_embd, M)
		muse_quant_x(m, cb, a.xn, m.n_embd, M)
		muse_q4k_mm(m, cb, L.ffn_gate, a.fgate, M)
		muse_q4k_mm(m, cb, L.ffn_up, a.fup, M)
		core.cmd_barrier(cb)

		pact := [12]u32{2, a.fgate, a.fup, a.fh, 0xFFFFFFFF, 0xFFFFFFFF, m.n_ff, 0, 0, 0, 0, 0}
		core.cmd_dispatch(cb, c, m.p_ops, (m.n_ff + 255) / 256, M, 1, pact[:])
		core.cmd_barrier(cb)

		muse_quant_x(m, cb, a.fh, m.n_ff, M)
		muse_q4k_mm(m, cb, L.ffn_down, a.op_out, M)
		core.cmd_barrier(cb)
		muse_rmsnorm(m, cb, a.op_out, a.x, L.post_ffn_norm, m.n_embd, M, add_off = a.x, post_add = true, eps = m.post_norm_eps)

		core.freeweights_apply(&m.fw, cb, c, il, a.x, m.n_embd, M)
	}

	// 2b. CPU-offloaded layers [n_gpu .. n_layer - 1] (single PCIe round-trip!)
	if m.n_gpu < m.n_layer {
		xbytes := vk.DeviceSize(M * m.n_embd * 4)
		r_down := vk.BufferCopy{srcOffset = vk.DeviceSize(a.x * 4), dstOffset = 0, size = xbytes}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &r_down)
		hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
		core.cmd_end(cb)
		core.submit_wait(c, cb)

		n_x := int(M * m.n_embd)
		copy(m.hx[:n_x], slice.reinterpret([]f32, m.io.mapped[:n_x * 4]))
		for il in int(m.n_gpu) ..< int(m.n_layer) {
			muse_cpu_layer(m, il, int(M))
		}
		copy(slice.reinterpret([]f32, m.io.mapped[:n_x * 4]), m.hx[:n_x])

		core.cmd_begin(c, cb, true)
		r_up := vk.BufferCopy{srcOffset = 0, dstOffset = vk.DeviceSize(a.x * 4), size = xbytes}
		vk.CmdCopyBuffer(cb, m.io.buf, m.acts.buf, 1, &r_up)
		ub := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.SHADER_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &ub, 0, nil, 0, nil)
	}

	// 3. Final norm + dp4a Q4_K LM head
	if all_logits {
		muse_rmsnorm(m, cb, a.x, a.xn, m.output_norm, m.n_embd, M)
		muse_quant_x(m, cb, a.xn, m.n_embd, M)
		muse_q4k_mm(m, cb, m.output, a.logits, M)
		core.cmd_barrier(cb)
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.logits * 4), dstOffset = 0, size = vk.DeviceSize(M * m.n_vocab * 4)}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
	} else {
		last_x := a.x + (M - 1) * m.n_embd
		muse_rmsnorm(m, cb, last_x, a.xn, m.output_norm, m.n_embd, 1)
		muse_quant_x(m, cb, a.xn, m.n_embd, 1)
		muse_q4k_mm(m, cb, m.output, a.logits, 1)
		core.cmd_barrier(cb)
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.logits * 4), dstOffset = 0, size = vk.DeviceSize(m.n_vocab * 4)}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
	}
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	core.cmd_end(cb)
	core.submit_wait(c, cb)
	m.pos += M

	n_out := int(all_logits ? M * m.n_vocab : m.n_vocab)
	out := slice.reinterpret([]f32, m.io.mapped[:n_out * 4])
	if m.logit_scale != 1.0 {
		ls := m.logit_scale
		for &v in out do v *= ls
	}
	if m.final_softcap > 0 {
		cap := m.final_softcap
		for &v in out do v = cap * f32(math.tanh(f64(v / cap)))
	}
	return out
}

@(private = "file")
muse_argmax :: proc(v: []f32) -> int {
	bi := 0
	bv := v[0]
	for i in 1 ..< len(v) {
		if v[i] > bv {bv = v[i]; bi = i}
	}
	return bi
}

muse_verify_eval :: proc(ctx: ^core.VkCtx, a: core.Args, prompt, ref_toks: []i32, ref_logits: []f32, V: int) -> (res: core.VerifyResult) {
	n_gen := len(ref_toks)
	n_ctx := a.n_ctx > 0 ? a.n_ctx : max(len(prompt) + n_gen + 16, 512)
	m: MuseModel
	if !muse_load(&m, ctx, a.model, u32(n_ctx), u32(a.ubatch), a.gpu_layers, a.threads) do return
	defer muse_destroy(&m)

	logits: []f32
	for off := 0; off < len(prompt); off += int(m.ubatch) {
		end := min(off + int(m.ubatch), len(prompt))
		logits = muse_forward(&m, prompt[off:end], false)
	}

	sum_kld: f64 = 0
	max_kld: f64 = 0
	same_top := 0
	k0, st0 := core.kl_divergence_logits(ref_logits[:V], logits[:V])
	sum_kld += k0; max_kld = max(max_kld, k0)
	if st0 do same_top += 1

	t0 := time.tick_now()
	for step in 1 ..< n_gen {
		tk := [1]i32{ref_toks[step - 1]}
		logits = muse_forward(&m, tk[:], false)
		ks, sts := core.kl_divergence_logits(ref_logits[step * V:(step + 1) * V], logits[:V])
		sum_kld += ks; max_kld = max(max_kld, ks)
		if sts do same_top += 1
	}
	dt := time.duration_seconds(time.tick_since(t0))
	res.mean_kld = sum_kld / f64(n_gen)
	res.max_kld = max_kld
	res.same_top_pct = 100.0 * f64(same_top) / f64(n_gen)
	res.tps = n_gen > 1 && dt > 0 ? f64(n_gen - 1) / dt : 0
	res.ok = true
	return
}

cmd_muse_gen :: proc(ctx: ^core.VkCtx, a: core.Args) {
	prompt := core.generic_parse_prompt(a)
	defer delete(prompt)
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : max(len(prompt) + a.n_gen + 16, 512))
	m: MuseModel
	if !muse_load(&m, ctx, a.model, n_ctx, u32(a.ubatch), a.gpu_layers, a.threads) do return
	defer muse_destroy(&m)

	t0 := time.tick_now()
	logits: []f32
	for off := 0; off < len(prompt); off += int(m.ubatch) {
		end := min(off + int(m.ubatch), len(prompt))
		logits = muse_forward(&m, prompt[off:end], false)
	}
	pf_ms := time.duration_milliseconds(time.tick_since(t0))

	out_toks := make([]i32, a.n_gen)
	defer delete(out_toks)
	tok := i32(muse_argmax(logits[:m.n_vocab]))
	out_toks[0] = tok

	t1 := time.tick_now()
	for step in 1 ..< a.n_gen {
		tk := [1]i32{tok}
		logits = muse_forward(&m, tk[:], false)
		tok = i32(muse_argmax(logits[:m.n_vocab]))
		out_toks[step] = tok
	}
	gen_ms := time.duration_milliseconds(time.tick_since(t1))
	fmt.eprintfln("muse-glimmer: prefill %d tok in %.1f ms (%.1f t/s) | gen %d tok in %.1f ms (%.2f t/s)",
		len(prompt), pf_ms, f64(len(prompt)) * 1000.0 / max(pf_ms, 0.001),
		a.n_gen, gen_ms, f64(max(a.n_gen - 1, 1)) * 1000.0 / max(gen_ms, 0.001))
	for tok_id, i in out_toks {
		if i > 0 do fmt.print(",")
		fmt.print(tok_id)
	}
	fmt.println()
}

cmd_muse_kld :: proc(ctx: ^core.VkCtx, a: core.Args) {
	if a.file == "" {fmt.eprintln("muse kld: need -f base.kld"); return}
	data, err := os.read_entire_file_from_path(a.file, context.allocator)
	if err != nil {fmt.eprintln("cannot read", a.file); return}
	defer delete(data)
	if string(data[:8]) != "_logits_" {fmt.eprintln("not a logits file"); return}
	n_ctx := int((cast(^u32)&data[8])^)
	n_vocab := int((cast(^i32)&data[12])^)
	n_chunk := int((cast(^i32)&data[16])^)
	tokens := ([^]i32)(&data[20])[:n_chunk * n_ctx]
	lp := ([^]u16)(&data[20 + n_chunk * n_ctx * 4])
	nv := 2 * ((n_vocab + 1) / 2) + 4
	first := n_ctx / 2
	per_chunk := (n_ctx - 1 - first) * nv
	if a.chunks >= 0 do n_chunk = min(n_chunk, a.chunks)

	m: MuseModel
	if !muse_load(&m, ctx, a.model, u32(n_ctx), u32(min(a.ubatch, n_ctx)), a.gpu_layers, a.threads) do return
	defer muse_destroy(&m)
	assert(int(m.n_vocab) == n_vocab)

	st: core.KLD_Stats
	t0 := time.tick_now()
	for ch in 0 ..< n_chunk {
		muse_reset(&m)
		ctoks := tokens[ch * n_ctx:(ch + 1) * n_ctx]
		c_before := st.count
		k_before := st.sum_kld
		s_before := st.n_same_top
		for p0 := 0; p0 < n_ctx - 1; p0 += int(m.ubatch) {
			p1 := min(p0 + int(m.ubatch), n_ctx - 1)
			logits := muse_forward(&m, ctoks[p0:p1], true)
			for t in p0 ..< p1 {
				if t < first do continue
				ei := t - first
				base := lp[ch * per_chunk + ei * nv:][:nv]
				core.kld_token(logits[(t - p0) * n_vocab:(t - p0 + 1) * n_vocab], base, int(ctoks[t + 1]), &st)
			}
		}
		dn := st.count - c_before
		fmt.eprintfln("chunk %d/%d  mean KLD %.6f  same top %.2f%%",
			ch + 1, n_chunk, (st.sum_kld - k_before) / f64(dn), 100.0 * f64(st.n_same_top - s_before) / f64(dn))
	}
	mean := st.sum_kld / f64(st.count)
	sd := math.sqrt(max(st.sum_kld2 / f64(st.count) - mean * mean, 0.0))
	fmt.printfln("muse-glimmer KLD (%d chunks, %d pos, %.1fs): %.6f ± %.6f | same top %.2f%% | PPL %.4f (base %.4f)",
		n_chunk, st.count, time.duration_seconds(time.tick_since(t0)),
		mean, sd, 100.0 * f64(st.n_same_top) / f64(st.count),
		math.exp(st.sum_nll / f64(st.count)), math.exp(st.sum_nll_base / f64(st.count)))
}

cmd_muse_serve :: proc(ctx: ^core.VkCtx, a: core.Args) {
	tok: core.Tokenizer
	if !core.tokenizer_load(&tok, a.model) do return
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : 4096)
	m: MuseModel
	if !muse_load(&m, ctx, a.model, n_ctx, u32(a.ubatch), a.gpu_layers, a.threads) do return
	be := core.ServeBackend{
		userdata = &m,
		reset = proc(u: rawptr) {muse_reset((^MuseModel)(u))},
		prefill = proc(u: rawptr, toks: []i32) -> i32 {
			mm := (^MuseModel)(u)
			logits: []f32
			for off := 0; off < len(toks); off += int(mm.ubatch) {
				end := min(off + int(mm.ubatch), len(toks))
				logits = muse_forward(mm, toks[off:end], false)
			}
			return i32(muse_argmax(logits[:mm.n_vocab]))
		},
		decode = proc(u: rawptr, id: i32) -> i32 {
			mm := (^MuseModel)(u)
			tk := [1]i32{id}
			return i32(muse_argmax(muse_forward(mm, tk[:], false)[:mm.n_vocab]))
		},
	}
	core.serve_run(&tok, be, a.model, a.host, a.port)
}
