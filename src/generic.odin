package gojo

// Generic reference driver: runs any standard Transformer / GQA / SWA / ShortConv GGUF model
// directly from raw GGUF bytes (zero weight repacking, zero shape/quant constraints).
//
// Purpose:
//   1. Day-0 community model support: any new GGUF architecture runs immediately with exact math
//      and KLD parity against llama.cpp, plus always-on freeweights orthogonal projection.
//   2. Kernel bootstrapping oracle: run `GOJO_PROF=1 gojo gen --generic -m model.gguf` to see
//      exact per-op timings, then replace hot generic ops with `<arch>_*.comp` fast kernels
//      validated against `--generic`.

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strings"
import "core:time"
import vk "vendor:vulkan"

SPV_GEN_MV   :: #load("../build/shaders/generic_mv.spv")
SPV_GEN_OPS  :: #load("../build/shaders/generic_ops.spv")
SPV_GEN_ATTN :: #load("../build/shaders/generic_attn.spv")

GenMat :: struct {
	byte_off: u64,
	type:     GGML_Type,
	N, K:     u32,
	bias_off: u32, // f32 offset in weights (0xFFFFFFFF = none)
}

GenLayer :: struct {
	is_attn:        bool,
	is_swa:         bool,
	attn_norm:      u32, // f32 offset in weights
	ffn_norm:       u32,
	post_attn_norm: u32, // 0xFFFFFFFF if none
	post_ffn_norm:  u32, // 0xFFFFFFFF if none
	// attention
	wq, wk, wv, wo: GenMat,
	wgate:          GenMat, // optional attention output gate (N == 0 if none)
	q_norm, k_norm: u32,    // 0xFFFFFFFF if none
	k_off, v_off:   u32,    // f16 offsets in kvbuf
	kv_cap:         u32,
	// shortconv
	in_proj:        GenMat,
	out_proj:       GenMat,
	conv_w:         u32, // f32 offset in weights
	state_off:      u32, // f32 offset in acts
	state_bak:      u32, // f32 backup offset in acts (speculative rollback)
	// ffn (SwiGLU / GeGLU)
	ffn_gate:       GenMat,
	ffn_up:         GenMat,
	ffn_down:       GenMat,
}

GenAct :: struct {
	x:       u32, // residual stream [M, n_embd]
	xn:      u32, // normed input [M, n_embd]
	q:       u32, // [M, n_head * hd]
	k:       u32, // [M, n_kv * hd]
	v:       u32, // [M, n_kv * hd]
	agate:   u32, // [M, n_head] (optional)
	bcx:     u32, // [M, 3 * n_embd] (shortconv)
	mid:     u32, // [M, max(n_embd, n_head * hd)]
	op_out:  u32, // [M, n_embd]
	fgate:   u32, // [M, n_ff]
	fup:     u32, // [M, n_ff]
	fh:      u32, // [M, n_ff]
	logits:  u32, // [n_vocab]
	total:   u32,
}

GenModel :: struct {
	ctx:          ^VkCtx,
	gguf:         GGUF_File,
	arch:         string,
	n_embd:       u32,
	n_layer:      u32,
	n_head:       u32,
	n_kv:         u32,
	hd:           u32,
	n_ff:         u32,
	n_vocab:      u32,
	n_ctx:        u32,
	ubatch:       u32,
	eps:          f32,
	rope_base:    f32,
	rope_neox:    bool,
	swa_window:   u32,
	l_cache:      u32,
	softcap:      f32,
	use_geglu:    bool,
	rope_freqs:   u32, // 0xFFFFFFFF if none
	tok_embd:     GenMat,
	output_norm:  u32,
	output:       GenMat,
	layers:       []GenLayer,
	weights, acts, kvbuf, params, io: Buffer,
	act:          GenAct,
	p_mv, p_ops, p_attn: Pipeline,
	fw:           FreeWeights,
	work_cb:      vk.CommandBuffer,
	pos:          u32,
}

@(private = "file")
GenMV_PC :: struct {
	w_byte_lo, w_byte_hi, w_type, N, K: u32,
	x_off, y_off, mode, x_stride, y_stride: u32,
	scale: f32,
	bias_off: u32,
}

@(private = "file")
GenOps_PC :: struct {
	op, a_off, b_off, c_off, w_off, w2_off: u32,
	p0, p1, p2, p3: u32,
	f0, f1: f32,
}

@(private = "file")
GenAttn_PC :: struct {
	q_off, q_stride, k_off, v_off, out_off, gate_off, gate_stride: u32,
	n_head, n_kv, hd, kv_cap, swa_win: u32,
	scale, softcap: f32,
}

@(private = "file")
gguf_u_opt :: proc(g: ^GGUF_File, key: string, def: u64) -> u64 {
	v, ok := g.kv[key]
	if !ok do return def
	#partial switch x in v {
	case u64: return x
	case i64: return u64(x)
	}
	return def
}

@(private = "file")
gguf_f_opt :: proc(g: ^GGUF_File, key: string, def: f64) -> f64 {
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
gen_pk_raw :: proc(p: ^Packer, t: ^GGUF_Tensor, dry: bool, bias: ^GGUF_Tensor = nil) -> GenMat {
	gm := GenMat{type = t.type, K = u32(t.dims[0]), N = u32(t.dims[1]), bias_off = 0xFFFFFFFF}
	off := pk_alloc(p, len(t.data))
	gm.byte_off = u64(off)
	if !dry {
		for o := 0; o < len(t.data); o += 32 << 20 {
			n := min(32 << 20, len(t.data) - o)
			dst := uploader_alloc(p.ctx, &p.up, p.dst, off + o, n)
			copy(dst, t.data[o:][:n])
		}
	}
	if bias != nil {
		gm.bias_off = gen_pk_f32(p, bias, dry)
	}
	return gm
}

@(private = "file")
gen_pk_f32 :: proc(p: ^Packer, t: ^GGUF_Tensor, dry: bool) -> u32 {
	n := int(t.dims[0] * t.dims[1])
	off := pk_alloc(p, n * 4)
	if dry do return u32(off / 4)
	dst := slice.reinterpret([]f32, uploader_alloc(p.ctx, &p.up, p.dst, off, n * 4))
	#partial switch t.type {
	case .F32:
		copy(dst, slice.reinterpret([]f32, t.data)[:n])
	case .F16:
		src := slice.reinterpret([]f16, t.data)
		for i in 0 ..< n do dst[i] = f32(src[i])
	case .BF16:
		src := slice.reinterpret([]u16, t.data)
		for i in 0 ..< n do dst[i] = transmute(f32)(u32(src[i]) << 16)
	case:
		fmt.panicf("generic: unsupported norm/bias tensor type %v for %s", t.type, t.name)
	}
	return u32(off / 4)
}

@(private = "file")
gen_opt_t :: proc(g: ^GGUF_File, name: string) -> ^GGUF_Tensor {
	t, ok := &g.tensors[name]
	return ok ? t : nil
}

@(private = "file")
gen_load_weights :: proc(m: ^GenModel, p: ^Packer, dry: bool) {
	g := &m.gguf
	m.tok_embd = gen_pk_raw(p, gguf_tensor(g, "token_embd.weight"), dry)
	m.output_norm = gen_pk_f32(p, gguf_tensor(g, "output_norm.weight"), dry)
	if ot := gen_opt_t(g, "output.weight"); ot != nil {
		m.output = gen_pk_raw(p, ot, dry)
	} else {
		m.output = m.tok_embd // tied embeddings
	}
	if rf := gen_opt_t(g, "rope_freqs.weight"); rf != nil {
		m.rope_freqs = gen_pk_f32(p, rf, dry)
	} else {
		m.rope_freqs = 0xFFFFFFFF
	}

	for il in 0 ..< int(m.n_layer) {
		L := &m.layers[il]
		tn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}
		L.attn_norm = gen_pk_f32(p, gguf_tensor(g, tn(il, "attn_norm.weight")), dry)
		L.ffn_norm = gen_pk_f32(p, gguf_tensor(g, tn(il, "ffn_norm.weight")), dry)
		if t := gen_opt_t(g, tn(il, "post_attention_norm.weight")); t != nil do L.post_attn_norm = gen_pk_f32(p, t, dry)
		else do L.post_attn_norm = 0xFFFFFFFF
		if t := gen_opt_t(g, tn(il, "post_ffw_norm.weight")); t != nil do L.post_ffn_norm = gen_pk_f32(p, t, dry)
		else do L.post_ffn_norm = 0xFFFFFFFF

		if !L.is_attn {
			L.in_proj = gen_pk_raw(p, gguf_tensor(g, tn(il, "shortconv.in_proj.weight")), dry)
			L.conv_w = gen_pk_f32(p, gguf_tensor(g, tn(il, "shortconv.conv.weight")), dry)
			L.out_proj = gen_pk_raw(p, gguf_tensor(g, tn(il, "shortconv.out_proj.weight")), dry)
		} else {
			L.wq = gen_pk_raw(p, gguf_tensor(g, tn(il, "attn_q.weight")), dry, gen_opt_t(g, tn(il, "attn_q.bias")))
			L.wk = gen_pk_raw(p, gguf_tensor(g, tn(il, "attn_k.weight")), dry, gen_opt_t(g, tn(il, "attn_k.bias")))
			L.wv = gen_pk_raw(p, gguf_tensor(g, tn(il, "attn_v.weight")), dry, gen_opt_t(g, tn(il, "attn_v.bias")))
			L.wo = gen_pk_raw(p, gguf_tensor(g, tn(il, "attn_output.weight")), dry, gen_opt_t(g, tn(il, "attn_output.bias")))
			if gt := gen_opt_t(g, tn(il, "attn_gate.weight")); gt != nil {
				L.wgate = gen_pk_raw(p, gt, dry)
			}
			if t := gen_opt_t(g, tn(il, "attn_q_norm.weight")); t != nil do L.q_norm = gen_pk_f32(p, t, dry)
			else do L.q_norm = 0xFFFFFFFF
			if t := gen_opt_t(g, tn(il, "attn_k_norm.weight")); t != nil do L.k_norm = gen_pk_f32(p, t, dry)
			else do L.k_norm = 0xFFFFFFFF
		}
		L.ffn_gate = gen_pk_raw(p, gguf_tensor(g, tn(il, "ffn_gate.weight")), dry)
		L.ffn_up = gen_pk_raw(p, gguf_tensor(g, tn(il, "ffn_up.weight")), dry)
		L.ffn_down = gen_pk_raw(p, gguf_tensor(g, tn(il, "ffn_down.weight")), dry)
		if !dry do uploader_flush(m.ctx, &p.up)
	}
	freeweights_pack(&m.fw, p, dry)
}

generic_load :: proc(m: ^GenModel, ctx: ^VkCtx, path: string, n_ctx: u32, ubatch: u32) -> bool {
	m.ctx = ctx
	ok: bool
	m.gguf, ok = gguf_open(path)
	if !ok do return false
	g := &m.gguf
	arch_v, has_arch := g.kv["general.architecture"]
	if !has_arch {fmt.eprintln("generic: missing general.architecture"); return false}
	m.arch = strings.clone(arch_v.(string))
	ak :: proc(arch, k: string) -> string {return fmt.tprintf("%s.%s", arch, k)}

	m.n_embd = u32(gguf_u(g, ak(m.arch, "embedding_length")))
	m.n_layer = u32(gguf_u(g, ak(m.arch, "block_count")))
	m.n_head = u32(gguf_u(g, ak(m.arch, "attention.head_count")))
	m.n_ff = u32(gguf_u_opt(g, ak(m.arch, "feed_forward_length"), 0))
	if m.n_ff == 0 {
		if gt := gen_opt_t(g, "blk.0.ffn_gate.weight"); gt != nil do m.n_ff = u32(gt.dims[1])
	}
	m.eps = f32(gguf_f_opt(g, ak(m.arch, "attention.layer_norm_rms_epsilon"), 1e-5))
	m.rope_base = f32(gguf_f_opt(g, ak(m.arch, "rope.freq_base"), 10000.0))
	m.swa_window = u32(gguf_u_opt(g, ak(m.arch, "attention.sliding_window"), 0))
	m.l_cache = u32(gguf_u_opt(g, ak(m.arch, "shortconv.l_cache"), 0))
	m.softcap = f32(gguf_f_opt(g, ak(m.arch, "attn_logit_softcapping"), 0.0))
	// Most modern models (Llama3, Qwen2/3, LFM2/3, Gemma, Mistral) use NeoX half-split RoPE
	m.rope_neox = m.arch != "gptj" && m.arch != "falcon"
	m.use_geglu = strings.has_prefix(m.arch, "gemma")

	// head_count_kv can be a scalar or per-layer array (hybrid models like lfm3)
	m.layers = make([]GenLayer, m.n_layer)
	m.n_kv = m.n_head
	if kvh_v, has_kv := g.kv[ak(m.arch, "attention.head_count_kv")]; has_kv {
		#partial switch x in kvh_v {
		case u64:
			m.n_kv = u32(x)
			for il in 0 ..< int(m.n_layer) do m.layers[il].is_attn = true
		case i64:
			m.n_kv = u32(x)
			for il in 0 ..< int(m.n_layer) do m.layers[il].is_attn = true
		case []GGUF_Value:
			for il in 0 ..< int(m.n_layer) {
				v := u32(gv_int(x[il]))
				m.layers[il].is_attn = v != 0
				if v != 0 do m.n_kv = v
			}
		}
	} else {
		for il in 0 ..< int(m.n_layer) {
			m.layers[il].is_attn = gen_opt_t(g, fmt.tprintf("blk.%d.shortconv.conv.weight", il)) == nil
		}
	}
	if swa_v, has_swa := g.kv[ak(m.arch, "attention.sliding_window_pattern")]; has_swa {
		if arr, is_arr := swa_v.([]GGUF_Value); is_arr {
			for il in 0 ..< min(len(arr), int(m.n_layer)) do m.layers[il].is_swa = arr[il].(bool)
		}
	}

	m.hd = u32(gguf_u_opt(g, ak(m.arch, "attention.key_length"), u64(m.n_embd / m.n_head)))
	m.n_vocab = u32(gguf_tensor(g, "token_embd.weight").dims[1])
	m.n_ctx = n_ctx
	m.ubatch = min(ubatch, 64) // keep generic activation memory modest

	freeweights_init(&m.fw, path, g, m.arch, m.n_embd, m.n_layer)

	// Pass 1 & 2: pack raw GGUF weights
	p := Packer{ctx = ctx, dst = &m.weights}
	gen_load_weights(m, &p, true)
	wsize := align_up(p.off, 256)
	m.weights = buffer_create(ctx, wsize, .Device)
	t0 := time.now()
	p.off = 0
	uploader_init(ctx, &p.up, 64 << 20)
	gen_load_weights(m, &p, false)
	uploader_destroy(ctx, &p.up)
	gguf_close(&m.gguf)
	fmt.eprintfln("generic [%s]: %dL d=%d h=%d/%d hd=%d ff=%d V=%d | %.1f MiB uploaded in %.2fs",
		m.arch, m.n_layer, m.n_embd, m.n_head, m.n_kv, m.hd, m.n_ff, m.n_vocab,
		f64(wsize) / (1 << 20), time.duration_seconds(time.since(t0)))

	// KV cache (f16)
	kvo: u32 = 0
	for &L in m.layers {
		if L.is_attn {
			L.kv_cap = (L.is_swa && m.swa_window > 0) ? min(m.swa_window + m.ubatch, n_ctx) : n_ctx
			L.k_off = kvo; kvo += L.kv_cap * m.n_kv * m.hd
			L.v_off = kvo; kvo += L.kv_cap * m.n_kv * m.hd
		}
	}
	m.kvbuf = buffer_create(ctx, max(int(kvo) * 2, 256), .Device)

	// Activations (f32)
	M := m.ubatch
	a := &m.act
	o: u32 = 0
	A :: proc(o: ^u32, n: u32) -> u32 {r := o^; o^ += (n + 63) &~ 63; return r}
	a.x = A(&o, M * m.n_embd)
	a.xn = A(&o, M * m.n_embd)
	a.q = A(&o, M * m.n_head * m.hd)
	a.k = A(&o, M * m.n_kv * m.hd)
	a.v = A(&o, M * m.n_kv * m.hd)
	a.agate = A(&o, M * m.n_head)
	a.bcx = A(&o, M * 3 * m.n_embd)
	a.mid = A(&o, M * max(m.n_embd, m.n_head * m.hd))
	a.op_out = A(&o, M * m.n_embd)
	a.fgate = A(&o, M * m.n_ff)
	a.fup = A(&o, M * m.n_ff)
	a.fh = A(&o, M * m.n_ff)
	a.logits = A(&o, M * m.n_vocab)
	for &L in m.layers {
		if !L.is_attn && m.l_cache > 1 {
			L.state_off = A(&o, m.n_embd * (m.l_cache - 1))
			L.state_bak = A(&o, m.n_embd * (m.l_cache - 1))
		}
	}
	a.total = o
	m.acts = buffer_create(ctx, int(o) * 4, .Device)
	m.params = buffer_create(ctx, 16 + int(M) * 4 + 256, .Device_Host)
	m.io = buffer_create(ctx, int(M * m.n_vocab) * 4, .Host)
	vk_bind_buffers(ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})

	m.p_mv = pipeline_create(ctx, "generic_mv", SPV_GEN_MV)
	m.p_ops = pipeline_create(ctx, "generic_ops", SPV_GEN_OPS)
	m.p_attn = pipeline_create(ctx, "generic_attn", SPV_GEN_ATTN)
	freeweights_pipeline(&m.fw, ctx)
	m.work_cb = cmd_alloc(ctx)
	generic_reset(m)
	return true
}

generic_reset :: proc(m: ^GenModel) {
	m.pos = 0
	cb := m.work_cb
	cmd_begin(m.ctx, cb, true)
	vk.CmdFillBuffer(cb, m.acts.buf, 0, vk.DeviceSize(m.acts.size), 0)
	vk.CmdFillBuffer(cb, m.kvbuf.buf, 0, vk.DeviceSize(m.kvbuf.size), 0)
	cmd_end(cb)
	submit_wait(m.ctx, cb)
}

@(private = "file")
gen_mv :: proc(m: ^GenModel, cb: vk.CommandBuffer, W: GenMat, x_off, y_off, M: u32, mode: u32 = 0, scale: f32 = 1.0) {
	push := [12]u32{
		u32(W.byte_off), u32(W.byte_off >> 32), u32(W.type), W.N, W.K,
		x_off, y_off, mode, 0, 0, f32w(scale), W.bias_off,
	}
	gx := mode == 1 ? u32(1) : W.N
	cmd_dispatch(cb, m.ctx, m.p_mv, gx, M, 1, push[:])
	cmd_barrier(cb)
}

@(private = "file")
gen_rmsnorm :: proc(m: ^GenModel, cb: vk.CommandBuffer, x_off, y_off, w_off, D, M: u32, add_off: u32 = 0, post_add: bool = false) {
	push := [12]u32{0, x_off, add_off, y_off, w_off, 0xFFFFFFFF, D, 0, 0, post_add ? 1 : 0, f32w(m.eps), 0}
	cmd_dispatch(cb, m.ctx, m.p_ops, 1, M, 1, push[:])
	cmd_barrier(cb)
}

@(private = "file")
gen_add :: proc(m: ^GenModel, cb: vk.CommandBuffer, a_off, b_off, c_off, N: u32, scale: f32 = 1.0) {
	push := [12]u32{1, a_off, b_off, c_off, 0xFFFFFFFF, 0xFFFFFFFF, N, 0, 0, 0, f32w(scale), 0}
	cmd_dispatch(cb, m.ctx, m.p_ops, (N + 255) / 256, 1, 1, push[:])
	cmd_barrier(cb)
}

// Execute a forward pass over `toks` (1 .. ubatch tokens) at `m.pos`.
// Returns logits: if `all_logits` is true, [len(toks) * n_vocab], else [n_vocab] for the last token.
generic_forward :: proc(m: ^GenModel, toks: []i32, all_logits: bool) -> []f32 {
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
	cmd_begin(c, cb, true)

	// 1. Token embeddings -> a.x [M, n_embd]
	gen_mv(m, cb, m.tok_embd, 0, a.x, M, mode = 1)

	// 2. Layers
	for il in 0 ..< int(m.n_layer) {
		L := &m.layers[il]
		gen_rmsnorm(m, cb, a.x, a.xn, L.attn_norm, m.n_embd, M)

		if !L.is_attn {
			// ShortConv
			gen_mv(m, cb, L.in_proj, a.xn, a.bcx, M)
			pc := [12]u32{6, a.bcx, 0, a.mid, L.conv_w, 0xFFFFFFFF, m.n_embd, m.l_cache, 0, L.state_off, 0, 0}
			cmd_dispatch(cb, c, m.p_ops, (m.n_embd + 255) / 256, 1, 1, pc[:])
			cmd_barrier(cb)
			gen_mv(m, cb, L.out_proj, a.mid, a.op_out, M)
		} else {
			// Attention
			gen_mv(m, cb, L.wq, a.xn, a.q, M)
			gen_mv(m, cb, L.wk, a.xn, a.k, M)
			gen_mv(m, cb, L.wv, a.xn, a.v, M)
			if L.wgate.N > 0 do gen_mv(m, cb, L.wgate, a.xn, a.agate, M)

			base := (L.is_swa && m.swa_window > 0 && m.arch == "lfm3") ? f32(10000.0) : m.rope_base
			rf := (L.is_swa && m.swa_window > 0) ? u32(0xFFFFFFFF) : m.rope_freqs
			pq := [12]u32{4, a.q, 0, 0, L.q_norm, rf, m.n_head, 0, m.hd, m.rope_neox ? 1 : 0, f32w(base), f32w(m.eps)}
			cmd_dispatch(cb, c, m.p_ops, m.n_head, M, 1, pq[:])
			pk := [12]u32{4, a.k, 0, 0, L.k_norm, rf, m.n_kv, 0, m.hd, m.rope_neox ? 1 : 0, f32w(base), f32w(m.eps)}
			cmd_dispatch(cb, c, m.p_ops, m.n_kv, M, 1, pk[:])
			cmd_barrier(cb)

			pkv := [12]u32{5, a.k, a.v, L.k_off, L.v_off, 0xFFFFFFFF, m.n_kv * m.hd, 0, L.kv_cap, 0, 0, 0}
			cmd_dispatch(cb, c, m.p_ops, (m.n_kv * m.hd + 255) / 256, M, 1, pkv[:])
			cmd_barrier(cb)

			pa := [14]u32{
				a.q, m.n_head * m.hd, L.k_off, L.v_off, a.mid,
				L.wgate.N > 0 ? a.agate : 0xFFFFFFFF, m.n_head,
				m.n_head, m.n_kv, m.hd, L.kv_cap, L.is_swa ? m.swa_window : 0,
				f32w(1.0 / math.sqrt(f32(m.hd))), f32w(m.softcap),
			}
			cmd_dispatch(cb, c, m.p_attn, m.n_head, M, 1, pa[:])
			cmd_barrier(cb)
			gen_mv(m, cb, L.wo, a.mid, a.op_out, M)
		}

		// Post-attention residual (optional post_attn_norm)
		if L.post_attn_norm != 0xFFFFFFFF {
			gen_rmsnorm(m, cb, a.op_out, a.x, L.post_attn_norm, m.n_embd, M, add_off = a.x, post_add = true)
		} else {
			gen_add(m, cb, a.x, a.op_out, a.x, M * m.n_embd)
		}

		// FFN
		gen_rmsnorm(m, cb, a.x, a.xn, L.ffn_norm, m.n_embd, M)
		gen_mv(m, cb, L.ffn_gate, a.xn, a.fgate, M)
		gen_mv(m, cb, L.ffn_up, a.xn, a.fup, M)
		pact := [12]u32{m.use_geglu ? 3 : 2, a.fgate, a.fup, a.fh, 0xFFFFFFFF, 0xFFFFFFFF, m.n_ff, 0, 0, 0, 0, 0}
		cmd_dispatch(cb, c, m.p_ops, (m.n_ff + 255) / 256, M, 1, pact[:])
		cmd_barrier(cb)
		gen_mv(m, cb, L.ffn_down, a.fh, a.op_out, M)

		if L.post_ffn_norm != 0xFFFFFFFF {
			gen_rmsnorm(m, cb, a.op_out, a.x, L.post_ffn_norm, m.n_embd, M, add_off = a.x, post_add = true)
		} else {
			gen_add(m, cb, a.x, a.op_out, a.x, M * m.n_embd)
		}

		// Always-on freeweights orthogonal projection (0 dispatches if no map loaded)
		freeweights_apply(&m.fw, cb, c, il, a.x, m.n_embd, M)
	}

	// 3. Output norm + LM head
	if all_logits {
		gen_rmsnorm(m, cb, a.x, a.xn, m.output_norm, m.n_embd, M)
		gen_mv(m, cb, m.output, a.xn, a.logits, M)
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.logits * 4), dstOffset = 0, size = vk.DeviceSize(M * m.n_vocab * 4)}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
	} else {
		last_x := a.x + (M - 1) * m.n_embd
		gen_rmsnorm(m, cb, last_x, a.xn, m.output_norm, m.n_embd, 1)
		gen_mv(m, cb, m.output, a.xn, a.logits, 1)
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.logits * 4), dstOffset = 0, size = vk.DeviceSize(m.n_vocab * 4)}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
	}
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	cmd_end(cb)
	submit_wait(c, cb)
	m.pos += M
	n_out := int(all_logits ? M * m.n_vocab : m.n_vocab)
	return slice.reinterpret([]f32, m.io.mapped[:n_out * 4])
}

@(private = "file")
gen_argmax :: proc(v: []f32) -> int {
	bi := 0
	bv := v[0]
	for i in 1 ..< len(v) {
		if v[i] > bv {bv = v[i]; bi = i}
	}
	return bi
}

@(private = "file")
gen_parse_prompt :: proc(a: Args) -> [dynamic]i32 {
	out: [dynamic]i32
	if a.file != "" {
		data, err := os.read_entire_file_from_path(a.file, context.temp_allocator)
		if err == nil {
			for tok in strings.fields(string(data), context.temp_allocator) {
				append(&out, i32(atoi(strings.trim(tok, ","))))
			}
		}
	} else if a.tokens != "" {
		for tok in strings.split(a.tokens, ",", context.temp_allocator) {
			append(&out, i32(atoi(strings.trim_space(tok))))
		}
	}
	if len(out) == 0 do append(&out, 1)
	return out
}

// Snapshot / restore ShortConv rolling state for lossless speculative verify rollback.
@(private = "file")
generic_save_state :: proc(m: ^GenModel, restore: bool) {
	if m.l_cache <= 1 do return
	sz := vk.DeviceSize(m.n_embd * (m.l_cache - 1) * 4)
	cb := m.work_cb
	cmd_begin(m.ctx, cb, true)
	any_sc := false
	for &L in m.layers {
		if L.is_attn do continue
		any_sc = true
		src := restore ? L.state_bak : L.state_off
		dst := restore ? L.state_off : L.state_bak
		r := vk.BufferCopy{srcOffset = vk.DeviceSize(src) * 4, dstOffset = vk.DeviceSize(dst) * 4, size = sz}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.acts.buf, 1, &r)
	}
	cmd_end(cb)
	if any_sc do submit_wait(m.ctx, cb)
}

cmd_generic_gen :: proc(ctx: ^VkCtx, a: Args) {
	prompt := gen_parse_prompt(a)
	defer delete(prompt)
	n_ctx := a.n_ctx > 0 ? a.n_ctx : max(len(prompt) + a.n_gen + 16, 512)
	m: GenModel
	if !generic_load(&m, ctx, a.model, u32(n_ctx), u32(a.ubatch)) do return

	t_pf := time.now()
	logits: []f32
	for off := 0; off < len(prompt); off += int(m.ubatch) {
		end := min(off + int(m.ubatch), len(prompt))
		logits = generic_forward(&m, prompt[off:end], false)
	}
	pf_ms := time.duration_milliseconds(time.since(t_pf))

	tok := i32(gen_argmax(logits))
	hist := make([dynamic]i32, 0, len(prompt) + a.n_gen)
	defer delete(hist)
	append(&hist, ..prompt[:])
	append(&hist, tok)
	gen_toks := make([dynamic]i32, 0, a.n_gen)
	defer delete(gen_toks)
	append(&gen_toks, tok)

	n_draft_prop, n_draft_acc: int
	max_draft := min(a.draft, int(m.ubatch) - 1)
	draft_buf := make([]i32, max(max_draft, 1))
	verify_buf := make([]i32, max(max_draft + 1, 1))
	defer {delete(draft_buf); delete(verify_buf)}

	t_gen := time.now()
	for len(gen_toks) < a.n_gen {
		k := 0
		if max_draft > 0 {
			rem := a.n_gen - len(gen_toks)
			k = ngram_lookup_propose(hist[:], draft_buf[:min(max_draft, rem - 1)])
		}
		if k == 0 {
			lg := generic_forward(&m, []i32{tok}, false)
			tok = i32(gen_argmax(lg))
			append(&gen_toks, tok)
			append(&hist, tok)
			continue
		}

		// Speculative verify: [tok, draft[0..k-1]] in one batched pass
		pos_before := m.pos
		generic_save_state(&m, false)
		verify_buf[0] = tok
		for i in 0 ..< k do verify_buf[1 + i] = draft_buf[i]
		n_draft_prop += k

		lg_all := generic_forward(&m, verify_buf[:1 + k], true)
		nv := int(m.n_vocab)
		acc := 0
		next_tok := i32(gen_argmax(lg_all[:nv]))
		for i in 0 ..< k {
			if next_tok != draft_buf[i] do break
			acc += 1
			next_tok = i32(gen_argmax(lg_all[(1 + i) * nv:(2 + i) * nv]))
		}
		n_draft_acc += acc

		// Roll back rejected suffix (for KV layers this is just m.pos; for ShortConv restore + replay accepted)
		if acc < k {
			m.pos = pos_before
			if m.l_cache > 1 {
				generic_save_state(&m, true)
				_ = generic_forward(&m, verify_buf[:1 + acc], false)
			} else {
				m.pos = pos_before + u32(1 + acc)
			}
		}
		for i in 0 ..< acc {
			append(&gen_toks, draft_buf[i])
			append(&hist, draft_buf[i])
		}
		if len(gen_toks) < a.n_gen {
			tok = next_tok
			append(&gen_toks, tok)
			append(&hist, tok)
		}
	}
	gen_ms := time.duration_milliseconds(time.since(t_gen))
	if n_draft_prop > 0 {
		fmt.printfln("generic [%s]: prefill %d tok in %.1f ms (%.1f t/s) | gen %d tok in %.1f ms (%.2f t/s) | ngram draft %d/%d accepted (%.1f%%)",
			m.arch, len(prompt), pf_ms, f64(len(prompt)) * 1000.0 / max(pf_ms, 0.001),
			len(gen_toks), gen_ms, f64(max(len(gen_toks) - 1, 1)) * 1000.0 / max(gen_ms, 0.001),
			n_draft_acc, n_draft_prop, 100.0 * f64(n_draft_acc) / f64(n_draft_prop))
	} else {
		fmt.printfln("generic [%s]: prefill %d tok in %.1f ms (%.1f t/s) | gen %d tok in %.1f ms (%.2f t/s)",
			m.arch, len(prompt), pf_ms, f64(len(prompt)) * 1000.0 / max(pf_ms, 0.001),
			len(gen_toks), gen_ms, f64(max(len(gen_toks) - 1, 1)) * 1000.0 / max(gen_ms, 0.001))
	}
	for t, i in gen_toks {
		if i > 0 do fmt.print(",")
		fmt.print(t)
	}
	fmt.println()
}

cmd_generic_kld :: proc(ctx: ^VkCtx, a: Args) {
	if a.file == "" {fmt.eprintln("generic kld: need -f base.kld"); return}
	data, err := os.read_entire_file_from_path(a.file, context.allocator)
	if err != nil {fmt.eprintln("cannot read", a.file); return}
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

	m: GenModel
	if !generic_load(&m, ctx, a.model, u32(n_ctx), u32(min(a.ubatch, n_ctx))) do return
	assert(int(m.n_vocab) == n_vocab)

	st: KLD_Stats
	t0 := time.tick_now()
	for c in 0 ..< n_chunk {
		generic_reset(&m)
		toks := tokens[c * n_ctx:][:n_ctx]
		pos := 0
		for pos < n_ctx {
			step := min(int(m.ubatch), n_ctx - pos)
			need := pos + step > first
			lg := generic_forward(&m, toks[pos:pos + step], need)
			if need {
				for i in 0 ..< step {
					p := pos + i
					if p < first || p + 1 >= n_ctx do continue
					row := lg[i * n_vocab:][:n_vocab]
					kld_token(row, lp[c * per_chunk + (p - first) * nv:][:nv], int(toks[p + 1]), &st)
				}
			}
			pos += step
		}
		fmt.eprintfln("chunk %d/%d  mean KLD %.6f  same top %.2f%%", c + 1, n_chunk, st.sum_kld / f64(st.count), 100 * f64(st.n_same_top) / f64(st.count))
	}
	dt := time.duration_seconds(time.tick_since(t0))
	N := f64(st.count)
	mean_kld := st.sum_kld / N
	sd_kld := math.sqrt(max(st.sum_kld2 / N - mean_kld * mean_kld, 0) / max(N - 1, 1))
	fmt.printfln("generic [%s] KLD (%d chunks, %d pos, %.1fs): %.6f ± %.6f | same top %.2f%% | PPL %.4f (base %.4f)",
		m.arch, n_chunk, st.count, dt, mean_kld, sd_kld,
		100 * f64(st.n_same_top) / N, math.exp(st.sum_nll / N), math.exp(st.sum_nll_base / N))
}
