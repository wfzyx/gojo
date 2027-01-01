package gojo_models

// Specialized Qwen3.5 / Qwen3.8-27B target backend: hybrid Gated DeltaNet (3 of 4 layers) + gated full attention.
// 100% GPU-resident (weights in <= 2 GiB BDA VRAM chunks, any GGUF quant via core.gemm_mat), batched GPU argmax,
// and DFlash 2 hooks: `tap_gpu_buf` (interleaved [t][ti][D] f32 pre-layer residual taps) + `n_commit` on qwen35_forward
// (0xFFFFFFFF = direct commit; 0..B = replay that many saved tokens of the previous speculative step, then run this step
// pending-commit; needs `spec_block` >= tokens per step at load).

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:time"
import vk "vendor:vulkan"
import core "../core"

Q35_DIRECT :: u32(0xFFFFFFFF)

Q35Layer :: struct {
	is_attn:                         bool,
	attn_norm, post_norm:            u32, // f32 offsets in weights (post_attention_norm = pre-FFN norm)
	ffn_gate, ffn_up, ffn_down:      core.GenMat,
	// Gated DeltaNet
	qkv, gate, alpha, beta, ssm_out: core.GenMat,
	conv_w, ssm_a, dt_bias, ssm_norm: u32,
	conv_state, gdn_state:           u32, // act offsets
	conv_pend, gdn_pend:             u32, // act offsets (spec_block tokens)
	// Full attention
	wq, wk, wv, wo:                  core.GenMat,
	q_norm, k_norm:                  u32,
	k_off, v_off:                    u32, // kv offsets (f16)
}

Q35Act :: struct {
	x, xn, qkv, cv, z, alpha, beta, gout, k, v, op_out: u32,
	fgate, fup, fh, logits, argmax, xq, xd, xs, total:  u32,
}

Qwen35Model :: struct {
	ctx:                                                  ^core.VkCtx,
	gguf:                                                 core.GGUF_File,
	n_embd, n_layer, n_ff, n_head, n_kv, hd, n_rot:       u32,
	d_conv, n_k_head, n_v_head, qkv_dim, v_dim:           u32,
	n_vocab, n_ctx, ubatch, spec_block:                   u32,
	eps, rope_base:                                       f32,
	tok_embd, output:                                     core.GenMat,
	output_norm:                                          u32,
	layers:                                               []Q35Layer,
	tap_layers:                                           []int,
	tap_gpu_buf:                                          core.Buffer, // .Device, interleaved [t][ti][D]
	weights, acts, kvbuf, params, io:                     core.Buffer,
	snap:                                                 core.SnapBuf, // serve prefix checkpoint: conv + GDN state of every recurrent layer
	w_chunks:                                             [dynamic]core.Buffer,
	act:                                                  Q35Act,
	p_mv, p_ops, p_attn, p_dops, p_q35, p_gconv, p_gdn:   core.Pipeline,
	gemm:                                                 core.GemmCtx,
	work_cb:                                              vk.CommandBuffer,
	pos:                                                  u32,
}

@(private = "file")
q35_f :: proc(g: ^core.GGUF_File, key: string, def: f64) -> f64 {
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
q35_pk_f32 :: proc(p: ^core.Packer, t: ^core.GGUF_Tensor, dry: bool) -> u32 {
	n := int(t.dims[0] * max(t.dims[1], 1))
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
	case: fmt.panicf("qwen35: unsupported f32-side tensor type %v (%s)", t.type, t.name)
	}
	return u32(off / 4)
}

@(private = "file")
q35_tn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}

@(private = "file")
q35_pack_norms :: proc(m: ^Qwen35Model, p: ^core.Packer, dry: bool) {
	g := &m.gguf
	m.output_norm = q35_pk_f32(p, core.gguf_tensor(g, "output_norm.weight"), dry)
	for il in 0 ..< int(m.n_layer) {
		L := &m.layers[il]
		L.attn_norm = q35_pk_f32(p, core.gguf_tensor(g, q35_tn(il, "attn_norm.weight")), dry)
		L.post_norm = q35_pk_f32(p, core.gguf_tensor(g, q35_tn(il, "post_attention_norm.weight")), dry)
		if L.is_attn {
			L.q_norm = q35_pk_f32(p, core.gguf_tensor(g, q35_tn(il, "attn_q_norm.weight")), dry)
			L.k_norm = q35_pk_f32(p, core.gguf_tensor(g, q35_tn(il, "attn_k_norm.weight")), dry)
		} else {
			L.conv_w = q35_pk_f32(p, core.gguf_tensor(g, q35_tn(il, "ssm_conv1d.weight")), dry)
			L.ssm_a = q35_pk_f32(p, core.gguf_tensor(g, q35_tn(il, "ssm_a")), dry)
			L.dt_bias = q35_pk_f32(p, core.gguf_tensor(g, q35_tn(il, "ssm_dt.bias")), dry)
			L.ssm_norm = q35_pk_f32(p, core.gguf_tensor(g, q35_tn(il, "ssm_norm.weight")), dry)
		}
	}
	if !dry do core.uploader_flush(m.ctx, &p.up)
}

// Upload every quantized matrix into <= 2 GiB device-local BDA chunks (keeps RADV from evicting giant BOs to GTT).
@(private = "file")
q35_pack_chunks :: proc(m: ^Qwen35Model, up: ^core.Uploader) -> int {
	g := &m.gguf
	Item :: struct {dst: ^core.GenMat, t: ^core.GGUF_Tensor, off: int}
	items := make([dynamic]Item, 0, 2 + int(m.n_layer) * 8)
	defer delete(items)
	add :: proc(items: ^[dynamic]Item, g: ^core.GGUF_File, dst: ^core.GenMat, name: string) {
		append(items, Item{dst, core.gguf_tensor(g, name), 0})
	}
	add(&items, g, &m.tok_embd, "token_embd.weight")
	add(&items, g, &m.output, "output.weight")
	for il in 0 ..< int(m.n_layer) {
		L := &m.layers[il]
		if L.is_attn {
			add(&items, g, &L.wq, q35_tn(il, "attn_q.weight"))
			add(&items, g, &L.wk, q35_tn(il, "attn_k.weight"))
			add(&items, g, &L.wv, q35_tn(il, "attn_v.weight"))
			add(&items, g, &L.wo, q35_tn(il, "attn_output.weight"))
		} else {
			add(&items, g, &L.qkv, q35_tn(il, "attn_qkv.weight"))
			add(&items, g, &L.gate, q35_tn(il, "attn_gate.weight"))
			add(&items, g, &L.alpha, q35_tn(il, "ssm_alpha.weight"))
			add(&items, g, &L.beta, q35_tn(il, "ssm_beta.weight"))
			add(&items, g, &L.ssm_out, q35_tn(il, "ssm_out.weight"))
		}
		add(&items, g, &L.ffn_gate, q35_tn(il, "ffn_gate.weight"))
		add(&items, g, &L.ffn_up, q35_tn(il, "ffn_up.weight"))
		add(&items, g, &L.ffn_down, q35_tn(il, "ffn_down.weight"))
	}

	MAX_CHUNK :: 2 << 30
	total := 0
	i := 0
	for i < len(items) {
		j, sz := i, 0
		for j < len(items) {
			n := core.align_up(len(items[j].t.data), 256)
			if j > i && sz + n > MAX_CHUNK do break
			items[j].off = sz
			sz += n
			j += 1
		}
		buf := core.buffer_create(m.ctx, max(sz, 256), .Device, bda = true)
		bda := core.buffer_address(m.ctx, buf)
		append(&m.w_chunks, buf)
		chunk := &m.w_chunks[len(m.w_chunks) - 1]
		for k in i ..< j {
			t := items[k].t
			items[k].dst^ = core.GenMat{type = t.type, K = u32(t.dims[0]), N = u32(t.dims[1]), byte_off = bda + u64(items[k].off), bias_off = 0xFFFFFFFF}
			for o := 0; o < len(t.data); o += 32 << 20 {
				n := min(32 << 20, len(t.data) - o)
				copy(core.uploader_alloc(m.ctx, up, chunk, items[k].off + o, n), t.data[o:][:n])
			}
		}
		core.uploader_flush(m.ctx, up)
		total += sz
		i = j
	}
	return total
}

// spec_block > 0 allocates per-layer pending-commit buffers so qwen35_forward can run with n_commit != Q35_DIRECT.
qwen35_load :: proc(m: ^Qwen35Model, ctx: ^core.VkCtx, path: string, n_ctx, ubatch: u32, spec_block: u32 = 0) -> bool {
	m.ctx = ctx
	ok: bool
	m.gguf, ok = core.gguf_open(path)
	if !ok do return false
	g := &m.gguf

	m.n_layer = u32(core.gguf_u(g, "qwen35.block_count") - core.gguf_u_opt(g, "qwen35.nextn_predict_layers", 0))
	m.n_embd = u32(core.gguf_u(g, "qwen35.embedding_length"))
	m.n_ff = u32(core.gguf_u(g, "qwen35.feed_forward_length"))
	m.n_head = u32(core.gguf_u(g, "qwen35.attention.head_count"))
	m.n_kv = u32(core.gguf_u(g, "qwen35.attention.head_count_kv"))
	m.hd = u32(core.gguf_u(g, "qwen35.attention.key_length"))
	m.n_rot = u32(core.gguf_u_opt(g, "qwen35.rope.dimension_count", u64(m.hd)))
	m.rope_base = f32(q35_f(g, "qwen35.rope.freq_base", 1e7))
	m.eps = f32(q35_f(g, "qwen35.attention.layer_norm_rms_epsilon", 1e-6))
	m.d_conv = u32(core.gguf_u(g, "qwen35.ssm.conv_kernel"))
	m.n_k_head = u32(core.gguf_u(g, "qwen35.ssm.group_count"))
	m.n_v_head = u32(core.gguf_u(g, "qwen35.ssm.time_step_rank"))
	assert(m.d_conv == 4 && core.gguf_u(g, "qwen35.ssm.state_size") == 128, "qwen35: GDN kernels need d_conv=4, head dim 128")
	m.v_dim = m.n_v_head * 128
	m.qkv_dim = 2 * m.n_k_head * 128 + m.v_dim
	interval := u32(core.gguf_u_opt(g, "qwen35.full_attention_interval", 4))
	m.n_vocab = u32(core.gguf_tensor(g, "token_embd.weight").dims[1])
	m.n_ctx = n_ctx
	m.ubatch = min(ubatch, 64)
	m.spec_block = min(spec_block, m.ubatch)

	m.layers = make([]Q35Layer, m.n_layer)
	for il in 0 ..< int(m.n_layer) do m.layers[il].is_attn = (u32(il) + 1) % interval == 0

	// Weights: small F32 tensors in `weights`, quantized matrices in BDA chunks.
	p := core.Packer{ctx = ctx, dst = &m.weights}
	q35_pack_norms(m, &p, true)
	nsize := core.align_up(p.off, 256)
	m.weights = core.buffer_create(ctx, max(nsize, 256), .Device, bda = true)
	t0 := time.now()
	p.off = 0
	core.uploader_init(ctx, &p.up, 64 << 20)
	q35_pack_norms(m, &p, false)
	qsize := q35_pack_chunks(m, &p.up)
	core.uploader_destroy(ctx, &p.up)
	core.gguf_close(&m.gguf)
	n_attn := 0
	for L in m.layers do if L.is_attn do n_attn += 1
	fmt.eprintfln("qwen35: %dL (%d attn + %d GDN) d=%d h=%d/%d hd=%d ff=%d V=%d | %.1f MiB VRAM (%d chunks) in %.2fs",
		m.n_layer, n_attn, int(m.n_layer) - n_attn, m.n_embd, m.n_head, m.n_kv, m.hd, m.n_ff, m.n_vocab,
		f64(nsize + qsize) / (1 << 20), len(m.w_chunks), time.duration_seconds(time.since(t0)))

	// KV cache (f16, full-attention layers only)
	kvo: u32 = 0
	for &L in m.layers {
		if !L.is_attn do continue
		L.k_off = kvo; kvo += n_ctx * m.n_kv * m.hd
		L.v_off = kvo; kvo += n_ctx * m.n_kv * m.hd
	}
	m.kvbuf = core.buffer_create(ctx, max(int(kvo) * 2, 256), .Device)

	// Activations (f32) + recurrent state + pending-commit buffers
	M := m.ubatch
	a := &m.act
	o: u32 = 0
	A :: proc(o: ^u32, n: u32) -> u32 {r := o^; o^ += (n + 63) &~ 63; return r}
	a.x = A(&o, M * m.n_embd)
	a.xn = A(&o, M * m.n_embd)
	a.qkv = A(&o, M * max(m.qkv_dim, m.n_head * m.hd * 2)) // GDN qkv / attn_q [Q_h, gate_h]
	a.cv = A(&o, M * max(m.qkv_dim, m.n_head * m.hd))      // GDN conv out / attn q
	a.z = A(&o, M * max(m.v_dim, m.n_head * m.hd))         // GDN z / attn gate
	a.alpha = A(&o, M * m.n_v_head)
	a.beta = A(&o, M * m.n_v_head)
	a.gout = A(&o, M * max(m.v_dim, m.n_head * m.hd))      // GDN out / attn out
	a.k = A(&o, M * m.n_kv * m.hd)
	a.v = A(&o, M * m.n_kv * m.hd)
	a.op_out = A(&o, M * m.n_embd)
	a.fgate = A(&o, M * m.n_ff)
	a.fup = A(&o, M * m.n_ff)
	a.fh = A(&o, M * m.n_ff)
	a.logits = A(&o, M * m.n_vocab)
	a.argmax = A(&o, M * 128)
	max_k := max(m.n_ff, max(m.n_embd, m.v_dim))
	a.xq = A(&o, M * (max_k / 4))
	a.xd = A(&o, M * (max_k / 32))
	a.xs = A(&o, M * (max_k / 32))
	ps := 2 * m.v_dim + 2 * m.n_v_head
	for &L in m.layers {
		if L.is_attn do continue
		L.conv_state = A(&o, m.qkv_dim * 3)
		L.gdn_state = A(&o, m.n_v_head * 128 * 128)
		if m.spec_block > 0 {
			L.conv_pend = A(&o, m.spec_block * m.qkv_dim)
			L.gdn_pend = A(&o, m.spec_block * ps)
		}
	}
	a.total = o
	m.acts = core.buffer_create(ctx, int(o) * 4, .Device)
	m.params = core.buffer_create(ctx, 16 + int(M) * 4 + 256, .Device_Host)
	m.io = core.buffer_create(ctx, int(M * m.n_vocab) * 4, .Host)
	core.vk_bind_buffers(ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})

	m.p_mv = core.pipeline_create(ctx, "q35_mv", core.SPV_GEN_MV)
	m.p_ops = core.pipeline_create(ctx, "q35_gops", core.SPV_GEN_OPS)
	m.p_attn = core.pipeline_create(ctx, "q35_attn", core.SPV_GEN_ATTN)
	m.p_dops = core.pipeline_create(ctx, "q35_dops", core.SPV_DFLASH_OPS)
	m.p_q35 = core.pipeline_create(ctx, "q35_ops", core.SPV_QWEN35_OPS)
	m.p_gconv = core.pipeline_create(ctx, "q35_gconv", core.SPV_QWEN35_GDN_CONV)
	m.p_gdn = core.pipeline_create(ctx, "q35_gdn", core.SPV_QWEN35_GDN)
	core.gemm_init(&m.gemm, ctx, want_q4k = true, want_q8 = false, want_multi = true)
	m.work_cb = core.cmd_alloc(ctx)
	qwen35_reset(m)
	fmt.eprintfln("qwen35: gemm=%s", core.gemm_q4k_name(&m.gemm))
	return true
}

qwen35_reset :: proc(m: ^Qwen35Model) {
	m.pos = 0
	core.snap_invalidate(&m.snap)
	cb := m.work_cb
	core.cmd_begin(m.ctx, cb, true)
	vk.CmdFillBuffer(cb, m.acts.buf, 0, vk.DeviceSize(m.acts.size), 0)
	vk.CmdFillBuffer(cb, m.kvbuf.buf, 0, vk.DeviceSize(m.kvbuf.size), 0)
	core.cmd_end(cb)
	core.submit_wait(m.ctx, cb)
}

// Serve prefix checkpoint. KV is flat per absolute position (full-attention layers only), so only the recurrent state is copied.
qwen35_snap_save :: proc(m: ^Qwen35Model) -> bool {
	if len(m.snap.regions) == 0 {
		for L in m.layers {
			if L.is_attn do continue
			core.snap_add_acts(&m.snap, L.conv_state, m.qkv_dim * 3)
			core.snap_add_acts(&m.snap, L.gdn_state, m.n_v_head * 128 * 128)
		}
	}
	return core.snap_save_regions(m.ctx, m.work_cb, &m.snap, &m.acts, &m.kvbuf, m.pos)
}

qwen35_snap_restore :: proc(m: ^Qwen35Model) -> bool {
	pos, ok := core.snap_restore_regions(m.ctx, m.work_cb, &m.snap, &m.acts, &m.kvbuf)
	if ok do m.pos = pos
	return ok
}

qwen35_destroy :: proc(m: ^Qwen35Model) {
	core.snap_destroy(m.ctx, &m.snap)
	core.buffer_destroy(m.ctx, &m.weights)
	for &ch in m.w_chunks do core.buffer_destroy(m.ctx, &ch)
	delete(m.w_chunks)
	core.buffer_destroy(m.ctx, &m.acts)
	core.buffer_destroy(m.ctx, &m.kvbuf)
	core.buffer_destroy(m.ctx, &m.params)
	core.buffer_destroy(m.ctx, &m.io)
	core.buffer_destroy(m.ctx, &m.tap_gpu_buf)
	delete(m.layers)
}

// DFlash 2 taps: copy the pre-layer residual of each tap layer into tap_gpu_buf [t][ti][D] (VRAM, no PCIe bounce).
qwen35_enable_taps :: proc(m: ^Qwen35Model, tap_layers: []int) {
	m.tap_layers = tap_layers
	if len(tap_layers) > 0 do m.tap_gpu_buf = core.buffer_create(m.ctx, int(m.ubatch) * len(tap_layers) * int(m.n_embd) * 4, .Device)
}

@(private = "file")
q35_rmsnorm :: proc(m: ^Qwen35Model, cb: vk.CommandBuffer, x_off, y_off, w_off, M: u32) {
	pc := [12]u32{0, x_off, 0, y_off, w_off, 0xFFFFFFFF, m.n_embd, 0, 0, 0, core.f32w(m.eps), 0}
	core.cmd_dispatch(cb, m.ctx, m.p_ops, 1, M, 1, pc[:])
	core.cmd_barrier(cb)
}

@(private = "file")
q35_add :: proc(m: ^Qwen35Model, cb: vk.CommandBuffer, a, b, c, n: u32) {
	pc := [12]u32{1, a, b, c, 0xFFFFFFFF, 0xFFFFFFFF, n, 0, 0, 0, core.f32w(1.0), 0}
	core.cmd_dispatch(cb, m.ctx, m.p_ops, (n + 255) / 256, 1, 1, pc[:])
	core.cmd_barrier(cb)
}

@(private = "file")
q35_prep :: proc(m: ^Qwen35Model, cb: vk.CommandBuffer, x_off, K, M: u32) {
	a := &m.act
	core.gemm_q4k_prep(&m.gemm, cb, x_off, a.xq, a.xd, a.xs, K, M)
}

@(private = "file")
q35_mm :: proc(m: ^Qwen35Model, cb: vk.CommandBuffer, W: core.GenMat, x_off, y_off, M: u32) {
	a := &m.act
	core.gemm_mat(&m.gemm, cb, W, x_off, a.xq, a.xd, a.xs, y_off, M)
}

@(private = "file")
q35_ffn :: proc(m: ^Qwen35Model, cb: vk.CommandBuffer, L: ^Q35Layer, M: u32) {
	a := &m.act
	q35_rmsnorm(m, cb, a.x, a.xn, L.post_norm, M)
	q35_prep(m, cb, a.xn, m.n_embd, M)
	q35_mm(m, cb, L.ffn_gate, a.xn, a.fgate, M)
	q35_mm(m, cb, L.ffn_up, a.xn, a.fup, M)
	core.cmd_barrier(cb)
	pact := [12]u32{2, a.fgate, a.fup, a.fh, 0xFFFFFFFF, 0xFFFFFFFF, m.n_ff, 0, 0, 0, 0, 0}
	core.cmd_dispatch(cb, m.ctx, m.p_ops, (m.n_ff + 255) / 256, M, 1, pact[:])
	core.cmd_barrier(cb)
	q35_prep(m, cb, a.fh, m.n_ff, M)
	q35_mm(m, cb, L.ffn_down, a.fh, a.op_out, M)
	core.cmd_barrier(cb)
	q35_add(m, cb, a.x, a.op_out, a.x, M * m.n_embd)
}

@(private = "file")
q35_gdn_layer :: proc(m: ^Qwen35Model, cb: vk.CommandBuffer, L: ^Q35Layer, M, n_commit: u32) {
	a := &m.act
	c := m.ctx
	q35_rmsnorm(m, cb, a.x, a.xn, L.attn_norm, M)
	q35_prep(m, cb, a.xn, m.n_embd, M)
	q35_mm(m, cb, L.qkv, a.xn, a.qkv, M)
	q35_mm(m, cb, L.gate, a.xn, a.z, M)
	q35_mm(m, cb, L.alpha, a.xn, a.alpha, M)
	q35_mm(m, cb, L.beta, a.xn, a.beta, M)
	core.cmd_barrier(cb)

	pc := [10]u32{a.qkv, L.conv_w, L.conv_state, a.cv, m.qkv_dim, m.qkv_dim, m.qkv_dim, M, L.conv_pend, n_commit}
	core.cmd_dispatch(cb, c, m.p_gconv, (m.qkv_dim + 255) / 256, 1, 1, pc[:])
	core.cmd_barrier(cb)

	pg := [18]u32{
		a.cv, m.qkv_dim, a.z, m.v_dim,
		a.alpha, a.beta, L.dt_bias, L.ssm_a,
		L.ssm_norm, L.gdn_state, a.gout, m.v_dim,
		L.gdn_pend, m.n_k_head, m.n_v_head, M,
		n_commit, core.f32w(m.eps),
	}
	core.cmd_dispatch(cb, c, m.p_gdn, m.n_v_head, 1, 1, pg[:])
	core.cmd_barrier(cb)

	q35_prep(m, cb, a.gout, m.v_dim, M)
	q35_mm(m, cb, L.ssm_out, a.gout, a.op_out, M)
	core.cmd_barrier(cb)
	q35_add(m, cb, a.x, a.op_out, a.x, M * m.n_embd)
}

@(private = "file")
q35_attn_layer :: proc(m: ^Qwen35Model, cb: vk.CommandBuffer, L: ^Q35Layer, M: u32) {
	a := &m.act
	c := m.ctx
	qd := m.n_head * m.hd
	q35_rmsnorm(m, cb, a.x, a.xn, L.attn_norm, M)
	q35_prep(m, cb, a.xn, m.n_embd, M)
	q35_mm(m, cb, L.wq, a.xn, a.qkv, M) // interleaved [Q_h(hd), gate_h(hd)]
	q35_mm(m, cb, L.wk, a.xn, a.k, M)
	q35_mm(m, cb, L.wv, a.xn, a.v, M)
	core.cmd_barrier(cb)

	// op 0: split Q/gate + per-head RMSNorm + partial NeoX RoPE; op 1: K norm + RoPE, K/V -> f16 cache
	p0 := [15]u32{0, m.n_head, m.n_kv, m.hd, m.n_rot, a.qkv, a.cv, a.z, L.q_norm, 0, 0, m.n_ctx, 0, core.f32w(m.eps), core.f32w(m.rope_base)}
	core.cmd_dispatch(cb, c, m.p_q35, m.n_head, M, 1, p0[:])
	p1 := [15]u32{1, m.n_head, m.n_kv, m.hd, m.n_rot, a.k, a.v, 0, L.k_norm, L.k_off, L.v_off, m.n_ctx, 0, core.f32w(m.eps), core.f32w(m.rope_base)}
	core.cmd_dispatch(cb, c, m.p_q35, m.n_kv, M, 1, p1[:])
	core.cmd_barrier(cb)

	pa := [14]u32{a.cv, qd, L.k_off, L.v_off, a.gout, 0xFFFFFFFF, m.n_head, m.n_head, m.n_kv, m.hd, m.n_ctx, 0, core.f32w(1.0 / math.sqrt(f32(m.hd))), 0}
	core.cmd_dispatch(cb, c, m.p_attn, m.n_head, M, 1, pa[:])
	core.cmd_barrier(cb)

	n := M * qd
	pg := [15]u32{2, m.n_head, m.n_kv, m.hd, m.n_rot, a.gout, a.z, 0, 0, 0, 0, m.n_ctx, n, 0, 0}
	core.cmd_dispatch(cb, c, m.p_q35, (n + 63) / 64, 1, 1, pg[:])
	core.cmd_barrier(cb)

	q35_prep(m, cb, a.gout, qd, M)
	q35_mm(m, cb, L.wo, a.gout, a.op_out, M)
	core.cmd_barrier(cb)
	q35_add(m, cb, a.x, a.op_out, a.x, M * m.n_embd)
}

// GOJO_Q35_PROF: submit what's recorded so far, wait, return elapsed ms since `t0`, and restart recording.
@(private = "file")
q35_prof_flush :: proc(m: ^Qwen35Model, cb: vk.CommandBuffer, t0: ^time.Time) -> f64 {
	core.cmd_end(cb)
	core.submit_wait(m.ctx, cb)
	ms := time.duration_milliseconds(time.since(t0^))
	core.cmd_begin(m.ctx, cb, true)
	t0^ = time.now()
	return ms
}

// GOJO_Q35_PROF is read once; when unset the forward pass records no extra flushes.
@(private = "file")
q35_prof_enabled :: proc() -> bool {
	@(static) state: int // 0 = unread, 1 = off, 2 = on
	if state == 0 do state = os.get_env("GOJO_Q35_PROF", context.temp_allocator) != "" ? 2 : 1
	return state == 2
}

// One step over `toks` at m.pos. Returns host logits ([n_out][V], when !gpu_argmax) or argmax ids (when gpu_argmax);
// n_out = M if all_logits else 1 (last token). n_commit: Q35_DIRECT (commit the GDN/conv state directly) or the number of
// previous-step pending tokens to commit first (DFlash 2 verify; requires spec_block > 0). m.pos always advances by M.
qwen35_forward :: proc(m: ^Qwen35Model, toks: []i32, all_logits, gpu_argmax: bool, n_commit: u32 = Q35_DIRECT) -> (logits: []f32, ids: []i32) {
	M := u32(len(toks))
	assert(M >= 1 && M <= m.ubatch)
	assert(n_commit == Q35_DIRECT || (M <= m.spec_block && n_commit <= m.spec_block), "qwen35: n_commit needs spec_block")
	pw := ([^]u32)(m.params.mapped)
	pw[0] = m.pos
	pw[1] = M
	pw[2] = m.pos + M
	pw[3] = 0
	pt := ([^]i32)(&pw[4])
	for tok, i in toks do pt[i] = tok

	c := m.ctx
	a := &m.act
	if len(m.tap_layers) > 0 do core.vk_bind_buffers(c, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
	cb := m.work_cb
	core.cmd_begin(c, cb, true)

	prof := q35_prof_enabled()
	pt0 := time.now()
	e := m.tok_embd.byte_off
	pe := [12]u32{u32(e), u32(e >> 32), u32(m.tok_embd.type), m.tok_embd.N, m.tok_embd.K, 0, a.x, 1, 0, 0, core.f32w(1.0), 0xFFFFFFFF}
	core.cmd_dispatch(cb, c, m.p_mv, 1, M, 1, pe[:])
	core.cmd_barrier(cb)

	for il in 0 ..< int(m.n_layer) {
		L := &m.layers[il]
		for tl, ti in m.tap_layers {
			if tl != il do continue
			regs: [64]vk.BufferCopy
			tap_w := u32(len(m.tap_layers)) * m.n_embd
			for t in 0 ..< M {
				regs[t] = vk.BufferCopy{
					srcOffset = vk.DeviceSize((a.x + t * m.n_embd) * 4),
					dstOffset = vk.DeviceSize((t * tap_w + u32(ti) * m.n_embd) * 4),
					size      = vk.DeviceSize(m.n_embd * 4),
				}
			}
			vk.CmdCopyBuffer(cb, m.acts.buf, m.tap_gpu_buf.buf, M, &regs[0])
		}
		if prof && il == 0 {
			ms := q35_prof_flush(m, cb, &pt0)
			fmt.eprintfln("PROF embed: %.2f ms", ms)
		}
		if L.is_attn do q35_attn_layer(m, cb, L, M)
		else do q35_gdn_layer(m, cb, L, M, n_commit)
		ms_a: f64
		if prof && il < 4 do ms_a = q35_prof_flush(m, cb, &pt0)
		q35_ffn(m, cb, L, M)
		if prof {
			if il < 4 {
				ms_f := q35_prof_flush(m, cb, &pt0)
				fmt.eprintfln("PROF layer %d (%s): %s=%.2f ms  ffn=%.2f ms  [gate=%v up=%v down=%v]", il,
					L.is_attn ? "attn" : "gdn", L.is_attn ? "attn" : "gdn", ms_a, ms_f, L.ffn_gate.type, L.ffn_up.type, L.ffn_down.type)
			} else if il % 8 == 7 || il == int(m.n_layer) - 1 {
				ms := q35_prof_flush(m, cb, &pt0)
				fmt.eprintfln("PROF layers..%d flushed: %.2f ms (since last flush)", il, ms)
			}
		}
	}

	n_out := all_logits ? M : 1
	x_off := all_logits ? a.x : a.x + (M - 1) * m.n_embd
	pn := [12]u32{0, x_off, 0, a.xn, m.output_norm, 0xFFFFFFFF, m.n_embd, 0, 0, 0, core.f32w(m.eps), 0}
	core.cmd_dispatch(cb, c, m.p_ops, 1, n_out, 1, pn[:])
	core.cmd_barrier(cb)
	q35_prep(m, cb, a.xn, m.n_embd, n_out)
	q35_mm(m, cb, m.output, a.xn, a.logits, n_out)
	core.cmd_barrier(cb)
	if prof {
		ms := q35_prof_flush(m, cb, &pt0)
		fmt.eprintfln("PROF lm_head (norm+prep+mm, type=%v): %.2f ms", m.output.type, ms)
	}

	if gpu_argmax {
		pa1 := [9]u32{5, a.logits, a.argmax, 0xFFFFFFFF, 0xFFFFFFFF, m.n_vocab, 0, 0, 0}
		core.cmd_dispatch(cb, c, m.p_dops, 64, n_out, 1, pa1[:])
		core.cmd_barrier(cb)
		pa2 := [9]u32{6, a.argmax, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, m.n_vocab, 0, 0, 0}
		core.cmd_dispatch(cb, c, m.p_dops, 1, n_out, 1, pa2[:])
		hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.SHADER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.COMPUTE_SHADER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	} else {
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.logits * 4), dstOffset = 0, size = vk.DeviceSize(n_out * m.n_vocab * 4)}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
		hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	}
	core.cmd_end(cb)
	core.submit_wait(c, cb)
	m.pos += M

	if gpu_argmax do return nil, slice.reinterpret([]i32, m.io.mapped[:int(n_out) * 4])
	return slice.reinterpret([]f32, m.io.mapped[:int(n_out * m.n_vocab) * 4]), nil
}

// Greedy token(s) via batched GPU argmax: last token only (or one per input token when all_logits).
qwen35_forward_tokens :: proc(m: ^Qwen35Model, toks: []i32, all_logits := false, n_commit: u32 = Q35_DIRECT) -> []i32 {
	_, ids := qwen35_forward(m, toks, all_logits, true, n_commit)
	return ids
}

qwen35_prefill :: proc(m: ^Qwen35Model, toks: []i32) -> (tok: i32) {
	for off := 0; off < len(toks); off += int(m.ubatch) {
		tok = qwen35_forward_tokens(m, toks[off:min(off + int(m.ubatch), len(toks))])[0]
	}
	return
}

// Host logits of the last position (full vocab row, valid until the next call); enables stochastic sampling.
qwen35_prefill_logits :: proc(m: ^Qwen35Model, toks: []i32) -> (logits: []f32) {
	for off := 0; off < len(toks); off += int(m.ubatch) {
		logits, _ = qwen35_forward(m, toks[off:min(off + int(m.ubatch), len(toks))], false, false)
	}
	return
}

qwen35_decode_logits :: proc(m: ^Qwen35Model, tok: i32) -> []f32 {
	tk := [1]i32{tok}
	logits, _ := qwen35_forward(m, tk[:], false, false)
	return logits
}

qwen35_generate :: proc(m: ^Qwen35Model, prompt: []i32, n_gen: int) -> (out: []i32, pf_ms, gen_ms: f64) {
	t0 := time.tick_now()
	tok := qwen35_prefill(m, prompt)
	pf_ms = time.duration_milliseconds(time.tick_since(t0))
	out = make([]i32, n_gen)
	if n_gen == 0 do return
	out[0] = tok
	t1 := time.tick_now()
	for step in 1 ..< n_gen {
		tk := [1]i32{tok}
		tok = qwen35_forward_tokens(m, tk[:])[0]
		out[step] = tok
	}
	gen_ms = time.duration_milliseconds(time.tick_since(t1))
	return
}

qwen35_verify_eval :: proc(ctx: ^core.VkCtx, a: core.Args, prompt, ref_toks: []i32, ref_logits: []f32, V: int) -> (res: core.VerifyResult) {
	n_gen := len(ref_toks)
	n_ctx := a.n_ctx > 0 ? a.n_ctx : max(len(prompt) + n_gen + 16, 512)
	m: Qwen35Model
	if !qwen35_load(&m, ctx, a.model, u32(n_ctx), u32(a.ubatch)) do return
	defer qwen35_destroy(&m)

	logits: []f32
	for off := 0; off < len(prompt); off += int(m.ubatch) {
		logits, _ = qwen35_forward(&m, prompt[off:min(off + int(m.ubatch), len(prompt))], false, false)
	}
	sum_kld, max_kld: f64
	same_top := 0
	k0, st0 := core.kl_divergence_logits(ref_logits[:V], logits[:V])
	sum_kld += k0; max_kld = max(max_kld, k0)
	if st0 do same_top += 1

	t0 := time.tick_now()
	for step in 1 ..< n_gen {
		tk := [1]i32{ref_toks[step - 1]}
		logits, _ = qwen35_forward(&m, tk[:], false, false)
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

cmd_qwen35_gen :: proc(ctx: ^core.VkCtx, a: core.Args) {
	prompt := core.generic_parse_prompt(a)
	defer delete(prompt)
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : max(len(prompt) + a.n_gen + 32, 512))
	spec_block: u32 = a.draft_model != "" ? 16 : 0
	m: Qwen35Model
	if !qwen35_load(&m, ctx, a.model, n_ctx, u32(a.ubatch), spec_block) do return
	defer qwen35_destroy(&m)
	if a.draft_model != "" {
		qwen35_dflash2_generate(&m, a, prompt[:])
		return
	}

	out, pf_ms, gen_ms := qwen35_generate(&m, prompt[:], a.n_gen)
	defer delete(out)
	fmt.eprintfln("qwen35: prefill %d tok in %.1f ms (%.1f t/s) | gen %d tok in %.1f ms (%.2f t/s)",
		len(prompt), pf_ms, f64(len(prompt)) * 1000.0 / max(pf_ms, 0.001),
		a.n_gen, gen_ms, f64(max(a.n_gen - 1, 1)) * 1000.0 / max(gen_ms, 0.001))
	for t, i in out {
		if i > 0 do fmt.print(",")
		fmt.print(t)
	}
	fmt.println()
}

cmd_qwen35_kld :: proc(ctx: ^core.VkCtx, a: core.Args) {
	if a.file == "" {fmt.eprintln("qwen35 kld: need -f base.kld"); return}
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

	m: Qwen35Model
	if !qwen35_load(&m, ctx, a.model, u32(n_ctx), u32(min(a.ubatch, n_ctx))) do return
	defer qwen35_destroy(&m)
	assert(int(m.n_vocab) == n_vocab)

	st: core.KLD_Stats
	t0 := time.tick_now()
	for ch in 0 ..< n_chunk {
		qwen35_reset(&m)
		ctoks := tokens[ch * n_ctx:(ch + 1) * n_ctx]
		c_before, k_before, s_before := st.count, st.sum_kld, st.n_same_top
		for p0 := 0; p0 < n_ctx - 1; p0 += int(m.ubatch) {
			p1 := min(p0 + int(m.ubatch), n_ctx - 1)
			logits, _ := qwen35_forward(&m, ctoks[p0:p1], true, false)
			for t in p0 ..< p1 {
				if t < first do continue
				base := lp[ch * per_chunk + (t - first) * nv:][:nv]
				core.kld_token(logits[(t - p0) * n_vocab:(t - p0 + 1) * n_vocab], base, int(ctoks[t + 1]), &st)
			}
		}
		dn := st.count - c_before
		fmt.eprintfln("chunk %d/%d  mean KLD %.6f  same top %.2f%%",
			ch + 1, n_chunk, (st.sum_kld - k_before) / f64(dn), 100.0 * f64(st.n_same_top - s_before) / f64(dn))
	}
	mean := st.sum_kld / f64(st.count)
	sd := math.sqrt(max(st.sum_kld2 / f64(st.count) - mean * mean, 0.0))
	fmt.printfln("qwen35 KLD (%d chunks, %d pos, %.1fs): %.6f ± %.6f | same top %.2f%% | PPL %.4f (base %.4f)",
		n_chunk, st.count, time.duration_seconds(time.tick_since(t0)),
		mean, sd, 100.0 * f64(st.n_same_top) / f64(st.count),
		math.exp(st.sum_nll / f64(st.count)), math.exp(st.sum_nll_base / f64(st.count)))
}

cmd_qwen35_serve :: proc(ctx: ^core.VkCtx, a: core.Args) {
	tok: core.Tokenizer
	if !core.tokenizer_load(&tok, a.model) do return
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : 4096)
	m: Qwen35Model
	if !qwen35_load(&m, ctx, a.model, n_ctx, u32(a.ubatch)) do return
	be := core.ServeBackend{
		userdata = &m,
		reset = proc(u: rawptr) {qwen35_reset((^Qwen35Model)(u))},
		prefill = proc(u: rawptr, toks: []i32) -> i32 {return qwen35_prefill((^Qwen35Model)(u), toks)},
		decode = proc(u: rawptr, id: i32) -> i32 {
			tk := [1]i32{id}
			return qwen35_forward_tokens((^Qwen35Model)(u), tk[:])[0]
		},
		prefill_logits = proc(u: rawptr, toks: []i32) -> []f32 {return qwen35_prefill_logits((^Qwen35Model)(u), toks)},
		decode_logits  = proc(u: rawptr, id: i32) -> []f32 {return qwen35_decode_logits((^Qwen35Model)(u), id)},
		snap_save      = proc(u: rawptr) -> bool {return qwen35_snap_save((^Qwen35Model)(u))},
		snap_restore   = proc(u: rawptr) -> bool {return qwen35_snap_restore((^Qwen35Model)(u))},
	}
	core.serve_run(&tok, be, a.model, a.host, a.port, int(n_ctx), a.alias)
}

// ---------------------------------------------------------------- DFlash 2 drafter (Qwen3.8-27B-DFlash2-Q8_0)
//
// Same GGUF layout / graph as the Muse Glimmer drafter, so weight loading and destruction are shared with muse_glimmer.odin
// (MuseDFlash2). Differences: the shared target tok_embd / output.weight are driven through core.gemm_mat (output.weight is
// Q6_K, so the M = B - 1 = 7 draft rows hit the quant_cm_f16 WMMA kernel), and taps come from the target's VRAM tap buffer.
// The descriptor set is bound to the drafter buffers during draft; target weights are BDA, X / Y offsets are in df.acts.

Qwen35DFlash2 :: MuseDFlash2

// What the shared DFlash 2 inject / draft procs need from a target model (qwen35, infix-v1): its VRAM tap buffer (interleaved
// [t][ti][D] f32), the shared embedding / output head (GenMat.byte_off = absolute device address) and a GEMM context.
DF2Target :: struct {
	tap_buf:  vk.Buffer,
	tok_embd: core.GenMat,
	output:   core.GenMat,
	p_mv:     core.Pipeline,
	gemm:     ^core.GemmCtx,
	n_vocab:  u32,
}

q35_df2_target :: proc(m: ^Qwen35Model) -> DF2Target {
	return {tap_buf = m.tap_gpu_buf.buf, tok_embd = m.tok_embd, output = m.output, p_mv = m.p_mv, gemm = &m.gemm, n_vocab = m.n_vocab}
}

// generic_ops op 4 flags (p3): bit0 = NeoX pairing (i, i + hd/2) [0 = interleaved (2i, 2i+1)], bit1 = skip RoPE (NoPE).
// DFlash 2 drafters use NeoX RoPE (rope_neox = 1), same as muse_glimmer.odin.
Q35_DF2_ROPE_FLAGS :: u32(1)

// Requires the target to be loaded with spec_block >= drafter block_size (pending-commit buffers).
qwen35_dflash2_load :: proc(df: ^Qwen35DFlash2, m: ^Qwen35Model, path: string, p_min: f32) -> bool {
	if !muse_dflash2_load(df, m.ctx, path, m.n_ctx, m.n_vocab, p_min) do return false
	// Qwen3.8 defaults when the drafter GGUF omits them.
	if "tokenizer.ggml.mask_token_id" not_in df.gguf.kv do df.mask_token_id = 248070
	if "dflash.rope.freq_base" not_in df.gguf.kv do df.rope_base = m.rope_base
	assert(df.n_embd == m.n_embd && int(df.fc.K) == len(df.target_layers) * int(m.n_embd), "dflash2: drafter / target hidden size mismatch")
	assert(df.block_size <= m.spec_block, "dflash2: target needs spec_block >= drafter block_size")
	return true
}

qwen35_dflash2_destroy :: proc(df: ^Qwen35DFlash2) {
	muse_dflash2_destroy(df)
}

@(private = "file")
q35_df2_rmsnorm :: proc(df: ^Qwen35DFlash2, cb: vk.CommandBuffer, x_off, y_off, w_off, M: u32) {
	pc := [12]u32{0, x_off, 0, y_off, w_off, 0xFFFFFFFF, df.n_embd, 0, 0, 0, core.f32w(df.eps), 0}
	core.cmd_dispatch(cb, df.ctx, df.p_gops, 1, M, 1, pc[:])
	core.cmd_barrier(cb)
}

@(private = "file")
q35_df2_prep :: proc(df: ^Qwen35DFlash2, cb: vk.CommandBuffer, x_off, K, M: u32) {
	core.gemm_q8_prep(&df.gemm, cb, x_off, df.a_xq, df.a_xd, K, M)
}

@(private = "file")
q35_df2_mm :: proc(df: ^Qwen35DFlash2, cb: vk.CommandBuffer, W: DF2_Q8Mat, y_off, M: u32) {
	core.gemm_q8(&df.gemm, cb, W.qs_off, W.d_off, W.N, W.K, df.a_xq, df.a_xd, y_off, M)
}

@(private = "file")
q35_df2_conv :: proc(df: ^Qwen35DFlash2, cb: vk.CommandBuffer, x_off, y_off, base_off, B, side: u32) {
	pc := [9]u32{7, x_off, y_off, base_off, df.a_dyn, df.n_embd, B, (df.conv_group_size << 1) | (side & 1), core.f32w(1.0)}
	core.cmd_dispatch(cb, df.ctx, df.p_dops, (df.n_embd + 255) / 256, B, 1, pc[:])
	core.cmd_barrier(cb)
}

// Record: taps[off_tok .. off_tok + M) -> fc -> enc norm -> per-layer K/V (NeoX RoPE) appended to the drafter context KV.
@(private = "file")
q35_df2_record_inject :: proc(df: ^Qwen35DFlash2, m: ^DF2Target, cb: vk.CommandBuffer, off_tok, M: u32) {
	tap_w := df.fc.K
	up := vk.BufferCopy{srcOffset = vk.DeviceSize(off_tok * tap_w * 4), dstOffset = vk.DeviceSize(df.a_tap * 4), size = vk.DeviceSize(M * tap_w * 4)}
	vk.CmdCopyBuffer(cb, m.tap_buf, df.acts.buf, 1, &up)
	ub := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.SHADER_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &ub, 0, nil, 0, nil)

	q35_df2_prep(df, cb, df.a_tap, tap_w, M)
	q35_df2_mm(df, cb, df.fc, df.a_ctx, M)
	core.cmd_barrier(cb)
	q35_df2_rmsnorm(df, cb, df.a_ctx, df.a_ctx, df.enc_norm, M)
	q35_df2_prep(df, cb, df.a_ctx, df.n_embd, M) // shared by every layer's wk / wv
	for il in 0 ..< int(df.n_layer) {
		L := &df.layers[il]
		q35_df2_mm(df, cb, L.wk, df.a_bk, M)
		q35_df2_mm(df, cb, L.wv, df.a_bv, M)
		core.cmd_barrier(cb)
		pk := [12]u32{4, df.a_bk, 0, 0, L.k_norm, 0xFFFFFFFF, df.n_kv, 0, df.hd, Q35_DF2_ROPE_FLAGS, core.f32w(df.rope_base), core.f32w(df.eps)}
		core.cmd_dispatch(cb, df.ctx, df.p_gops, df.n_kv, M, 1, pk[:])
		core.cmd_barrier(cb)
		pkv := [12]u32{5, df.a_bk, df.a_bv, L.ck_off, L.cv_off, 0xFFFFFFFF, df.n_kv * df.hd, 0, df.kv_cap, 0, 0, 0}
		core.cmd_dispatch(cb, df.ctx, df.p_gops, (df.n_kv * df.hd + 255) / 256, M, 1, pkv[:])
		core.cmd_barrier(cb)
	}
}

// Standalone inject of the first n_tok taps of the target's tap buffer (prefill chunks), B tokens per submit.
qwen35_dflash2_inject :: proc(df: ^Qwen35DFlash2, m: ^DF2Target, n_tok: int) {
	core.vk_bind_buffers(df.ctx, {&df.weights, &df.acts, &df.kvbuf, &df.params, &df.io})
	B := int(df.block_size)
	for off := 0; off < n_tok; off += B {
		M := u32(min(B, n_tok - off))
		pw := ([^]u32)(df.params.mapped)
		pw[0], pw[1], pw[2], pw[3] = df.ctx_pos, M, df.ctx_pos + M, 0
		cb := df.work_cb
		core.cmd_begin(df.ctx, cb, true)
		q35_df2_record_inject(df, m, cb, u32(off), M)
		core.cmd_end(cb)
		core.submit_wait(df.ctx, cb)
		df.ctx_pos += M
	}
}

@(private = "file")
q35_dq8_row :: proc(base: [^]u8, row, K: int, dst: []f32) {
	nb := K / 32
	p := base[row * nb * 34:]
	for b in 0 ..< nb {
		bp := p[b * 34:]
		d := f32((cast(^f16)&bp[0])^)
		q := ([^]i8)(&bp[2])
		for j in 0 ..< 32 do dst[b * 32 + j] = d * f32(q[j])
	}
}

// ONE submit: inject n_inj accepted taps, draft a block (anchor + B-1 masks), shared-head logits for rows 1..B-1 and
// selector gates; then the CPU rank-R selector walk picks out_draft (top-K of the logits + predecessor/successor bias).
qwen35_dflash2_inject_and_draft :: proc(df: ^Qwen35DFlash2, m: ^DF2Target, n_inj: int, anchor_tok: i32, out_draft: []i32) -> (n_out: int) {
	c := df.ctx
	core.vk_bind_buffers(c, {&df.weights, &df.acts, &df.kvbuf, &df.params, &df.io})
	B := df.block_size
	V := int(m.n_vocab)
	pw := ([^]u32)(df.params.mapped)
	pt := ([^]i32)(&pw[4])
	pt[0] = anchor_tok
	for i in 1 ..< int(B) do pt[i] = df.mask_token_id

	cb := df.work_cb
	core.cmd_begin(c, cb, true)
	if n_inj > 0 {
		M_inj := u32(n_inj)
		pw[0], pw[1], pw[2], pw[3] = df.ctx_pos, M_inj, df.ctx_pos + M_inj, 0
		q35_df2_record_inject(df, m, cb, 0, M_inj)
		df.ctx_pos += M_inj
		// Rewrite the params header on the GPU so inject + draft share one submit.
		hdr := [4]u32{df.ctx_pos, B, df.ctx_pos + B, 0}
		b1 := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.SHADER_READ, .SHADER_WRITE}, dstAccessMask = {.TRANSFER_WRITE}}
		vk.CmdPipelineBarrier(cb, {.COMPUTE_SHADER}, {.TRANSFER}, {}, 1, &b1, 0, nil, 0, nil)
		vk.CmdUpdateBuffer(cb, df.params.buf, 0, 16, &hdr[0])
		b2 := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.SHADER_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &b2, 0, nil, 0, nil)
	} else {
		pw[0], pw[1], pw[2], pw[3] = df.ctx_pos, B, df.ctx_pos + B, 0
	}

	// Shared target tok_embd lookup via BDA (no embd norm).
	emb := m.tok_embd.byte_off
	pe := [12]u32{u32(emb), u32(emb >> 32), u32(m.tok_embd.type), m.tok_embd.N, m.tok_embd.K, 0, df.a_x, 1, 0, 0, core.f32w(1.0), 0xFFFFFFFF}
	core.cmd_dispatch(cb, c, m.p_mv, 1, B, 1, pe[:])
	core.cmd_barrier(cb)

	s_start: u32 = (df.swa_win > 0 && df.ctx_pos > df.swa_win) ? (df.ctx_pos - df.swa_win) : 0
	padd := [12]u32{1, df.a_x, df.a_xn, df.a_x, 0xFFFFFFFF, 0xFFFFFFFF, B * df.n_embd, 0, 0, 0, core.f32w(1.0), 0}
	for il in 0 ..< int(df.n_layer) {
		L := &df.layers[il]
		q35_df2_rmsnorm(df, cb, df.a_x, df.a_xn, L.attn_norm, B)
		q35_df2_prep(df, cb, df.a_xn, df.n_embd, B)
		q35_df2_mm(df, cb, L.attn_conv_proj, df.a_dyn, B)
		core.cmd_barrier(cb)
		q35_df2_conv(df, cb, df.a_xn, df.a_op, L.attn_conv_base, B, 0)

		q35_df2_prep(df, cb, df.a_op, df.n_embd, B)
		q35_df2_mm(df, cb, L.wq, df.a_q, B)
		q35_df2_mm(df, cb, L.wk, df.a_bk, B)
		q35_df2_mm(df, cb, L.wv, df.a_bv, B)
		core.cmd_barrier(cb)
		pq := [12]u32{4, df.a_q, 0, 0, L.q_norm, 0xFFFFFFFF, df.n_head, 0, df.hd, Q35_DF2_ROPE_FLAGS, core.f32w(df.rope_base), core.f32w(df.eps)}
		core.cmd_dispatch(cb, c, df.p_gops, df.n_head, B, 1, pq[:])
		pk := [12]u32{4, df.a_bk, 0, 0, L.k_norm, 0xFFFFFFFF, df.n_kv, 0, df.hd, Q35_DF2_ROPE_FLAGS, core.f32w(df.rope_base), core.f32w(df.eps)}
		core.cmd_dispatch(cb, c, df.p_gops, df.n_kv, B, 1, pk[:])
		core.cmd_barrier(cb)

		pa := [14]u32{
			df.a_q, df.a_bk, df.a_bv, L.ck_off, L.cv_off, df.a_mid, df.n_head, df.n_kv, df.hd, df.ctx_pos, B, df.kv_cap,
			core.f32w(1.0 / math.sqrt(f32(df.hd))), s_start,
		}
		core.cmd_dispatch(cb, c, df.p_dattn, df.n_head, (B + 3) / 4, 1, pa[:])
		core.cmd_barrier(cb)

		q35_df2_prep(df, cb, df.a_mid, df.n_head * df.hd, B)
		q35_df2_mm(df, cb, L.wo, df.a_op, B)
		core.cmd_barrier(cb)
		q35_df2_conv(df, cb, df.a_op, df.a_xn, L.attn_conv_base, B, 1)
		core.cmd_dispatch(cb, c, df.p_gops, (B * df.n_embd + 255) / 256, 1, 1, padd[:])
		core.cmd_barrier(cb)

		q35_df2_rmsnorm(df, cb, df.a_x, df.a_xn, L.ffn_norm, B)
		q35_df2_prep(df, cb, df.a_xn, df.n_embd, B)
		q35_df2_mm(df, cb, L.ffn_conv_proj, df.a_dyn, B)
		core.cmd_barrier(cb)
		q35_df2_conv(df, cb, df.a_xn, df.a_op, L.ffn_conv_base, B, 0)

		q35_df2_prep(df, cb, df.a_op, df.n_embd, B)
		q35_df2_mm(df, cb, L.ffn_gate, df.a_fg, B)
		q35_df2_mm(df, cb, L.ffn_up, df.a_fu, B)
		core.cmd_barrier(cb)
		pact := [12]u32{2, df.a_fg, df.a_fu, df.a_fh, 0xFFFFFFFF, 0xFFFFFFFF, df.n_ff, 0, 0, 0, 0, 0}
		core.cmd_dispatch(cb, c, df.p_gops, (df.n_ff + 255) / 256, B, 1, pact[:])
		core.cmd_barrier(cb)

		q35_df2_prep(df, cb, df.a_fh, df.n_ff, B)
		q35_df2_mm(df, cb, L.ffn_down, df.a_op, B)
		core.cmd_barrier(cb)
		q35_df2_conv(df, cb, df.a_op, df.a_xn, L.ffn_conv_base, B, 1)
		core.cmd_dispatch(cb, c, df.p_gops, (B * df.n_embd + 255) / 256, 1, 1, padd[:])
		core.cmd_barrier(cb)
	}

	// Final norm + selector_hidden gates (all B rows) + shared target output.weight head on rows 1..B-1.
	q35_df2_rmsnorm(df, cb, df.a_x, df.a_xn, df.output_norm, B)
	q35_df2_prep(df, cb, df.a_xn, df.n_embd, B)
	q35_df2_mm(df, cb, df.sel_hidden, df.a_gate, B)
	core.cmd_barrier(cb)
	M_lm := B - 1
	core.gemm_mat_prep(m.gemm, cb, m.output, df.a_xn + df.n_embd, df.a_xq, df.a_xd, df.a_xs, M_lm)
	core.gemm_mat(m.gemm, cb, m.output, df.a_xn + df.n_embd, df.a_xq, df.a_xd, df.a_xs, df.a_logits, M_lm)
	core.cmd_barrier(cb)

	gate_bytes := vk.DeviceSize(B * df.selector_rank * 4)
	cg := vk.BufferCopy{srcOffset = vk.DeviceSize(df.a_gate * 4), dstOffset = 0, size = gate_bytes}
	cl := vk.BufferCopy{srcOffset = vk.DeviceSize(df.a_logits * 4), dstOffset = gate_bytes, size = vk.DeviceSize(M_lm * m.n_vocab * 4)}
	vk.CmdCopyBuffer(cb, df.acts.buf, df.io.buf, 1, &cg)
	vk.CmdCopyBuffer(cb, df.acts.buf, df.io.buf, 1, &cl)
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	core.cmd_end(cb)
	td0 := time.tick_now()
	core.submit_wait(c, cb)
	td_gpu := time.duration_milliseconds(time.tick_since(td0))
	td1 := time.tick_now()

	// CPU selector walk: per row top-K of the draft logits, scored with successor . (predecessor * gate) rank-R bias.
	R, K := int(df.selector_rank), int(df.selector_top_k)
	gates := slice.reinterpret([]f32, df.io.mapped[:int(B) * R * 4])
	logits := slice.reinterpret([]f32, df.io.mapped[int(gate_bytes):int(gate_bytes) + int(M_lm) * V * 4])
	prev_vec := make([]f32, R, context.temp_allocator)
	next_vec := make([]f32, R, context.temp_allocator)
	cond := make([]f32, R, context.temp_allocator)
	cand_ids := make([]i32, K, context.temp_allocator)
	cand_vals := make([]f32, K, context.temp_allocator)
	scores := make([]f32, K, context.temp_allocator)

	prev_tok := anchor_tok
	for pos in 1 ..< int(B) {
		lrow := logits[(pos - 1) * V:pos * V]
		for k in 0 ..< K {cand_ids[k] = 0; cand_vals[k] = -1e30}
		min_k := 0
		min_v: f32 = -1e30
		for v in 0 ..< V {
			if lrow[v] > min_v {
				cand_ids[min_k], cand_vals[min_k] = i32(v), lrow[v]
				min_v, min_k = cand_vals[0], 0
				for k in 1 ..< K do if cand_vals[k] < min_v {min_v, min_k = cand_vals[k], k}
			}
		}
		q35_dq8_row(df.h_sel_prev, int(prev_tok), R, prev_vec)
		grow := gates[pos * R:(pos + 1) * R]
		for j in 0 ..< R do cond[j] = prev_vec[j] * grow[j]
		best_k := 0
		best_s: f32 = -1e30
		for k in 0 ..< K {
			q35_dq8_row(df.h_sel_next, int(cand_ids[k]), R, next_vec)
			dot: f32 = 0
			for j in 0 ..< R do dot += next_vec[j] * cond[j]
			scores[k] = cand_vals[k] + dot
			if scores[k] > best_s {best_s, best_k = scores[k], k}
		}
		if df.p_min > 0 {
			se: f64 = 0
			for k in 0 ..< K do se += math.exp(f64(scores[k] - best_s))
			if 1.0 / se < f64(df.p_min) do break
		}
		out_draft[n_out] = cand_ids[best_k]
		n_out += 1
		prev_tok = cand_ids[best_k]
	}
	if os.get_env("GOJO_MUSE_PROF", context.temp_allocator) != "" {
		fmt.eprintfln("  [draft B=%d] gpu=%.2f ms cpu_sel=%.2f ms", B, td_gpu, time.duration_milliseconds(time.tick_since(td1)))
	}
	return n_out
}

// Greedy speculative decode: draft block -> single verify forward of [tok, drafts...] in pending-commit GDN mode -> accept the
// matching prefix. n_commit = 0 on the first verify, then 1 + n_matched (replay the accepted tokens); KV rolls back via pos.
// Prefill uses direct mode (n_commit = Q35_DIRECT). Prints comma-separated token ids on stdout.
qwen35_dflash2_generate :: proc(m: ^Qwen35Model, a: core.Args, prompt: []i32) {
	df: Qwen35DFlash2
	if !qwen35_dflash2_load(&df, m, a.draft_model, a.draft_p_min) do return
	defer qwen35_dflash2_destroy(&df)
	qwen35_enable_taps(m, df.target_layers[:])
	tgt := q35_df2_target(m)

	t0 := time.tick_now()
	tok: i32 = 0
	for off := 0; off < len(prompt); off += int(m.ubatch) {
		end := min(off + int(m.ubatch), len(prompt))
		tok = qwen35_forward_tokens(m, prompt[off:end])[0]
		qwen35_dflash2_inject(&df, &tgt, end - off)
	}
	pf_ms := time.duration_milliseconds(time.tick_since(t0))

	out_toks: [dynamic]i32
	defer delete(out_toks)
	append(&out_toks, tok)
	draft_buf := make([]i32, df.block_size)
	verify_buf := make([]i32, df.block_size)
	defer delete(draft_buf)
	defer delete(verify_buf)

	t1 := time.tick_now()
	n_cycles, tot_prop, tot_acc, pending_inj := 0, 0, 0, 0
	n_commit: u32 = 0 // first verify: nothing pending (prefill committed the state directly)
	draft_ms, verify_ms: f64
	for len(out_toks) < a.n_gen {
		free_all(context.temp_allocator)
		td0 := time.tick_now()
		k := qwen35_dflash2_inject_and_draft(&df, &tgt, pending_inj, tok, draft_buf[:])
		draft_ms += time.duration_milliseconds(time.tick_since(td0))
		rem := a.n_gen - len(out_toks)
		if a.draft > 0 && k > a.draft do k = a.draft
		if k > rem - 1 do k = max(rem - 1, 0)

		verify_buf[0] = tok
		for i in 0 ..< k do verify_buf[1 + i] = draft_buf[i]
		pos_before := m.pos
		tv0 := time.tick_now()
		vpreds := qwen35_forward_tokens(m, verify_buf[:1 + k], true, n_commit)
		verify_ms += time.duration_milliseconds(time.tick_since(tv0))

		n_matched := 0
		next_tok: i32 = 0
		for i in 0 ..< k {
			if vpreds[i] != draft_buf[i] {next_tok = vpreds[i]; break}
			n_matched += 1
		}
		if n_matched == k do next_tok = vpreds[k]

		m.pos = pos_before + u32(1 + n_matched) // exact KV rollback
		n_commit = u32(1 + n_matched) // GDN / conv rollback: replay these on the next verify
		pending_inj = 1 + n_matched
		for i in 0 ..< n_matched do append(&out_toks, draft_buf[i])
		if len(out_toks) < a.n_gen {
			tok = next_tok
			append(&out_toks, tok)
		}
		n_cycles += 1
		tot_prop += k
		tot_acc += n_matched
	}
	gen_ms := time.duration_milliseconds(time.tick_since(t1))
	n_gen := max(len(out_toks) - 1, 1)
	fmt.eprintfln("qwen35+dflash2: prefill %d tok in %.1f ms (%.1f t/s) | gen %d tok in %.1f ms (%.2f t/s) | %.2f tok/cyc (%d/%d acc) | draft=%.1f ms/cyc verify=%.1f ms/cyc",
		len(prompt), pf_ms, f64(len(prompt)) * 1000.0 / max(pf_ms, 0.001), len(out_toks), gen_ms, f64(n_gen) * 1000.0 / max(gen_ms, 0.001),
		f64(n_gen) / f64(max(n_cycles, 1)), tot_acc, tot_prop, draft_ms / f64(max(n_cycles, 1)), verify_ms / f64(max(n_cycles, 1)))
	for id, i in out_toks {
		if i > 0 do fmt.print(",")
		fmt.print(id)
	}
	fmt.println()
}
