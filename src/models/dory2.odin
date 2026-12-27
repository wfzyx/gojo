package gojo_models

// Specialized GPU-resident Vulkan backend for NVIDIA Nemotron-Labs Dory2.0 (arch = "dory2").
// Hybrid Householder Gated Delta Product (M) + NoPE Full Attention (*) + ReLU^2 MLP (-) with looped recurrence.
// Loop conditioning vectors are constant for a given num_loops and are precomputed once on CPU at load time.

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:time"
import vk "vendor:vulkan"
import core "../core"

SPV_DORY2_OPS      :: #load("../../build/shaders/dory2_ops.spv")
SPV_DORY2_GDP_CONV :: #load("../../build/shaders/dory2_gdp_conv.spv")
SPV_DORY2_GDP      :: #load("../../build/shaders/dory2_gdp.spv")

foreign import dory2_cpu "../../build/libgeneric_cpu.a"
@(default_calling_convention = "c")
foreign dory2_cpu {
	gen_cpu_matmul :: proc(ty, M, N, K: u32, W: [^]u8, X: [^]f32, bias: [^]f32, Y: [^]f32, n_threads: i32) ---
}

D2PhysGPU :: struct {
	kind:                     u8, // 'M', '*', '-'
	attn_norm:                u32,
	// '-'
	ffn_up, ffn_down:         core.GenMat,
	// '*'
	wq, wk, wv, wo:           core.GenMat,
	// 'M'
	wz:                       core.GenMat,
	ssm_alpha, ssm_beta:      core.GenMat,
	ssm_a, ssm_dt, conv_w:    u32,
	ssm_norm:                 u32,
	ssm_out:                  core.GenMat,
	// loop adapter (physical layers >= n_in, rank > 0)
	ad_up, ad_down:           core.GenMat,
}

D2VirtGPU :: struct {
	phys:                     int,
	cond:                     int, // index into loop k, -1 = unconditioned
	scale, beta, gate:        u32, // f32 offsets in weights (1+gamma, beta, 1+gate)
	ad_gate:                  u32,
	k_off, v_off:             u32, // '*' f16 offsets in kvbuf
	conv_state, gdp_state:    u32, // 'M' f32 offsets in acts
}

D2Act :: struct {
	x, input_h, state, loop_in, xn, op, tmp: u32,
	big, aq, ak, av, amid:                   u32,
	gq, gk, gv, gz, cvo, galpha, gbeta, gout: u32,
	adp, logits, argmax:                     u32,
	xq, xd, xs, total:                       u32,
}

Dory2Model :: struct {
	ctx:                                    ^core.VkCtx,
	gguf:                                   core.GGUF_File,
	n_embd, n_head, n_kv, hd, n_ff:         u32,
	n_in, n_rec, n_out, n_loops, max_loops: u32,
	n_cond, rank, hh, conv_k:               u32,
	hv, hk, sk, sv, inner:                  u32,
	n_vocab, n_ctx, ubatch:                 u32,
	input_mixing:                           bool,
	eps:                                    f32,
	pattern:                                string,
	tok_embd, output, state_update:         core.GenMat,
	entry_norm, state_alpha, output_norm:   u32,
	state_update_bias:                      u32,
	e_scale, e_beta, e_mix, e_gate:         []u32, // per loop k
	phys:                                   []D2PhysGPU,
	virt:                                   []D2VirtGPU,
	fw:                                     core.FreeWeights,
	engram:                                 core.EngramSidecar,
	weights, acts, kvbuf, params, io:       core.Buffer,
	snap:                                   core.SnapBuf, // serve prefix checkpoint: conv + GDP state of every 'M' layer
	snap_eng:                               int,          // engram seq_toks length at the checkpoint
	w_chunks:                               [dynamic]core.Buffer,
	act:                                    D2Act,
	p_mv, p_ops, p_attn, p_dops:            core.Pipeline,
	p_d2ops, p_gconv, p_gdp:                core.Pipeline,
	gemm:                                   core.GemmCtx,
	work_cb:                                vk.CommandBuffer,
	pos:                                    u32,
}

@(private = "file")
d2g_softplus :: #force_inline proc(x: f32) -> f32 {
	return x > 20 ? x : f32(math.ln(1 + math.exp(f64(x))))
}

@(private = "file")
d2g_silu :: #force_inline proc(x: f32) -> f32 {
	return x / (1.0 + f32(math.exp(-f64(x))))
}

@(private = "file")
d2g_tn :: proc(p: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", p, s)}

@(private = "file")
d2g_pk_slice :: proc(p: ^core.Packer, data: []f32, dry: bool) -> u32 {
	off := core.pk_alloc(p, len(data) * 4)
	if dry do return u32(off / 4)
	dst := slice.reinterpret([]f32, core.uploader_alloc(p.ctx, &p.up, p.dst, off, len(data) * 4))
	copy(dst, data)
	return u32(off / 4)
}

@(private = "file")
d2g_pk_f32 :: proc(p: ^core.Packer, t: ^core.GGUF_Tensor, dry: bool, softplus := false) -> u32 {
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
	case: fmt.panicf("dory2: unsupported f32-side tensor type %v (%s)", t.type, t.name)
	}
	if softplus do for &v in dst do v = d2g_softplus(v)
	return u32(off / 4)
}

@(private = "file")
d2g_cpu_lin :: proc(g: ^core.GGUF_File, w_name, b_name: string, x: []f32, add_one := false) -> []f32 {
	wt := core.gguf_tensor(g, w_name)
	K, N := u32(wt.dims[0]), u32(wt.dims[1])
	var_b: [^]f32 = nil
	b_buf: []f32
	if b_name != "" {
		bt := core.gguf_tensor(g, b_name)
		b_buf = core.gen_tensor_to_f32(bt)
		var_b = raw_data(b_buf)
	}
	defer if b_buf != nil do delete(b_buf)
	out := make([]f32, N)
	gen_cpu_matmul(u32(wt.type), 1, N, K, raw_data(wt.data), raw_data(x), var_b, raw_data(out), 1)
	if add_one do for &v in out do v += 1
	return out
}

@(private = "file")
d2g_cond_vec :: proc(g: ^core.GGUF_File, n_cond: int, progress, budget: f32) -> []f32 {
	half := n_cond / 2
	inp := make([]f32, 2 * n_cond)
	defer delete(inp)
	ln100 := f32(math.ln(f64(100)))
	embed :: proc(dst: []f32, half: int, v, ln100: f32) {
		for i in 0 ..< half {
			freq := f32(math.exp(f64(f32(i) * (-ln100 / f32(half)))))
			a := freq * (100 * v)
			dst[i] = f32(math.cos(f64(a)))
			dst[half + i] = f32(math.sin(f64(a)))
		}
	}
	embed(inp[:n_cond], half, progress, ln100)
	embed(inp[n_cond:], half, budget, ln100)
	h := d2g_cpu_lin(g, "loop_cond_up.weight", "loop_cond_up.bias", inp)
	defer delete(h)
	for &v in h do v = d2g_silu(v)
	return d2g_cpu_lin(g, "loop_cond_down.weight", "loop_cond_down.bias", h)
}

@(private = "file")
d2g_pack_side :: proc(m: ^Dory2Model, p: ^core.Packer, dry: bool,
	e_sc, e_bt, e_mx, e_gt: [][]f32,
	v_sc, v_bt, v_gt, v_ad: [][]f32) {
	g := &m.gguf
	m.entry_norm = d2g_pk_f32(p, core.gguf_tensor(g, "loop_entry_norm.weight"), dry)
	m.state_alpha = d2g_pk_f32(p, core.gguf_tensor(g, "state_alpha.weight"), dry, softplus = true)
	m.state_update_bias = d2g_pk_f32(p, core.gguf_tensor(g, "state_update.bias"), dry)
	m.output_norm = d2g_pk_f32(p, core.gguf_tensor(g, "output_norm.weight"), dry)

	for k in 0 ..< int(m.n_loops) {
		m.e_scale[k] = d2g_pk_slice(p, e_sc[k], dry)
		m.e_beta[k] = d2g_pk_slice(p, e_bt[k], dry)
		if m.input_mixing do m.e_mix[k] = d2g_pk_slice(p, e_mx[k], dry)
		m.e_gate[k] = d2g_pk_slice(p, e_gt[k], dry)
	}
	for i in 0 ..< len(m.phys) {
		L := &m.phys[i]
		L.attn_norm = d2g_pk_f32(p, core.gguf_tensor(g, d2g_tn(i, "attn_norm.weight")), dry)
		if L.kind == 'M' {
			L.ssm_a = d2g_pk_f32(p, core.gguf_tensor(g, d2g_tn(i, "ssm_a")), dry)
			L.ssm_dt = d2g_pk_f32(p, core.gguf_tensor(g, d2g_tn(i, "ssm_dt.bias")), dry)
			L.conv_w = d2g_pk_f32(p, core.gguf_tensor(g, d2g_tn(i, "ssm_conv1d.weight")), dry)
			L.ssm_norm = d2g_pk_f32(p, core.gguf_tensor(g, d2g_tn(i, "ssm_norm.weight")), dry)
		}
	}
	for il in 0 ..< len(m.virt) {
		V := &m.virt[il]
		if V.cond < 0 do continue
		V.scale = d2g_pk_slice(p, v_sc[il], dry)
		V.beta = d2g_pk_slice(p, v_bt[il], dry)
		V.gate = d2g_pk_slice(p, v_gt[il], dry)
		if m.rank > 0 do V.ad_gate = d2g_pk_slice(p, v_ad[il], dry)
	}
	core.freeweights_pack(&m.fw, p, dry)
	if !dry do core.uploader_flush(m.ctx, &p.up)
}

@(private = "file")
d2g_pack_chunks :: proc(m: ^Dory2Model, up: ^core.Uploader) -> int {
	g := &m.gguf
	Item :: struct {dst: ^core.GenMat, t: ^core.GGUF_Tensor, off: int, bias_off: u32}
	items := make([dynamic]Item, 0, 4 + len(m.phys) * 10)
	defer delete(items)
	add :: proc(items: ^[dynamic]Item, g: ^core.GGUF_File, dst: ^core.GenMat, name: string, bias_off: u32 = 0xFFFFFFFF) {
		append(items, Item{dst, core.gguf_tensor(g, name), 0, bias_off})
	}
	add(&items, g, &m.tok_embd, "token_embd.weight")
	out_t := core.gen_opt_t(g, "output.weight")
	if out_t != nil do add(&items, g, &m.output, "output.weight")
	add(&items, g, &m.state_update, "state_update.weight", m.state_update_bias)
	for i in 0 ..< len(m.phys) {
		L := &m.phys[i]
		if i >= int(m.n_in) && m.rank > 0 {
			add(&items, g, &L.ad_down, d2g_tn(i, "loop_adapter_down.weight"))
			add(&items, g, &L.ad_up, d2g_tn(i, "loop_adapter_up.weight"))
		}
		switch L.kind {
		case '-':
			add(&items, g, &L.ffn_up, d2g_tn(i, "ffn_up.weight"))
			add(&items, g, &L.ffn_down, d2g_tn(i, "ffn_down.weight"))
		case '*':
			add(&items, g, &L.wq, d2g_tn(i, "attn_q.weight"))
			add(&items, g, &L.wk, d2g_tn(i, "attn_k.weight"))
			add(&items, g, &L.wv, d2g_tn(i, "attn_v.weight"))
			add(&items, g, &L.wo, d2g_tn(i, "attn_output.weight"))
		case 'M':
			add(&items, g, &L.wq, d2g_tn(i, "attn_q.weight"))
			add(&items, g, &L.wk, d2g_tn(i, "attn_k.weight"))
			add(&items, g, &L.wv, d2g_tn(i, "attn_v.weight"))
			add(&items, g, &L.wz, d2g_tn(i, "attn_gate.weight"))
			add(&items, g, &L.ssm_alpha, d2g_tn(i, "ssm_alpha.weight"))
			add(&items, g, &L.ssm_beta, d2g_tn(i, "ssm_beta.weight"))
			add(&items, g, &L.ssm_out, d2g_tn(i, "ssm_out.weight"))
		}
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
			items[k].dst^ = core.GenMat{
				type = t.type, K = u32(t.dims[0]), N = u32(t.dims[1]),
				byte_off = bda + u64(items[k].off), bias_off = items[k].bias_off,
			}
			for o := 0; o < len(t.data); o += 32 << 20 {
				n := min(32 << 20, len(t.data) - o)
				copy(core.uploader_alloc(m.ctx, up, chunk, items[k].off + o, n), t.data[o:][:n])
			}
		}
		core.uploader_flush(m.ctx, up)
		total += sz
		i = j
	}
	if out_t == nil do m.output = m.tok_embd
	return total
}

dory2_load :: proc(m: ^Dory2Model, ctx: ^core.VkCtx, path: string, n_ctx, ubatch: u32) -> bool {
	m.ctx = ctx
	ok: bool
	m.gguf, ok = core.gguf_open(path)
	if !ok do return false
	g := &m.gguf
	ak :: proc(k: string) -> string {return fmt.tprintf("dory2.%s", k)}

	m.n_embd = u32(core.gguf_u(g, ak("embedding_length")))
	m.n_head = u32(core.gguf_u(g, ak("attention.head_count")))
	m.n_kv = u32(core.gguf_u(g, ak("attention.head_count_kv")))
	m.hd = u32(core.gguf_u(g, ak("attention.key_length")))
	m.n_ff = u32(core.gguf_u(g, ak("feed_forward_length")))
	m.eps = f32(core.gguf_f(g, ak("attention.layer_norm_rms_epsilon")))
	m.n_in = u32(core.gguf_u(g, ak("input_layer_count")))
	m.n_rec = u32(core.gguf_u(g, ak("recurrent_layer_count")))
	m.n_out = u32(core.gguf_u(g, ak("output_layer_count")))
	m.n_loops = u32(core.gguf_u(g, ak("num_loops")))
	m.max_loops = u32(core.gguf_u(g, ak("loop_conditioning.max_loops")))
	m.n_cond = u32(core.gguf_u(g, ak("loop_conditioning.hidden_size")))
	m.rank = u32(core.gguf_u(g, ak("loop_adapter_rank")))
	m.input_mixing = g.kv[ak("loop_input_mixing")].(bool)
	m.conv_k = u32(core.gguf_u(g, ak("ssm.conv_kernel")))
	m.inner = u32(core.gguf_u(g, ak("ssm.inner_size")))
	m.sk = u32(core.gguf_u(g, ak("ssm.state_size")))
	m.hv = u32(core.gguf_u(g, ak("ssm.time_step_rank")))
	m.hk = u32(core.gguf_u(g, ak("ssm.group_count")))
	m.hh = u32(core.gguf_u(g, ak("ssm.householder_count")))
	m.sv = m.inner / m.hv
	m.pattern = g.kv[ak("layer_pattern")].(string)
	mode := g.kv[ak("recurrent_kv_cache_mode")].(string)
	n_phys := m.n_in + m.n_rec + m.n_out
	if len(m.pattern) != int(n_phys) || mode != "per_loop" || m.sk != 64 || m.sv != 32 || m.conv_k != 4 || m.hv % m.hk != 0 {
		fmt.eprintfln("dory2: unsupported model config (pattern=%d, mode=%s, sk=%d, sv=%d, conv_k=%d)", len(m.pattern), mode, m.sk, m.sv, m.conv_k)
		return false
	}
	m.n_vocab = u32(core.gguf_tensor(g, "token_embd.weight").dims[1])
	m.n_ctx = n_ctx
	m.ubatch = min(ubatch, 64)

	m.phys = make([]D2PhysGPU, n_phys)
	for i in 0 ..< int(n_phys) do m.phys[i].kind = m.pattern[i]

	n_virt := int(m.n_in + m.n_rec * m.n_loops + m.n_out)
	m.virt = make([]D2VirtGPU, n_virt)
	il := 0
	for i in 0 ..< int(m.n_in) {m.virt[il].phys = i; m.virt[il].cond = -1; il += 1}
	for k in 0 ..< int(m.n_loops) {
		for i in 0 ..< int(m.n_rec) {m.virt[il].phys = int(m.n_in) + i; m.virt[il].cond = k; il += 1}
	}
	for i in 0 ..< int(m.n_out) {m.virt[il].phys = int(m.n_in + m.n_rec) + i; m.virt[il].cond = int(m.n_loops) - 1; il += 1}

	core.freeweights_init(&m.fw, path, g, "dory2", m.n_embd, u32(n_virt))

	// Precompute constant loop conditioning vectors on CPU once.
	budget := f32(min(m.n_loops, m.max_loops)) / f32(m.max_loops)
	conds := make([][]f32, m.n_loops)
	e_sc := make([][]f32, m.n_loops)
	e_bt := make([][]f32, m.n_loops)
	e_mx := make([][]f32, m.n_loops)
	e_gt := make([][]f32, m.n_loops)
	m.e_scale = make([]u32, m.n_loops)
	m.e_beta = make([]u32, m.n_loops)
	m.e_mix = make([]u32, m.n_loops)
	m.e_gate = make([]u32, m.n_loops)
	for k in 0 ..< int(m.n_loops) {
		conds[k] = d2g_cond_vec(g, int(m.n_cond), f32(k + 1) / f32(m.n_loops), budget)
		c := conds[k]
		e_sc[k] = d2g_cpu_lin(g, "loop_entry_gamma.weight", "loop_entry_gamma.bias", c, add_one = true)
		e_bt[k] = d2g_cpu_lin(g, "loop_entry_beta.weight", "loop_entry_beta.bias", c)
		if m.input_mixing do e_mx[k] = d2g_cpu_lin(g, "loop_input_mix.weight", "loop_input_mix.bias", c)
		e_gt[k] = d2g_cpu_lin(g, "loop_exit_gate.weight", "loop_exit_gate.bias", c, add_one = (k == 0))
	}
	v_sc := make([][]f32, n_virt)
	v_bt := make([][]f32, n_virt)
	v_gt := make([][]f32, n_virt)
	v_ad := make([][]f32, n_virt)
	for v_i in 0 ..< n_virt {
		V := &m.virt[v_i]
		if V.cond < 0 do continue
		c := conds[V.cond]
		p_i := V.phys
		v_sc[v_i] = d2g_cpu_lin(g, d2g_tn(p_i, "loop_gamma.weight"), d2g_tn(p_i, "loop_gamma.bias"), c, add_one = true)
		v_bt[v_i] = d2g_cpu_lin(g, d2g_tn(p_i, "loop_beta.weight"), d2g_tn(p_i, "loop_beta.bias"), c)
		v_gt[v_i] = d2g_cpu_lin(g, d2g_tn(p_i, "loop_gate.weight"), d2g_tn(p_i, "loop_gate.bias"), c, add_one = true)
		if m.rank > 0 do v_ad[v_i] = d2g_cpu_lin(g, d2g_tn(p_i, "loop_adapter_gate.weight"), d2g_tn(p_i, "loop_adapter_gate.bias"), c)
	}
	defer {
		for s in conds do delete(s)
		delete(conds)
		for s in e_sc do delete(s); delete(e_sc)
		for s in e_bt do delete(s); delete(e_bt)
		for s in e_mx do delete(s); delete(e_mx)
		for s in e_gt do delete(s); delete(e_gt)
		for s in v_sc do delete(s); delete(v_sc)
		for s in v_bt do delete(s); delete(v_bt)
		for s in v_gt do delete(s); delete(v_gt)
		for s in v_ad do delete(s); delete(v_ad)
	}

	// Upload side F32 tensors into `weights`, quantized matrices into BDA chunks.
	t0 := time.now()
	p := core.Packer{ctx = ctx, dst = &m.weights}
	d2g_pack_side(m, &p, true, e_sc, e_bt, e_mx, e_gt, v_sc, v_bt, v_gt, v_ad)
	nsize := core.align_up(p.off, 256)
	m.weights = core.buffer_create(ctx, max(nsize, 256), .Device, bda = true)
	p.off = 0
	core.uploader_init(ctx, &p.up, 64 << 20)
	d2g_pack_side(m, &p, false, e_sc, e_bt, e_mx, e_gt, v_sc, v_bt, v_gt, v_ad)
	qsize := d2g_pack_chunks(m, &p.up)
	core.uploader_destroy(ctx, &p.up)
	core.gguf_close(&m.gguf)

	// KV cache (f16, per virtual '*' layer)
	kvo: u32 = 0
	n_kv_layers := 0
	for &V in m.virt {
		if m.phys[V.phys].kind != '*' do continue
		V.k_off = kvo; kvo += n_ctx * m.n_kv * m.hd
		V.v_off = kvo; kvo += n_ctx * m.n_kv * m.hd
		n_kv_layers += 1
	}
	m.kvbuf = core.buffer_create(ctx, max(int(kvo) * 2, 256), .Device)

	// Activations + per-virtual-'M'-layer conv/GDP states
	M := m.ubatch
	D := m.n_embd
	kd := m.hk * m.sk
	vd := m.hv * m.sv
	cd := m.hh * vd + (m.hh + 1) * kd
	a := &m.act
	o: u32 = 0
	A :: proc(o: ^u32, n: u32) -> u32 {r := o^; o^ += (n + 63) &~ 63; return r}
	a.x = A(&o, M * D)
	a.input_h = A(&o, M * D)
	a.state = A(&o, M * D)
	a.loop_in = A(&o, M * D)
	a.xn = A(&o, M * D)
	a.op = A(&o, M * D)
	a.tmp = A(&o, M * D)
	a.big = A(&o, M * m.n_ff)
	a.aq = A(&o, M * m.n_head * m.hd)
	a.ak = A(&o, M * m.n_kv * m.hd)
	a.av = A(&o, M * m.n_kv * m.hd)
	a.amid = A(&o, M * m.n_head * m.hd)
	a.gq = A(&o, M * kd)
	a.gk = A(&o, M * m.hh * kd)
	a.gv = A(&o, M * m.hh * vd)
	a.gz = A(&o, M * vd)
	a.cvo = A(&o, M * cd)
	a.galpha = A(&o, M * m.hv)
	a.gbeta = A(&o, M * m.hh * m.hv)
	a.gout = A(&o, M * vd)
	a.adp = A(&o, M * max(m.rank, 1))
	a.logits = A(&o, M * m.n_vocab)
	a.argmax = A(&o, M * 128)
	max_k := max(m.n_ff, max(D, vd))
	a.xq = A(&o, M * (max_k / 4))
	a.xd = A(&o, M * (max_k / 32))
	a.xs = A(&o, M * (max_k / 32))
	for &V in m.virt {
		if m.phys[V.phys].kind != 'M' do continue
		V.conv_state = A(&o, cd * (m.conv_k - 1))
		V.gdp_state = A(&o, m.hv * m.sv * m.sk)
	}
	a.total = o

	m.acts = core.buffer_create(ctx, int(o) * 4, .Device)
	m.params = core.buffer_create(ctx, 16 + int(M) * 4 + 256, .Device_Host)
	m.io = core.buffer_create(ctx, int(M * m.n_vocab) * 4, .Host)
	core.vk_bind_buffers(ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})

	m.p_mv = core.pipeline_create(ctx, "d2_mv", core.SPV_GEN_MV)
	m.p_ops = core.pipeline_create(ctx, "d2_gops", core.SPV_GEN_OPS)
	m.p_attn = core.pipeline_create(ctx, "d2_attn", core.SPV_GEN_ATTN)
	m.p_dops = core.pipeline_create(ctx, "d2_dops", core.SPV_DFLASH_OPS)
	m.p_d2ops = core.pipeline_create(ctx, "dory2_ops", SPV_DORY2_OPS)
	m.p_gconv = core.pipeline_create(ctx, "dory2_gdp_conv", SPV_DORY2_GDP_CONV)
	m.p_gdp = core.pipeline_create(ctx, "dory2_gdp", SPV_DORY2_GDP)
	core.freeweights_pipeline(&m.fw, ctx)
	core.engram_maybe_init(&m.engram, ctx, path, m.n_embd, ubatch)
	core.gemm_init(&m.gemm, ctx, want_q4k = true, want_q8 = false, want_multi = true)
	m.work_cb = core.cmd_alloc(ctx)
	dory2_reset(m)

	fmt.eprintfln("dory2: %d phys / %d virt layers (%d in + %d rec x%d + %d out), %d KV caches, d=%d V=%d | %.1f MiB VRAM (%d chunks) in %.2fs | gemm=%s",
		n_phys, n_virt, m.n_in, m.n_rec, m.n_loops, m.n_out, n_kv_layers, D, m.n_vocab,
		f64(nsize + qsize) / (1 << 20), len(m.w_chunks), time.duration_seconds(time.since(t0)),
		core.gemm_q4k_name(&m.gemm))
	return true
}

// Serve prefix checkpoint. Attention KV ('*' layers) is flat per absolute position, so only the recurrent conv / GDP state
// is copied; the engram history is a token prefix and is truncated on restore.
dory2_snap_save :: proc(m: ^Dory2Model) -> bool {
	if len(m.snap.regions) == 0 {
		kd := m.hk * m.sk
		vd := m.hv * m.sv
		cd := m.hh * vd + (m.hh + 1) * kd
		for V in m.virt {
			if m.phys[V.phys].kind != 'M' do continue
			core.snap_add_acts(&m.snap, V.conv_state, cd * (m.conv_k - 1))
			core.snap_add_acts(&m.snap, V.gdp_state, m.hv * m.sv * m.sk)
		}
	}
	m.snap_eng = len(m.engram.seq_toks)
	return core.snap_save_regions(m.ctx, m.work_cb, &m.snap, &m.acts, &m.kvbuf, m.pos)
}

dory2_snap_restore :: proc(m: ^Dory2Model) -> bool {
	pos, ok := core.snap_restore_regions(m.ctx, m.work_cb, &m.snap, &m.acts, &m.kvbuf)
	if !ok do return false
	m.pos = pos
	if m.engram.enabled && len(m.engram.seq_toks) >= m.snap_eng do resize(&m.engram.seq_toks, m.snap_eng)
	return true
}

dory2_reset :: proc(m: ^Dory2Model) {
	core.snap_invalidate(&m.snap)
	core.engram_reset(&m.engram)
	m.pos = 0
	cb := m.work_cb
	core.cmd_begin(m.ctx, cb, true)
	vk.CmdFillBuffer(cb, m.acts.buf, 0, vk.DeviceSize(m.acts.size), 0)
	vk.CmdFillBuffer(cb, m.kvbuf.buf, 0, vk.DeviceSize(m.kvbuf.size), 0)
	core.cmd_end(cb)
	core.submit_wait(m.ctx, cb)
}

dory2_destroy :: proc(m: ^Dory2Model) {
	core.snap_destroy(m.ctx, &m.snap)
	core.engram_destroy(&m.engram)
	core.buffer_destroy(m.ctx, &m.weights)
	for &ch in m.w_chunks do core.buffer_destroy(m.ctx, &ch)
	delete(m.w_chunks)
	core.buffer_destroy(m.ctx, &m.acts)
	core.buffer_destroy(m.ctx, &m.kvbuf)
	core.buffer_destroy(m.ctx, &m.params)
	core.buffer_destroy(m.ctx, &m.io)
	delete(m.phys)
	delete(m.virt)
	delete(m.e_scale)
	delete(m.e_beta)
	delete(m.e_mix)
	delete(m.e_gate)
}

@(private = "file")
d2g_rmsnorm :: proc(m: ^Dory2Model, cb: vk.CommandBuffer, x_off, y_off, w_off, M: u32) {
	pc := [12]u32{0, x_off, 0, y_off, w_off, 0xFFFFFFFF, m.n_embd, 0, 0, 0, core.f32w(m.eps), 0}
	core.cmd_dispatch(cb, m.ctx, m.p_ops, 1, M, 1, pc[:])
	core.cmd_barrier(cb)
}

@(private = "file")
d2g_op :: proc(m: ^Dory2Model, cb: vk.CommandBuffer, op, a_off, b_off, c_off, w0, w1, w2, D, M, gx, gy: u32, kv0: u32 = 0, kv1: u32 = 0, eps: f32 = 0, flag: u32 = 0) {
	pc := [14]u32{op, a_off, b_off, c_off, w0, w1, w2, 0, D, M, kv0, kv1, core.f32w(eps), flag}
	core.cmd_dispatch(cb, m.ctx, m.p_d2ops, gx, gy, 1, pc[:])
	core.cmd_barrier(cb)
}

@(private = "file")
d2g_mm :: proc(m: ^Dory2Model, cb: vk.CommandBuffer, W: core.GenMat, x_off, y_off, M: u32, prep := true) {
	a := &m.act
	if prep && W.type == .Q4_K do core.gemm_q4k_prep(&m.gemm, cb, x_off, a.xq, a.xd, a.xs, W.K, M)
	core.gemm_mat(&m.gemm, cb, W, x_off, a.xq, a.xd, a.xs, y_off, M)
}

@(private = "file")
d2g_layer :: proc(m: ^Dory2Model, cb: vk.CommandBuffer, il: int, M: u32) {
	a := &m.act
	V := &m.virt[il]
	L := &m.phys[V.phys]
	D := m.n_embd
	gxD := (D + 255) / 256

	d2g_rmsnorm(m, cb, a.x, a.xn, L.attn_norm, M)
	if V.cond >= 0 {
		// scale & shift: xn = xn * scale + beta
		d2g_op(m, cb, 0, a.xn, 0, a.xn, V.scale, V.beta, 0, D, M, gxD, M)
		if m.rank > 0 {
			d2g_mm(m, cb, L.ad_down, a.xn, a.adp, M)
			core.cmd_barrier(cb)
			d2g_op(m, cb, 7, a.adp, 0, a.adp, V.ad_gate, 0, 0, m.rank, M, (m.rank + 255) / 256, M)
			d2g_mm(m, cb, L.ad_up, a.adp, a.tmp, M)
			core.cmd_barrier(cb)
			d2g_op(m, cb, 9, a.xn, a.tmp, a.xn, 0, 0, 0, M * D, 1, (M * D + 255) / 256, 1)
		}
	}

	switch L.kind {
	case '-':
		d2g_mm(m, cb, L.ffn_up, a.xn, a.big, M)
		core.cmd_barrier(cb)
		d2g_op(m, cb, 1, a.big, 0, a.big, 0, 0, 0, M * m.n_ff, 1, (M * m.n_ff + 255) / 256, 1)
		d2g_mm(m, cb, L.ffn_down, a.big, a.op, M)
		core.cmd_barrier(cb)
	case '*':
		kv_row := m.n_kv * m.hd
		qd := m.n_head * m.hd
		need_prep := L.wq.type == .Q4_K || L.wk.type == .Q4_K || L.wv.type == .Q4_K
		if need_prep do core.gemm_q4k_prep(&m.gemm, cb, a.xn, a.xq, a.xd, a.xs, D, M)
		d2g_mm(m, cb, L.wq, a.xn, a.aq, M, prep = false)
		d2g_mm(m, cb, L.wk, a.xn, a.ak, M, prep = false)
		d2g_mm(m, cb, L.wv, a.xn, a.av, M, prep = false)
		core.cmd_barrier(cb)
		d2g_op(m, cb, 5, a.ak, a.av, 0, 0, 0, 0, kv_row, M, (kv_row + 255) / 256, M, kv0 = V.k_off, kv1 = V.v_off)
		pa := [14]u32{a.aq, qd, V.k_off, V.v_off, a.amid, 0xFFFFFFFF, m.n_head, m.n_head, m.n_kv, m.hd, m.n_ctx, 0, core.f32w(1.0 / math.sqrt(f32(m.hd))), 0}
		core.cmd_dispatch(cb, m.ctx, m.p_attn, m.n_head, M, 1, pa[:])
		core.cmd_barrier(cb)
		d2g_mm(m, cb, L.wo, a.amid, a.op, M)
		core.cmd_barrier(cb)
	case 'M':
		kd := m.hk * m.sk
		vd := m.hv * m.sv
		cd := m.hh * vd + (m.hh + 1) * kd
		need_prep := L.wq.type == .Q4_K || L.wk.type == .Q4_K || L.wv.type == .Q4_K || L.wz.type == .Q4_K || L.ssm_alpha.type == .Q4_K || L.ssm_beta.type == .Q4_K
		if need_prep do core.gemm_q4k_prep(&m.gemm, cb, a.xn, a.xq, a.xd, a.xs, D, M)
		d2g_mm(m, cb, L.wq, a.xn, a.gq, M, prep = false)
		d2g_mm(m, cb, L.wk, a.xn, a.gk, M, prep = false)
		d2g_mm(m, cb, L.wv, a.xn, a.gv, M, prep = false)
		d2g_mm(m, cb, L.wz, a.xn, a.gz, M, prep = false)
		d2g_mm(m, cb, L.ssm_alpha, a.xn, a.galpha, M, prep = false)
		d2g_mm(m, cb, L.ssm_beta, a.xn, a.gbeta, M, prep = false)
		core.cmd_barrier(cb)

		pconv := [11]u32{a.gv, a.gk, a.gq, a.cvo, V.conv_state, L.conv_w, m.hh, kd, vd, cd, M}
		core.cmd_dispatch(cb, m.ctx, m.p_gconv, (cd + 255) / 256, 1, 1, pconv[:])
		core.cmd_barrier(cb)

		pgdp := [11]u32{a.cvo, a.galpha, a.gbeta, V.gdp_state, a.gout, L.ssm_a, L.ssm_dt, m.hh, m.hk, m.hv, M}
		core.cmd_dispatch(cb, m.ctx, m.p_gdp, m.hv, 1, 1, pgdp[:])
		core.cmd_barrier(cb)

		grp := vd / m.hk
		d2g_op(m, cb, 6, a.gout, a.gz, 0, L.ssm_norm, 0, 0, grp, vd, m.hk, M, eps = m.eps)
		d2g_mm(m, cb, L.ssm_out, a.gout, a.op, M)
		core.cmd_barrier(cb)
	}

	if V.cond >= 0 {
		d2g_op(m, cb, 2, a.x, a.op, a.x, V.gate, 0, 0, D, M, gxD, M)
	} else {
		d2g_op(m, cb, 9, a.x, a.op, a.x, 0, 0, 0, M * D, 1, (M * D + 255) / 256, 1)
	}
	core.freeweights_apply(&m.fw, cb, m.ctx, il, a.x, D, M)
}

dory2_forward :: proc(m: ^Dory2Model, toks: []i32, all_logits, gpu_argmax: bool) -> (logits: []f32, ids: []i32) {
	M := u32(len(toks))
	assert(M >= 1 && M <= m.ubatch)
	assert(m.pos + M <= m.n_ctx, "dory2: context overflow")

	hdr := slice.reinterpret([]u32, m.params.mapped[:16 + int(M) * 4])
	hdr[0] = m.pos; hdr[1] = M; hdr[2] = m.pos + M; hdr[3] = 0
	for i in 0 ..< int(M) do hdr[4 + i] = u32(toks[i])

	c := m.ctx
	a := &m.act
	D := m.n_embd
	V := m.n_vocab
	gxD := (D + 255) / 256
	gxMD := (M * D + 255) / 256
	cb := m.work_cb
	core.cmd_begin(c, cb, true)

	// Token embedding lookup
	ea := m.tok_embd.byte_off
	pe := [12]u32{u32(ea), u32(ea >> 32), u32(m.tok_embd.type), m.tok_embd.N, m.tok_embd.K, 0, a.x, 1, 0, 0, core.f32w(1.0), 0xFFFFFFFF}
	core.cmd_dispatch(cb, c, m.p_mv, 1, M, 1, pe[:])
	core.cmd_barrier(cb)

	core.engram_prepare(&m.engram, toks)
	il := 0
	for _ in 0 ..< int(m.n_in) {
		if m.engram.enabled && il == m.engram.inj_layer do core.engram_record_dump(&m.engram, cb, a.x, M, 0)
		d2g_layer(m, cb, il, M)
		if m.engram.enabled && il == m.engram.inj_layer {
			core.engram_record_dump(&m.engram, cb, a.x, M, 1)
			core.engram_record_inject(&m.engram, cb, a.x, M)
		}
		il += 1
	}
	d2g_op(m, cb, 8, a.x, 0, a.input_h, 0, 0, 0, M * D, 1, gxMD, 1)
	d2g_op(m, cb, 8, a.x, 0, a.state, 0, 0, 0, M * D, 1, gxMD, 1)

	for k in 0 ..< int(m.n_loops) {
		d2g_op(m, cb, 9, a.state, a.input_h, a.loop_in, 0, 0, 0, M * D, 1, gxMD, 1)
		d2g_op(m, cb, 8, a.loop_in, 0, a.x, 0, 0, 0, M * D, 1, gxMD, 1)
		if k > 0 {
			d2g_rmsnorm(m, cb, a.x, a.x, m.entry_norm, M)
			d2g_op(m, cb, 3, a.x, a.input_h, a.x, m.e_scale[k], m.e_beta[k], m.input_mixing ? m.e_mix[k] : 0, D, M, gxD, M, flag = m.input_mixing ? 1 : 0)
		}
		for _ in 0 ..< int(m.n_rec) {d2g_layer(m, cb, il, M); il += 1}
		d2g_mm(m, cb, m.state_update, a.loop_in, a.tmp, M)
		core.cmd_barrier(cb)
		d2g_op(m, cb, 4, a.tmp, a.x, a.state, m.state_alpha, m.e_gate[k], 0, D, M, gxD, M)
	}

	d2g_op(m, cb, 8, a.state, 0, a.x, 0, 0, 0, M * D, 1, gxMD, 1)
	for _ in 0 ..< int(m.n_out) {d2g_layer(m, cb, il, M); il += 1}

	n_out: u32 = all_logits ? M : 1
	src := all_logits ? a.x : a.x + (M - 1) * D
	d2g_rmsnorm(m, cb, src, a.xn, m.output_norm, n_out)
	d2g_mm(m, cb, m.output, a.xn, a.logits, n_out)
	core.cmd_barrier(cb)

	if gpu_argmax {
		pa1 := [9]u32{5, a.logits, a.argmax, 0xFFFFFFFF, 0xFFFFFFFF, V, 0, 0, 0}
		core.cmd_dispatch(cb, c, m.p_dops, 64, n_out, 1, pa1[:])
		core.cmd_barrier(cb)
		pa2 := [9]u32{6, a.argmax, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, V, 0, 0, 0}
		core.cmd_dispatch(cb, c, m.p_dops, 1, n_out, 1, pa2[:])
		hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.SHADER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.COMPUTE_SHADER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	} else {
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.logits * 4), dstOffset = 0, size = vk.DeviceSize(n_out * V * 4)}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
		hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	}
	core.cmd_end(cb)
	core.submit_wait(c, cb)
	core.engram_flush_dump(&m.engram, M)
	m.pos += M

	if gpu_argmax do return nil, slice.reinterpret([]i32, m.io.mapped[:int(n_out) * 4])
	return slice.reinterpret([]f32, m.io.mapped[:int(n_out * V) * 4]), nil
}

dory2_forward_tokens :: proc(m: ^Dory2Model, toks: []i32, all_logits := false) -> []i32 {
	_, ids := dory2_forward(m, toks, all_logits, true)
	return ids
}

// Host logits of the last position (full vocab row, valid until the next call); enables stochastic sampling.
dory2_prefill_logits :: proc(m: ^Dory2Model, toks: []i32) -> (logits: []f32) {
	for off := 0; off < len(toks); off += int(m.ubatch) {
		logits, _ = dory2_forward(m, toks[off:min(off + int(m.ubatch), len(toks))], false, false)
	}
	return
}

dory2_decode_logits :: proc(m: ^Dory2Model, tok: i32) -> []f32 {
	tk := [1]i32{tok}
	logits, _ := dory2_forward(m, tk[:], false, false)
	return logits
}

cmd_dory2_gen :: proc(ctx: ^core.VkCtx, a: core.Args) {
	m: Dory2Model
	if !dory2_load(&m, ctx, a.model, u32(max(a.n_ctx, 2048)), u32(a.ubatch_set ? a.ubatch : 64)) do os.exit(1)
	defer dory2_destroy(&m)
	prompt := core.generic_parse_prompt(a)
	out := make([dynamic]i32)
	defer delete(out)

	t0 := time.now()
	tok: i32 = 0
	for off := 0; off < len(prompt); off += int(m.ubatch) {
		tok = dory2_forward_tokens(&m, prompt[off:min(off + int(m.ubatch), len(prompt))])[0]
	}
	pf_ms := time.duration_seconds(time.since(t0)) * 1000
	append(&out, tok)
	t1 := time.now()
	for len(out) < a.n_gen {
		tk := [1]i32{tok}
		tok = dory2_forward_tokens(&m, tk[:])[0]
		append(&out, tok)
		free_all(context.temp_allocator)
	}
	gen_ms := time.duration_seconds(time.since(t1)) * 1000
	n_dec := max(len(out) - 1, 1)
	fmt.eprintfln("dory2: prefill %d tok in %.1f ms (%.1f t/s) | decode %d tok in %.1f ms (%.1f t/s)",
		len(prompt), pf_ms, f64(len(prompt)) * 1000 / max(pf_ms, 0.001), n_dec, gen_ms, f64(n_dec) * 1000 / max(gen_ms, 0.001))
	for id, i in out {
		if i > 0 do fmt.print(",")
		fmt.print(id)
	}
	fmt.println()
}

cmd_dory2_kld :: proc(ctx: ^core.VkCtx, a: core.Args) {
	if a.file == "" {fmt.eprintln("dory2 kld: need -f base.kld"); return}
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

	m: Dory2Model
	if !dory2_load(&m, ctx, a.model, u32(n_ctx), u32(min(a.ubatch_set ? a.ubatch : 64, n_ctx))) do return
	defer dory2_destroy(&m)
	assert(int(m.n_vocab) == n_vocab)

	st: core.KLD_Stats
	t0 := time.tick_now()
	for ch in 0 ..< n_chunk {
		dory2_reset(&m)
		ctoks := tokens[ch * n_ctx:(ch + 1) * n_ctx]
		c_before, k_before, s_before := st.count, st.sum_kld, st.n_same_top
		for p0 := 0; p0 < n_ctx - 1; p0 += int(m.ubatch) {
			p1 := min(p0 + int(m.ubatch), n_ctx - 1)
			logits, _ := dory2_forward(&m, ctoks[p0:p1], true, false)
			for t in p0 ..< p1 {
				if t < first do continue
				base := lp[ch * per_chunk + (t - first) * nv:][:nv]
				core.kld_token(logits[(t - p0) * n_vocab:(t - p0 + 1) * n_vocab], base, int(ctoks[t + 1]), &st)
			}
			free_all(context.temp_allocator)
		}
		dn := st.count - c_before
		fmt.eprintfln("chunk %d/%d  mean KLD %.6f  same top %.2f%%",
			ch + 1, n_chunk, (st.sum_kld - k_before) / f64(dn), 100.0 * f64(st.n_same_top - s_before) / f64(dn))
	}
	mean := st.sum_kld / f64(st.count)
	sd := math.sqrt(max(st.sum_kld2 / f64(st.count) - mean * mean, 0.0))
	fmt.printfln("dory2 KLD (%d chunks, %d pos, %.1fs): %.6f ± %.6f | same top %.2f%% | PPL %.4f (base %.4f)",
		n_chunk, st.count, time.duration_seconds(time.tick_since(t0)),
		mean, sd, 100.0 * f64(st.n_same_top) / f64(st.count),
		math.exp(st.sum_nll / f64(st.count)), math.exp(st.sum_nll_base / f64(st.count)))
}

cmd_dory2_serve :: proc(ctx: ^core.VkCtx, a: core.Args) {
	tok: core.Tokenizer
	if !core.tokenizer_load(&tok, a.model) do return
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : 4096)
	m: Dory2Model
	if !dory2_load(&m, ctx, a.model, n_ctx, u32(a.ubatch_set ? a.ubatch : 64)) do return
	defer dory2_destroy(&m)
	be := core.ServeBackend{
		userdata = &m,
		reset = proc(u: rawptr) {dory2_reset((^Dory2Model)(u))},
		prefill = proc(u: rawptr, toks: []i32) -> i32 {
			m := (^Dory2Model)(u)
			tok: i32 = 0
			for off := 0; off < len(toks); off += int(m.ubatch) {
				tok = dory2_forward_tokens(m, toks[off:min(off + int(m.ubatch), len(toks))])[0]
			}
			return tok
		},
		decode = proc(u: rawptr, id: i32) -> i32 {
			tk := [1]i32{id}
			return dory2_forward_tokens((^Dory2Model)(u), tk[:])[0]
		},
		prefill_logits = proc(u: rawptr, toks: []i32) -> []f32 {return dory2_prefill_logits((^Dory2Model)(u), toks)},
		decode_logits  = proc(u: rawptr, id: i32) -> []f32 {return dory2_decode_logits((^Dory2Model)(u), id)},
		snap_save      = proc(u: rawptr) -> bool {return dory2_snap_save((^Dory2Model)(u))},
		snap_restore   = proc(u: rawptr) -> bool {return dory2_snap_restore((^Dory2Model)(u))},
	}
	core.serve_run(&tok, be, a.model, a.host, a.port, int(n_ctx), a.alias)
}
