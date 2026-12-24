package gojo_core

// Dory2 (NVIDIA Nemotron-Labs Dory2.0) reference path for the generic driver: CPU-only, zero weight repacking
// (weights stay in the GGUF mmap and go through gen_cpu_matmul). Every formula below is ported from
// llama.cpp PR #32766 (src/models/dory2.cpp: load_arch_hparams, load_arch_tensors, graph::graph, build_condition,
// build_layer, build_gdp; ggml-cpu/ops.cpp gated_delta_net; src/models/models.h build_gdn_l2_norm). See DORY2_NOTES.md.
//
// Layer kinds (layer_pattern): 'M' = gated delta product (householder GDN), '*' = full attention (NoPE), '-' = relu^2 MLP.
// Physical layers [0, n_in) run once, [n_in, n_in + n_rec) run n_loops times (shared weights, own KV / SSM state per
// loop = recurrent_kv_cache_mode per_loop), the last n_out layers run once.

import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"

foreign import generic_cpu_d2 "../../build/libgeneric_cpu.a"
@(default_calling_convention = "c")
foreign generic_cpu_d2 {
	gen_cpu_dequant_row :: proc(ty: u32, row: [^]u8, out: [^]f32, K: u32) ---
}

D2Phys :: struct {
	kind:                     u8, // 'M', '*', '-'
	attn_norm:                []f32,
	// loop conditioning (physical layers >= n_in)
	gamma, beta, gate:        GenMat,
	ad_gate, ad_up, ad_down:  GenMat,
	// '-'
	ffn_up, ffn_down:         GenMat,
	// '*'
	wq, wk, wv, wo:           GenMat,
	// 'M'
	wz:                       GenMat, // attn_gate
	ssm_alpha, ssm_beta:      GenMat,
	ssm_a, ssm_dt, conv_w:    []f32,
	ssm_norm:                 []f32,
	ssm_out:                  GenMat,
}

D2Virt :: struct {
	phys:         int,
	cond:         int,   // index into Dory2.conds, -1 = none
	scale:        []f32, // 1 + gamma(c)
	beta:         []f32,
	gate:         []f32, // 1 + gate(c)
	ad_gate:      []f32,
	cond_ready:   bool,
	k_cache:      []f16, // '*'
	v_cache:      []f16,
	conv:         []f32, // 'M': [channel][conv_k - 1], oldest first
	S:            []f32, // 'M': [hv][sv][sk]
}

Dory2 :: struct {
	n_embd, n_head, n_kv, hd, n_ff:       int,
	n_in, n_rec, n_out, n_loops, max_loops: int,
	n_cond, rank, hh, conv_k:             int,
	hv, hk, sk, sv, inner:                int,
	n_vocab, cap_m, n_ctx:                int,
	input_mixing:                         bool,
	eps:                                  f32,
	pattern:                              string,
	phys:                                 []D2Phys,
	virt:                                 []D2Virt,
	cond_up, cond_down:                   GenMat,
	entry_gamma, entry_beta, exit_gate:   GenMat,
	input_mix, state_update:              GenMat,
	entry_norm, state_alpha, output_norm: []f32, // state_alpha already softplus'd
	conds:                                [][]f32, // [loop][n_cond]
	e_scale, e_beta, e_mix, e_gate:       [][]f32, // [loop][n_embd]
	loop_ready:                           bool,
	// scratch (rows = cap_m)
	x, input_h, state, loop_in, xn, op, tmp: []f32,
	big, aq, ak, av, amid:                []f32,
	gq, gk, gv, gz, mixed, cvo, galpha, gbeta, gout: []f32,
	adp:                                  []f32,
	logits:                               []f32,
	row:                                  []f32,
	s_acc, s_hist, s_qn, s_kn, s_delta:   []f32, // persistent per-call scratch (no temp allocator use)
}

d2_mat :: proc(g: ^GGUF_File, name: string, bias := "") -> GenMat {
	t := gguf_tensor(g, name)
	b: ^GGUF_Tensor = nil
	if bias != "" do b = gguf_tensor(g, bias)
	return gen_host_mat(t, b)
}

d2_f32 :: proc(g: ^GGUF_File, name: string) -> []f32 {
	return gen_tensor_to_f32(gguf_tensor(g, name))
}

d2_softplus :: #force_inline proc(x: f32) -> f32 {
	return x > 20 ? x : f32(math.ln(1 + math.exp(f64(x))))
}

d2_sigmoid :: #force_inline proc(x: f32) -> f32 {
	return f32(1.0 / (1.0 + math.exp(-f64(x))))
}

d2_silu :: #force_inline proc(x: f32) -> f32 {
	return x * d2_sigmoid(x)
}

dory2_load :: proc(m: ^GenModel, n_ctx: u32, ubatch: u32, threads: int) -> bool {
	g := &m.gguf
	ak :: proc(k: string) -> string {return fmt.tprintf("dory2.%s", k)}
	d := new(Dory2)
	d.n_embd = int(gguf_u(g, ak("embedding_length")))
	d.n_head = int(gguf_u(g, ak("attention.head_count")))
	d.n_kv = int(gguf_u(g, ak("attention.head_count_kv")))
	d.hd = int(gguf_u(g, ak("attention.key_length")))
	d.n_ff = int(gguf_u(g, ak("feed_forward_length")))
	d.eps = f32(gguf_f(g, ak("attention.layer_norm_rms_epsilon")))
	d.n_in = int(gguf_u(g, ak("input_layer_count")))
	d.n_rec = int(gguf_u(g, ak("recurrent_layer_count")))
	d.n_out = int(gguf_u(g, ak("output_layer_count")))
	d.n_loops = int(gguf_u(g, ak("num_loops")))
	d.max_loops = int(gguf_u(g, ak("loop_conditioning.max_loops")))
	d.n_cond = int(gguf_u(g, ak("loop_conditioning.hidden_size")))
	d.rank = int(gguf_u(g, ak("loop_adapter_rank")))
	d.input_mixing = g.kv[ak("loop_input_mixing")].(bool)
	d.conv_k = int(gguf_u(g, ak("ssm.conv_kernel")))
	d.inner = int(gguf_u(g, ak("ssm.inner_size")))
	d.sk = int(gguf_u(g, ak("ssm.state_size")))
	d.hv = int(gguf_u(g, ak("ssm.time_step_rank")))
	d.hk = int(gguf_u(g, ak("ssm.group_count")))
	d.hh = int(gguf_u(g, ak("ssm.householder_count")))
	d.sv = d.inner / d.hv
	d.pattern = strings.clone(g.kv[ak("layer_pattern")].(string))
	mode := g.kv[ak("recurrent_kv_cache_mode")].(string)
	n_phys := d.n_in + d.n_rec + d.n_out
	if len(d.pattern) != n_phys || (mode != "per_loop" && mode != "last_loop") || d.n_cond % 2 != 0 || d.hv % d.hk != 0 ||
		d.inner % d.hv != 0 || d.hh < 1 || d.conv_k < 2 {
		fmt.eprintln("dory2: invalid recurrence metadata")
		return false
	}
	if mode == "last_loop" {
		// llama.cpp shares only the attention KV of recurrent layers across loops. Not needed by the shipped GGUFs.
		fmt.eprintln("dory2: recurrent_kv_cache_mode=last_loop is not implemented in gojo (per_loop only)")
		return false
	}
	d.n_vocab = int(gguf_tensor(g, "token_embd.weight").dims[1])
	d.n_ctx = int(n_ctx)
	d.cap_m = int(min(ubatch, 64))
	m.cpu_threads = i32(threads)

	tn :: proc(p: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", p, s)}
	d.cond_up = d2_mat(g, "loop_cond_up.weight", "loop_cond_up.bias")
	d.cond_down = d2_mat(g, "loop_cond_down.weight", "loop_cond_down.bias")
	d.entry_gamma = d2_mat(g, "loop_entry_gamma.weight", "loop_entry_gamma.bias")
	d.entry_beta = d2_mat(g, "loop_entry_beta.weight", "loop_entry_beta.bias")
	d.exit_gate = d2_mat(g, "loop_exit_gate.weight", "loop_exit_gate.bias")
	if d.input_mixing do d.input_mix = d2_mat(g, "loop_input_mix.weight", "loop_input_mix.bias")
	d.state_update = d2_mat(g, "state_update.weight", "state_update.bias")
	d.entry_norm = d2_f32(g, "loop_entry_norm.weight")
	d.state_alpha = d2_f32(g, "state_alpha.weight")
	for &v in d.state_alpha do v = d2_softplus(v)
	d.output_norm = d2_f32(g, "output_norm.weight")

	d.phys = make([]D2Phys, n_phys)
	for p in 0 ..< n_phys {
		L := &d.phys[p]
		L.kind = d.pattern[p]
		L.attn_norm = d2_f32(g, tn(p, "attn_norm.weight"))
		if p >= d.n_in {
			L.gamma = d2_mat(g, tn(p, "loop_gamma.weight"), tn(p, "loop_gamma.bias"))
			L.beta = d2_mat(g, tn(p, "loop_beta.weight"), tn(p, "loop_beta.bias"))
			L.gate = d2_mat(g, tn(p, "loop_gate.weight"), tn(p, "loop_gate.bias"))
			if d.rank > 0 {
				L.ad_gate = d2_mat(g, tn(p, "loop_adapter_gate.weight"), tn(p, "loop_adapter_gate.bias"))
				L.ad_up = d2_mat(g, tn(p, "loop_adapter_up.weight"))
				L.ad_down = d2_mat(g, tn(p, "loop_adapter_down.weight"))
			}
		}
		switch L.kind {
		case '-':
			L.ffn_up = d2_mat(g, tn(p, "ffn_up.weight"))
			L.ffn_down = d2_mat(g, tn(p, "ffn_down.weight"))
		case '*':
			L.wq = d2_mat(g, tn(p, "attn_q.weight"))
			L.wk = d2_mat(g, tn(p, "attn_k.weight"))
			L.wv = d2_mat(g, tn(p, "attn_v.weight"))
			L.wo = d2_mat(g, tn(p, "attn_output.weight"))
		case 'M':
			L.wq = d2_mat(g, tn(p, "attn_q.weight"))
			L.wk = d2_mat(g, tn(p, "attn_k.weight"))
			L.wv = d2_mat(g, tn(p, "attn_v.weight"))
			L.wz = d2_mat(g, tn(p, "attn_gate.weight"))
			L.ssm_alpha = d2_mat(g, tn(p, "ssm_alpha.weight"))
			L.ssm_beta = d2_mat(g, tn(p, "ssm_beta.weight"))
			L.ssm_a = d2_f32(g, tn(p, "ssm_a"))
			L.ssm_dt = d2_f32(g, tn(p, "ssm_dt.bias"))
			L.conv_w = d2_f32(g, tn(p, "ssm_conv1d.weight"))
			L.ssm_norm = d2_f32(g, tn(p, "ssm_norm.weight"))
			L.ssm_out = d2_mat(g, tn(p, "ssm_out.weight"))
		case:
			fmt.eprintfln("dory2: unknown layer kind '%c'", L.kind)
			return false
		}
	}

	// Virtual layers (execution order) with their private state.
	n_virt := d.n_in + d.n_rec * d.n_loops + d.n_out
	d.virt = make([]D2Virt, n_virt)
	conv_dim := d.hh * d.inner + (d.hh + 1) * d.hk * d.sk
	kv_row := d.n_kv * d.hd
	il := 0
	for i in 0 ..< d.n_in {d.virt[il].phys = i; d.virt[il].cond = -1; il += 1}
	for k in 0 ..< d.n_loops {
		for i in 0 ..< d.n_rec {d.virt[il].phys = d.n_in + i; d.virt[il].cond = k; il += 1}
	}
	for i in 0 ..< d.n_out {d.virt[il].phys = d.n_in + d.n_rec + i; d.virt[il].cond = d.n_loops - 1; il += 1}
	for &V in d.virt {
		switch d.phys[V.phys].kind {
		case '*':
			V.k_cache = make([]f16, d.n_ctx * kv_row)
			V.v_cache = make([]f16, d.n_ctx * kv_row)
		case 'M':
			V.conv = make([]f32, conv_dim * (d.conv_k - 1))
			V.S = make([]f32, d.hv * d.sv * d.sk)
		}
	}

	M := d.cap_m
	D := d.n_embd
	mk :: proc(n: int) -> []f32 {return make([]f32, n)}
	d.x, d.input_h, d.state, d.loop_in, d.xn, d.op, d.tmp = mk(M * D), mk(M * D), mk(M * D), mk(M * D), mk(M * D), mk(M * D), mk(M * D)
	d.big = mk(M * d.n_ff)
	d.aq, d.ak, d.av, d.amid = mk(M * d.n_head * d.hd), mk(M * kv_row), mk(M * kv_row), mk(M * d.n_head * d.hd)
	d.gq, d.gk, d.gv, d.gz = mk(M * d.hk * d.sk), mk(M * d.hh * d.hk * d.sk), mk(M * d.hh * d.inner), mk(M * d.inner)
	d.mixed, d.cvo = mk(M * conv_dim), mk(M * conv_dim)
	d.galpha, d.gbeta, d.gout = mk(M * d.hv), mk(M * d.hh * d.hv), mk(M * d.inner)
	d.adp = mk(M * max(d.rank, 1))
	d.logits = mk(M * d.n_vocab)
	d.row = mk(D)
	d.s_acc = mk(d.hd)
	d.s_hist = mk(d.conv_k - 1 + M)
	d.s_qn = mk(d.hk * d.sk)
	d.s_kn = mk(d.hh * d.hk * d.sk)
	d.s_delta = mk(d.sv)
	m.dory = d
	m.n_vocab = u32(d.n_vocab)
	m.n_embd = u32(D)
	m.ubatch = u32(M)
	m.n_ctx = n_ctx
	n_kv_layers := 0
	for V in d.virt do if len(V.k_cache) > 0 do n_kv_layers += 1
	fmt.eprintfln("generic [dory2]: %d physical / %d virtual layers (%d in + %d rec x%d + %d out), pattern %s, CPU path, ctx %d, %d attn KV caches",
		n_phys, n_virt, d.n_in, d.n_rec, d.n_loops, d.n_out, d.pattern, d.n_ctx, n_kv_layers)
	dory2_reset(m)
	return true
}

dory2_reset :: proc(m: ^GenModel) {
	d := m.dory
	m.pos = 0
	for &V in d.virt {
		if len(V.conv) > 0 do slice.zero(V.conv)
		if len(V.S) > 0 do slice.zero(V.S)
	}
}

dory2_destroy :: proc(m: ^GenModel) {
	d := m.dory
	if d == nil do return
	for &V in d.virt {
		delete(V.k_cache); delete(V.v_cache); delete(V.conv); delete(V.S)
	}
	gguf_close(&m.gguf)
	m.dory = nil
}

// y[t] = rmsnorm(x[t]) * w   (eps = f_norm_rms_eps)
@(private = "file")
d2_rms :: proc(x, y, w: []f32, D, M: int, eps: f32) {
	cpu_rmsnorm(x, y, w, D, M, eps)
}

// Condition vector c for (progress, budget): build_condition in dory2.cpp.
@(private = "file")
d2_condition :: proc(m: ^GenModel, d: ^Dory2, progress, budget: f32) -> []f32 {
	half := d.n_cond / 2
	inp := make([]f32, 2 * d.n_cond)
	defer delete(inp)
	ln100 := f32(math.ln(f64(100)))
	embed :: proc(dst: []f32, half: int, v: f32, ln100: f32) {
		for i in 0 ..< half {
			freq := f32(math.exp(f64(f32(i) * (-ln100 / f32(half)))))
			a := freq * (100 * v)
			dst[i] = f32(math.cos(f64(a)))
			dst[half + i] = f32(math.sin(f64(a)))
		}
	}
	embed(inp[:d.n_cond], half, progress, ln100)
	embed(inp[d.n_cond:], half, budget, ln100)
	h := make([]f32, d.n_cond)
	defer delete(h)
	cpu_mm(m, d.cond_up, inp, h, 1)
	for &v in h do v = d2_silu(v)
	c := make([]f32, d.n_cond)
	cpu_mm(m, d.cond_down, h, c, 1)
	return c
}

@(private = "file")
d2_lin1 :: proc(m: ^GenModel, W: GenMat, c: []f32) -> []f32 {
	out := make([]f32, W.N)
	cpu_mm(m, W, c, out, 1)
	return out
}

@(private = "file")
d2_prepare_loops :: proc(m: ^GenModel, d: ^Dory2) {
	if d.loop_ready do return
	budget := f32(min(d.n_loops, d.max_loops)) / f32(d.max_loops)
	d.conds = make([][]f32, d.n_loops)
	d.e_scale = make([][]f32, d.n_loops)
	d.e_beta = make([][]f32, d.n_loops)
	d.e_mix = make([][]f32, d.n_loops)
	d.e_gate = make([][]f32, d.n_loops)
	for k in 0 ..< d.n_loops {
		d.conds[k] = d2_condition(m, d, f32(k + 1) / f32(d.n_loops), budget)
		c := d.conds[k]
		d.e_scale[k] = d2_lin1(m, d.entry_gamma, c)
		for &v in d.e_scale[k] do v += 1
		d.e_beta[k] = d2_lin1(m, d.entry_beta, c)
		if d.input_mixing do d.e_mix[k] = d2_lin1(m, d.input_mix, c)
		d.e_gate[k] = d2_lin1(m, d.exit_gate, c)
		if k == 0 do for &v in d.e_gate[k] do v += 1
	}
	for &V in d.virt {
		if V.cond < 0 do continue
		L := &d.phys[V.phys]
		c := d.conds[V.cond]
		V.scale = d2_lin1(m, L.gamma, c)
		for &v in V.scale do v += 1
		V.beta = d2_lin1(m, L.beta, c)
		V.gate = d2_lin1(m, L.gate, c)
		for &v in V.gate do v += 1
		if d.rank > 0 do V.ad_gate = d2_lin1(m, L.ad_gate, c)
	}
	d.loop_ready = true
}

// Full attention ('*'): GQA, no RoPE, no QK norm, scale 1/sqrt(hd), per-virtual-layer f16 KV cache.
@(private = "file")
d2_attn :: proc(m: ^GenModel, d: ^Dory2, L: ^D2Phys, V: ^D2Virt, xn, out: []f32, M: int) {
	nh, nkv, hd := d.n_head, d.n_kv, d.hd
	kv_row := nkv * hd
	cpu_mm(m, L.wq, xn, d.aq, u32(M))
	cpu_mm(m, L.wk, xn, d.ak, u32(M))
	cpu_mm(m, L.wv, xn, d.av, u32(M))
	pos0 := int(m.pos)
	for t in 0 ..< M {
		for i in 0 ..< kv_row {
			V.k_cache[(pos0 + t) * kv_row + i] = f16(d.ak[t * kv_row + i])
			V.v_cache[(pos0 + t) * kv_row + i] = f16(d.av[t * kv_row + i])
		}
	}
	scale := f32(1.0 / math.sqrt(f64(hd)))
	acc := d.s_acc
	for t in 0 ..< M {
		end_pos := pos0 + t
		for h in 0 ..< nh {
			kvh := h * nkv / nh
			qrow := d.aq[(t * nh + h) * hd:][:hd]
			mv: f32 = -1e30
			lv: f32 = 0
			slice.zero(acc)
			for s in 0 ..= end_pos {
				krow := V.k_cache[s * kv_row + kvh * hd:][:hd]
				vrow := V.v_cache[s * kv_row + kvh * hd:][:hd]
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
			orow := d.amid[(t * nh + h) * hd:][:hd]
			for i in 0 ..< hd do orow[i] = acc[i] * inv_l
		}
	}
	cpu_mm(m, L.wo, d.amid, out, u32(M))
}

// Gated delta product with householder_count substeps (build_gdp in dory2.cpp).
@(private = "file")
d2_gdp :: proc(m: ^GenModel, d: ^Dory2, L: ^D2Phys, V: ^D2Virt, xn, out: []f32, M: int) {
	hh, hk, hv, sk, sv := d.hh, d.hk, d.hv, d.sk, d.sv
	kd := hk * sk
	vd := hv * sv
	cd := hh * vd + (hh + 1) * kd
	nc := d.conv_k - 1

	cpu_mm(m, L.wq, xn, d.gq, u32(M)) // [M][kd]
	cpu_mm(m, L.wk, xn, d.gk, u32(M)) // [M][hh*kd]
	cpu_mm(m, L.wv, xn, d.gv, u32(M)) // [M][hh*vd]
	cpu_mm(m, L.wz, xn, d.gz, u32(M)) // [M][vd]
	cpu_mm(m, L.ssm_alpha, xn, d.galpha, u32(M)) // [M][hv]
	cpu_mm(m, L.ssm_beta, xn, d.gbeta, u32(M))   // [M][hh*hv], index s*hv + h

	// mixed = [v | k | q]
	for t in 0 ..< M {
		row := d.mixed[t * cd:][:cd]
		copy(row[:hh * vd], d.gv[t * hh * vd:][:hh * vd])
		copy(row[hh * vd:][:hh * kd], d.gk[t * hh * kd:][:hh * kd])
		copy(row[hh * vd + hh * kd:][:kd], d.gq[t * kd:][:kd])
	}
	// causal depthwise conv (ggml_ssm_conv) + silu; weights [channel][conv_k], oldest tap first.
	hist := d.s_hist
	for ch in 0 ..< cd {
		st := V.conv[ch * nc:][:nc]
		copy(hist[:nc], st)
		for t in 0 ..< M do hist[nc + t] = d.mixed[t * cd + ch]
		w := L.conv_w[ch * d.conv_k:][:d.conv_k]
		for t in 0 ..< M {
			y: f32 = 0
			for i in 0 ..< d.conv_k do y += hist[t + i] * w[i]
			d.cvo[t * cd + ch] = d2_silu(y)
		}
		copy(st, hist[M:][:nc])
	}

	rep := hv / hk
	qn := d.s_qn
	kn := d.s_kn
	inv_sqrt_sk := f32(1.0 / math.sqrt(f64(sk)))
	delta := d.s_delta
	for t in 0 ..< M {
		cv := d.cvo[t * cd:][:cd]
		// L2 normalise q and every substep's k per key head (eps 1e-6 added to the sum of squares)
		for s in 0 ..< hh {
			for kh in 0 ..< hk {
				src := cv[hh * vd + s * kd + kh * sk:][:sk]
				dst := kn[s * kd + kh * sk:][:sk]
				ss: f32 = 0
				for i in 0 ..< sk do ss += src[i] * src[i]
				inv := f32(1.0 / math.sqrt(f64(ss + 1e-6)))
				for i in 0 ..< sk do dst[i] = src[i] * inv
			}
		}
		for kh in 0 ..< hk {
			src := cv[hh * (vd + kd) + kh * sk:][:sk]
			dst := qn[kh * sk:][:sk]
			ss: f32 = 0
			for i in 0 ..< sk do ss += src[i] * src[i]
			inv := f32(1.0 / math.sqrt(f64(ss + 1e-6)))
			for i in 0 ..< sk do dst[i] = src[i] * inv
		}
		for h in 0 ..< hv {
			kh := h / rep
			S := V.S[h * sv * sk:][:sv * sk]
			g := d2_softplus(d.galpha[t * hv + h] + L.ssm_dt[h]) * L.ssm_a[h]
			// decay only on substep 0; substeps 1..hh-1 use g = 0 (exp(0) = 1)
			eg := f32(math.exp(f64(g)))
			for i in 0 ..< sv * sk do S[i] *= eg
			for s in 0 ..< hh {
				k := kn[s * kd + kh * sk:][:sk]
				v := cv[s * vd + h * sv:][:sv]
				b := d2_sigmoid(d.gbeta[t * hh * hv + s * hv + h])
				for j in 0 ..< sv {
					Sj := S[j * sk:][:sk]
					dot: f32 = 0
					for i in 0 ..< sk do dot += Sj[i] * k[i]
					delta[j] = (v[j] - dot) * b
				}
				for j in 0 ..< sv {
					Sj := S[j * sk:][:sk]
					dj := delta[j]
					for i in 0 ..< sk do Sj[i] += dj * k[i]
				}
			}
			q := qn[kh * sk:][:sk]
			for j in 0 ..< sv {
				Sj := S[j * sk:][:sk]
				dot: f32 = 0
				for i in 0 ..< sk do dot += Sj[i] * q[i]
				d.gout[t * vd + h * sv + j] = dot * inv_sqrt_sk
			}
		}
	}
	// out * silu(z); RMSNorm over hk contiguous groups of vd/hk channels; * ssm_norm
	grp := vd / hk
	for t in 0 ..< M {
		o := d.gout[t * vd:][:vd]
		z := d.gz[t * vd:][:vd]
		for i in 0 ..< vd do o[i] *= d2_silu(z[i])
		for gi in 0 ..< hk {
			seg := o[gi * grp:][:grp]
			ss: f64 = 0
			for v in seg do ss += f64(v) * f64(v)
			inv := f32(1.0 / math.sqrt(ss / f64(grp) + f64(d.eps)))
			for i in 0 ..< grp do seg[i] = seg[i] * inv * L.ssm_norm[gi * grp + i]
		}
	}
	cpu_mm(m, L.ssm_out, d.gout, out, u32(M))
}

// One virtual layer (build_layer in dory2.cpp). x is [M][D], updated in place.
@(private = "file")
d2_layer :: proc(m: ^GenModel, d: ^Dory2, il: int, M: int) {
	V := &d.virt[il]
	L := &d.phys[V.phys]
	D := d.n_embd
	x := d.x
	d2_rms(x, d.xn, L.attn_norm, D, M, d.eps)
	if V.cond >= 0 {
		for t in 0 ..< M {
			r := d.xn[t * D:][:D]
			for i in 0 ..< D do r[i] = r[i] * V.scale[i] + V.beta[i]
		}
		if d.rank > 0 {
			cpu_mm(m, L.ad_down, d.xn, d.adp, u32(M))
			for t in 0 ..< M {
				for i in 0 ..< d.rank do d.adp[t * d.rank + i] *= V.ad_gate[i]
			}
			cpu_mm(m, L.ad_up, d.adp, d.tmp, u32(M))
			for i in 0 ..< M * D do d.xn[i] += d.tmp[i]
		}
	}
	switch L.kind {
	case '-':
		cpu_mm(m, L.ffn_up, d.xn, d.big, u32(M))
		for i in 0 ..< M * d.n_ff {
			v := max(d.big[i], 0)
			d.big[i] = v * v
		}
		cpu_mm(m, L.ffn_down, d.big, d.op, u32(M))
	case '*':
		d2_attn(m, d, L, V, d.xn, d.op, M)
	case 'M':
		d2_gdp(m, d, L, V, d.xn, d.op, M)
	}
	if V.cond >= 0 {
		for t in 0 ..< M {
			for i in 0 ..< D do d.op[t * D + i] *= V.gate[i]
		}
	}
	for i in 0 ..< M * D do x[i] += d.op[i]
}

dory2_forward :: proc(m: ^GenModel, toks: []i32, all_logits: bool) -> []f32 {
	d := m.dory
	M := len(toks)
	D := d.n_embd
	assert(M >= 1 && M <= d.cap_m)
	assert(int(m.pos) + M <= d.n_ctx, "dory2: context overflow")
	d2_prepare_loops(m, d)

	// token embedding rows
	emb := gguf_tensor(&m.gguf, "token_embd.weight")
	rb := len(emb.data) / d.n_vocab
	for t in 0 ..< M {
		tk := int(toks[t])
		assert(tk >= 0 && tk < d.n_vocab)
		gen_cpu_dequant_row(u32(emb.type), raw_data(emb.data[tk * rb:]), raw_data(d.x[t * D:]), u32(D))
	}

	il := 0
	for _ in 0 ..< d.n_in {d2_layer(m, d, il, M); il += 1}
	copy(d.input_h[:M * D], d.x[:M * D])
	copy(d.state[:M * D], d.x[:M * D])
	alpha := d.state_alpha
	for k in 0 ..< d.n_loops {
		for i in 0 ..< M * D do d.loop_in[i] = d.state[i] + d.input_h[i]
		copy(d.x[:M * D], d.loop_in[:M * D])
		if k > 0 {
			d2_rms(d.x, d.x, d.entry_norm, D, M, d.eps)
			for t in 0 ..< M {
				for i in 0 ..< D {
					v := d.x[t * D + i] * d.e_scale[k][i] + d.e_beta[k][i]
					if d.input_mixing do v += d.input_h[t * D + i] * d.e_mix[k][i]
					d.x[t * D + i] = v
				}
			}
		}
		for _ in 0 ..< d.n_rec {d2_layer(m, d, il, M); il += 1}
		cpu_mm(m, d.state_update, d.loop_in, d.tmp, u32(M))
		for t in 0 ..< M {
			for i in 0 ..< D {
				o := t * D + i
				beta := d2_sigmoid(d.tmp[o]) * alpha[i]
				new_state := d.state[o] + beta * (d.x[o] - d.state[o])
				d.state[o] = d.state[o] + (new_state - d.state[o]) * d.e_gate[k][i]
			}
		}
	}
	copy(d.x[:M * D], d.state[:M * D])
	for _ in 0 ..< d.n_out {d2_layer(m, d, il, M); il += 1}

	V := d.n_vocab
	first := all_logits ? 0 : M - 1
	nrow := all_logits ? M : 1
	d2_rms(d.x[first * D:], d.xn, d.output_norm, D, nrow, d.eps)
	out := gen_opt_t(&m.gguf, "output.weight")
	if out == nil do out = emb
	cpu_mm(m, gen_host_mat(out), d.xn, d.logits, u32(nrow))
	m.pos += u32(M)
	return d.logits[:nrow * V]
}
