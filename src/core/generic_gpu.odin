package gojo_core

// GPU routed MoE and GPU DeepSeek-style MLA for `--generic`.
//
// Before this file the generic driver ran routed experts (`gen_cpu_moe_ffn`) and MLA attention (`gen_cpu_mla_attn`) on the CPU with
// a PCIe round trip per layer.  Now, per layer and automatically:
//   * MoE: router -> softmax / sigmoid -> top-K -> (norm, scale) -> SwiGLU / GeGLU expert FFN -> weighted sum (+ shared expert) all
//     run on the GPU when that layer's fused expert tensors fit the device's VRAM budget.  The expert matvecs index the weights through the
//     GPU-resident expert ids (`generic_mv_moe`: every GGML type generic_mv decodes; `mxfp4_dp4a_moe`: integer-exact MXFP4 DP4A).
//   * MLA: q_a / q_b / kv_a_mqa / kv_b / output projections via gen_mv (MXFP4 weights take the DP4A path), RoPE + latent-KV store in
//     `generic_mla.comp`, the kv_b expansion of every NEW token is cached once (f32, exactly the values the CPU re-derives each step) and
//     `generic_mla.comp` runs the online-softmax attention over it.
// Layers whose tensors do not fit stay on the CPU path; GOJO_GEN_CPU_MOE=1 / GOJO_GEN_CPU_MLA=1 force it for A/B parity runs.
// GOJO_GEN_VRAM_MIB=<n> overrides the VRAM total the fit check uses (default: the device-local heap; shared GPUs need this).

import "core:fmt"
import "core:math"
import "core:os"
import vk "vendor:vulkan"

SPV_GEN_MOE        :: #load("../../build/shaders/generic_moe.spv")
SPV_GEN_MLA        :: #load("../../build/shaders/generic_mla.spv")
SPV_GEN_MV_MOE     :: #load("../../build/shaders/generic_mv_moe.spv")
SPV_GEN_MV_MOE_FAST :: #load("../../build/shaders/generic_mv_moe_fast.spv")
SPV_MXFP4_MOE      :: #load("../../build/shaders/mxfp4_dp4a_moe.spv")

GEN_MOE_MAX_EXPERTS :: 1024 // generic_moe.comp shared-memory limit
GEN_MOE_MAX_USED    :: 64

// f32 offsets in acts of the routed-MoE scratch (J = ubatch * n_expert_used slots)
GenMoeAct :: struct {
	logit, ids, wts, gate, up, h, yd: u32,
	sh_gate, sh_up, sh_h, sh_out, sh_g: u32,
}

GenMlaAct :: struct {
	q_lat, q_lat_n, q_full, kv_a, cn, mid: u32,
}

gen_env_on :: proc(name: string) -> bool {
	v := os.get_env(name, context.temp_allocator)
	return v != "" && v != "0"
}

// MXFP4 anywhere in the GGUF (dense, MLA or expert tensors).
gen_has_elastic :: proc(g: ^GGUF_File) -> bool {
	for _, &t in g.tensors do if elastic_is(&t) do return true
	return false
}

gen_has_mxfp4 :: proc(g: ^GGUF_File) -> bool {
	for _, t in g.tensors do if t.type == .MXFP4 do return true
	return false
}

gen_moe_type_ok :: proc(t: ^GGUF_Tensor) -> bool {
	if t == nil || t.n_dims != 3 do return false
	#partial switch t.type {
	case .MXFP4: return t.dims[0] % 32 == 0
	case .F32, .F16, .BF16: return true
	}
	be, _, ok := gen_block_info(u32(t.type))
	return ok && t.dims[0] % u64(be) == 0
}

@(private = "file")
tn_ :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}

@(private = "file")
tbytes :: proc(g: ^GGUF_File, il: int, s: string) -> int {
	if t := gen_opt_t(g, tn_(il, s)); t != nil do return len(t.data)
	return 0
}

// Can this layer's routed MoE run on the GPU?  Returns the VRAM bytes it needs.
gen_moe_gpu_cost :: proc(m: ^GenModel, il: int) -> (bytes: int, ok: bool) {
	g := &m.gguf
	if m.n_expert == 0 || m.n_expert > GEN_MOE_MAX_EXPERTS || m.n_expert_used == 0 || m.n_expert_used > GEN_MOE_MAX_USED do return 0, false
	gt, ut, dt := gen_opt_t(g, tn_(il, "ffn_gate_exps.weight")), gen_opt_t(g, tn_(il, "ffn_up_exps.weight")), gen_opt_t(g, tn_(il, "ffn_down_exps.weight"))
	if !gen_moe_type_ok(gt) || !gen_moe_type_ok(ut) || !gen_moe_type_ok(dt) do return 0, false
	ne := int(m.n_expert)
	if u64(ne) != gt.dims[2] || u64(ne) != ut.dims[2] || u64(ne) != dt.dims[2] do return 0, false
	for t in ([?]^GGUF_Tensor{gt, ut, dt}) {
		if len(t.data) % ne != 0 || (len(t.data) / ne) % 4 != 0 do return 0, false // per-expert base must stay 4-byte aligned
		if len(t.data) / ne >= 1 << 32 do return 0, false
	}
	rt := gen_opt_t(g, tn_(il, "ffn_gate_inp.weight"))
	if rt == nil do return 0, false
	#partial switch rt.type {
	case .F32, .F16, .BF16: // router: always a plain float matrix in practice
	case: return 0, false
	}
	if sg := gen_opt_t(g, tn_(il, "ffn_gate_shexp.weight")); sg != nil && qx_is_ext(sg.type) do return 0, false
	bytes = len(gt.data) + len(ut.data) + len(dt.data) + len(rt.data)
	for s in ([?]string{"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_gate_inp_shexp.weight", "exp_probs_b.bias", "ffn_exp_probs_b.bias"}) do bytes += tbytes(g, il, s)
	return bytes + (1 << 20), true
}

gen_mla_gpu_bytes :: proc(m: ^GenModel, il: int) -> (w_bytes, lat_bytes, kvx_bytes: int, ok: bool) {
	g := &m.gguf
	names := [?]string{"attn_q_a.weight", "attn_q_b.weight", "attn_q.weight", "attn_kv_a_mqa.weight", "attn_kv_b.weight", "attn_output.weight"}
	for s in names {
		if t := gen_opt_t(g, tn_(il, s)); t != nil {
			if qx_is_ext(t.type) do return 0, 0, 0, false
			w_bytes += len(t.data)
		}
	}
	if m.v_hd_mla > 512 || m.qk_nope_hd + m.qk_rope_hd > 1024 do return 0, 0, 0, false
	lat_bytes = int(m.n_ctx) * int(m.kv_lora_rank + m.qk_rope_hd) * 2
	kvx_bytes = int(m.n_ctx) * int(m.n_head * (m.qk_nope_hd + m.v_hd_mla)) * 4
	return w_bytes, lat_bytes, kvx_bytes, true
}

// Decide per layer (before any packing) which MLA / MoE layers go to the GPU.  Greedy in layer order against the VRAM budget left
// after the dense weights, embeddings and attention KV caches of this model / pipeline stage.
gen_gpu_plan :: proc(m: ^GenModel) {
	g := &m.gguf
	cpu_moe := gen_env_on("GOJO_GEN_CPU_MOE")
	cpu_mla := gen_env_on("GOJO_GEN_CPU_MLA")
	vram := vk_vram_bytes(m.ctx)
	if v := os.get_env("GOJO_GEN_VRAM_MIB", context.temp_allocator); v != "" {
		n := 0
		for ch in v do if ch >= '0' && ch <= '9' {n = n * 10 + int(ch - '0')}
		if n > 0 do vram = n << 20
	}
	budget := max(vram - (1536 << 20), 0)
	used := 0
	need_embd := !m.pp_stage || m.pp_embd
	need_out := !m.pp_stage || m.pp_tail
	if et := gen_opt_t(g, "token_embd.weight"); et != nil && (need_embd || (need_out && gen_opt_t(g, "output.weight") == nil)) do used += len(et.data)
	if ot := gen_opt_t(g, "output.weight"); ot != nil && need_out do used += len(ot.data)
	for il in 0 ..< int(m.n_layer) {
		L := &m.layers[il]
		if !L.on_gpu do continue
		used += gen_layer_bytes(g, il, L.is_attn, L.is_moe)
		if L.is_attn && !L.is_mla do used += 4 * int(m.n_ctx) * int(m.n_kv * m.hd)
	}
	kvx_total := 0
	for il in 0 ..< int(m.n_layer) {
		L := &m.layers[il]
		if !L.on_gpu || !L.is_mla || cpu_mla do continue
		w, lat, kvx, ok := gen_mla_gpu_bytes(m, il)
		if !ok || kvx_total + kvx > (3 << 30) || used + w + lat + kvx > budget do continue
		L.mla.gpu = true
		used += w + lat + kvx
		kvx_total += kvx
		m.gpu_mla = true
	}
	if !cpu_moe {
		scratch := int(m.ubatch * m.n_expert_used) * int(m.n_ff_exp * 3 + m.n_embd) * 4
		for il in 0 ..< int(m.n_layer) {
			L := &m.layers[il]
			if !L.on_gpu || !L.is_moe do continue
			cost, ok := gen_moe_gpu_cost(m, il)
			if !ok || used + cost + (m.gpu_moe ? 0 : scratch) > budget do continue
			if !m.gpu_moe do used += scratch
			L.moe_gpu = true
			used += cost
			m.gpu_moe = true
		}
	}
	if !cpu_moe do gen_ecache_plan(m, budget, &used)
	if m.gpu_moe || m.gpu_mla {
		n_moe, n_mla, t_moe, t_mla := 0, 0, 0, 0
		for &L in m.layers {
			if !L.on_gpu do continue
			if L.is_moe {t_moe += 1; if L.moe_gpu do n_moe += 1}
			if L.is_mla {t_mla += 1; if L.mla.gpu do n_mla += 1}
		}
		fmt.eprintfln("generic: GPU MoE %d/%d layers, GPU MLA %d/%d layers (%.1f GiB planned of %.1f GiB budget)%s",
			n_moe, t_moe, n_mla, t_mla, f64(used) / (1 << 30), f64(budget) / (1 << 30), (cpu_moe || cpu_mla) ? " [CPU override]" : "")
	}
}

// Pack this layer's MLA weights (norms are packed in phase 1 by gen_gpu_pack_mla_norms).
gen_gpu_pack_mla :: proc(m: ^GenModel, p: ^Packer, il: int, L: ^GenLayer, dry: bool) {
	g := &m.gguf
	mla := &L.mla
	mla.q_lora_rank, mla.kv_lora_rank, mla.qk_nope_hd, mla.qk_rope_hd, mla.v_hd = m.q_lora_rank, m.kv_lora_rank, m.qk_nope_hd, m.qk_rope_hd, m.v_hd_mla
	if m.q_lora_rank > 0 {
		mla.q_a = gen_pk_raw(p, gguf_tensor(g, tn_(il, "attn_q_a.weight")), dry)
		mla.q_b = gen_pk_raw(p, gguf_tensor(g, tn_(il, "attn_q_b.weight")), dry)
	} else {
		mla.q_b = gen_pk_raw(p, gguf_tensor(g, tn_(il, "attn_q.weight")), dry)
	}
	mla.kv_a = gen_pk_raw(p, gguf_tensor(g, tn_(il, "attn_kv_a_mqa.weight")), dry)
	mla.kv_b = gen_pk_raw(p, gguf_tensor(g, tn_(il, "attn_kv_b.weight")), dry)
	mla.wo = gen_pk_raw(p, gguf_tensor(g, tn_(il, "attn_output.weight")), dry)
}

gen_gpu_pack_mla_norms :: proc(m: ^GenModel, p: ^Packer, il: int, L: ^GenLayer, dry: bool) {
	g := &m.gguf
	if m.q_lora_rank > 0 do L.mla.q_a_norm = gen_pk_f32(p, gguf_tensor(g, tn_(il, "attn_q_a_norm.weight")), dry)
	L.mla.kv_a_norm = gen_pk_f32(p, gguf_tensor(g, tn_(il, "attn_kv_a_norm.weight")), dry)
}

gen_gpu_pack_moe_norms :: proc(m: ^GenModel, p: ^Packer, il: int, L: ^GenLayer, dry: bool) {
	if bt := gen_exp_bias_t(&m.gguf, il); bt != nil do L.g_exp_bias = gen_pk_f32(p, bt, dry)
	else do L.g_exp_bias = 0xFFFFFFFF
}

gen_gpu_pack_moe :: proc(m: ^GenModel, p: ^Packer, il: int, L: ^GenLayer, dry: bool, cached := false) {
	g := &m.gguf
	ne := int(m.n_expert)
	L.g_router = gen_pk_raw(p, gguf_tensor(g, tn_(il, "ffn_gate_inp.weight")), dry)
	gt, ut, dt := gguf_tensor(g, tn_(il, "ffn_gate_exps.weight")), gguf_tensor(g, tn_(il, "ffn_up_exps.weight")), gguf_tensor(g, tn_(il, "ffn_down_exps.weight"))
	if cached { // hot-expert cache: the experts live in the layer's slab (gen_ecache_init); only their geometry is recorded here
		mk :: proc(t: ^GGUF_Tensor) -> GenMat {return {type = t.type, K = u32(t.dims[0]), N = u32(t.dims[1]), bias_off = 0xFFFFFFFF}}
		L.g_e_gate, L.g_e_up, L.g_e_down = mk(gt), mk(ut), mk(dt)
	} else {
		L.g_e_gate, L.g_e_up, L.g_e_down = gen_pk_raw(p, gt, dry), gen_pk_raw(p, ut, dry), gen_pk_raw(p, dt, dry)
	}
	L.g_e_stride = {u32(len(gt.data) / ne), u32(len(ut.data) / ne), u32(len(dt.data) / ne)}
	L.has_shexp = false
	if sg := gen_opt_t(g, tn_(il, "ffn_gate_shexp.weight")); sg != nil {
		L.has_shexp = true
		L.g_sh_gate = gen_pk_raw(p, sg, dry)
		L.g_sh_up = gen_pk_raw(p, gguf_tensor(g, tn_(il, "ffn_up_shexp.weight")), dry)
		L.g_sh_down = gen_pk_raw(p, gguf_tensor(g, tn_(il, "ffn_down_shexp.weight")), dry)
		if gi := gen_opt_t(g, tn_(il, "ffn_gate_inp_shexp.weight")); gi != nil do L.g_sh_inp = gen_pk_raw(p, gi, dry)
	}
}

// Activation scratch for GPU MoE / MLA.  `A` hands out 64-float aligned f32 offsets in acts.
gen_gpu_alloc_acts :: proc(m: ^GenModel, o: ^u32) {
	A :: proc(o: ^u32, n: u32) -> u32 {r := o^; o^ += (n + 63) &~ 63; return r}
	M := m.ubatch
	if m.gpu_moe {
		J := M * m.n_expert_used
		mo := &m.moe_act
		mo.logit = A(o, M * m.n_expert)
		mo.ids = A(o, J)
		mo.wts = A(o, J)
		mo.gate = A(o, J * m.n_ff_exp)
		mo.up = A(o, J * m.n_ff_exp)
		mo.h = A(o, J * m.n_ff_exp)
		mo.yd = A(o, J * m.n_embd)
		mo.sh_gate = A(o, M * m.n_ff_shexp)
		mo.sh_up = A(o, M * m.n_ff_shexp)
		mo.sh_h = A(o, M * m.n_ff_shexp)
		mo.sh_out = A(o, M * m.n_embd)
		mo.sh_g = A(o, M)
	}
	if m.gpu_mla {
		ma := &m.mla_act
		q_hd := m.qk_nope_hd + m.qk_rope_hd
		ma.q_lat = A(o, M * max(m.q_lora_rank, 1))
		ma.q_lat_n = A(o, M * max(m.q_lora_rank, 1))
		ma.q_full = A(o, M * m.n_head * q_hd)
		ma.kv_a = A(o, M * (m.kv_lora_rank + m.qk_rope_hd))
		ma.cn = A(o, M * m.kv_lora_rank)
		ma.mid = A(o, M * m.n_head * m.v_hd_mla)
		for &L in m.layers {
			if L.on_gpu && L.is_mla && L.mla.gpu do L.mla.kvx_off = A(o, m.n_ctx * m.n_head * (m.qk_nope_hd + m.v_hd_mla))
		}
	}
}

// Largest K a quantized activation row can have (sizes the Q8_1 / int8 scratch of gen_mv's gemm path).
gen_gpu_kmax :: proc(m: ^GenModel) -> u32 {
	k := max(m.n_embd, max(m.n_ff, m.n_head * m.hd))
	k = max(k, max(m.n_ff_exp, m.n_ff_shexp))
	if m.has_mla do k = max(k, max(max(m.q_lora_rank, m.kv_lora_rank), m.n_head * m.v_hd_mla))
	return k
}

gen_gpu_make_pipes :: proc(m: ^GenModel) {
	if m.gpu_moe {
		m.p_moe_ops = pipeline_create(m.ctx, "generic_moe", SPV_GEN_MOE)
		if m.gemm.has_mxfp4 do m.p_moe_mx = pipeline_create(m.ctx, "mxfp4_dp4a_moe", SPV_MXFP4_MOE)
	}
	if m.gpu_mla do m.p_mla = pipeline_create(m.ctx, "generic_mla", SPV_GEN_MLA)
}

gen_gpu_destroy :: proc(m: ^GenModel) {
	delete(m.p_moe_mv)
}

@(private = "file")
gen_moe_pipe :: proc(m: ^GenModel, ty: GGML_Type) -> Pipeline {
	if p, ok := m.p_moe_mv[u32(ty)]; ok do return p
	spec := [4]u32{256, 4, 1, u32(ty)}
	spv := gen_tune_is_iq(u32(ty)) ? SPV_GEN_MV_MOE : SPV_GEN_MV_MOE_FAST
	p := pipeline_create(m.ctx, "generic_mv_moe", spv, spec[:])
	m.p_moe_mv[u32(ty)] = p
	return p
}

// Indirect expert matvec: for every slot j in [0, M * n_used): Y[j, :] = W[expert(j)] . X[row(j)].
// x_per_slot: X has one row per slot (down projection); else one per token (gate / up).
@(private = "file")
gen_moe_mv :: proc(m: ^GenModel, cb: vk.CommandBuffer, W: GenMat, stride: u32, x_off, y_off, M: u32, x_per_slot: bool) {
	nu := m.n_expert_used
	J := M * nu
	addr := m.w_bda + W.byte_off
	nx := nu | (x_per_slot ? u32(0x80000000) : 0)
	if W.type == .MXFP4 && m.gemm.has_mxfp4 && !m.mx_exact {
		gemm_mxfp4_prep(&m.gemm, cb, x_off, m.xq, m.xd, W.K, x_per_slot ? J : M)
		pc := [15]u32{u32(addr), u32(addr >> 32), W.N, W.K, 1, m.xq, y_off, 0, 0, 0, m.xd, 0, stride, m.moe_act.ids, nx}
		cmd_dispatch(cb, m.ctx, m.p_moe_mx, (W.N + 3) / 4, J, 1, pc[:])
	} else {
		pc := [16]u32{u32(addr), u32(addr >> 32), u32(W.type), W.N, W.K, x_off, y_off, 0, 0, 0, f32w(1.0), 0xFFFFFFFF, 0, stride, m.moe_act.ids, nx}
		cmd_dispatch(cb, m.ctx, gen_moe_pipe(m, W.type), min((W.N + 3) / 4, 65535), J, 1, pc[:])
	}
	cmd_barrier(cb)
}

// Routed MoE FFN of layer L for M tokens: reads a.xn, writes a.op_out.
gen_gpu_moe :: proc(m: ^GenModel, cb: vk.CommandBuffer, L: ^GenLayer, M: u32) {
	gen_gpu_moe_route(m, cb, L, M)
	gen_gpu_moe_rest(m, cb, L, M)
}

// Router + top-K: writes expert ids (mo.ids, u32) and weights (mo.wts).
gen_gpu_moe_route :: proc(m: ^GenModel, cb: vk.CommandBuffer, L: ^GenLayer, M: u32) {
	a := &m.act
	mo := &m.moe_act
	D, nu, ne := m.n_embd, m.n_expert_used, m.n_expert
	gen_mv(m, cb, L.g_router, a.xn, mo.logit, M)
	flags := (m.quirks.moe_sigmoid ? u32(1) : 0) | (m.quirks.moe_norm_w ? u32(2) : 0) | (L.has_shexp ? u32(4) : 0)
	pr := [14]u32{0, ne, nu, D, mo.logit, mo.ids, mo.wts, L.g_exp_bias, flags, 0, 0, 0, 0, f32w(m.quirks.moe_w_scale)}
	cmd_dispatch(cb, m.ctx, m.p_moe_ops, 1, M, 1, pr[:])
	cmd_barrier(cb)
}

// Routed experts (ids already in mo.ids; slot ids when the layer is cached) + shared expert + weighted combine.
gen_gpu_moe_rest :: proc(m: ^GenModel, cb: vk.CommandBuffer, L: ^GenLayer, M: u32) {
	a := &m.act
	mo := &m.moe_act
	c := m.ctx
	D, nu, ne := m.n_embd, m.n_expert_used, m.n_expert
	J := M * nu
	nff := L.g_e_gate.N
	flags := (m.quirks.moe_sigmoid ? u32(1) : 0) | (m.quirks.moe_norm_w ? u32(2) : 0) | (L.has_shexp ? u32(4) : 0)

	gen_moe_mv(m, cb, L.g_e_gate, L.g_e_stride[0], a.xn, mo.gate, M, false)
	gen_moe_mv(m, cb, L.g_e_up, L.g_e_stride[1], a.xn, mo.up, M, false)
	pact := [12]u32{m.quirks.use_geglu ? 3 : 2, mo.gate, mo.up, mo.h, 0xFFFFFFFF, 0xFFFFFFFF, nff, 0, 0, L.clamp_exp > 0 ? 16 : 0, f32w(L.clamp_exp), 0}
	cmd_dispatch(cb, c, m.p_ops, (nff + 255) / 256, J, 1, pact[:])
	cmd_barrier(cb)
	gen_moe_mv(m, cb, L.g_e_down, L.g_e_stride[2], mo.h, mo.yd, M, true)

	shg: u32 = 0xFFFFFFFF
	if L.has_shexp {
		nffs := L.g_sh_gate.N
		gen_mv(m, cb, L.g_sh_gate, a.xn, mo.sh_gate, M)
		gen_mv(m, cb, L.g_sh_up, a.xn, mo.sh_up, M)
		ps := [12]u32{m.quirks.use_geglu ? 3 : 2, mo.sh_gate, mo.sh_up, mo.sh_h, 0xFFFFFFFF, 0xFFFFFFFF, nffs, 0, 0, L.clamp_ffn > 0 ? 16 : 0, f32w(L.clamp_ffn), 0}
		cmd_dispatch(cb, c, m.p_ops, (nffs + 255) / 256, M, 1, ps[:])
		cmd_barrier(cb)
		gen_mv(m, cb, L.g_sh_down, mo.sh_h, mo.sh_out, M)
		if L.g_sh_inp.N > 0 {
			gen_mv(m, cb, L.g_sh_inp, a.xn, mo.sh_g, M)
			shg = mo.sh_g
		}
	}
	pcb := [14]u32{1, ne, nu, D, 0, mo.ids, mo.wts, 0, flags, mo.yd, a.op_out, mo.sh_out, shg, 0}
	cmd_dispatch(cb, c, m.p_moe_ops, (D + 255) / 256, M, 1, pcb[:])
	cmd_barrier(cb)
}

// MLA attention of layer L for M tokens: reads a.xn, writes a.op_out.
gen_gpu_mla :: proc(m: ^GenModel, cb: vk.CommandBuffer, L: ^GenLayer, M: u32) {
	a := &m.act
	ma := &m.mla_act
	mla := &L.mla
	c := m.ctx
	nh := m.n_head
	ql, kvl, qkn, qkr, vhd := mla.q_lora_rank, mla.kv_lora_rank, mla.qk_nope_hd, mla.qk_rope_hd, mla.v_hd
	assert(m.pos + M <= m.n_ctx, "generic: MLA position exceeds the context")

	if ql > 0 {
		gen_mv(m, cb, mla.q_a, a.xn, ma.q_lat, M)
		gen_rmsnorm(m, cb, ma.q_lat, ma.q_lat_n, mla.q_a_norm, ql, M)
		gen_mv(m, cb, mla.q_b, ma.q_lat_n, ma.q_full, M)
	} else {
		gen_mv(m, cb, mla.q_b, a.xn, ma.q_full, M)
	}
	gen_mv(m, cb, mla.kv_a, a.xn, ma.kv_a, M)

	flags := (m.quirks.rope_neox ? u32(1) : 0) | (m.quirks.is_bidirectional ? u32(2) : 0)
	pc := [20]u32{
		0, ma.q_full, ma.kv_a, ma.cn, mla.lat_off, nh, kvl, qkn, qkr, vhd,
		mla.kv_a_norm, m.rope_freqs, flags, m.n_ctx, mla.kvx_off, ma.mid,
		f32w(m.rope_base), f32w(m.eps), f32w(f32(1.0 / math.sqrt(f64(qkn + qkr)))), 0,
	}
	cmd_dispatch(cb, c, m.p_mla, nh + 1, M, 1, pc[:])
	cmd_barrier(cb)

	// kv_b expansion of the new tokens' latent, appended to the expanded cache at row m.pos
	stride := nh * (qkn + vhd)
	gen_mv(m, cb, mla.kv_b, ma.cn, mla.kvx_off + m.pos * stride, M)

	pc[0] = 1
	cmd_dispatch(cb, c, m.p_mla, nh, M, 1, pc[:])
	cmd_barrier(cb)
	gen_mv(m, cb, mla.wo, ma.mid, a.op_out, M)
}
