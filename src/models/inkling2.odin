package gojo_models

// Specialized GPU-resident Vulkan backend for Thinking Machines Lab Inkling 2 (arch = "inkling2_loop" / "inkling2").
// Looped hybrid SWA/Full-Attention MoE with 16-dim relative-position bias, zero sink, causal + dynamic shortconv,
// block attention residuals, cross-pass loop controllers, and SITU-activated NVFP4/Q5_K/Q8_0 MoE experts.

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:time"
import vk "vendor:vulkan"
import core "../core"

SPV_INKLING2_OPS    :: #load("../../build/shaders/inkling2_ops.spv")
SPV_INKLING2_ATTN   :: #load("../../build/shaders/inkling2_attn.spv")
SPV_INKLING2_MOE    :: #load("../../build/shaders/inkling2_moe.spv")
SPV_INKLING2_MOE_PF :: #load("../../build/shaders/inkling2_moe_pf.spv")
SPV_INKLING2_Q8MV   :: #load("../../build/shaders/inkling2_q8mv.spv")

InkPhysLayer :: struct {
	is_swa:              bool,
	// side f32 weights (offsets in w_f32[])
	attn_norm:           u32,
	attn_q_inp_norm:     u32,
	attn_k_inp_norm:     u32,
	attn_v_inp_norm:     u32,
	attn_q_clip:         u32,
	attn_rel_bias:       u32,
	attn_rel_clip:       u32,
	attn_k_conv:         u32,
	attn_v_conv:         u32,
	attn_post_conv:      u32,
	ffn_post_conv:       u32,
	attn_res_query:      u32, // 0xFFFFFFFF for layer 0
	ffn_res_query:       u32,
	ffn_norm:            u32,
	ffn_gate_inp:        u32,
	ffn_exp_probs_b:     u32, // 0xFFFFFFFF if absent
	ffn_gate_up_scale:   u32, // 0xFFFFFFFF if absent
	ffn_down_scale:      u32, // 0xFFFFFFFF if absent
	// chunked BDA weights
	wq, wk, wv, wo:      core.GenMat,
	wgate, wrel, wsink:  core.GenMat,
	wk_conv_proj:        core.GenMat,
	wv_conv_proj:        core.GenMat,
	ffn_gate_up_exps:    core.GenMat,
	ffn_down_exps:       core.GenMat,
	gu_exp_bytes:        u32,
	dn_exp_bytes:        u32,
}

InkLoopLayer :: struct {
	msg_query:   u32,       // [4, n_embd] in w_f32[]
	ctrl_down:   [4]u32,    // [rank, 2*n_embd]
	ctrl_gain:   [4]u32,    // [n_embd, rank]
	ctrl_forget: [4]u32,    // [n_embd, rank]
}

InkSlot :: struct {
	phys:          int,
	is_swa:        bool,
	k_off, v_off:  u32, // f16 offsets in kvbuf
	kv_cap:        u32,
	conv_k:        u32, // f32 offsets in acts
	conv_v:        u32,
	conv_attn:     u32,
	conv_ffn:      u32,
}

InkAct :: struct {
	cur, inp_sa, ffn_inp:    u32,
	in_q, in_k, in_v:        u32,
	blocks:                  u32, // 5 slots of [ubatch, n_embd]
	prelude:                 u32, // [ubatch, n_embd]
	prelude_blk:             u32, // 2 slots of [ubatch, n_embd]
	bank:                    u32, // 3 slots of [ubatch, n_embd]
	bank_out:                u32, // [ubatch, n_embd]
	blk_stride:              u32, // ubatch * n_embd
	msgs:                    u32, // [4, ubatch, n_embd]
	ctrl_in:                 u32, // 3 * [ubatch, 2*n_embd] (parallel Q/K/V loop controllers!)
	ctrl_h:                  u32, // 3 * [ubatch, rank]
	ctrl_g, ctrl_f:          u32, // 3 * [ubatch, n_embd]
	q, k, v, r, sinks:       u32,
	agate, attn_out:         u32,
	k_dyn, v_dyn:            u32,
	attn_part:               u32, // split-K partials
	router_logits:           u32,
	topk_ids, topk_wts:      u32,
	moe_bucket:              u32, // 512 + ubatch * top_k
	moe_gu:                  u32, // ubatch * top_k * 2 * n_ff_exp (for prefill coopmat gate_up)
	moe_mid, moe_out:        u32,
	ffn_out:                 u32,
	logits:                  u32,
	conv_base, conv_total:   u32,
	total:                   u32,
}

Inkling2Model :: struct {
	ctx:                 ^core.VkCtx,
	gguf:                core.GGUF_File,
	arch:                string,
	n_phys, n_slot:      u32,
	core_start, core_end: u32,
	n_passes, gate_rank: u32,
	n_embd, n_ff_exp:    u32,
	n_head, n_kv, hd:    u32,
	n_expert, top_k:     u32,
	n_vocab_padded:      u32,
	n_vocab_unpadded:    u32,
	n_swa, n_conv:       u32,
	n_rel, n_rel_extent: u32,
	attn_res_block_size: u32,
	log_scale_floor:     u32,
	n_ctx, ubatch:       u32,
	eps, qk_clip:        f32,
	rel_clip:            f32,
	log_scale_alpha:     f32,
	situ_beta:           f32,
	situ_linear_beta:    f32,
	expert_weights_scale: f32,
	logit_softcap:       f32,

	tok_embd, output:    core.GenMat,
	tok_norm:            u32,
	output_norm:         u32,
	output_res_query:    u32,
	phys:                []InkPhysLayer,
	loop_layers:         []InkLoopLayer,
	slots:               []InkSlot,
	fw:                  core.FreeWeights,
	engram:              core.EngramSidecar,

	weights, acts, kvbuf, params, io: core.Buffer,
	snap:     core.SnapBuf, // serve prefix checkpoint: conv state + SWA rings
	snap_eng: int,          // engram seq_toks length at the checkpoint
	w_chunks:            [dynamic]core.Buffer,
	act:                 InkAct,
	p_ops, p_attn, p_moe, p_moe_pf, p_q8mv: core.Pipeline,
	gemm:                core.GemmCtx,
	work_cb:             vk.CommandBuffer,
	decode_cbs:          [3]vk.CommandBuffer, // pre-recorded M=1 CBs for n_splits = 1, 4, 8
	pos:                 u32,
}

@(private = "file")
ink_tn :: proc(p: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", p, s)}

@(private = "file")
ink_u_or_arr0 :: proc(g: ^core.GGUF_File, key: string, def: u64 = 0) -> u64 {
	if v, ok := g.kv[key]; ok {
		#partial switch x in v {
		case u64: return x
		case i64: return u64(x)
		case []core.GGUF_Value:
			if len(x) > 0 {
				#partial switch e in x[0] {
				case u64: return e
				case i64: return u64(e)
				}
			}
		}
	}
	return def
}

@(private = "file")
ink_pk_f32 :: proc(p: ^core.Packer, t: ^core.GGUF_Tensor, dry: bool) -> u32 {
	n := 1
	for d in 0 ..< int(t.n_dims) do n *= int(t.dims[d])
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
	case: fmt.panicf("inkling2: unsupported f32-side tensor type %v (%s)", t.type, t.name)
	}
	return u32(off / 4)
}

@(private = "file")
ink_pack_side :: proc(m: ^Inkling2Model, p: ^core.Packer, dry: bool) {
	g := &m.gguf
	m.tok_norm = ink_pk_f32(p, core.gguf_tensor(g, "token_embd_norm.weight"), dry)
	m.output_norm = ink_pk_f32(p, core.gguf_tensor(g, "output_norm.weight"), dry)
	m.output_res_query = ink_pk_f32(p, core.gguf_tensor(g, "output_res_query.weight"), dry)

	for i in 0 ..< int(m.n_phys) {
		L := &m.phys[i]
		if L.is_swa {
			L.attn_norm = ink_pk_f32(p, core.gguf_tensor(g, ink_tn(i, "attn_norm.weight")), dry)
		} else {
			L.attn_q_inp_norm = ink_pk_f32(p, core.gguf_tensor(g, ink_tn(i, "attn_q_inp_norm.weight")), dry)
			L.attn_k_inp_norm = ink_pk_f32(p, core.gguf_tensor(g, ink_tn(i, "attn_k_inp_norm.weight")), dry)
			L.attn_v_inp_norm = ink_pk_f32(p, core.gguf_tensor(g, ink_tn(i, "attn_v_inp_norm.weight")), dry)
		}
		L.attn_q_clip    = ink_pk_f32(p, core.gguf_tensor(g, ink_tn(i, "attn_q_clip.weight")), dry)
		L.attn_rel_bias  = ink_pk_f32(p, core.gguf_tensor(g, ink_tn(i, "attn_rel_bias.weight")), dry)
		L.attn_rel_clip  = ink_pk_f32(p, core.gguf_tensor(g, ink_tn(i, "attn_rel_clip.weight")), dry)
		L.attn_k_conv    = ink_pk_f32(p, core.gguf_tensor(g, ink_tn(i, "attn_k_conv.weight")), dry)
		L.attn_v_conv    = ink_pk_f32(p, core.gguf_tensor(g, ink_tn(i, "attn_v_conv.weight")), dry)
		L.attn_post_conv = ink_pk_f32(p, core.gguf_tensor(g, ink_tn(i, "attn_post_conv.weight")), dry)
		L.ffn_post_conv  = ink_pk_f32(p, core.gguf_tensor(g, ink_tn(i, "ffn_post_conv.weight")), dry)
		if i > 0 {
			L.attn_res_query = ink_pk_f32(p, core.gguf_tensor(g, ink_tn(i, "attn_res_query.weight")), dry)
		} else {
			L.attn_res_query = 0xFFFFFFFF
		}
		L.ffn_res_query = ink_pk_f32(p, core.gguf_tensor(g, ink_tn(i, "ffn_res_query.weight")), dry)
		L.ffn_norm      = ink_pk_f32(p, core.gguf_tensor(g, ink_tn(i, "ffn_norm.weight")), dry)
		L.ffn_gate_inp  = ink_pk_f32(p, core.gguf_tensor(g, ink_tn(i, "ffn_gate_inp.weight")), dry)
		if t := core.gen_opt_t(g, ink_tn(i, "exp_probs_b.bias")); t != nil {
			L.ffn_exp_probs_b = ink_pk_f32(p, t, dry)
		} else {
			L.ffn_exp_probs_b = 0xFFFFFFFF
		}
		if t := core.gen_opt_t(g, ink_tn(i, "ffn_gate_up_exps.scale")); t != nil {
			L.ffn_gate_up_scale = ink_pk_f32(p, t, dry)
		} else {
			L.ffn_gate_up_scale = 0xFFFFFFFF
		}
		if t := core.gen_opt_t(g, ink_tn(i, "ffn_down_exps.scale")); t != nil {
			L.ffn_down_scale = ink_pk_f32(p, t, dry)
		} else {
			L.ffn_down_scale = 0xFFFFFFFF
		}
	}

	ctrl_names := [4]string{"q", "k", "v", "ffn"}
	for li in 0 ..< len(m.loop_layers) {
		il := int(m.core_start) + li
		LL := &m.loop_layers[li]
		LL.msg_query = ink_pk_f32(p, core.gguf_tensor(g, ink_tn(il, "loop_msg_query.weight")), dry)
		for c in 0 ..< 4 {
			LL.ctrl_down[c]   = ink_pk_f32(p, core.gguf_tensor(g, fmt.tprintf("blk.%d.loop_%s_ctrl_down.weight", il, ctrl_names[c])), dry)
			LL.ctrl_gain[c]   = ink_pk_f32(p, core.gguf_tensor(g, fmt.tprintf("blk.%d.loop_%s_ctrl_gain.weight", il, ctrl_names[c])), dry)
			LL.ctrl_forget[c] = ink_pk_f32(p, core.gguf_tensor(g, fmt.tprintf("blk.%d.loop_%s_ctrl_forget.weight", il, ctrl_names[c])), dry)
		}
	}

	core.freeweights_pack(&m.fw, p, dry)
	if !dry do core.uploader_flush(m.ctx, &p.up)
}

@(private = "file")
ink_pack_chunks :: proc(m: ^Inkling2Model, up: ^core.Uploader) -> int {
	g := &m.gguf
	Item :: struct {dst: ^core.GenMat, t: ^core.GGUF_Tensor, off: int}
	items := make([dynamic]Item, 0, 2 + int(m.n_phys) * 12)
	defer delete(items)
	add :: proc(items: ^[dynamic]Item, g: ^core.GGUF_File, dst: ^core.GenMat, name: string) {
		append(items, Item{dst, core.gguf_tensor(g, name), 0})
	}
	add(&items, g, &m.tok_embd, "token_embd.weight")
	add(&items, g, &m.output, "output.weight")
	for i in 0 ..< int(m.n_phys) {
		L := &m.phys[i]
		add(&items, g, &L.wq, ink_tn(i, "attn_q.weight"))
		add(&items, g, &L.wk, ink_tn(i, "attn_k.weight"))
		add(&items, g, &L.wv, ink_tn(i, "attn_v.weight"))
		add(&items, g, &L.wo, ink_tn(i, "attn_output.weight"))
		add(&items, g, &L.wgate, ink_tn(i, "attn_gate.weight"))
		add(&items, g, &L.wrel, ink_tn(i, "attn_rel.weight"))
		add(&items, g, &L.wsink, ink_tn(i, "attn_sink_proj.weight"))
		if !L.is_swa {
			add(&items, g, &L.wk_conv_proj, ink_tn(i, "attn_k_conv_proj.weight"))
			add(&items, g, &L.wv_conv_proj, ink_tn(i, "attn_v_conv_proj.weight"))
		}
		add(&items, g, &L.ffn_gate_up_exps, ink_tn(i, "ffn_gate_up_exps.weight"))
		add(&items, g, &L.ffn_down_exps, ink_tn(i, "ffn_down_exps.weight"))
	}

	MAX_CHUNK :: 512 << 20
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
			it := items[k]
			for o := 0; o < len(it.t.data); o += 32 << 20 {
				n := min(32 << 20, len(it.t.data) - o)
				copy(core.uploader_alloc(m.ctx, up, chunk, it.off + o, n), it.t.data[o:][:n])
			}
			it.dst^ = core.GenMat{
				byte_off = bda + u64(it.off),
				type     = it.t.type,
				K        = u32(it.t.dims[0]),
				N        = u32(it.t.dims[1]),
				bias_off = 0xFFFFFFFF,
			}
		}
		core.uploader_flush(m.ctx, up)
		total += sz
		i = j
	}
	// Compute per-expert byte strides for 3D expert tensors
	for p in 0 ..< int(m.n_phys) {
		L := &m.phys[p]
		elems_gu, bytes_gu := core.ggml_block_size(L.ffn_gate_up_exps.type)
		L.gu_exp_bytes = u32((int(L.ffn_gate_up_exps.K) / elems_gu) * bytes_gu * int(L.ffn_gate_up_exps.N))
		elems_dn, bytes_dn := core.ggml_block_size(L.ffn_down_exps.type)
		L.dn_exp_bytes = u32((int(L.ffn_down_exps.K) / elems_dn) * bytes_dn * int(L.ffn_down_exps.N))
	}
	return total
}

inkling2_load :: proc(ctx: ^core.VkCtx, path: string, n_ctx_req: int = 0, ubatch_req: int = 0) -> (m: Inkling2Model, ok: bool) {
	t0 := time.tick_now()
	m.ctx = ctx
	g, gok := core.gguf_open(path)
	if !gok do return
	m.gguf = g

	arch := "inkling2_loop"
	if v, has := g.kv["general.architecture"]; has {
		if s, is_s := v.(string); is_s do arch = s
	}
	m.arch = arch
	u := proc(g: ^core.GGUF_File, a, k: string, def: u64 = 0) -> u32 {
		return u32(ink_u_or_arr0(g, fmt.tprintf("%s.%s", a, k), def))
	}
	f := proc(g: ^core.GGUF_File, a, k: string, def: f64 = 0) -> f32 {
		key := fmt.tprintf("%s.%s", a, k)
		if v, has := g.kv[key]; has {
			#partial switch x in v {
			case f64: return f32(x)
			case u64: return f32(x)
			case i64: return f32(x)
			}
		}
		return f32(def)
	}

	m.n_phys              = u(&g, arch, "block_count")
	m.n_embd              = u(&g, arch, "embedding_length")
	m.n_ff_exp            = u(&g, arch, "expert_feed_forward_length", u64(u(&g, arch, "feed_forward_length")))
	m.n_head              = u(&g, arch, "attention.head_count")
	m.n_kv                = u(&g, arch, "attention.head_count_kv")
	m.hd                  = u(&g, arch, "attention.key_length", 128)
	m.n_expert            = u(&g, arch, "expert_count")
	m.top_k               = u(&g, arch, "expert_used_count")
	m.n_vocab_padded      = u(&g, arch, "vocab_size")
	m.n_vocab_unpadded    = u(&g, arch, "vocab_size_unpadded", u64(m.n_vocab_padded))
	m.n_swa               = u(&g, arch, "attention.sliding_window", 1024)
	m.n_conv              = u(&g, arch, "shortconv.l_cache", 4)
	m.n_rel               = u(&g, arch, "attention.relative_length", 16)
	m.n_rel_extent        = u(&g, arch, "attention.relative_extent", 1024)
	m.attn_res_block_size = u(&g, arch, "attn_res.block_size", 6)
	m.log_scale_floor     = u(&g, arch, "attention.log_scale_floor", 8192)
	m.eps                 = f(&g, arch, "attention.layer_norm_rms_epsilon", 1e-6)
	m.qk_clip             = f(&g, arch, "attention.qk_clip", 22.627417)
	m.rel_clip            = f(&g, arch, "attention.relative_clip", 8.0)
	m.log_scale_alpha     = f(&g, arch, "attention.log_scale_alpha", 0.1)
	m.situ_beta           = f(&g, arch, "activation.situ_beta", 4.0)
	m.situ_linear_beta    = f(&g, arch, "activation.situ_linear_beta", 25.0)
	m.expert_weights_scale = f(&g, arch, "expert_weights_scale", 8.0)
	m.logit_softcap       = f(&g, arch, "final_logit_softcapping", 0.0)

	if arch == "inkling2_loop" {
		m.core_start = u(&g, arch, "loop.start")
		m.core_end   = u(&g, arch, "loop.end")
		m.n_passes   = u(&g, arch, "loop.count")
		m.gate_rank  = u(&g, arch, "loop.gate_rank")
		m.n_slot     = m.n_phys + (m.n_passes - 1) * (m.core_end - m.core_start)
	} else {
		m.n_passes = 1
		m.n_slot   = m.n_phys
	}

	m.n_ctx = n_ctx_req > 0 ? u32(n_ctx_req) : 65536
	m.ubatch = ubatch_req > 0 ? u32(min(ubatch_req, 128)) : 128

	m.phys = make([]InkPhysLayer, m.n_phys)
	if pat, has := g.kv[fmt.tprintf("%s.attention.sliding_window_pattern", arch)]; has {
		if arr, is_arr := pat.([]core.GGUF_Value); is_arr {
			for i in 0 ..< min(len(arr), int(m.n_phys)) {
				if b, is_b := arr[i].(bool); is_b do m.phys[i].is_swa = b
			}
		}
	}
	if m.core_end > m.core_start {
		m.loop_layers = make([]InkLoopLayer, m.core_end - m.core_start)
	}
	m.slots = make([]InkSlot, m.n_slot)
	for il in 0 ..< int(m.n_slot) {
		p := il < int(m.n_phys) ? il : int(m.core_start) + (il - int(m.n_phys)) % int(m.core_end - m.core_start)
		m.slots[il].phys = p
		m.slots[il].is_swa = m.phys[p].is_swa
		m.slots[il].kv_cap = m.phys[p].is_swa ? m.n_swa : m.n_ctx
	}

	core.freeweights_init(&m.fw, path, &m.gguf, arch, m.n_embd, m.n_slot)

	// Pack side F32 weights
	pk := core.Packer{ctx = ctx, dst = &m.weights}
	ink_pack_side(&m, &pk, true)
	m.weights = core.buffer_create(ctx, max(core.align_up(pk.off, 256), 256), .Device, bda = true)
	pk.off = 0
	core.uploader_init(ctx, &pk.up, 64 << 20)
	ink_pack_side(&m, &pk, false)

	// Pack chunked BDA weights
	chunk_bytes := ink_pack_chunks(&m, &pk.up)
	core.uploader_destroy(ctx, &pk.up)

	// Allocate KV cache (f16)
	kv_dim := m.n_kv * m.hd
	kv_f16: u64 = 0
	for il in 0 ..< int(m.n_slot) {
		s := &m.slots[il]
		s.k_off = u32(kv_f16); kv_f16 += u64(s.kv_cap) * u64(kv_dim)
		s.v_off = u32(kv_f16); kv_f16 += u64(s.kv_cap) * u64(kv_dim)
	}
	m.kvbuf = core.buffer_create(ctx, max(int(kv_f16 * 2), 256), .Device)

	// Layout activations buffer
	B := m.ubatch
	D := m.n_embd
	HQ := m.n_head * m.hd
	HKV := m.n_kv * m.hd
	off: u32 = 0
	alloc_a :: proc(off: ^u32, n: u32) -> u32 {
		r := (off^ + 63) & ~u32(63)
		off^ = r + n
		return r
	}
	a := &m.act
	a.blk_stride    = B * D
	a.cur           = alloc_a(&off, B * D)
	a.inp_sa        = alloc_a(&off, B * D)
	a.ffn_inp       = alloc_a(&off, B * D)
	a.in_q          = alloc_a(&off, B * D)
	a.in_k          = alloc_a(&off, B * D)
	a.in_v          = alloc_a(&off, B * D)
	a.blocks        = alloc_a(&off, 5 * B * D)
	a.prelude       = alloc_a(&off, B * D)
	a.prelude_blk   = alloc_a(&off, 2 * B * D)
	a.bank          = alloc_a(&off, 3 * B * D)
	a.bank_out      = alloc_a(&off, B * D)
	a.msgs          = alloc_a(&off, 4 * B * D)
	a.ctrl_in       = alloc_a(&off, 3 * B * 2 * D)
	a.ctrl_h        = alloc_a(&off, 3 * B * max(m.gate_rank, 1))
	a.ctrl_g        = alloc_a(&off, 3 * B * D)
	a.ctrl_f        = alloc_a(&off, 3 * B * D)
	a.q             = alloc_a(&off, B * HQ)
	a.k             = alloc_a(&off, B * HKV)
	a.v             = alloc_a(&off, B * HKV)
	a.r             = alloc_a(&off, B * m.n_head * m.n_rel)
	a.sinks         = alloc_a(&off, B * m.n_head)
	a.agate         = alloc_a(&off, B * HQ)
	a.attn_out      = alloc_a(&off, B * HQ)
	a.k_dyn         = alloc_a(&off, B * m.n_kv * m.n_conv)
	a.v_dyn         = alloc_a(&off, B * m.n_kv * m.n_conv)
	a.attn_part     = alloc_a(&off, B * m.n_head * 16 * 130)
	a.router_logits = alloc_a(&off, B * m.n_expert)
	a.topk_ids      = alloc_a(&off, B * m.top_k)
	a.topk_wts      = alloc_a(&off, B * m.top_k)
	a.moe_bucket    = alloc_a(&off, 512 + B * m.top_k)
	a.moe_gu        = alloc_a(&off, B * m.top_k * 2 * m.n_ff_exp)
	a.moe_mid       = alloc_a(&off, B * m.top_k * m.n_ff_exp)
	a.moe_out       = alloc_a(&off, B * m.top_k * D)
	a.ffn_out       = alloc_a(&off, B * D)
	a.logits        = alloc_a(&off, m.n_vocab_padded)

	a.conv_base = off
	cm1 := m.n_conv - 1
	for il in 0 ..< int(m.n_slot) {
		s := &m.slots[il]
		s.conv_k    = alloc_a(&off, HKV * cm1)
		s.conv_v    = alloc_a(&off, HKV * cm1)
		s.conv_attn = alloc_a(&off, D * cm1)
		s.conv_ffn  = alloc_a(&off, D * cm1)
	}
	a.conv_total = off - a.conv_base
	a.total = off

	m.acts   = core.buffer_create(ctx, int(a.total) * 4, .Device)
	m.params = core.buffer_create(ctx, (4 + int(B)) * 4 + 256, .Device_Host)
	m.io     = core.buffer_create(ctx, max(int(m.n_vocab_unpadded) * 4, 4096), .Host)

	core.vk_bind_buffers(ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})

	m.p_ops    = core.pipeline_create(ctx, "inkling2_ops", SPV_INKLING2_OPS)
	m.p_attn   = core.pipeline_create(ctx, "inkling2_attn", SPV_INKLING2_ATTN)
	m.p_moe    = core.pipeline_create(ctx, "inkling2_moe", SPV_INKLING2_MOE)
	if ctx.coopmat do m.p_moe_pf = core.pipeline_create(ctx, "inkling2_moe_pf", SPV_INKLING2_MOE_PF)
	m.p_q8mv   = core.pipeline_create(ctx, "inkling2_q8mv", SPV_INKLING2_Q8MV)
	core.gemm_init(&m.gemm, ctx, want_q4k = false, want_q8 = false, want_multi = true)
	core.freeweights_pipeline(&m.fw, ctx)
	core.engram_maybe_init(&m.engram, ctx, path, m.n_embd, m.ubatch)

	m.work_cb = core.cmd_alloc(ctx)
	splits_tbl := [3]u32{1, 4, 8}
	for si in 0 ..< 3 {
		m.decode_cbs[si] = core.cmd_alloc(ctx)
		core.cmd_begin(ctx, m.decode_cbs[si], false)
		ink_record_graph(&m, m.decode_cbs[si], 1, true, splits_tbl[si])
		core.cmd_end(m.decode_cbs[si])
	}
	inkling2_reset(&m)

	fmt.eprintfln("inkling2: loaded %s (%d phys / %d logical, d=%d, h=%d/%d, exp=%d/%d, ctx=%d, %.1f MiB w + %.1f MiB kv + %.1f MiB act) in %.2fs",
		m.arch, m.n_phys, m.n_slot, m.n_embd, m.n_head, m.n_kv, m.top_k, m.n_expert, m.n_ctx,
		f64(pk.off + chunk_bytes) / (1024 * 1024), f64(kv_f16 * 2) / (1024 * 1024),
		f64(u64(a.total) * 4) / (1024 * 1024), time.duration_seconds(time.tick_since(t0)))
	return m, true
}

inkling2_destroy :: proc(m: ^Inkling2Model) {
	ctx := m.ctx
	vk.DeviceWaitIdle(ctx.device)
	core.snap_destroy(ctx, &m.snap)
	core.engram_destroy(&m.engram)
	core.buffer_destroy(ctx, &m.weights)
	core.buffer_destroy(ctx, &m.acts)
	core.buffer_destroy(ctx, &m.kvbuf)
	core.buffer_destroy(ctx, &m.params)
	core.buffer_destroy(ctx, &m.io)
	for &b in m.w_chunks do core.buffer_destroy(ctx, &b)
	delete(m.w_chunks)
	delete(m.phys)
	delete(m.loop_layers)
	delete(m.slots)
	core.gguf_close(&m.gguf)
}

// Serve prefix checkpoint: the rolling conv state and the SWA rings (kv_cap == n_swa, no slack) change under later tokens;
// global-attention KV is flat per position and the engram history is a prefix, so both are truncated, not copied.
inkling2_snap_save :: proc(m: ^Inkling2Model) -> bool {
	if len(m.snap.regions) == 0 {
		core.snap_add_acts(&m.snap, m.act.conv_base, m.act.conv_total)
		kv_dim := u64(m.n_kv) * u64(m.hd)
		for s in m.slots {
			if !s.is_swa do continue
			core.snap_add_kv_f16(&m.snap, u64(s.k_off), u64(s.kv_cap) * kv_dim)
			core.snap_add_kv_f16(&m.snap, u64(s.v_off), u64(s.kv_cap) * kv_dim)
		}
	}
	m.snap_eng = len(m.engram.seq_toks)
	return core.snap_save_regions(m.ctx, m.work_cb, &m.snap, &m.acts, &m.kvbuf, m.pos)
}

inkling2_snap_restore :: proc(m: ^Inkling2Model) -> bool {
	pos, ok := core.snap_restore_regions(m.ctx, m.work_cb, &m.snap, &m.acts, &m.kvbuf)
	if !ok do return false
	m.pos = pos
	if m.engram.enabled && len(m.engram.seq_toks) >= m.snap_eng do resize(&m.engram.seq_toks, m.snap_eng)
	return true
}

inkling2_reset :: proc(m: ^Inkling2Model) {
	core.snap_invalidate(&m.snap)
	core.engram_reset(&m.engram)
	m.pos = 0
	core.cmd_begin(m.ctx, m.work_cb, true)
	vk.CmdFillBuffer(m.work_cb, m.acts.buf, vk.DeviceSize(u64(m.act.conv_base) * 4), vk.DeviceSize(u64(m.act.conv_total) * 4), 0)
	core.cmd_barrier(m.work_cb)
	core.cmd_end(m.work_cb)
	core.submit_wait(m.ctx, m.work_cb)
}

@(private = "file")
InkOpsPC :: struct {
	op, a_off, b_off, c_off: u32,
	w0_off, w1_off, d_off:   u32,
	D, M, N:                 u32,
	f0, f1:                  f32,
	u0, u1, u2, u3:          u32,
}

@(private = "file")
ink_ops :: proc(m: ^Inkling2Model, cb: vk.CommandBuffer, gx, gy, gz: u32, pc: InkOpsPC, bar := true) {
	p := pc
	core.cmd_dispatch(cb, m.ctx, m.p_ops, gx, gy, gz, slice.from_ptr(cast(^u32)&p, size_of(InkOpsPC) / 4))
	if bar do core.cmd_barrier(cb)
}

@(private = "file")
ink_f32_mm :: proc(m: ^Inkling2Model, cb: vk.CommandBuffer, x_off, w_off, y_off, K, N, M: u32, bar := true) {
	if K <= 256 {
		ink_ops(m, cb, (N + 255) / 256, M, 1, InkOpsPC{
			op = 6, a_off = x_off, w0_off = w_off, c_off = y_off, D = K, M = M, N = N, u0 = 1,
		}, bar)
	} else {
		ink_ops(m, cb, N, M, 1, InkOpsPC{
			op = 6, a_off = x_off, w0_off = w_off, c_off = y_off, D = K, M = M, N = N, u0 = 0,
		}, bar)
	}
}

@(private = "file")
ink_copy :: proc(m: ^Inkling2Model, cb: vk.CommandBuffer, src, dst, count: u32, bar := true) {
	ink_ops(m, cb, (count + 255) / 256, 1, 1, InkOpsPC{
		op = 8, a_off = src, b_off = 0xFFFFFFFF, c_off = dst, D = count, M = 1,
	}, bar)
}

@(private = "file")
ink_add :: proc(m: ^Inkling2Model, cb: vk.CommandBuffer, a, b, dst, count: u32, bar := true) {
	ink_ops(m, cb, (count + 255) / 256, 1, 1, InkOpsPC{
		op = 8, a_off = a, b_off = b, c_off = dst, D = count, M = 1,
	}, bar)
}

@(private = "file")
ink_mix :: proc(m: ^Inkling2Model, cb: vk.CommandBuffer, blocks_off, n_blk, cur_off, q_off, out_off, n_q, out_q_stride, M: u32, bar := true) {
	ink_ops(m, cb, n_q, M, 1, InkOpsPC{
		op = 3, a_off = blocks_off, b_off = cur_off, c_off = out_off, w0_off = q_off,
		D = m.n_embd, M = M, N = n_blk,
		f0 = 1e-6, f1 = 1.0 / math.sqrt(f32(m.n_embd)),
		u0 = m.act.blk_stride, u1 = out_q_stride,
	}, bar)
}

@(private = "file")
ink_control :: proc(m: ^Inkling2Model, cb: vk.CommandBuffer, cur_off, msg_off, out_off: u32, LL: ^InkLoopLayer, ctrl: int, M: u32) {
	D := m.n_embd
	a := &m.act
	ink_ops(m, cb, M, 1, 1, InkOpsPC{
		op = 4, a_off = cur_off, b_off = msg_off, c_off = a.ctrl_in, D = D, M = M,
	})
	ink_f32_mm(m, cb, a.ctrl_in, LL.ctrl_down[ctrl], a.ctrl_h, 2 * D, m.gate_rank, M)
	ink_f32_mm(m, cb, a.ctrl_h, LL.ctrl_gain[ctrl], a.ctrl_g, m.gate_rank, D, M, bar = false)
	ink_f32_mm(m, cb, a.ctrl_h, LL.ctrl_forget[ctrl], a.ctrl_f, m.gate_rank, D, M, bar = true)
	ink_ops(m, cb, (M * D + 255) / 256, 1, 1, InkOpsPC{
		op = 5, a_off = cur_off, b_off = msg_off, c_off = a.ctrl_g, d_off = a.ctrl_f,
		D = D, M = M, u0 = out_off,
	})
}

@(private = "file")
ink_mat :: proc(m: ^Inkling2Model, cb: vk.CommandBuffer, W: core.GenMat, x_off, y_off, M: u32) {
	if M <= 4 && (W.type == .Q8_0 || W.type == .BF16) {
		pc := [7]u32{
			u32(W.byte_off), u32(W.byte_off >> 32), u32(W.type), W.N, W.K, x_off, y_off,
		}
		core.cmd_dispatch(cb, m.ctx, m.p_q8mv, (W.N + 7) / 8, M, 1, pc[:])
		return
	}
	core.gemm_mat(&m.gemm, cb, W, x_off, 0, 0, 0, y_off, M)
}

@(private = "file")
ink_control_qkv :: proc(m: ^Inkling2Model, cb: vk.CommandBuffer, cur_q, cur_k, cur_v: u32, LL: ^InkLoopLayer, M: u32) {
	D := m.n_embd
	a := &m.act
	s_in := m.ubatch * 2 * D
	s_h  := m.ubatch * max(m.gate_rank, 1)
	s_g  := m.ubatch * D
	curs := [3]u32{cur_q, cur_k, cur_v}
	outs := [3]u32{a.in_q, a.in_k, a.in_v}
	for c in 0 ..< 3 {
		ink_ops(m, cb, M, 1, 1, InkOpsPC{
			op = 4, a_off = curs[c], b_off = a.msgs + u32(c) * a.blk_stride, c_off = a.ctrl_in + u32(c) * s_in, D = D, M = M,
		}, bar = (c == 2))
	}
	for c in 0 ..< 3 {
		ink_f32_mm(m, cb, a.ctrl_in + u32(c) * s_in, LL.ctrl_down[c], a.ctrl_h + u32(c) * s_h, 2 * D, m.gate_rank, M, bar = (c == 2))
	}
	for c in 0 ..< 3 {
		ink_f32_mm(m, cb, a.ctrl_h + u32(c) * s_h, LL.ctrl_gain[c], a.ctrl_g + u32(c) * s_g, m.gate_rank, D, M, bar = false)
		ink_f32_mm(m, cb, a.ctrl_h + u32(c) * s_h, LL.ctrl_forget[c], a.ctrl_f + u32(c) * s_g, m.gate_rank, D, M, bar = (c == 2))
	}
	for c in 0 ..< 3 {
		ink_ops(m, cb, (M * D + 255) / 256, 1, 1, InkOpsPC{
			op = 5, a_off = curs[c], b_off = a.msgs + u32(c) * a.blk_stride,
			c_off = a.ctrl_g + u32(c) * s_g, d_off = a.ctrl_f + u32(c) * s_g,
			D = D, M = M, u0 = outs[c],
		}, bar = (c == 2))
	}
}

@(private = "file")
ink_record_layer :: proc(m: ^Inkling2Model, cb: vk.CommandBuffer, il, ip: int, M: u32, n_blk: ^u32, has_msg: bool, LL: ^InkLoopLayer, fixed_splits: u32 = 0) {
	a := &m.act
	L := &m.phys[ip]
	S := &m.slots[il]
	D := m.n_embd
	HQ := m.n_head * m.hd
	HKV := m.n_kv * m.hd

	// Attention inputs via block attn-res mix (inpSA stays untouched in a.cur until attn_post_conv!)
	if L.attn_res_query != 0xFFFFFFFF {
		if L.is_swa {
			ink_mix(m, cb, a.blocks, n_blk^, a.cur, L.attn_res_query, a.in_q, 1, a.blk_stride, M)
			if has_msg do ink_control_qkv(m, cb, a.in_q, a.in_q, a.in_q, LL, M)
		} else {
			ink_mix(m, cb, a.blocks, n_blk^, a.cur, L.attn_res_query, a.in_q, 3, a.in_k - a.in_q, M)
			if has_msg do ink_control_qkv(m, cb, a.in_q, a.in_k, a.in_v, LL, M)
		}
	} else {
		if has_msg {
			ink_control_qkv(m, cb, a.cur, a.cur, a.cur, LL, M)
		} else {
			// Layer 0 (SWA, no res query, no msg): read directly from a.cur into a.in_q via RMSNorm below!
		}
	}

	// Input RMSNorms
	q_src := (L.attn_res_query == 0xFFFFFFFF && !has_msg) ? a.cur : a.in_q
	if L.is_swa && !has_msg {
		ink_ops(m, cb, M, 1, 1, InkOpsPC{op = 0, a_off = q_src, c_off = a.in_q, w0_off = L.attn_norm, D = D, f0 = m.eps})
	} else if L.is_swa {
		ink_ops(m, cb, M, 1, 1, InkOpsPC{op = 0, a_off = a.in_q, c_off = a.in_q, w0_off = L.attn_norm, D = D, f0 = m.eps}, bar = false)
		ink_ops(m, cb, M, 1, 1, InkOpsPC{op = 0, a_off = a.in_k, c_off = a.in_k, w0_off = L.attn_norm, D = D, f0 = m.eps}, bar = false)
		ink_ops(m, cb, M, 1, 1, InkOpsPC{op = 0, a_off = a.in_v, c_off = a.in_v, w0_off = L.attn_norm, D = D, f0 = m.eps}, bar = true)
	} else {
		ink_ops(m, cb, M, 1, 1, InkOpsPC{op = 0, a_off = a.in_q, c_off = a.in_q, w0_off = L.attn_q_inp_norm, D = D, f0 = m.eps}, bar = false)
		ink_ops(m, cb, M, 1, 1, InkOpsPC{op = 0, a_off = a.in_k, c_off = a.in_k, w0_off = L.attn_k_inp_norm, D = D, f0 = m.eps}, bar = false)
		ink_ops(m, cb, M, 1, 1, InkOpsPC{op = 0, a_off = a.in_v, c_off = a.in_v, w0_off = L.attn_v_inp_norm, D = D, f0 = m.eps}, bar = true)
	}
	in_k_off := (L.is_swa && !has_msg) ? a.in_q : a.in_k
	in_v_off := (L.is_swa && !has_msg) ? a.in_q : a.in_v

	// Q, K, V, R, sinks, agate (+ dynamic conv taps on full-attn layers)
	ink_mat(m, cb, L.wq, a.in_q, a.q, M)
	ink_mat(m, cb, L.wk, in_k_off, a.k, M)
	ink_mat(m, cb, L.wv, in_v_off, a.v, M)
	ink_mat(m, cb, L.wrel, a.in_q, a.r, M)
	ink_mat(m, cb, L.wsink, a.in_q, a.sinks, M)
	ink_mat(m, cb, L.wgate, a.in_q, a.agate, M)
	if !L.is_swa {
		ink_mat(m, cb, L.wk_conv_proj, in_k_off, a.k_dyn, M)
		ink_mat(m, cb, L.wv_conv_proj, in_v_off, a.v_dyn, M)
	}
	core.cmd_barrier(cb)

	// ShortConv on K and V
	kv_mult: u32 = L.is_swa ? 1 : 2
	kv_conv_scale := f32(1.0) / math.sqrt(f32(kv_mult * m.n_conv + 1))
	ink_ops(m, cb, (HKV + 255) / 256, 1, 1, InkOpsPC{
		op = 2, a_off = a.k, b_off = L.is_swa ? 0xFFFFFFFF : a.k_dyn, c_off = a.k,
		w0_off = L.attn_k_conv, d_off = S.conv_k, D = HKV, M = M,
		f0 = kv_conv_scale, u0 = m.n_conv, u2 = m.n_kv,
	}, bar = false)
	ink_ops(m, cb, (HKV + 255) / 256, 1, 1, InkOpsPC{
		op = 2, a_off = a.v, b_off = L.is_swa ? 0xFFFFFFFF : a.v_dyn, c_off = a.v,
		w0_off = L.attn_v_conv, d_off = S.conv_v, D = HKV, M = M,
		f0 = kv_conv_scale, u0 = m.n_conv, u2 = m.n_kv,
	}, bar = true)

	// Clip Q, K, R (with tau on full-attn for Q & R) and RMSNorm V
	use_tau: u32 = L.is_swa ? 0 : 1
	ink_ops(m, cb, m.n_head, M, 1, InkOpsPC{
		op = 1, a_off = a.q, c_off = a.q, w0_off = L.attn_q_clip, D = m.hd, M = M, N = m.n_head,
		f0 = m.qk_clip, f1 = m.log_scale_alpha, u0 = m.log_scale_floor, u1 = use_tau,
	}, bar = false)
	ink_ops(m, cb, m.n_kv, M, 1, InkOpsPC{
		op = 1, a_off = a.k, c_off = a.k, w0_off = 0xFFFFFFFF, D = m.hd, M = M, N = m.n_kv,
		f0 = m.qk_clip,
	}, bar = false)
	ink_ops(m, cb, M * m.n_kv, 1, 1, InkOpsPC{
		op = 0, a_off = a.v, c_off = a.v, w0_off = 0xFFFFFFFF, D = m.hd, f0 = m.eps,
	}, bar = false)
	ink_ops(m, cb, m.n_head, M, 1, InkOpsPC{
		op = 1, a_off = a.r, c_off = a.r, w0_off = L.attn_rel_clip, D = m.n_rel, M = M, N = m.n_head,
		f0 = m.rel_clip, f1 = m.log_scale_alpha, u0 = m.log_scale_floor, u1 = use_tau,
	}, bar = true)

	// Write K, V to KV cache
	ink_ops(m, cb, (HKV + 255) / 256, M, 1, InkOpsPC{
		op = 10, a_off = a.k, b_off = a.v, D = HKV, u0 = S.kv_cap, u1 = S.k_off, u2 = S.v_off,
	})

	// Split-K Flash Attention + fused sigmoid gate
	n_splits: u32 = 1
	if fixed_splits > 0 {
		n_splits = fixed_splits
	} else if M <= 4 {
		n_kv_est := m.pos + M
		if L.is_swa && n_kv_est > m.n_swa do n_kv_est = m.n_swa
		if n_kv_est >= 512 do n_splits = 8
		else if n_kv_est >= 128 do n_splits = 4
	}
	gqa := m.n_head / m.n_kv
	groups_per_kv := (gqa + 2) / 3
	AttnPC :: struct {
		q_off, r_off, sink_off, rel_bias_off: u32,
		k_off, v_off, out_off, agate_off:     u32,
		n_head, n_kv, kv_cap, swa_win:        u32,
		rel_extent:                           u32,
		scale:                                f32,
		n_splits, part_off, op:               u32,
	}
	apc := AttnPC{
		q_off = a.q, r_off = a.r, sink_off = a.sinks, rel_bias_off = L.attn_rel_bias,
		k_off = S.k_off, v_off = S.v_off, out_off = a.attn_out, agate_off = a.agate,
		n_head = m.n_head, n_kv = m.n_kv, kv_cap = S.kv_cap, swa_win = L.is_swa ? m.n_swa : 0,
		rel_extent = L.is_swa ? m.n_swa : m.n_rel_extent,
		scale = 1.0 / math.sqrt(f32(m.hd)),
		n_splits = n_splits, part_off = a.attn_part, op = 0,
	}
	core.cmd_dispatch(cb, m.ctx, m.p_attn, m.n_kv * groups_per_kv, n_splits, M, slice.from_ptr(cast(^u32)&apc, size_of(AttnPC) / 4))
	core.cmd_barrier(cb)
	if n_splits > 1 {
		apc.op = 1
		core.cmd_dispatch(cb, m.ctx, m.p_attn, m.n_head, M, 1, slice.from_ptr(cast(^u32)&apc, size_of(AttnPC) / 4))
		core.cmd_barrier(cb)
	}

	// O proj -> a.ffn_out, then fused attn_post_conv + block-boundary/residual-add -> a.cur (and a.ffn_inp)!
	ink_mat(m, cb, L.wo, a.attn_out, a.ffn_out, M)
	core.cmd_barrier(cb)
	post_conv_scale := 1.0 / math.sqrt(f32(m.n_conv + 1))
	is_blk_start := (u32(ip) % m.attn_res_block_size == 0)
	ink_ops(m, cb, (D + 255) / 256, 1, 1, InkOpsPC{
		op = 13, a_off = a.ffn_out, b_off = a.cur, c_off = a.cur,
		w0_off = L.attn_post_conv, d_off = S.conv_attn, D = D, M = M,
		f0 = post_conv_scale, u1 = is_blk_start ? 1 : 0,
		u2 = a.blocks + n_blk^ * a.blk_stride, u3 = a.ffn_inp,
	})
	if is_blk_start do n_blk^ += 1

	// MoE FFN: mix -> optional loop control -> ffn_norm -> router -> experts -> ffn_post_conv -> add
	ink_mix(m, cb, a.blocks, n_blk^, a.cur, L.ffn_res_query, a.in_q, 1, a.blk_stride, M)
	if has_msg {
		ink_control(m, cb, a.in_q, a.msgs + 3 * a.blk_stride, a.in_q, LL, 3, M)
	}
	ink_ops(m, cb, M, 1, 1, InkOpsPC{op = 0, a_off = a.in_q, c_off = a.in_q, w0_off = L.ffn_norm, D = D, f0 = m.eps})

	// Router logits + top-k
	ink_f32_mm(m, cb, a.in_q, L.ffn_gate_inp, a.router_logits, D, m.n_expert, M)
	ink_ops(m, cb, M, 1, 1, InkOpsPC{
		op = 7, a_off = a.router_logits, w0_off = L.ffn_exp_probs_b,
		c_off = a.topk_ids, d_off = a.topk_wts,
		D = m.n_expert, M = M, N = m.top_k, f0 = m.expert_weights_scale,
	})

	// MoE Experts: gate_up + SITU -> down -> combine
	MoePC :: struct {
		op, addr_lo, addr_hi, w_type: u32,
		scale_off, ids_off, wts_off:  u32,
		x_off, y_off:                 u32,
		K, N, M, top_k:               u32,
		beta, lb:                     f32,
		exp_bytes, bucket_off:        u32,
	}
	if m.ctx.coopmat && M > 1 {
		bkt_pc := MoePC{
			op = 3, ids_off = a.topk_ids, M = M, top_k = m.top_k, bucket_off = a.moe_bucket,
		}
		core.cmd_dispatch(cb, m.ctx, m.p_moe_pf, 1, 1, 1, slice.from_ptr(cast(^u32)&bkt_pc, size_of(MoePC) / 4))
		core.cmd_barrier(cb)

		max_tiles := min(m.n_expert + (M * m.top_k) / 16, M * m.top_k)
		gu_pc := MoePC{
			op = 4, addr_lo = u32(L.ffn_gate_up_exps.byte_off), addr_hi = u32(L.ffn_gate_up_exps.byte_off >> 32),
			w_type = u32(L.ffn_gate_up_exps.type), scale_off = L.ffn_gate_up_scale,
			ids_off = a.topk_ids, wts_off = a.topk_wts,
			x_off = a.in_q, y_off = a.moe_gu,
			K = D, N = 2 * m.n_ff_exp, M = M, top_k = m.top_k,
			exp_bytes = L.gu_exp_bytes, bucket_off = a.moe_bucket,
		}
		core.cmd_dispatch(cb, m.ctx, m.p_moe_pf, (2 * m.n_ff_exp + 63) / 64, max_tiles, 1, slice.from_ptr(cast(^u32)&gu_pc, size_of(MoePC) / 4))
		core.cmd_barrier(cb)

		// SITU activation: moe_gu -> moe_mid
		ink_ops(m, cb, (M * m.top_k * m.n_ff_exp + 255) / 256, 1, 1, InkOpsPC{
			op = 14, a_off = a.moe_gu, c_off = a.moe_mid, D = m.n_ff_exp, M = M * m.top_k,
			f0 = m.situ_beta, f1 = m.situ_linear_beta,
		})

		dn_pc := MoePC{
			op = 5, addr_lo = u32(L.ffn_down_exps.byte_off), addr_hi = u32(L.ffn_down_exps.byte_off >> 32),
			w_type = u32(L.ffn_down_exps.type), scale_off = L.ffn_down_scale,
			ids_off = a.topk_ids, wts_off = a.topk_wts,
			x_off = a.moe_mid, y_off = a.moe_out,
			K = m.n_ff_exp, N = D, M = M, top_k = m.top_k,
			exp_bytes = L.dn_exp_bytes, bucket_off = a.moe_bucket,
		}
		core.cmd_dispatch(cb, m.ctx, m.p_moe_pf, (D + 63) / 64, max_tiles, 1, slice.from_ptr(cast(^u32)&dn_pc, size_of(MoePC) / 4))
		core.cmd_barrier(cb)
	} else {
		gu_pc := MoePC{
			op = 0, addr_lo = u32(L.ffn_gate_up_exps.byte_off), addr_hi = u32(L.ffn_gate_up_exps.byte_off >> 32),
			w_type = u32(L.ffn_gate_up_exps.type), scale_off = L.ffn_gate_up_scale,
			ids_off = a.topk_ids, wts_off = a.topk_wts,
			x_off = a.in_q, y_off = a.moe_mid,
			K = D, N = m.n_ff_exp, M = M, top_k = m.top_k,
			beta = m.situ_beta, lb = m.situ_linear_beta, exp_bytes = L.gu_exp_bytes,
		}
		core.cmd_dispatch(cb, m.ctx, m.p_moe, (m.n_ff_exp + 7) / 8, m.top_k, M, slice.from_ptr(cast(^u32)&gu_pc, size_of(MoePC) / 4))
		core.cmd_barrier(cb)

		dn_pc := MoePC{
			op = 1, addr_lo = u32(L.ffn_down_exps.byte_off), addr_hi = u32(L.ffn_down_exps.byte_off >> 32),
			w_type = u32(L.ffn_down_exps.type), scale_off = L.ffn_down_scale,
			ids_off = a.topk_ids, wts_off = a.topk_wts,
			x_off = a.moe_mid, y_off = a.moe_out,
			K = m.n_ff_exp, N = D, M = M, top_k = m.top_k,
			exp_bytes = L.dn_exp_bytes,
		}
		core.cmd_dispatch(cb, m.ctx, m.p_moe, (D + 7) / 8, m.top_k, M, slice.from_ptr(cast(^u32)&dn_pc, size_of(MoePC) / 4))
		core.cmd_barrier(cb)
	}

	// Fused MoE combine + ffn_post_conv + residual add -> a.cur + FreeWeights!
	ink_ops(m, cb, (D + 255) / 256, 1, 1, InkOpsPC{
		op = 12, a_off = a.moe_out, b_off = a.ffn_inp, c_off = a.cur,
		w0_off = L.ffn_post_conv, d_off = S.conv_ffn, D = D, M = M, N = m.top_k,
		f0 = post_conv_scale,
	})
	core.freeweights_apply(&m.fw, cb, m.ctx, il, a.cur, D, M)
}

@(private = "file")
ink_record_graph :: proc(m: ^Inkling2Model, cb: vk.CommandBuffer, M: u32, want_logits: bool, fixed_splits: u32 = 0) {
	a := &m.act
	D := m.n_embd
	MD := M * D

	// Token embedding lookup (Q8_0) + token_embd_norm
	ink_ops(m, cb, M, 1, 1, InkOpsPC{
		op = 11, a_off = u32(m.tok_embd.byte_off), b_off = u32(m.tok_embd.byte_off >> 32),
		c_off = a.cur, w0_off = m.tok_norm, D = D, M = M, f0 = m.eps,
	})

	n_blk: u32 = 0
	if m.n_passes > 1 {
		start := int(m.core_start)
		end   := int(m.core_end)
		for il in 0 ..< start {
			if m.engram.enabled && il == m.engram.inj_layer do core.engram_record_dump(&m.engram, cb, a.cur, M, 0)
			ink_record_layer(m, cb, il, il, M, &n_blk, false, nil, fixed_splits)
			if m.engram.enabled && il == m.engram.inj_layer {
				core.engram_record_dump(&m.engram, cb, a.cur, M, 1)
				core.engram_record_inject(&m.engram, cb, a.cur, M)
			}
		}
		prelude_n_blk := n_blk
		ink_copy(m, cb, a.cur, a.prelude, MD, bar = false)
		for b in 0 ..< prelude_n_blk {
			ink_copy(m, cb, a.blocks + b * a.blk_stride, a.prelude_blk + b * a.blk_stride, MD, bar = false)
		}
		core.cmd_barrier(cb)

		for pass in 0 ..< int(m.n_passes) {
			n_bank: u32 = 0
			if pass > 0 {
				for b in prelude_n_blk + 1 ..< n_blk {
					ink_copy(m, cb, a.blocks + b * a.blk_stride, a.bank + n_bank * a.blk_stride, MD, bar = false)
					n_bank += 1
				}
				ink_copy(m, cb, a.cur, a.bank_out, MD, bar = false)
				ink_copy(m, cb, a.prelude, a.cur, MD, bar = false)
				for b in 0 ..< prelude_n_blk {
					ink_copy(m, cb, a.prelude_blk + b * a.blk_stride, a.blocks + b * a.blk_stride, MD, bar = false)
				}
				n_blk = prelude_n_blk
				core.cmd_barrier(cb)
			}
			for ip in start ..< end {
				il := pass == 0 ? ip : int(m.n_phys) + (pass - 1) * (end - start) + (ip - start)
				if pass == 0 {
					ink_record_layer(m, cb, il, ip, M, &n_blk, false, nil, fixed_splits)
				} else {
					LL := &m.loop_layers[ip - start]
					ink_mix(m, cb, a.bank, n_bank, a.bank_out, LL.msg_query, a.msgs, 4, a.blk_stride, M)
					ink_record_layer(m, cb, il, ip, M, &n_blk, true, LL, fixed_splits)
				}
			}
		}
		for il in end ..< int(m.n_phys) {
			ink_record_layer(m, cb, il, il, M, &n_blk, false, nil, fixed_splits)
		}
	} else {
		for il in 0 ..< int(m.n_phys) {
			ink_record_layer(m, cb, il, il, M, &n_blk, false, nil, fixed_splits)
		}
	}

	if want_logits {
		ink_mix(m, cb, a.blocks, n_blk, a.cur, m.output_res_query, a.in_q, 1, a.blk_stride, M)
		last_off := a.in_q + (M - 1) * D
		ink_ops(m, cb, 1, 1, 1, InkOpsPC{op = 0, a_off = last_off, c_off = last_off, w0_off = m.output_norm, D = D, f0 = m.eps})
		ink_mat(m, cb, m.output, last_off, a.logits, 1)
		core.cmd_barrier(cb)
		ink_ops(m, cb, 1, 1, 1, InkOpsPC{op = 9, a_off = a.logits, D = m.n_vocab_unpadded, f0 = m.logit_softcap})
	}
}

@(private = "file")
ink_forward :: proc(m: ^Inkling2Model, toks: []i32, want_logits: bool) -> i32 {
	M := u32(len(toks))
	assert(M >= 1 && M <= m.ubatch)

	// Write params
	p := cast([^]u32)m.params.mapped
	p[0] = m.pos
	p[1] = M
	p[2] = m.pos + M
	p[3] = 0
	for i in 0 ..< len(toks) do p[4 + i] = u32(toks[i])

	core.engram_prepare(&m.engram, toks)
	if M == 1 && want_logits {
		si := 0
		if m.pos >= 512 do si = 2
		else if m.pos >= 128 do si = 1
		core.submit_wait(m.ctx, m.decode_cbs[si])
	} else {
		cb := m.work_cb
		core.cmd_begin(m.ctx, cb, true)
		ink_record_graph(m, cb, M, want_logits, 0)
		core.cmd_end(cb)
		core.submit_wait(m.ctx, cb)
	}
	core.engram_flush_dump(&m.engram, M)
	m.pos += M
	if !want_logits do return 0
	return i32(transmute(u32)(cast(^f32)m.io.mapped)^)
}

inkling2_prefill :: proc(m: ^Inkling2Model, toks: []i32) -> i32 {
	i := 0
	last_tok: i32 = 0
	for i < len(toks) {
		n := min(int(m.ubatch), len(toks) - i)
		is_last := (i + n == len(toks))
		last_tok = ink_forward(m, toks[i:i + n], is_last)
		i += n
	}
	return last_tok
}

inkling2_decode :: proc(m: ^Inkling2Model, tok: i32) -> i32 {
	t := [1]i32{tok}
	return ink_forward(m, t[:], true)
}

// Host logits: the graph leaves the softcapped row in acts (op 9 writes it back), so a small transfer CB copies it
// into the host-visible io buffer (overwrites the argmax id at io[0]). The slice stays valid until the next call.
@(private = "file")
ink_read_logits :: proc(m: ^Inkling2Model) -> []f32 {
	cb := m.work_cb
	core.cmd_begin(m.ctx, cb, true)
	region := vk.BufferCopy{srcOffset = vk.DeviceSize(m.act.logits * 4), dstOffset = 0, size = vk.DeviceSize(m.n_vocab_unpadded * 4)}
	vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	core.cmd_end(cb)
	core.submit_wait(m.ctx, cb)
	return slice.reinterpret([]f32, m.io.mapped[:int(m.n_vocab_unpadded) * 4])
}

inkling2_prefill_logits :: proc(m: ^Inkling2Model, toks: []i32) -> []f32 {
	inkling2_prefill(m, toks)
	return ink_read_logits(m)
}

inkling2_decode_logits :: proc(m: ^Inkling2Model, tok: i32) -> []f32 {
	inkling2_decode(m, tok)
	return ink_read_logits(m)
}

@(private = "file")
ink_prof_step :: proc(m: ^Inkling2Model) {
	// Measure exact GPU time per phase across all 48 layers for 1 decode token using query_pool timestamps.
	// We time layer 0 (SWA, pass 0), layer 5 (Full, pass 0), layer 24 (SWA, pass 1 with loop ctrl), and lm_head.
	ctx := m.ctx
	a := &m.act
	D := m.n_embd
	HQ := m.n_head * m.hd
	HKV := m.n_kv * m.hd
	ts_period := ctx.timestamp_ns * 1e-6 // ms per tick
	if ts_period <= 0 do ts_period = 1e-6

	// Measure whole decode step + per-category breakdown by running isolated 1-layer timings
	measure :: proc(ctx: ^core.VkCtx, cb: vk.CommandBuffer) -> f64 {
		core.cmd_end(cb)
		core.submit_wait(ctx, cb)
		ts: [2]u64
		vk.GetQueryPoolResults(ctx.device, ctx.query_pool, 0, 2, size_of(ts), &ts[0], 8, {.WAIT, ._64})
		return f64(ts[1] - ts[0]) * ctx.timestamp_ns * 1e-6
	}
	begin_q :: proc(ctx: ^core.VkCtx, cb: vk.CommandBuffer) {
		core.cmd_begin(ctx, cb, true)
		vk.CmdResetQueryPool(cb, ctx.query_pool, 0, 2)
		vk.CmdWriteTimestamp(cb, {.BOTTOM_OF_PIPE}, ctx.query_pool, 0)
	}
	end_q :: proc(ctx: ^core.VkCtx, cb: vk.CommandBuffer) -> f64 {
		vk.CmdWriteTimestamp(cb, {.BOTTOM_OF_PIPE}, ctx.query_pool, 1)
		return measure(ctx, cb)
	}

	cb := m.work_cb
	// 1. QKV+R+sink+gate (1 SWA layer)
	L := &m.phys[0]
	S := &m.slots[0]
	begin_q(ctx, cb)
	ink_mat(m, cb, L.wq, a.in_q, a.q, 1)
	ink_mat(m, cb, L.wk, a.in_q, a.k, 1)
	ink_mat(m, cb, L.wv, a.in_q, a.v, 1)
	ink_mat(m, cb, L.wrel, a.in_q, a.r, 1)
	ink_mat(m, cb, L.wsink, a.in_q, a.sinks, 1)
	ink_mat(m, cb, L.wgate, a.in_q, a.agate, 1)
	core.cmd_barrier(cb)
	t_qkv := end_q(ctx, cb)

	// 2. O proj
	begin_q(ctx, cb)
	ink_mat(m, cb, L.wo, a.attn_out, a.cur, 1)
	core.cmd_barrier(cb)
	t_o := end_q(ctx, cb)

	// 3. MoE gate_up (NVFP4 layer 0)
	MoePC :: struct {
		op, addr_lo, addr_hi, w_type: u32,
		scale_off, ids_off, wts_off:  u32,
		x_off, y_off:                 u32,
		K, N, M, top_k:               u32,
		beta, lb:                     f32,
		exp_bytes, bucket_off:        u32,
	}
	begin_q(ctx, cb)
	gu_pc := MoePC{
		op = 0, addr_lo = u32(L.ffn_gate_up_exps.byte_off), addr_hi = u32(L.ffn_gate_up_exps.byte_off >> 32),
		w_type = u32(L.ffn_gate_up_exps.type), scale_off = L.ffn_gate_up_scale,
		ids_off = a.topk_ids, wts_off = a.topk_wts,
		x_off = a.in_q, y_off = a.moe_mid,
		K = D, N = m.n_ff_exp, M = 1, top_k = m.top_k,
		beta = m.situ_beta, lb = m.situ_linear_beta, exp_bytes = L.gu_exp_bytes,
	}
	core.cmd_dispatch(cb, ctx, m.p_moe, (m.n_ff_exp + 7) / 8, m.top_k, 1, slice.from_ptr(cast(^u32)&gu_pc, size_of(MoePC) / 4))
	core.cmd_barrier(cb)
	t_gu_nv := end_q(ctx, cb)

	// 4. MoE down (NVFP4 layer 0)
	begin_q(ctx, cb)
	dn_pc := MoePC{
		op = 1, addr_lo = u32(L.ffn_down_exps.byte_off), addr_hi = u32(L.ffn_down_exps.byte_off >> 32),
		w_type = u32(L.ffn_down_exps.type), scale_off = L.ffn_down_scale,
		ids_off = a.topk_ids, wts_off = a.topk_wts,
		x_off = a.moe_mid, y_off = a.moe_out,
		K = m.n_ff_exp, N = D, M = 1, top_k = m.top_k,
		exp_bytes = L.dn_exp_bytes,
	}
	core.cmd_dispatch(cb, ctx, m.p_moe, (D + 7) / 8, m.top_k, 1, slice.from_ptr(cast(^u32)&dn_pc, size_of(MoePC) / 4))
	core.cmd_barrier(cb)
	t_dn_nv := end_q(ctx, cb)

	// 5. MoE gate_up + down (Q5_K / Q8_0 layer 20)
	L20 := &m.phys[20]
	begin_q(ctx, cb)
	gu20 := gu_pc
	gu20.addr_lo = u32(L20.ffn_gate_up_exps.byte_off); gu20.addr_hi = u32(L20.ffn_gate_up_exps.byte_off >> 32)
	gu20.w_type = u32(L20.ffn_gate_up_exps.type); gu20.scale_off = L20.ffn_gate_up_scale; gu20.exp_bytes = L20.gu_exp_bytes
	core.cmd_dispatch(cb, ctx, m.p_moe, (m.n_ff_exp + 7) / 8, m.top_k, 1, slice.from_ptr(cast(^u32)&gu20, size_of(MoePC) / 4))
	core.cmd_barrier(cb)
	t_gu_q5 := end_q(ctx, cb)

	begin_q(ctx, cb)
	dn20 := dn_pc
	dn20.addr_lo = u32(L20.ffn_down_exps.byte_off); dn20.addr_hi = u32(L20.ffn_down_exps.byte_off >> 32)
	dn20.w_type = u32(L20.ffn_down_exps.type); dn20.scale_off = L20.ffn_down_scale; dn20.exp_bytes = L20.dn_exp_bytes
	core.cmd_dispatch(cb, ctx, m.p_moe, (D + 7) / 8, m.top_k, 1, slice.from_ptr(cast(^u32)&dn20, size_of(MoePC) / 4))
	core.cmd_barrier(cb)
	t_dn_q8 := end_q(ctx, cb)

	// 6. Router F32 mm + loop controller (1x)
	begin_q(ctx, cb)
	ink_f32_mm(m, cb, a.in_q, L.ffn_gate_inp, a.router_logits, D, m.n_expert, 1)
	t_router := end_q(ctx, cb)

	begin_q(ctx, cb)
	if len(m.loop_layers) > 0 do ink_control(m, cb, a.in_q, a.msgs, a.in_q, &m.loop_layers[0], 0, 1)
	t_ctrl := end_q(ctx, cb)

	// 7. lm_head
	begin_q(ctx, cb)
	ink_mat(m, cb, m.output, a.in_q, a.logits, 1)
	core.cmd_barrier(cb)
	t_lm := end_q(ctx, cb)

	// 8. Full 1-layer SWA (layer 0) and full 1-layer loop (layer 24)
	n_blk: u32 = 2
	begin_q(ctx, cb)
	ink_record_layer(m, cb, 0, 0, 1, &n_blk, false, nil, 1)
	t_l0 := end_q(ctx, cb)

	n_blk = 2
	begin_q(ctx, cb)
	if len(m.loop_layers) > 0 do ink_record_layer(m, cb, 24, 6, 1, &n_blk, true, &m.loop_layers[0], 1)
	t_l24 := end_q(ctx, cb)

	// 9. Prefill M=64 breakdown (qkv, moe_pf, attn, full layer 24)
	begin_q(ctx, cb)
	ink_mat(m, cb, L.wq, a.in_q, a.q, 64)
	ink_mat(m, cb, L.wk, a.in_q, a.k, 64)
	ink_mat(m, cb, L.wv, a.in_q, a.v, 64)
	ink_mat(m, cb, L.wrel, a.in_q, a.r, 64)
	ink_mat(m, cb, L.wsink, a.in_q, a.sinks, 64)
	ink_mat(m, cb, L.wgate, a.in_q, a.agate, 64)
	ink_mat(m, cb, L.wo, a.attn_out, a.ffn_out, 64)
	core.cmd_barrier(cb)
	t_pf_qkv := end_q(ctx, cb)

	begin_q(ctx, cb)
	bkt64 := MoePC{op = 3, ids_off = a.topk_ids, M = 64, top_k = m.top_k, bucket_off = a.moe_bucket}
	core.cmd_dispatch(cb, ctx, m.p_moe_pf, 1, 1, 1, slice.from_ptr(cast(^u32)&bkt64, size_of(MoePC) / 4))
	core.cmd_barrier(cb)
	gu64 := gu_pc; gu64.op = 4; gu64.M = 64; gu64.N = 2 * m.n_ff_exp; gu64.y_off = a.moe_gu; gu64.bucket_off = a.moe_bucket
	core.cmd_dispatch(cb, ctx, m.p_moe_pf, (2 * m.n_ff_exp + 63) / 64, 160, 1, slice.from_ptr(cast(^u32)&gu64, size_of(MoePC) / 4))
	core.cmd_barrier(cb)
	dn64 := dn_pc; dn64.op = 5; dn64.M = 64; dn64.bucket_off = a.moe_bucket
	core.cmd_dispatch(cb, ctx, m.p_moe_pf, (D + 63) / 64, 160, 1, slice.from_ptr(cast(^u32)&dn64, size_of(MoePC) / 4))
	core.cmd_barrier(cb)
	t_pf_moe := end_q(ctx, cb)

	n_blk = 2
	begin_q(ctx, cb)
	if len(m.loop_layers) > 0 do ink_record_layer(m, cb, 24, 6, 64, &n_blk, true, &m.loop_layers[0], 1)
	t_pf_l24 := end_q(ctx, cb)

	_ = HQ; _ = HKV; _ = S
	fmt.eprintfln("PROF (ms): qkv=%.3f (x48=%.2f) | o=%.3f (x48=%.2f) | moe_nv=%.3f+%.3f (x44=%.2f) | moe_q5/8=%.3f+%.3f (x4=%.2f) | router=%.3f (x48=%.2f) | ctrl=%.3f (x96=%.2f) | lm_head=%.3f | L0=%.3f L24=%.3f",
		t_qkv, t_qkv * 48, t_o, t_o * 48,
		t_gu_nv, t_dn_nv, (t_gu_nv + t_dn_nv) * 44,
		t_gu_q5, t_dn_q8, (t_gu_q5 + t_dn_q8) * 4,
		t_router, t_router * 48, t_ctrl, t_ctrl * 96,
		t_lm, t_l0, t_l24)
	fmt.eprintfln("PROF PF64 (ms/L): qkv+o=%.3f | moe_pf=%.3f | full_L24=%.3f (x48=%.1f ms -> %.0f t/s)",
		t_pf_qkv, t_pf_moe, t_pf_l24, t_pf_l24 * 48, 64000.0 / max(t_pf_l24 * 48, 0.001))
}

cmd_inkling2_gen :: proc(ctx: ^core.VkCtx, a: core.Args) {
	m, ok := inkling2_load(ctx, a.model, a.n_ctx, a.ubatch_set ? a.ubatch : 0)
	if !ok {fmt.eprintln("inkling2: failed to load", a.model); os.exit(1)}
	defer inkling2_destroy(&m)

	tok: core.Tokenizer
	core.tokenizer_load(&tok, a.model)
	prompt := core.generic_parse_prompt(a)
	defer delete(prompt)

	reps := max(a.reps, 1)
	for rep in 0 ..< reps {
		inkling2_reset(&m)
		t0 := time.tick_now()
		next := inkling2_prefill(&m, prompt[:])
		t_pf := time.tick_since(t0)

		out := make([dynamic]i32, 0, a.n_gen)
		defer delete(out)
		t1 := time.tick_now()
		for step in 0 ..< a.n_gen {
			append(&out, next)
			if step + 1 < a.n_gen {
				next = inkling2_decode(&m, next)
			}
		}
		t_gen := time.tick_since(t1)
		dt_pf := time.duration_seconds(t_pf)
		dt_gen := time.duration_seconds(t_gen)
		if rep == reps - 1 {
			fmt.printf("tokens:")
			for id in out do fmt.printf(" %d", id)
			fmt.println()
			if tok.loaded {
				fmt.printf("text: ")
				for id in out do fmt.printf("%s", core.tok_decode_piece(&tok, id))
				fmt.println()
			}
		}
		fmt.eprintfln("rep %d: pp%d %.1f t/s (%.2fs) | tg%d %.2f t/s (%.2fs)",
			rep, len(prompt), f64(len(prompt)) / max(dt_pf, 1e-9), dt_pf,
			len(out), f64(len(out)) / max(dt_gen, 1e-9), dt_gen)
		if rep == reps - 1 && os.get_env("GOJO_PROF", context.temp_allocator) != "" {
			ink_prof_step(&m)
		}
	}
}

cmd_inkling2_serve :: proc(ctx: ^core.VkCtx, a: core.Args) {
	m, ok := inkling2_load(ctx, a.model, a.n_ctx, a.ubatch_set ? a.ubatch : 0)
	if !ok {fmt.eprintln("inkling2: failed to load", a.model); os.exit(1)}
	defer inkling2_destroy(&m)
	tok: core.Tokenizer
	if !core.tokenizer_load(&tok, a.model) do return
	be := core.ServeBackend{
		userdata = &m,
		reset    = proc(ud: rawptr) {inkling2_reset((^Inkling2Model)(ud))},
		prefill  = proc(ud: rawptr, toks: []i32) -> i32 {return inkling2_prefill((^Inkling2Model)(ud), toks)},
		decode   = proc(ud: rawptr, tok: i32) -> i32 {return inkling2_decode((^Inkling2Model)(ud), tok)},
		prefill_logits = proc(ud: rawptr, toks: []i32) -> []f32 {return inkling2_prefill_logits((^Inkling2Model)(ud), toks)},
		decode_logits  = proc(ud: rawptr, tok: i32) -> []f32 {return inkling2_decode_logits((^Inkling2Model)(ud), tok)},
		snap_save      = proc(ud: rawptr) -> bool {return inkling2_snap_save((^Inkling2Model)(ud))},
		snap_restore   = proc(ud: rawptr) -> bool {return inkling2_snap_restore((^Inkling2Model)(ud))},
	}
	core.serve_run(&tok, be, a.model, a.host, a.port, int(m.n_ctx), a.alias)
}
