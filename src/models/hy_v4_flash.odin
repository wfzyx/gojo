package gojo_models

// Hy4.1-flash (GGUF arch "hy_v4_flash"): Vulkan backend with host-RAM routed experts and an mmap'd Engram table.
//
// Math follows llama.cpp src/models/hy-v4-flash.cpp:
//   * iHC hyper-connections: hc parallel residual streams. Before each block the streams are RMS-normed as one
//     vector, mixed down to 2*hc numbers (hc_*_fn), and pre = sigmoid(mix * scale0 + base) + eps picks the block input
//     (sum_h pre_h * stream_h); post = sigmoid(mix * scale1 + base) * magnitude + eps writes the block output back
//     (stream_h += post_h * out). Sandwich norms: attn_norm / post_attention_norm and ffn_norm / post_ffw_norm.
//   * Layer 0..leading_dense_block_count-1: dense SwiGLU FFN. All other layers: latent MoE (below).
//   * Gated MLA, head_kv = 1: q = wq_b(norm(wq_a x)); the latent kv_c = norm(wkv_a x)[:kv_lora] and k_pe = rope(rest) are
//     cached (f16). The query is absorbed (q_nope @ wk_b per head), scores run over [kv_c | k_pe], values are kv_c, the
//     per-head latent is expanded with wv_b, multiplied by sigmoid(wqkv_gate x) and projected by wo. One attention sink
//     logit per head joins the softmax. Sliding-window layers (n_swa = 512, own rope base) read a ring cache; the other
//     layers attend through a pooled indexer: every kpool tokens form a pool, a token scores the earlier pools and keeps
//     the best top_k / kpool - 1 plus its own pool (exactly dense while there are few pools).
//   * Latent MoE: router scores the full-width input (sigmoid + selection bias, top-16 of 512, normalised, scaled);
//     the experts run at expert_latent_length (routed_down -> experts -> routed_up) with the SwiGLU clamp
//     (silu(gate) <= lim, |up| <= lim); the shared expert is added; then the sandwich post norm.
//   * Engram / PLE on 4 layers: the previous ngram_size - 1 tokens hash (multiply / xor / modulo, per head) into rows of
//     per_layer_token_embd.weight (35 GB, mmap'd from NVMe, only the hashed rows are read). Rows are rms-normed
//     (eps = fp32 epsilon), projected to per-stream keys and a value, gated and added to the streams.
//   * Output: iHC head -> output_norm -> lm head.
//
// Placement (20 GiB VRAM + 62 GiB RAM): dense weights, shared experts, routers, caches in VRAM; routed experts stay in the
// mmap'd GGUF (page cache) and run on the CPU (cpu/hy_v4_flash_cpu.c), grouped by expert across the ubatch tokens. Each MoE
// layer is one GPU submission up to the router, one CPU expert step and the rest of the layer in the next submission.

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:sys/posix"
import "core:time"
import vk "vendor:vulkan"
import core "../core"

foreign import hycpu "../../build/libhy_v4_flash_cpu.a"

Hy_Moe_C :: struct {
	gate, up, down:      [^]u8,
	gt, ut, dt:          u32,
	g_exp, u_exp, d_exp: u64,
	K, F, ne, topk:      i32,
	limit:               f32,
}

Hy_Pack_Ent :: struct {
	g, u, d:    [^]u8,
	gs, us, ds: u64,
}

foreign hycpu {
	hy_cpu_moe2 :: proc(L: ^Hy_Moe_C, T: i32, ids: [^]i32, wts: [^]f32, x: [^]f32, y: [^]f32, skip: [^]u64) -> i32 ---
	hy_cpu_pack :: proc(dst: [^]u8, stride: u64, ents: [^]Hy_Pack_Ent, n: i32) ---
	hy_grid_words :: proc() -> i32 ---
	hy_grid_fill :: proc(o: [^]u32) ---
	hy_cpu_start :: proc(n: i32) -> i32 ---
	hy_cpu_stop :: proc() ---
	hy_dequant_row :: proc(t: u32, src: [^]u8, y: [^]f32, n: i64) ---
	hy_row_bytes :: proc(t: u32, n: i64) -> uint ---
	hy_type_supported :: proc(t: u32) -> i32 ---
	hy_cpu_moe :: proc(L: ^Hy_Moe_C, T: i32, ids: [^]i32, wts: [^]f32, x: [^]f32, y: [^]f32) -> i32 ---
	hy_cpu_engram :: proc(tab: [^]u8, type: u32, dim: i32, ids: [^]i32, n: i32, out: [^]f32) ---
	hy_cpu_touch :: proc(p: [^]u8, n: uint) ---
}

SPV_HY_OPS  :: #load("../../build/shaders/hy_v4_flash_ops.spv")
SPV_HY_ATTN :: #load("../../build/shaders/hy_v4_flash_attn.spv")
SPV_HY_IDX  :: #load("../../build/shaders/hy_v4_flash_idx.spv")
SPV_HY_MV   :: #load("../../build/shaders/generic_mv.spv")
SPV_HY_F32  :: #load("../../build/shaders/hy_v4_flash_f32mv.spv")
SPV_HY_Q8CM :: #load("../../build/shaders/hy_v4_flash_q8cm.spv")
SPV_HY_MOE  :: #load("../../build/shaders/hy_v4_flash_moe.spv")

HY_NONE :: u32(0xFFFFFFFF)
HY_MAX_HC :: 8

Hy_Layer :: struct {
	is_swa, dense, has_idx: bool,
	eng:                    int, // Engram module index, -1 if none
	n_head:                 u32,
	limit:                  f32, // swiglu clamp of the routed experts
	// f32 side tensors (offsets in the weights buffer, f32 units)
	attn_norm, q_a_norm, kv_a_norm, attn_post, ffn_norm, ffn_post, sinks: u32,
	hc_a_scale, hc_a_base, hc_f_scale, hc_f_base:                         u32,
	exp_bias:                                                             u32,
	idx_knorm, idx_cnorm, idx_ape:                                        u32,
	eng_kvb, eng_gate, eng_lnorm, eng_gamma, eng_hcs:                     u32,
	wk_b, wv_b:                                                           u32, // f16 offsets (f16 units)
	// matrices (raw GGUF bytes in VRAM, BDA)
	hc_a_fn, hc_f_fn, wq_a, wq_b, wkv_a, wo, wgate:                       core.GenMat,
	idx_q, idx_k, idx_v, idx_g, idx_w:                                    core.GenMat,
	eng_kv:                                                               core.GenMat,
	ffn_gate, ffn_up, ffn_down:                                           core.GenMat,
	router, r_down, r_up, sh_gate, sh_up, sh_down:                        core.GenMat,
	moe:                                                                  Hy_Moe_C,
	// caches
	kv_base, ring:                                                        u32, // latent K cache (f16 units), rows
	ivg_base:                                                             u32, // indexer [iv | ig] cache (f16 units)
	pool_off:                                                             u32, // pooled keys (act f32 units)
	// GPU routed experts (see "GPU experts" below)
	mi:                                                                   int,  // index among the MoE layers
	gpu_ok, pinned:                                                       bool, // GPU kernel handles the layer / the whole layer sits in the pinned host tier
	rec, u_off, d_off:                                                    u64,  // record stride, up / down offsets inside a record
	store:                                                                core.Buffer, // pinned host tier: 512 records
	store_addr:                                                           u64,
	tab:                                                                  [^]u64, // GPU expert table (mapped): record address per expert, 0 = CPU
	tab_addr:                                                             u64,
}

Hy_Act :: struct {
	res, cur, xn, flatn, mixes, post:     u32,
	qa, qr, q, kvp, qabs, part:           u32,
	gate, attn_o, ao:                     u32,
	eng_r, eng_kv:                        u32,
	iqb, ik, iv, ig, iw, score, sel:      u32,
	router, xl, yl, moe_o, f:             u32,
	moe_h, moe_yp:                        u32, // GPU experts: swiglu output / per-pair down output

	sh_g, sh_u, sh_h, sh_o:               u32,
	logits:                               u32,
	pooled_base, total, snap:             u32,
	part_cap:                             u32,
}

Hy_Io :: struct {
	logits, xl, ids, wts, yl, eng, valid, total: u32, // f32 units (ids / wts: one region per MoE layer)
}

HY_LA :: 3 // layers of lookahead
HY_DECAY :: f32(0.995)

Hy_Swap :: struct {
	w, slot, victim: int,
}

// VRAM hot-expert cache + background SDMA copies + routing statistics
Hy_Cache :: struct {
	on:                          bool,
	n_moe, ne:                   int,
	bufs:                        [dynamic]core.Buffer,
	addrs:                       []u64,   // slot -> device address
	owner:                       []i32,   // slot -> expert (w = mi * ne + e), -1 none
	slot_of:                     []i32,   // w -> slot, -1 none
	state:                       []u8,    // w: 0 idle, 1 incoming, 2 outgoing
	spare:                       [dynamic]int,
	slot_bytes:                  u64,
	per_chunk:                   int,
	score:                       []f32,   // decayed use count per expert
	cnt:                         []u32,
	co:                          []u32,   // [mi][e][f]: expert e of MoE layer mi was followed by f in mi + 1
	bw:                          []f32,   // per MoE layer: cost of a miss (CPU layers are expensive)
	victims:                     [dynamic]int,
	staging:                     core.Buffer,
	stage_max:                   int,
	xfer_cb:                     vk.CommandBuffer,
	xfer_fence:                  vk.Fence,
	xfer_sem:                    vk.Semaphore,
	xfer_value, sem_waited, pub_value: u64,
	grid_addr:                   u64,
	la_on:                       bool,
	busy:                        bool,
	pending:                     [dynamic]Hy_Swap,
	swaps, la_swaps:             u64,
	n_hit_vram, n_hit_host, n_cpu_pairs: u64,
	max_swaps:                   int,
	grid:                        core.Buffer,
	etab:                        core.Buffer,
	cand:                        [dynamic]int,
}

HyModel :: struct {
	ctx:                                      ^core.VkCtx,
	g:                                        core.GGUF_File,
	shards:                                   [dynamic]core.GGUF_File,
	path:                                     string,
	// dimensions
	n_layer, n_embd, n_vocab, n_ctx, ub:      u32,
	hc:                                       u32,
	hc_eps, hc_mag, rms_eps:                  f32,
	q_lora, kv_lora, hk, hv, n_rot, nope:     u32,
	kstride:                                  u32,
	n_dense, n_ff:                            u32,
	n_ff_exp, n_expert, n_used, n_shared:     u32,
	lat:                                      u32,
	w_norm:                                   bool,
	w_scale:                                  f32,
	n_swa:                                    u32,
	max_head:                                 u32,
	// indexer
	idx_top_k, idx_nhead, idx_dim, kpool:     u32,
	idx_tail, top_n, pool_cap:                u32,
	// engram
	eng_layers:                               [dynamic]u32,
	eng_ngram, eng_heads, eng_cols, eng_dim:  u32,
	eng_pad:                                  u32,
	eng_mult, eng_off, eng_prime:             []u64,
	eng_map:                                  []i32,
	eng_tab:                                  ^core.GGUF_Tensor,
	eng_rows:                                 u64,
	eng_eps:                                  f32,
	layers:                                   []Hy_Layer,
	tok_embd, output, hc_head_fn:             core.GenMat,
	hc_head_scale, hc_head_base, out_norm:    u32,
	rope_off:                                 [2]u32, // [0] sliding-window layers, [1] full layers
	fw:                                       core.FreeWeights,
	weights, acts, kvbuf, params, io:         core.Buffer,
	snap:                                     core.SnapBuf, // serve prefix checkpoint: SWA latent-KV rings
	snap_hist:                                int,          // len(m.hist) at the checkpoint
	w_chunks:                                 [dynamic]core.Buffer,
	act:                                      Hy_Act,
	iof:                                      Hy_Io,
	p_ops, p_attn, p_idx, p_mv, p_f32, p_q8cm:    core.Pipeline,
	gemm:                                     core.GemmCtx,
	cb:                                       vk.CommandBuffer,
	hist:                                     [dynamic]i32,
	eng_ids:                                  [dynamic]i32,
	pos:                                      u32,
	cpu_ns, gpu_ns:                           i64,
	n_cpu_experts, n_cpu_layers:              u64,
	// GPU experts
	gpu_moe, cpu_exps:                        bool,
	p_gu, p_dn:                               [32]core.Pipeline,
	p_comb:                                   core.Pipeline,
	n_moe:                                    int,
	c:                                        Hy_Cache,
	pinned_bytes, vram_cache_bytes:           u64,
	// speculative decode: layers with a VRAM cache record without the per-layer host round trip
	spec_on:                                  bool,
	spec_clean:                               int,
	tp_done:                                  bool,
	q8cm:                                     bool, // decode Q8_0 matvec: 16-row coopmat tiles, bit-identical to the GEMM (GOJO_HY_Q8CM=0: off)
	tp_seen:                                  int,
	spec_tokens, spec_redo:                   u64,
}

// ---------------------------------------------------------------------------------------------------------------- GGUF helpers

@(private = "file")
hy_truthy :: proc(v: core.GGUF_Value) -> bool {
	#partial switch x in v {
	case bool: return x
	case u64: return x != 0
	case i64: return x != 0
	}
	return false
}

@(private = "file")
hy_int :: proc(v: core.GGUF_Value) -> i64 {
	#partial switch x in v {
	case u64: return i64(x)
	case i64: return x
	case bool: return x ? 1 : 0
	}
	return 0
}

@(private = "file")
hy_flt :: proc(v: core.GGUF_Value) -> f64 {
	#partial switch x in v {
	case f64: return x
	case u64: return f64(x)
	case i64: return f64(x)
	}
	return 0
}

@(private = "file")
hy_has :: proc(g: ^core.GGUF_File, key: string) -> bool {
	_, ok := g.kv[key]
	return ok
}

// scalar, or element `il` of a per-layer array
@(private = "file")
hy_u :: proc(g: ^core.GGUF_File, key: string, def: u64 = 0, il: int = 0) -> u64 {
	v, ok := g.kv[key]
	if !ok do return def
	if arr, is_arr := v.([]core.GGUF_Value); is_arr {
		if len(arr) == 0 do return def
		return u64(hy_int(arr[min(il, len(arr) - 1)]))
	}
	return u64(hy_int(v))
}

@(private = "file")
hy_f :: proc(g: ^core.GGUF_File, key: string, def: f64 = 0, il: int = 0) -> f64 {
	v, ok := g.kv[key]
	if !ok do return def
	if arr, is_arr := v.([]core.GGUF_Value); is_arr {
		if len(arr) == 0 do return def
		return hy_flt(arr[min(il, len(arr) - 1)])
	}
	return hy_flt(v)
}

@(private = "file")
hy_arr_u64 :: proc(g: ^core.GGUF_File, key: string) -> []u64 {
	v, ok := g.kv[key]
	if !ok do return nil
	arr, is_arr := v.([]core.GGUF_Value)
	if !is_arr do return nil
	out := make([]u64, len(arr))
	for e, i in arr do out[i] = u64(hy_int(e))
	return out
}

@(private = "file")
hy_tensor :: proc(m: ^HyModel, name: string) -> ^core.GGUF_Tensor {
	if t := hy_tensor_opt(m, name); t != nil do return t
	fmt.panicf("hy_v4_flash: missing tensor %s", name)
}

@(private = "file")
hy_tensor_opt :: proc(m: ^HyModel, name: string) -> ^core.GGUF_Tensor {
	if t, ok := &m.g.tensors[name]; ok do return t
	for &s in m.shards {
		if t, ok := &s.tensors[name]; ok do return t
	}
	return nil
}

@(private = "file")
hy_tn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}

@(private = "file")
hy_nelem :: proc(t: ^core.GGUF_Tensor) -> int {return int(t.dims[0] * t.dims[1] * t.dims[2] * t.dims[3])}

// ---------------------------------------------------------------------------------------------------------------- rope tables

// cos / sin pairs [pos][n_rot] with ggml's exact fp32 recurrence (rope_norm + yarn), mscale folded into both
@(private = "file")
hy_rope_table :: proc(n_ctx, n_rot: u32, base, fscale, ext, attn_f: f32, n_ctx_orig: u32, beta_fast, beta_slow: f32) -> []f32 {
	out := make([]f32, int(n_ctx) * int(n_rot))
	corr_dim :: proc(n_dims: u32, n_orig: u32, n_rot_b, base: f32) -> f32 {
		return f32(n_dims) * math.ln(f32(n_orig) / (n_rot_b * 2 * math.PI)) / (2 * math.ln(base))
	}
	lo := max(0, math.floor(corr_dim(n_rot, n_ctx_orig, beta_fast, base)))
	hi := min(f32(n_rot - 1), math.ceil(corr_dim(n_rot, n_ctx_orig, beta_slow, base)))
	theta_scale := math.pow(base, -2.0 / f32(n_rot))
	for pos in 0 ..< int(n_ctx) {
		theta := f32(pos)
		for i in 0 ..< int(n_rot / 2) {
			interp := fscale * theta
			th := interp
			ms := attn_f
			if ext != 0 {
				y := (f32(i) - lo) / max(0.001, hi - lo)
				ramp := 1 - min(1, max(0, y))
				mix := ramp * ext
				th = interp * (1 - mix) + theta * mix
				ms *= 1.0 + 0.1 * math.ln(1.0 / fscale)
			}
			out[pos * int(n_rot) + 2 * i] = math.cos(th) * ms
			out[pos * int(n_rot) + 2 * i + 1] = math.sin(th) * ms
			theta *= theta_scale
		}
	}
	return out
}

// ---------------------------------------------------------------------------------------------------------------- weight packing

@(private = "file")
hy_pk_f32 :: proc(p: ^core.Packer, t: ^core.GGUF_Tensor, dry: bool) -> u32 {
	n := hy_nelem(t)
	off := core.pk_alloc(p, n * 4)
	if dry do return u32(off / 4)
	d0 := int(t.dims[0])
	rb := int(hy_row_bytes(u32(t.type), i64(d0)))
	assert(hy_type_supported(u32(t.type)) != 0, "hy_v4_flash: unsupported type of a side tensor")
	rows_per := max(1, (16 << 20) / (d0 * 4))
	for r0 := 0; r0 < n / d0; r0 += rows_per {
		nr := min(rows_per, n / d0 - r0)
		dst := slice.reinterpret([]f32, core.uploader_alloc(p.ctx, &p.up, p.dst, off + r0 * d0 * 4, nr * d0 * 4))
		for r in 0 ..< nr do hy_dequant_row(u32(t.type), &t.data[(r0 + r) * rb], &dst[r * d0], i64(d0))
	}
	return u32(off / 4)
}

// dequantised to f16 (wk_b / wv_b: read by the attention kernels as packed halves)
@(private = "file")
hy_pk_f16 :: proc(p: ^core.Packer, t: ^core.GGUF_Tensor, dry: bool) -> u32 {
	n := hy_nelem(t)
	off := core.pk_alloc(p, n * 2)
	if dry do return u32(off / 2)
	d0 := int(t.dims[0])
	rb := int(hy_row_bytes(u32(t.type), i64(d0)))
	tmp := make([]f32, d0)
	defer delete(tmp)
	rows_per := max(1, (16 << 20) / (d0 * 2))
	for r0 := 0; r0 < n / d0; r0 += rows_per {
		nr := min(rows_per, n / d0 - r0)
		dst := slice.reinterpret([]f16, core.uploader_alloc(p.ctx, &p.up, p.dst, off + r0 * d0 * 2, nr * d0 * 2))
		for r in 0 ..< nr {
			hy_dequant_row(u32(t.type), &t.data[(r0 + r) * rb], raw_data(tmp), i64(d0))
			for i in 0 ..< d0 do dst[r * d0 + i] = f16(tmp[i])
		}
	}
	return u32(off / 2)
}

@(private = "file")
hy_pk_raw_f32 :: proc(p: ^core.Packer, data: []f32, dry: bool) -> u32 {
	off := core.pk_alloc(p, len(data) * 4)
	if dry do return u32(off / 4)
	CH :: 4 << 20
	for o := 0; o < len(data); o += CH {
		n := min(CH, len(data) - o)
		copy(slice.reinterpret([]f32, core.uploader_alloc(p.ctx, &p.up, p.dst, off + o * 4, n * 4)), data[o:][:n])
	}
	return u32(off / 4)
}

@(private = "file")
hy_pack_side :: proc(m: ^HyModel, p: ^core.Packer, dry: bool, rope_tabs: [2][]f32) {
	opt :: proc(m: ^HyModel, p: ^core.Packer, dry: bool, name: string) -> u32 {
		if t := hy_tensor_opt(m, name); t != nil do return hy_pk_f32(p, t, dry)
		return HY_NONE
	}
	req :: proc(m: ^HyModel, p: ^core.Packer, dry: bool, name: string) -> u32 {
		return hy_pk_f32(p, hy_tensor(m, name), dry)
	}
	m.out_norm = req(m, p, dry, "output_norm.weight")
	m.hc_head_scale = req(m, p, dry, "output_hc_scale.weight")
	m.hc_head_base = req(m, p, dry, "output_hc_base.weight")
	for i in 0 ..< int(m.n_layer) {
		L := &m.layers[i]
		L.attn_norm = req(m, p, dry, hy_tn(i, "attn_norm.weight"))
		L.q_a_norm = req(m, p, dry, hy_tn(i, "attn_q_a_norm.weight"))
		L.kv_a_norm = req(m, p, dry, hy_tn(i, "attn_kv_a_norm.weight"))
		L.attn_post = req(m, p, dry, hy_tn(i, "post_attention_norm.weight"))
		L.ffn_norm = req(m, p, dry, hy_tn(i, "ffn_norm.weight"))
		L.ffn_post = req(m, p, dry, hy_tn(i, "post_ffw_norm.weight"))
		L.sinks = req(m, p, dry, hy_tn(i, "attn_sinks.weight"))
		L.hc_a_scale = req(m, p, dry, hy_tn(i, "hc_attn_scale.weight"))
		L.hc_a_base = req(m, p, dry, hy_tn(i, "hc_attn_base.weight"))
		L.hc_f_scale = req(m, p, dry, hy_tn(i, "hc_ffn_scale.weight"))
		L.hc_f_base = req(m, p, dry, hy_tn(i, "hc_ffn_base.weight"))
		L.exp_bias = HY_NONE
		if !L.dense do L.exp_bias = opt(m, p, dry, hy_tn(i, "exp_probs_b.bias"))
		if L.has_idx {
			L.idx_knorm = req(m, p, dry, hy_tn(i, "indexer.k_norm.weight"))
			L.idx_cnorm = req(m, p, dry, hy_tn(i, "indexer_compressor_norm.weight"))
			L.idx_ape = req(m, p, dry, hy_tn(i, "indexer_compressor_ape.weight"))
		}
		if L.eng >= 0 {
			L.eng_kvb = req(m, p, dry, hy_tn(i, "engram_kv_b.weight"))
			L.eng_gate = req(m, p, dry, hy_tn(i, "engram_gate.weight"))
			L.eng_lnorm = req(m, p, dry, hy_tn(i, "engram_lookup_norm.weight"))
			L.eng_gamma = req(m, p, dry, hy_tn(i, "engram_pre_gamma.weight"))
			L.eng_hcs = req(m, p, dry, hy_tn(i, "engram_hc_scale.weight"))
		}
		L.wk_b = hy_pk_f16(p, hy_tensor(m, hy_tn(i, "attn_k_b.weight")), dry)
		L.wv_b = hy_pk_f16(p, hy_tensor(m, hy_tn(i, "attn_v_b.weight")), dry)
	}
	m.rope_off[0] = hy_pk_raw_f32(p, rope_tabs[0], dry)
	m.rope_off[1] = hy_pk_raw_f32(p, rope_tabs[1], dry)
	core.freeweights_pack(&m.fw, p, dry)
	if !dry do core.uploader_flush(m.ctx, &p.up)
}

// every matrix as raw GGUF bytes in 512 MiB device chunks (64-bit buffer device addresses)
@(private = "file")
hy_pack_chunks :: proc(m: ^HyModel, up: ^core.Uploader) -> int {
	Item :: struct {
		dst: ^core.GenMat,
		t:   ^core.GGUF_Tensor,
		off: int,
	}
	items := make([dynamic]Item, 0, 64 + int(m.n_layer) * 24)
	defer delete(items)
	add :: proc(items: ^[dynamic]Item, m: ^HyModel, dst: ^core.GenMat, name: string) {
		append(items, Item{dst, hy_tensor(m, name), 0})
	}
	add_opt :: proc(items: ^[dynamic]Item, m: ^HyModel, dst: ^core.GenMat, name: string) {
		if t := hy_tensor_opt(m, name); t != nil do append(items, Item{dst, t, 0})
	}
	add(&items, m, &m.tok_embd, "token_embd.weight")
	add(&items, m, &m.output, "output.weight")
	add(&items, m, &m.hc_head_fn, "output_hc_fn.weight")
	for i in 0 ..< int(m.n_layer) {
		L := &m.layers[i]
		add(&items, m, &L.hc_a_fn, hy_tn(i, "hc_attn_fn.weight"))
		add(&items, m, &L.hc_f_fn, hy_tn(i, "hc_ffn_fn.weight"))
		add(&items, m, &L.wq_a, hy_tn(i, "attn_q_a.weight"))
		add(&items, m, &L.wq_b, hy_tn(i, "attn_q_b.weight"))
		add(&items, m, &L.wkv_a, hy_tn(i, "attn_kv_a_mqa.weight"))
		add(&items, m, &L.wo, hy_tn(i, "attn_output.weight"))
		add(&items, m, &L.wgate, hy_tn(i, "attn_gate.weight"))
		if L.has_idx {
			add(&items, m, &L.idx_q, hy_tn(i, "indexer.attn_q_b.weight"))
			add(&items, m, &L.idx_k, hy_tn(i, "indexer.attn_k.weight"))
			add(&items, m, &L.idx_v, hy_tn(i, "indexer_compressor_value.weight"))
			add(&items, m, &L.idx_g, hy_tn(i, "indexer_compressor_gate.weight"))
			add(&items, m, &L.idx_w, hy_tn(i, "indexer.proj.weight"))
		}
		if L.eng >= 0 do add(&items, m, &L.eng_kv, hy_tn(i, "engram_kv.weight"))
		if L.dense {
			add(&items, m, &L.ffn_gate, hy_tn(i, "ffn_gate.weight"))
			add(&items, m, &L.ffn_up, hy_tn(i, "ffn_up.weight"))
			add(&items, m, &L.ffn_down, hy_tn(i, "ffn_down.weight"))
		} else {
			add(&items, m, &L.router, hy_tn(i, "ffn_gate_inp.weight"))
			add(&items, m, &L.r_down, hy_tn(i, "ffn_routed_down.weight"))
			add(&items, m, &L.r_up, hy_tn(i, "ffn_routed_up.weight"))
			add(&items, m, &L.sh_gate, hy_tn(i, "ffn_gate_shexp.weight"))
			add(&items, m, &L.sh_up, hy_tn(i, "ffn_up_shexp.weight"))
			add(&items, m, &L.sh_down, hy_tn(i, "ffn_down_shexp.weight"))
		}
	}
	_ = add_opt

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
				bias_off = HY_NONE,
			}
			assert(hy_type_supported(u32(it.t.type)) != 0, "hy_v4_flash: unsupported weight type")
		}
		core.uploader_flush(m.ctx, up)
		total += sz
		i = j
	}
	return total
}

// ---------------------------------------------------------------------------------------------------------------- load

@(private = "file")
hy_fail :: proc(msg: string, args: ..any) -> bool {
	fmt.eprintf("hy_v4_flash: ")
	fmt.eprintfln(msg, ..args)
	return false
}

hy_load :: proc(m: ^HyModel, ctx: ^core.VkCtx, path: string, n_ctx_req: int, ub_req: int, threads: int, cache_mib := -1) -> bool {
	t0 := time.tick_now()
	m.ctx = ctx
	m.path = path
	ok: bool
	m.g, ok = core.gguf_open(path)
	if !ok do return false
	g := &m.g
	arch := "hy_v4_flash"
	if s, is_s := g.kv["general.architecture"].(string); !is_s || s != arch do return hy_fail("not a hy_v4_flash model")
	// shard 2.. (the Engram table; the layers too when the file is split further) next to shard 1
	if i := strings.index(path, "-00001-of-"); i >= 0 && len(path) >= i + 15 {
		n := core.atoi(path[i + 10:i + 15])
		for k in 2 ..= n {
			pk := fmt.tprintf("%s-%05d-of-%05d%s", path[:i], k, n, path[i + 15:])
			gk, okk := core.gguf_open(pk)
			if !okk do return hy_fail("cannot open shard %s", pk)
			append(&m.shards, gk)
		}
	}
	K :: proc(k: string) -> string {return fmt.tprintf("hy_v4_flash.%s", k)}
	U :: proc(g: ^core.GGUF_File, k: string, def: u64 = 0, il := 0) -> u32 {return u32(hy_u(g, K(k), def, il))}
	F :: proc(g: ^core.GGUF_File, k: string, def: f64 = 0) -> f32 {return f32(hy_f(g, K(k), def))}

	n_all := int(U(g, "block_count"))
	m.n_layer = u32(n_all) - U(g, "nextn_predict_layers", 0)
	m.n_embd = U(g, "embedding_length")
	m.rms_eps = F(g, "attention.layer_norm_rms_epsilon", 1e-6)
	m.n_dense = U(g, "leading_dense_block_count", 0)
	m.q_lora = U(g, "attention.q_lora_rank")
	m.kv_lora = U(g, "attention.kv_lora_rank")
	m.hk = U(g, "attention.key_length_mla")
	m.hv = U(g, "attention.value_length_mla")
	if m.hv % 8 != 0 || m.hv / 8 > 256 || m.kv_lora % 8 != 0 || m.kv_lora / 8 > 64 {
		return hy_fail("value_length %d / kv_lora %d: the split attention kernels need value_length <= 256 and kv_lora <= 512", m.hv, m.kv_lora)
	}
	m.n_rot = U(g, "rope.dimension_count", u64(m.hk))
	m.nope = m.hk - m.n_rot
	m.n_ff_exp = U(g, "expert_feed_forward_length")
	m.n_expert = U(g, "expert_count")
	m.n_used = U(g, "expert_used_count")
	m.n_shared = U(g, "expert_shared_count", 1)
	m.lat = U(g, "expert_latent_length", u64(m.n_embd))
	m.w_norm = hy_u(g, K("expert_weights_norm"), 1) != 0
	m.w_scale = F(g, "expert_weights_scale", 1)
	if hy_u(g, K("expert_gating_func"), 2) != 2 do return hy_fail("only sigmoid expert gating (expert_gating_func = 2) is supported")
	m.hc = U(g, "hyper_connection.count")
	m.hc_eps = F(g, "hyper_connection.epsilon", 1e-6)
	m.hc_mag = F(g, "hyper_connection.magnitude", 1)
	m.n_swa = U(g, "attention.sliding_window")
	m.n_ff = U(g, "feed_forward_length")
	m.idx_top_k = U(g, "attention.indexer.top_k")
	m.idx_nhead = U(g, "attention.indexer.head_count")
	m.idx_dim = U(g, "attention.indexer.key_length")
	m.kpool = U(g, "attention.indexer.kpool", 4)
	m.idx_tail = U(g, "attention.indexer.kpool_select_tail", 1)
	if hy_u(g, K("attention.head_count_kv"), 1) != 1 do return hy_fail("head_count_kv must be 1 (MLA)")
	if m.hc == 0 || m.hc > HY_MAX_HC do return hy_fail("hyper_connection.count %d unsupported", m.hc)
	if (m.kv_lora + m.n_rot) % 32 != 0 || m.kv_lora % 8 != 0 || m.kv_lora > 1024 || m.kv_lora + m.n_rot > 1152 do return hy_fail("unsupported MLA geometry (kv_lora %d, rope %d)", m.kv_lora, m.n_rot)
	if m.nope % 4 != 0 || m.nope > 512 || m.n_rot % 2 != 0 do return hy_fail("unsupported nope / rope split (%d / %d)", m.nope, m.n_rot)
	if m.n_expert > 1024 || m.n_used > 32 do return hy_fail("unsupported expert counts")
	if m.kpool > 32 || m.kpool < 2 || m.idx_dim > 512 || m.idx_nhead * m.idx_dim > 4096 || (2 * m.idx_dim) % 8 != 0 do return hy_fail("unsupported indexer geometry")
	m.kstride = u32(core.align_up(int(m.kv_lora + m.n_rot), 8))

	t_embd := hy_tensor(m, "token_embd.weight")
	m.n_vocab = u32(t_embd.dims[1])

	m.n_ctx = n_ctx_req > 0 ? u32(n_ctx_req) : 8192
	ctx_train := U(g, "context_length", 1 << 20)
	if m.n_ctx > ctx_train do m.n_ctx = ctx_train
	m.ub = ub_req > 0 ? u32(min(ub_req, 128)) : 64
	m.pool_cap = m.n_ctx / m.kpool + 2
	m.top_n = min(m.pool_cap, m.idx_top_k / m.kpool - m.idx_tail)

	// layers
	swa_pat, _ := g.kv[K("attention.sliding_window_pattern")].([]core.GGUF_Value)
	idx_types, _ := g.kv[K("attention.indexer.types")].([]core.GGUF_Value)
	m.layers = make([]Hy_Layer, m.n_layer)
	for i in 0 ..< int(m.n_layer) {
		L := &m.layers[i]
		L.eng = -1
		L.n_head = U(g, "attention.head_count", 0, i)
		m.max_head = max(m.max_head, L.n_head)
		L.is_swa = i < len(swa_pat) && hy_truthy(swa_pat[i])
		L.dense = u32(i) < m.n_dense
		L.mi = i - int(m.n_dense)
		L.limit = f32(hy_f(g, K("swiglu_clamp_exp"), 0, i))
		L.has_idx = !L.is_swa && hy_tensor_opt(m, hy_tn(i, "indexer.attn_k.weight")) != nil
		_ = idx_types
		if !L.is_swa && !L.has_idx do fmt.eprintfln("hy_v4_flash: layer %d is a full-attention layer without an indexer: using dense causal attention", i)
	}

	// Engram / PLE
	if layers_v, has := g.kv[K("ple.layers")].([]core.GGUF_Value); has && len(layers_v) > 0 {
		for v in layers_v do append(&m.eng_layers, u32(hy_int(v)))
		m.eng_ngram = U(g, "ple.ngram_size")
		m.eng_heads = U(g, "ple.heads_per_ngram")
		m.eng_dim = U(g, "embedding_length_per_layer_input")
		m.eng_pad = U(g, "engram.pad_token_id")
		m.eng_mult = hy_arr_u64(g, K("ple.layer_multipliers"))
		m.eng_off = hy_arr_u64(g, K("ple.head_offsets"))
		m.eng_prime = hy_arr_u64(g, K("ple.head_vocab_sizes"))
		if mv, has_map := g.kv[K("engram.token_map")].([]core.GGUF_Value); has_map {
			m.eng_map = make([]i32, len(mv))
			for v, i in mv do m.eng_map[i] = i32(hy_int(v))
		}
		n_e := len(m.eng_layers)
		m.eng_cols = (m.eng_ngram - 1) * m.eng_heads
		if m.eng_ngram < 2 || m.eng_ngram > 8 || m.eng_cols == 0 || m.eng_dim == 0 ||
		   len(m.eng_mult) != n_e * int(m.eng_ngram) || len(m.eng_off) != n_e * int(m.eng_cols) || len(m.eng_prime) != n_e * int(m.eng_cols) ||
		   int(m.eng_pad) >= len(m.eng_map) {
			return hy_fail("engram metadata is inconsistent")
		}
		for p in m.eng_prime do if p < 2 do return hy_fail("engram bucket count < 2")
		m.eng_eps = 1.1920929e-07 // HY_V4_FLASH_ENGRAM_EPS: the reference norms leave eps unset
		m.eng_tab = hy_tensor(m, "per_layer_token_embd.weight")
		m.eng_rows = m.eng_tab.dims[1]
		if m.eng_tab.dims[0] != u64(m.eng_dim) do return hy_fail("per_layer_token_embd row width %d != %d", m.eng_tab.dims[0], m.eng_dim)
		if hy_type_supported(u32(m.eng_tab.type)) == 0 do return hy_fail("unsupported Engram table type %v", m.eng_tab.type)
		for l, e in m.eng_layers {
			if int(l) >= int(m.n_layer) do return hy_fail("engram layer %d out of range", l)
			m.layers[l].eng = e
		}
	}

	// expert tensors stay in the mmap (host RAM / page cache)
	for i in 0 ..< int(m.n_layer) {
		L := &m.layers[i]
		if L.dense do continue
		tg, tu, td := hy_tensor(m, hy_tn(i, "ffn_gate_exps.weight")), hy_tensor(m, hy_tn(i, "ffn_up_exps.weight")), hy_tensor(m, hy_tn(i, "ffn_down_exps.weight"))
		for t in ([3]^core.GGUF_Tensor{tg, tu, td}) do if hy_type_supported(u32(t.type)) == 0 do return hy_fail("unsupported expert type %v in %s", t.type, t.name)
		if tg.dims[0] != u64(m.lat) || tg.dims[1] != u64(m.n_ff_exp) || td.dims[0] != u64(m.n_ff_exp) || td.dims[1] != u64(m.lat) || tg.dims[2] != u64(m.n_expert) {
			return hy_fail("layer %d expert tensor shapes do not match the metadata", i)
		}
		L.moe = Hy_Moe_C{
			gate = raw_data(tg.data), up = raw_data(tu.data), down = raw_data(td.data),
			gt = u32(tg.type), ut = u32(tu.type), dt = u32(td.type),
			g_exp = u64(len(tg.data)) / u64(m.n_expert), u_exp = u64(len(tu.data)) / u64(m.n_expert), d_exp = u64(len(td.data)) / u64(m.n_expert),
			K = i32(m.lat), F = i32(m.n_ff_exp), ne = i32(m.n_expert), topk = i32(m.n_used),
			limit = L.limit,
		}
	}

	// rope tables
	rope_tabs: [2][]f32
	{
		freq_base := F(g, "rope.freq_base", 10000)
		freq_base_swa := F(g, "rope.freq_base_swa", 10000)
		type_s, _ := g.kv[K("rope.scaling.type")].(string)
		if type_s == "" do type_s = "linear"
		factor := F(g, "rope.scaling.factor", 0)
		fs_train: f32 = factor == 0 ? 1 : 1 / factor
		fs_full: f32 = type_s == "none" ? 1 : fs_train
		ext := F(g, "rope.scaling.yarn_ext_factor", -1)
		if ext < 0 do ext = type_s == "yarn" ? 1 : 0
		attn_f := F(g, "rope.scaling.yarn_attn_factor", 1)
		if ext != 0 {
			get_mscale :: proc(scale, mscale: f32) -> f32 {return scale <= 1 ? 1 : 0.1 * mscale * math.ln(scale) + 1}
			fac := 1 / fs_full
			log_mul := F(g, "rope.scaling.yarn_log_multiplier", 0)
			yarn := log_mul != 0 ? get_mscale(fac, 1) / get_mscale(fac, log_mul) : get_mscale(fac, 1)
			attn_f = yarn * (1 / (1 + 0.1 * math.ln(fac)))
		}
		attn_f *= F(g, "rope.scaling.attn_factor", 1)
		n_orig := U(g, "rope.scaling.original_context_length", u64(ctx_train))
		bf, bs := F(g, "rope.scaling.yarn_beta_fast", 32), F(g, "rope.scaling.yarn_beta_slow", 1)
		rope_tabs[0] = hy_rope_table(m.n_ctx, m.n_rot, freq_base_swa, fs_train, ext, attn_f, n_orig, bf, bs)
		rope_tabs[1] = hy_rope_table(m.n_ctx, m.n_rot, freq_base, fs_full, ext, attn_f, n_orig, bf, bs)
	}
	defer {delete(rope_tabs[0]); delete(rope_tabs[1])}

	core.freeweights_init(&m.fw, path, g, arch, m.n_embd, m.n_layer)

	// kv caches (f16): latent rows for every layer, indexer [iv | ig] rows for the sparse layers
	kv_f16: u64 = 0
	for i in 0 ..< int(m.n_layer) {
		L := &m.layers[i]
		L.ring = L.is_swa ? m.n_swa + m.ub : m.n_ctx
		L.kv_base = u32(kv_f16)
		kv_f16 += u64(L.ring) * u64(m.kstride)
		if L.has_idx {
			L.ivg_base = u32(kv_f16)
			kv_f16 += u64(m.n_ctx) * u64(2 * m.idx_dim)
		}
	}
	if kv_f16 * 2 > u64(ctx.props.limits.maxStorageBufferRange) do return hy_fail("KV cache (%.1f GiB) exceeds the storage buffer range: lower --ctx", f64(kv_f16 * 2) / f64(1 << 30))
	m.kvbuf = core.buffer_create(ctx, int(kv_f16 * 2), .Device)

	// activations
	{
		a := &m.act
		off: u32 = 0
		al :: proc(off: ^u32, n: u32) -> u32 {
			r := (off^ + 63) & ~u32(63)
			off^ = r + n
			return r
		}
		UB, D, hc, NH := m.ub, m.n_embd, m.hc, m.max_head
		KR := m.kv_lora + m.n_rot
		n_ff_sh := max(m.n_ff, m.n_ff_exp * m.n_shared)
		a.res = al(&off, UB * hc * D)
		a.cur = al(&off, UB * D)
		a.xn = al(&off, UB * D)
		a.flatn = al(&off, UB * hc * D)
		a.mixes = al(&off, UB * 2 * hc)
		a.post = al(&off, UB * hc)
		a.qa = al(&off, UB * m.q_lora)
		a.qr = al(&off, UB * m.q_lora)
		a.q = al(&off, UB * NH * m.hk)
		a.kvp = al(&off, UB * KR)
		a.qabs = al(&off, UB * NH * KR)
		a.part_cap = max(UB * NH, NH * 16)
		a.part = al(&off, a.part_cap * (m.kv_lora + 2))
		a.gate = al(&off, UB * NH * m.hv)
		a.attn_o = al(&off, UB * NH * m.hv)
		a.ao = al(&off, UB * D)
		if m.eng_cols > 0 {
			a.eng_r = al(&off, UB * m.eng_cols * m.eng_dim)
			a.eng_kv = al(&off, UB * (hc + 1) * D)
		}
		a.iqb = al(&off, UB * m.idx_nhead * m.idx_dim)
		a.ik = al(&off, UB * m.idx_dim)
		a.iv = al(&off, UB * m.idx_dim)
		a.ig = al(&off, UB * m.idx_dim)
		a.iw = al(&off, UB * m.idx_nhead)
		a.score = al(&off, UB * m.pool_cap)
		a.sel = al(&off, UB * (2 + m.top_n))
		a.router = al(&off, UB * m.n_expert)
		a.xl = al(&off, UB * m.lat)
		a.yl = al(&off, UB * m.lat)
		a.moe_h = al(&off, UB * m.n_used * m.n_ff_exp)
		a.moe_yp = al(&off, UB * m.n_used * m.lat)
		a.moe_o = al(&off, UB * D)
		a.f = al(&off, UB * D)
		a.sh_g = al(&off, UB * n_ff_sh)
		a.sh_u = al(&off, UB * n_ff_sh)
		a.sh_h = al(&off, UB * n_ff_sh)
		a.sh_o = al(&off, UB * D)
		a.logits = al(&off, UB * m.n_vocab)
		a.snap = al(&off, (m.n_layer - m.n_dense) * hc * D)
		a.pooled_base = al(&off, 0)
		for i in 0 ..< int(m.n_layer) {
			if m.layers[i].has_idx do m.layers[i].pool_off = al(&off, m.pool_cap * m.idx_dim)
		}
		a.total = off
		if u64(a.total) * 4 > u64(ctx.props.limits.maxStorageBufferRange) do return hy_fail("activation buffer exceeds the storage buffer range: lower --ctx / --ubatch")
	}
	m.acts = core.buffer_create(ctx, int(m.act.total) * 4, .Device)

	// host staging (io): logits out, expert mailbox, Engram rows
	{
		i := &m.iof
		off: u32 = 0
		al :: proc(off: ^u32, n: u32) -> u32 {
			r := (off^ + 15) & ~u32(15)
			off^ = r + n
			return r
		}
		i.logits = al(&off, m.ub * m.n_vocab)
		i.xl = al(&off, m.ub * m.lat)
		n_moe := u32(m.n_layer - m.n_dense)
		i.ids = al(&off, n_moe * m.ub * m.n_used)
		i.wts = al(&off, n_moe * m.ub * m.n_used)
		i.yl = al(&off, m.ub * m.lat)
		i.valid = al(&off, m.ub)
		i.eng = al(&off, u32(len(m.eng_layers)) * m.ub * m.eng_cols * m.eng_dim)
		i.total = off
	}
	m.io = core.buffer_create(ctx, int(m.iof.total) * 4, .Host)
	m.params = core.buffer_create(ctx, (4 + int(m.ub)) * 4 + 256, .Device_Host)

	// weights: side tensors first (dry run sizes the buffer), then the matrices
	pk := core.Packer{ctx = ctx, dst = &m.weights}
	hy_pack_side(m, &pk, true, rope_tabs)
	m.weights = core.buffer_create(ctx, max(core.align_up(pk.off, 256), 256), .Device, bda = true)
	pk.off = 0
	core.uploader_init(ctx, &pk.up, 64 << 20)
	hy_pack_side(m, &pk, false, rope_tabs)
	side_bytes := pk.off
	dense_bytes := hy_pack_chunks(m, &pk.up)
	core.uploader_destroy(ctx, &pk.up)

	core.vk_bind_buffers(ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
	m.p_ops = core.pipeline_create(ctx, "hy_v4_flash_ops", SPV_HY_OPS)
	m.p_attn = core.pipeline_create(ctx, "hy_v4_flash_attn", SPV_HY_ATTN)
	m.p_idx = core.pipeline_create(ctx, "hy_v4_flash_idx", SPV_HY_IDX)
	m.p_mv = core.pipeline_create(ctx, "hy_v4_flash_mv", SPV_HY_MV)
	m.p_f32 = core.pipeline_create(ctx, "hy_v4_flash_f32mv", SPV_HY_F32)
	core.gemm_init(&m.gemm, ctx, want_q4k = false, want_q8 = false, want_multi = true)
	m.q8cm = os.get_env("GOJO_HY_Q8CM", context.temp_allocator) != "0" && m.gemm.has_quant_cm && ctx.subgroup_size == 64
	if m.q8cm do m.p_q8cm = core.pipeline_create(ctx, "hy_v4_flash_q8cm", SPV_HY_Q8CM)
	core.freeweights_pipeline(&m.fw, ctx)
	m.cb = core.cmd_alloc(ctx)

	nt := hy_cpu_start(i32(threads))
	if os.get_env("GOJO_HY_PRELOAD", context.temp_allocator) == "1" {
		// optional: pull every routed expert into the page cache now instead of on first use
		for &L in m.layers do if !L.dense {
			hy_cpu_touch(L.moe.gate, uint(L.moe.g_exp * u64(m.n_expert)))
			hy_cpu_touch(L.moe.up, uint(L.moe.u_exp * u64(m.n_expert)))
			hy_cpu_touch(L.moe.down, uint(L.moe.d_exp * u64(m.n_expert)))
		}
	}
	hy_moe_init(m, cache_mib)
	hy_reset(m)
	fmt.eprintfln("hy_v4_flash: %d layers (%d dense, %d swa), d=%d hc=%d, experts %d/%d latent %d, ctx %d, ubatch %d: %.2f GiB VRAM weights (+%.1f MiB side), %.1f MiB kv, %.1f MiB act, %d CPU threads, engram %s, loaded in %.2fs",
		m.n_layer, m.n_dense, hy_n_swa_layers(m), m.n_embd, m.hc, m.n_used, m.n_expert, m.lat, m.n_ctx, m.ub,
		f64(dense_bytes) / f64(1 << 30), f64(side_bytes) / f64(1 << 20), f64(kv_f16 * 2) / f64(1 << 20), f64(m.act.total) * 4 / f64(1 << 20),
		nt, m.eng_tab != nil ? "mmap" : "none", time.duration_seconds(time.tick_since(t0)))
	return true
}

@(private = "file")
hy_n_swa_layers :: proc(m: ^HyModel) -> int {
	n := 0
	for l in m.layers do if l.is_swa do n += 1
	return n
}

hy_destroy :: proc(m: ^HyModel) {
	ctx := m.ctx
	vk.DeviceWaitIdle(ctx.device)
	core.snap_destroy(ctx, &m.snap)
	hy_cpu_stop()
	if m.gpu_moe do hy_moe_destroy(m)
	core.buffer_destroy(ctx, &m.weights)
	core.buffer_destroy(ctx, &m.acts)
	core.buffer_destroy(ctx, &m.kvbuf)
	core.buffer_destroy(ctx, &m.params)
	core.buffer_destroy(ctx, &m.io)
	for &b in m.w_chunks do core.buffer_destroy(ctx, &b)
	delete(m.w_chunks)
	delete(m.layers)
	delete(m.hist)
	delete(m.eng_ids)
	delete(m.eng_layers)
	delete(m.eng_mult)
	delete(m.eng_off)
	delete(m.eng_prime)
	delete(m.eng_map)
	for &s in m.shards do core.gguf_close(&s)
	delete(m.shards)
	core.gguf_close(&m.g)
}

// Serve prefix checkpoint. Full-context latent KV and the indexer rows (ivg) are flat per absolute position and every pooled
// key is rebuilt from them when its group completes, so only the SWA rings (slot = pos % ring, overwritten by later tokens)
// need a copy; m.hist is append-only and is truncated on restore.
hy_snap_save :: proc(m: ^HyModel) -> bool {
	if len(m.snap.regions) == 0 {
		for i in 0 ..< int(m.n_layer) {
			L := &m.layers[i]
			if L.is_swa do core.snap_add_kv_f16(&m.snap, u64(L.kv_base), u64(L.ring) * u64(m.kstride))
		}
	}
	m.snap_hist = len(m.hist)
	return core.snap_save_regions(m.ctx, m.cb, &m.snap, &m.acts, &m.kvbuf, m.pos)
}

hy_snap_restore :: proc(m: ^HyModel) -> bool {
	pos, ok := core.snap_restore_regions(m.ctx, m.cb, &m.snap, &m.acts, &m.kvbuf)
	if !ok do return false
	m.pos = pos
	if len(m.hist) >= m.snap_hist do resize(&m.hist, m.snap_hist)
	return true
}

hy_reset :: proc(m: ^HyModel) {
	core.snap_invalidate(&m.snap)
	m.pos = 0
	clear(&m.hist)
}

// ---------------------------------------------------------------------------------------------------------------- command recording

@(private = "file")
HyOpsPC :: struct {
	op, a, b, c, d:                    u32,
	w0, w1, w2, w3:                    u32,
	n0, n1, n2, n3:                    u32,
	u0, u1, u2, u3, u4, u5:            u32,
	f0, f1, f2, f3:                    f32,
}

@(private = "file")
hy_ops :: proc(m: ^HyModel, cb: vk.CommandBuffer, gx, gy, gz: u32, pc: HyOpsPC, bar := true) {
	p := pc
	core.cmd_dispatch(cb, m.ctx, m.p_ops, gx, gy, gz, slice.from_ptr(cast(^u32)&p, size_of(HyOpsPC) / 4))
	if core.prof.enabled && core.prof.n > 0 do core.prof.names[core.prof.n - 1] = fmt.aprintf("ops#%d", pc.op, allocator = context.temp_allocator)
	if bar do core.cmd_barrier(cb)
}

@(private = "file")
hy_mv :: proc(m: ^HyModel, cb: vk.CommandBuffer, W: core.GenMat, x_off, y_off, M: u32) {
	if W.type == .F32 {
		addr := W.byte_off
		pc := [7]u32{u32(addr), u32(addr >> 32), u32(W.type), W.N, W.K, x_off, y_off}
		core.cmd_dispatch(cb, m.ctx, m.p_f32, W.N, M, 1, pc[:])
	} else if W.type == .Q8_0 && M == 1 && W.K % 256 == 0 && W.bias_off == 0xFFFFFFFF && W.mt12 == 0 && m.q8cm {
		// same arithmetic as the coopmat GEMM below, 16-row tiles + prefetch (shaders/hy_v4_flash_q8cm.comp)
		addr := W.byte_off
		pc := [7]u32{u32(addr), u32(addr >> 32), W.N, W.K, M, x_off, y_off}
		core.cmd_dispatch(cb, m.ctx, m.p_q8cm, (W.N + 15) / 16, 1, 1, pc[:])
	} else if W.type == .Q4_K {
		// the coopmat / dp4a Q4_K paths need pre-quantised activations: use the universal kernel
		addr := W.byte_off
		pc := [12]u32{u32(addr), u32(addr >> 32), u32(W.type), W.N, W.K, x_off, y_off, 0, 0, 0, core.f32w(1.0), HY_NONE}
		core.cmd_dispatch(cb, m.ctx, m.p_mv, min(W.N, 65535), M, 1, pc[:])
	} else {
		if hy_dbg && M == 1 do fmt.eprintfln("hy_mv fallback type=%v N=%d K=%d bias=%x mt12=%d", W.type, W.N, W.K, W.bias_off, W.mt12)
		core.gemm_mat(&m.gemm, cb, W, x_off, 0, 0, 0, y_off, M)
	}
}

@(private = "file")
hy_rms :: proc(m: ^HyModel, cb: vk.CommandBuffer, rows, D, src, dst, w: u32, eps: f32, in_stride: u32 = 0, out_stride: u32 = 0, bar := true) {
	hy_ops(m, cb, rows, 1, 1, HyOpsPC{op = 0, a = src, c = dst, w0 = w, n0 = D, u0 = in_stride, u1 = out_stride, f0 = eps}, bar)
}

@(private = "file")
hy_rope :: proc(m: ^HyModel, cb: vk.CommandBuffer, base, row_stride, n_heads, head_stride, col0, T, pos0, table: u32) {
	gx := (n_heads * (m.n_rot / 2) + 255) / 256
	hy_ops(m, cb, gx, T, 1, HyOpsPC{op = 13, a = base, n0 = row_stride, n1 = n_heads, n2 = head_stride, n3 = col0, u0 = m.n_rot, u1 = pos0, w0 = table}, false)
}

@(private = "file")
hy_copy :: proc(m: ^HyModel, cb: vk.CommandBuffer, src, dst, n, flags: u32, bar := true) {
	hy_ops(m, cb, (n + 255) / 256, 1, 1, HyOpsPC{op = 7, a = src, c = dst, n0 = n, u0 = flags}, bar)
}

// iHC: streams -> (block input in act.cur, post gates in act.post)
@(private = "file")
hy_hc_pre :: proc(m: ^HyModel, cb: vk.CommandBuffer, fn: core.GenMat, scale, base, T: u32) {
	a := &m.act
	D, hc := m.n_embd, m.hc
	hy_rms(m, cb, T, hc * D, a.res, a.flatn, HY_NONE, m.rms_eps)
	hy_mv(m, cb, fn, a.flatn, a.mixes, T)
	core.cmd_barrier(cb)
	hy_ops(m, cb, T, 1, 1, HyOpsPC{op = 2, a = a.mixes, b = a.res, c = a.cur, d = a.post, w0 = scale, w1 = base, n0 = D, n1 = hc, f0 = m.hc_eps, f1 = m.hc_mag})
}

@(private = "file")
hy_hc_post :: proc(m: ^HyModel, cb: vk.CommandBuffer, x_off, T: u32) {
	a := &m.act
	hy_ops(m, cb, (m.n_embd + 255) / 256, T, 1, HyOpsPC{op = 4, a = x_off, b = a.res, d = a.post, n0 = m.n_embd, n1 = m.hc})
}

@(private = "file")
hy_rec_engram :: proc(m: ^HyModel, cb: vk.CommandBuffer, il: int, T: u32) {
	a := &m.act
	L := &m.layers[il]
	D, hc := m.n_embd, m.hc
	// rows of this module were gathered into io by hy_forward
	hy_ops(m, cb, m.eng_cols, T, 1, HyOpsPC{op = 10, a = m.iof.eng + u32(L.eng) * m.ub * m.eng_cols * m.eng_dim, b = m.iof.valid, c = a.eng_r, w0 = L.eng_lnorm, n0 = m.eng_dim, n1 = m.eng_cols, f0 = m.eng_eps})
	hy_mv(m, cb, L.eng_kv, a.eng_r, a.eng_kv, T)
	core.cmd_barrier(cb)
	hy_ops(m, cb, T, 1, 1, HyOpsPC{op = 11, a = a.eng_kv, b = a.res, c = m.iof.valid, w0 = L.eng_kvb, w1 = L.eng_gate, w2 = L.eng_gamma, w3 = L.eng_hcs, n0 = D, n1 = hc, f0 = m.eng_eps})
}

@(private = "file")
HyAttnPC :: struct {
	op:                                   u32,
	q_off, part_off, out_off, gate_off:   u32,
	kv_base, kstride, ring, pos0:         u32,
	n_head, kv_lora, rope, hv:            u32,
	n_swa, mode, kpool, n_splits:         u32,
	sel_off, sel_stride:                  u32,
	sink_w, wvb:                          u32,
	tail:                                 u32,
	scale:                                f32,
}

@(private = "file")
HyIdxPC :: struct {
	op:                                   u32,
	a, b, c, d:                           u32,
	n_idx, n_head, n_rot, kpool:          u32,
	pos0, T, g0, n_groups:                u32,
	ivg_base:                             u32,
	w_ape, w_cnorm, rope_w:               u32,
	top_n, score_stride, sel_off, sel_stride: u32,
	eps, wscale:                          f32,
}

@(private = "file")
hy_idx :: proc(m: ^HyModel, cb: vk.CommandBuffer, gx, gy: u32, pc: HyIdxPC, bar := true) {
	p := pc
	core.cmd_dispatch(cb, m.ctx, m.p_idx, gx, gy, 1, slice.from_ptr(cast(^u32)&p, size_of(HyIdxPC) / 4))
	if bar do core.cmd_barrier(cb)
}

@(private = "file")
hy_rec_attn :: proc(m: ^HyModel, cb: vk.CommandBuffer, il: int, T, pos0: u32) {
	a := &m.act
	L := &m.layers[il]
	D, KL, RP, NH := m.n_embd, m.kv_lora, m.n_rot, L.n_head
	KR := KL + RP
	table := m.rope_off[L.is_swa ? 0 : 1]

	hy_hc_pre(m, cb, L.hc_a_fn, L.hc_a_scale, L.hc_a_base, T)
	hy_rms(m, cb, T, D, a.cur, a.xn, L.attn_norm, m.rms_eps)

	// projections that only need the normed block input
	hy_mv(m, cb, L.wq_a, a.xn, a.qa, T)
	hy_mv(m, cb, L.wkv_a, a.xn, a.kvp, T)
	hy_mv(m, cb, L.wgate, a.xn, a.gate, T)
	if L.has_idx {
		hy_mv(m, cb, L.idx_k, a.xn, a.ik, T)
		hy_mv(m, cb, L.idx_w, a.xn, a.iw, T)
	}
	core.cmd_barrier(cb)
	hy_rms(m, cb, T, m.q_lora, a.qa, a.qr, L.q_a_norm, m.rms_eps, bar = false)
	hy_rms(m, cb, T, KL, a.kvp, a.kvp, L.kv_a_norm, m.rms_eps, KR, KR, bar = false)
	if L.has_idx do hy_rms(m, cb, T, m.idx_dim, a.ik, a.ik, L.idx_knorm, m.rms_eps, bar = false)
	core.cmd_barrier(cb)
	hy_mv(m, cb, L.wq_b, a.qr, a.q, T)
	if L.has_idx {
		hy_mv(m, cb, L.idx_q, a.qr, a.iqb, T)
		hy_mv(m, cb, L.idx_v, a.ik, a.iv, T)
		hy_mv(m, cb, L.idx_g, a.ik, a.ig, T)
	}
	hy_rope(m, cb, a.kvp, KR, 1, 0, KL, T, pos0, table) // k_pe
	core.cmd_barrier(cb)
	hy_ops(m, cb, (KR + 255) / 256, T, 1, HyOpsPC{op = 14, a = a.kvp, u0 = KR, u1 = L.kv_base, u2 = m.kstride, u3 = L.ring, u4 = pos0, n0 = KR}, false)
	hy_rope(m, cb, a.q, NH * m.hk, NH, m.hk, m.nope, T, pos0, table) // q_pe
	core.cmd_barrier(cb)
	hy_ops(m, cb, NH * 8, T, 1, HyOpsPC{op = 15, a = a.q, c = a.qabs, n0 = m.nope, n1 = KL, n2 = RP, n3 = NH, u0 = L.wk_b, u1 = m.hk}, true)

	if L.has_idx {
		ND, NIH := m.idx_dim, m.idx_nhead
		hy_rope(m, cb, a.iqb, NIH * ND, NIH, ND, ND - RP, T, pos0, table)
		core.cmd_barrier(cb)
		base := HyIdxPC{
			n_idx = ND, n_head = NIH, n_rot = RP, kpool = m.kpool, pos0 = pos0, T = T, ivg_base = L.ivg_base,
			w_ape = L.idx_ape, w_cnorm = L.idx_cnorm, rope_w = table,
			top_n = m.top_n, score_stride = m.pool_cap, sel_off = a.sel, sel_stride = 2 + m.top_n,
			eps = m.rms_eps, wscale = 1.0 / math.sqrt(f32(ND * NIH)),
		}
		st := base
		st.op = 0; st.a = a.iv; st.b = a.ig; st.c = a.iw
		hy_idx(m, cb, T, 1, st)
		// groups completed by this ubatch
		g0 := pos0 / m.kpool
		g1 := (pos0 + T) / m.kpool
		if g1 > g0 {
			po := base
			po.op = 1; po.a = L.pool_off; po.g0 = g0; po.n_groups = g1 - g0
			hy_idx(m, cb, g1 - g0, 1, po)
		}
		g_max := (pos0 + T - 1) / m.kpool
		if g_max > m.top_n {
			sc := base
			sc.op = 2; sc.a = L.pool_off; sc.b = a.iqb; sc.c = a.iw; sc.d = a.score
			hy_idx(m, cb, (g_max + 255) / 256, T, sc)
		}
		se := base
		se.op = 3; se.d = a.score
		hy_idx(m, cb, T, 1, se)
	}

	// attention: flash tiles (split over keys for few tokens) + combine / wv_b / gate
	n_keys_est := L.is_swa ? min(pos0 + T, m.n_swa) : (L.has_idx ? min(pos0 + T, m.idx_top_k) : pos0 + T)
	splits: u32 = 1
	if T * NH < 512 {
		splits = min(16, (512 + T * NH - 1) / (T * NH))
		splits = min(splits, max(1, n_keys_est / 256))
	}
	for splits > 1 && T * NH * splits > a.part_cap do splits -= 1
	apc := HyAttnPC{
		q_off = a.qabs, part_off = a.part, out_off = a.attn_o, gate_off = a.gate,
		kv_base = L.kv_base, kstride = m.kstride, ring = L.ring, pos0 = pos0,
		n_head = NH, kv_lora = KL, rope = RP, hv = m.hv,
		n_swa = m.n_swa, mode = L.has_idx ? 1 : 0, kpool = m.kpool, n_splits = splits,
		sel_off = a.sel, sel_stride = 2 + m.top_n,
		sink_w = L.sinks, wvb = L.wv_b, tail = m.idx_tail,
		scale = 1.0 / math.sqrt(f32(m.hk)),
	}
	if !L.is_swa && !L.has_idx {
		// no indexer on a full layer: every position, as a window as wide as the context
		apc.mode = 0
		apc.n_swa = m.n_ctx
	}
	core.cmd_dispatch(cb, m.ctx, m.p_attn, NH, T, splits, slice.from_ptr(cast(^u32)&apc, size_of(HyAttnPC) / 4))
	core.cmd_barrier(cb)
	apc.op = 1
	core.cmd_dispatch(cb, m.ctx, m.p_attn, NH, T, 8, slice.from_ptr(cast(^u32)&apc, size_of(HyAttnPC) / 4))
	core.cmd_barrier(cb)

	hy_mv(m, cb, L.wo, a.attn_o, a.ao, T)
	core.cmd_barrier(cb)
	hy_rms(m, cb, T, D, a.ao, a.ao, L.attn_post, m.rms_eps)
	hy_hc_post(m, cb, a.ao, T)
}

// GOJO_HY_TPROF=<pos>: GPU timestamps of every dispatch of the decode token at that position (all submissions);
// "gap" is the time between the last dispatch before a submit and the first one after it (host round trip)
@(private = "file")
hy_tprof_start :: proc(m: ^HyModel, cb: vk.CommandBuffer, pos0: u32) -> bool {
	v := os.get_env("GOJO_HY_TPROF", context.temp_allocator)
	if v == "" || m.tp_done do return false
	n, ok := strconv.parse_uint(v)
	if !ok || u32(n) != pos0 do return false
	m.tp_seen += 1
	nth := 1
	if w, ok2 := strconv.parse_uint(os.get_env("GOJO_HY_TPROF_NTH", context.temp_allocator)); ok2 do nth = int(w)
	if m.tp_seen != nth do return false
	vk.CmdResetQueryPool(cb, m.ctx.query_pool, 0, 1024)
	m.tp_done = true
	return true
}

@(private = "file")
hy_begin :: proc(m: ^HyModel, cb: vk.CommandBuffer) {
	core.cmd_begin(m.ctx, cb, true)
	if core.prof.enabled && core.prof.n < 1023 {
		vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, m.ctx.query_pool, core.prof.n)
		core.prof.names[core.prof.n] = "~gap"
		core.prof.n += 1
	}
}

@(private = "file")
hy_tprof_report :: proc(m: ^HyModel) {
	ctx := m.ctx
	core.prof.enabled = false
	n := core.prof.n
	ts := make([]u64, n, context.temp_allocator)
	vk.GetQueryPoolResults(ctx.device, ctx.query_pool, 0, n, int(n) * 8, raw_data(ts), 8, {._64, .WAIT})
	names := make([dynamic]string, context.temp_allocator)
	sums := make([dynamic]f64, context.temp_allocator)
	cnts := make([dynamic]int, context.temp_allocator)
	for i in 1 ..< n {
		nm := core.prof.names[i]
		us := f64(ts[i] - ts[i - 1]) * ctx.timestamp_ns / 1000.0
		if core.prof.names[i - 1] == "~gap" do nm = fmt.tprintf("%s(after gap)", nm)
		k := -1
		for j in 0 ..< len(names) do if names[j] == nm {k = j; break}
		if k < 0 {append(&names, nm); append(&sums, 0); append(&cnts, 0); k = len(names) - 1}
		sums[k] += us
		cnts[k] += 1
	}
	if os.get_env("GOJO_HY_TPROF_DUMP", context.temp_allocator) != "" {
		for i in 1 ..< min(n, 70) do fmt.eprintfln("tprof-seq %3d %-22s %7.1f us", i, core.prof.names[i], f64(ts[i] - ts[i - 1]) * ctx.timestamp_ns / 1000.0)
	}
	tot := f64(ts[n - 1] - ts[0]) * ctx.timestamp_ns / 1000.0
	fmt.eprintfln("tprof: token total %.1f us, %d dispatches", tot, n - 1)
	for j in 0 ..< len(names) do fmt.eprintfln("tprof %-34s %4d x %8.1f us total (%5.1f%%)", names[j], cnts[j], sums[j], 100 * sums[j] / tot)
}

// FFN part 1: iHC pre-mix, norm and (MoE) the router; the ids / weights land in this layer's io region
@(private = "file")
hy_rec_ffn_a1 :: proc(m: ^HyModel, cb: vk.CommandBuffer, il: int, T: u32) {
	a := &m.act
	L := &m.layers[il]
	D := m.n_embd
	hy_hc_pre(m, cb, L.hc_f_fn, L.hc_f_scale, L.hc_f_base, T)
	hy_rms(m, cb, T, D, a.cur, a.xn, L.ffn_norm, m.rms_eps)
	if L.dense do return
	// router scores the full-width input; experts take the latent input
	hy_mv(m, cb, L.router, a.xn, a.router, T)
	hy_mv(m, cb, L.r_down, a.xn, a.xl, T)
	core.cmd_barrier(cb)
	reg := u32(L.mi) * m.ub * m.n_used
	hy_ops(m, cb, T, 1, 1, HyOpsPC{op = 9, a = a.router, c = m.iof.ids + reg, d = m.iof.wts + reg, w0 = L.exp_bias, n0 = m.n_expert, n1 = m.n_used, u0 = m.w_norm ? 1 : 0, f0 = m.w_scale}, false)
	if !L.pinned || !m.gpu_moe do hy_copy(m, cb, a.xl, m.iof.xl, T * m.lat, 2, false) // the CPU may need the latent input
	core.cmd_barrier(cb)
}

// FFN part 2: shared expert (MoE) or the dense FFN (complete layer)
@(private = "file")
hy_rec_ffn_a2 :: proc(m: ^HyModel, cb: vk.CommandBuffer, il: int, T: u32) {
	a := &m.act
	L := &m.layers[il]
	D := m.n_embd
	gate, up, down, n_ff, o := L.sh_gate, L.sh_up, L.sh_down, m.n_ff_exp * m.n_shared, a.sh_o
	if L.dense do gate, up, down, n_ff, o = L.ffn_gate, L.ffn_up, L.ffn_down, m.n_ff, a.f
	hy_mv(m, cb, gate, a.xn, a.sh_g, T)
	hy_mv(m, cb, up, a.xn, a.sh_u, T)
	core.cmd_barrier(cb)
	hy_ops(m, cb, (T * n_ff + 255) / 256, 1, 1, HyOpsPC{op = 5, a = a.sh_g, b = a.sh_u, c = a.sh_h, n0 = T * n_ff})
	hy_mv(m, cb, down, a.sh_h, o, T)
	core.cmd_barrier(cb)
	if L.dense {
		hy_rms(m, cb, T, D, a.f, a.f, L.ffn_post, m.rms_eps)
		hy_hc_post(m, cb, a.f, T)
		core.freeweights_apply(&m.fw, cb, m.ctx, il, a.res, D, T * m.hc)
	}
}

// the rest of a MoE layer once act.yl holds the latent expert output (copy_cpu: it is in io, written by the CPU)
@(private = "file")
hy_rec_ffn_b :: proc(m: ^HyModel, cb: vk.CommandBuffer, il: int, T: u32, copy_cpu: bool) {
	a := &m.act
	L := &m.layers[il]
	D := m.n_embd
	if copy_cpu do hy_copy(m, cb, m.iof.yl, a.yl, T * m.lat, 1)
	hy_mv(m, cb, L.r_up, a.yl, a.moe_o, T)
	core.cmd_barrier(cb)
	hy_ops(m, cb, (T * D + 255) / 256, 1, 1, HyOpsPC{op = 6, a = a.moe_o, b = a.sh_o, c = a.f, n0 = T * D})
	hy_rms(m, cb, T, D, a.f, a.f, L.ffn_post, m.rms_eps)
	hy_hc_post(m, cb, a.f, T)
	core.freeweights_apply(&m.fw, cb, m.ctx, il, a.res, D, T * m.hc)
}

@(private = "file")
hy_submit :: proc(m: ^HyModel, cb: vk.CommandBuffer) {
	core.cmd_end(cb)
	hy_qsubmit(m, cb)
	hy_qwait(m)
}

// ---------------------------------------------------------------------------------------------------------------- Engram hashing

// Row ids (hashed n-grams) of every Engram module for the tokens of this ubatch; gathers the rows from the mmap'd table.
@(private = "file")
hy_engram_gather :: proc(m: ^HyModel, toks: []i32, pos0: u32) {
	T := len(toks)
	cols, ng, nh := int(m.eng_cols), int(m.eng_ngram), int(m.eng_heads)
	n_e := len(m.eng_layers)
	io_f := cast([^]f32)m.io.mapped
	resize(&m.eng_ids, n_e * T * cols)
	pad := u64(m.eng_map[m.eng_pad])
	cid :: proc(m: ^HyModel, t: i32) -> i64 {
		return (t < 0 || int(t) >= len(m.eng_map)) ? -1 : i64(m.eng_map[t])
	}
	for i in 0 ..< T {
		p := int(pos0) + i
		c0 := cid(m, toks[i])
		alive := c0 >= 0
		(io_f[m.iof.valid:])[i] = alive ? 1 : 0
		hist: [8]u64
		hist[0] = alive ? u64(c0) : pad
		for s in 1 ..< ng {
			c: i64 = -1
			if p - s >= 0 do c = cid(m, m.hist[p - s])
			hist[s] = c < 0 ? pad : u64(c)
		}
		for e in 0 ..< n_e {
			mult := m.eng_mult[e * ng:]
			rolling := hist[0] * mult[0]
			for o in 1 ..< ng {
				rolling ~= hist[o] * mult[o]
				for h in 0 ..< nh {
					col := (o - 1) * nh + h
					id := rolling % m.eng_prime[e * cols + col] + m.eng_off[e * cols + col]
					if id >= m.eng_rows do id = 0
					m.eng_ids[(e * T + i) * cols + col] = i32(id)
				}
			}
		}
	}
	for e in 0 ..< n_e {
		hy_cpu_engram(raw_data(m.eng_tab.data), u32(m.eng_tab.type), i32(m.eng_dim), &m.eng_ids[e * T * cols], i32(T * cols), &(io_f[m.iof.eng + u32(e) * m.ub * m.eng_cols * m.eng_dim:])[0])
	}
}

// ---------------------------------------------------------------------------------------------------------------- forward

// Run `toks` (<= ubatch) through the model. rows: 0 = no logits, 1 = last row, 2 = every row.
// Returns the logits (valid until the next call, rows * n_vocab floats).
hy_forward :: proc(m: ^HyModel, toks: []i32, rows: int) -> []f32 {
	T := u32(len(toks))
	pos0 := m.pos
	assert(T >= 1 && T <= m.ub, "hy_v4_flash: bad ubatch size")
	if pos0 + T > m.n_ctx {
		fmt.eprintfln("hy_v4_flash: context full (%d + %d > %d)", pos0, T, m.n_ctx)
		os.exit(1)
	}
	ctx := m.ctx
	a := &m.act
	D, hc := m.n_embd, m.hc
	append(&m.hist, ..toks)

	p := cast([^]u32)m.params.mapped
	p[0] = pos0
	p[1] = T
	p[2] = pos0 + T
	p[3] = 0
	for t in 0 ..< int(T) do p[4 + t] = u32(toks[t])
	if len(m.eng_layers) > 0 do hy_engram_gather(m, toks, pos0)

	cb := m.cb
	if m.gpu_moe do hy_cache_publish(m)
	core.cmd_begin(ctx, cb, true)
	tprof := hy_tprof_start(m, cb, pos0)
	// token embedding -> every stream
	addr := m.tok_embd.byte_off
	epc := [12]u32{u32(addr), u32(addr >> 32), u32(m.tok_embd.type), m.n_vocab, D, 0, a.cur, 1, 0, 0, core.f32w(1.0), HY_NONE}
	core.cmd_dispatch(cb, ctx, m.p_mv, 1, T, 1, epc[:])
	core.cmd_barrier(cb)
	hy_ops(m, cb, (D + 255) / 256, T, 1, HyOpsPC{op = 12, a = a.cur, c = a.res, n0 = D, n1 = hc})

	io_f := cast([^]f32)m.io.mapped
	kprof := os.get_env("GOJO_HY_KPROF", context.temp_allocator) != "" && pos0 > 0
	n_rows: u32 = rows == 2 ? T : 1
	spec := m.spec_on && m.gpu_moe && T == 1 && (m.spec_clean >= 2 || hy_spec_force)
	start := 0
	tok_cpu := 0
	tp_l0 := 0
	if tprof do if v, ok := strconv.parse_uint(os.get_env("GOJO_HY_TPROF_L0", context.temp_allocator)); ok do tp_l0 = int(v)
	redo: for {
	for il in start ..< int(m.n_layer) {
		L := &m.layers[il]
		if tprof && il == tp_l0 {
			vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, ctx.query_pool, 0)
			core.prof.enabled = true
			core.prof.n = 1
			core.prof.names[0] = "start"
		}
		if spec && !L.dense && L.gpu_ok && !L.pinned {
			// snapshot of the residual: a CPU miss found after the token restarts from here
			core.cmd_barrier(cb)
			hy_copy(m, cb, a.res, a.snap + u32(L.mi) * hc * D, hc * D, 0, false)
			core.cmd_barrier(cb)
		}
		if L.eng >= 0 do hy_rec_engram(m, cb, il, T)
		hy_rec_attn(m, cb, il, T, pos0)
		hy_rec_ffn_a1(m, cb, il, T)
		if L.dense {
			hy_rec_ffn_a2(m, cb, il, T)
			continue
		}
		reg := u32(L.mi) * m.ub * m.n_used
		ids := cast([^]i32)&io_f[m.iof.ids + reg]

		if m.gpu_moe && L.gpu_ok && L.pinned {
			// every expert of the layer has a GPU address: no host round trip
			hy_rec_ffn_a2(m, cb, il, T)
			hy_rec_moe_experts(m, cb, il, T)
			hy_rec_moe_combine(m, cb, il, T, false)
			hy_rec_ffn_b(m, cb, il, T, false)
			if T > 1 {
				// prefill reads every picked expert once per pair over PCIe: keep each GPU job short (hang watchdog)
				hy_submit(m, cb)
				hy_begin(m, cb)
			}
			continue
		}

		if spec && m.gpu_moe && L.gpu_ok {
			// speculation: assume the router picked only GPU-resident experts; the check runs once the token is done
			hy_rec_ffn_a2(m, cb, il, T)
			hy_rec_moe_experts(m, cb, il, T)
			hy_rec_moe_combine(m, cb, il, T, false)
			hy_rec_ffn_b(m, cb, il, T, false)
			continue
		}

		if m.gpu_moe && L.gpu_ok {
			// CPU layer with a VRAM cache: sync for the ids, GPU runs the resident experts while the CPU does the rest
			hy_submit(m, cb)
			hy_cache_publish(m)
			n_cpu := 0
			for i in 0 ..< int(T * m.n_used) do if L.tab[ids[i]] == 0 do n_cpu += 1
			if n_cpu > 0 do tok_cpu += 1
			hy_lookahead(m, il, T, ids)
			hy_begin(m, cb)
			hy_rec_ffn_a2(m, cb, il, T)
			hy_rec_moe_experts(m, cb, il, T)
			la_new := !m.c.busy && len(m.c.pending) > 0 // queued by hy_lookahead, not started yet
			if n_cpu > 0 || la_new {
				// launch the experts now; the CPU misses and the lookahead copies (host pack + SDMA submit) overlap them
				core.cmd_end(cb)
				hy_qsubmit(m, cb)
				if la_new do hy_cache_start(m)
				if n_cpu > 0 {
					t0 := time.tick_now()
					n := hy_cpu_moe2(&L.moe, i32(T), ids, &io_f[m.iof.wts + reg], &io_f[m.iof.xl], &io_f[m.iof.yl], L.tab)
					m.cpu_ns += i64(time.tick_diff(t0, time.tick_now()))
					m.n_cpu_experts += u64(n)
					m.n_cpu_layers += 1
				}
				hy_qwait(m)
				hy_begin(m, cb)
			}
			hy_rec_moe_combine(m, cb, il, T, n_cpu > 0)
			hy_rec_ffn_b(m, cb, il, T, false)
			continue
		}

		// all experts on the CPU
		hy_rec_ffn_a2(m, cb, il, T)
		hy_submit(m, cb)
		if kprof && il == 5 && core.prof.enabled {
			core.prof.enabled = false
			n := core.prof.n
			ts := make([]u64, n, context.temp_allocator)
			vk.GetQueryPoolResults(ctx.device, ctx.query_pool, 0, n, int(n) * 8, raw_data(ts), 8, {._64, .WAIT})
			for i in 1 ..< n do fmt.eprintfln("kprof %3d %-20s %8.1f us", i, core.prof.names[i], f64(ts[i] - ts[i - 1]) * ctx.timestamp_ns / 1000.0)
		}
		tok_cpu += 1
		t0 := time.tick_now()
		n := hy_cpu_moe2(&L.moe, i32(T), ids, &io_f[m.iof.wts + reg], &io_f[m.iof.xl], &io_f[m.iof.yl], nil)
		m.cpu_ns += i64(time.tick_diff(t0, time.tick_now()))
		m.n_cpu_experts += u64(n)
		m.n_cpu_layers += 1
		hy_begin(m, cb)
		if kprof && il == 4 {
			vk.CmdResetQueryPool(cb, ctx.query_pool, 0, 1024)
			vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, ctx.query_pool, 0)
			core.prof.enabled = true
			core.prof.n = 1
		}
		hy_rec_ffn_b(m, cb, il, T, true)
	}

	if rows > 0 {
		row0: u32 = rows == 2 ? 0 : T - 1
		res_row := a.res + row0 * hc * D
		hy_rms(m, cb, n_rows, hc * D, res_row, a.flatn, HY_NONE, m.rms_eps)
		hy_mv(m, cb, m.hc_head_fn, a.flatn, a.mixes, n_rows)
		core.cmd_barrier(cb)
		hy_ops(m, cb, n_rows, 1, 1, HyOpsPC{op = 2, u0 = 1, a = a.mixes, b = res_row, c = a.cur, w0 = m.hc_head_scale, w1 = m.hc_head_base, n0 = D, n1 = hc, f0 = m.hc_eps})
		hy_rms(m, cb, n_rows, D, a.cur, a.xn, m.out_norm, m.rms_eps)
		hy_mv(m, cb, m.output, a.xn, a.logits, n_rows)
		core.cmd_barrier(cb)
		hy_copy(m, cb, a.logits, m.iof.logits, n_rows * m.n_vocab, 2, false)
	}
	hy_submit(m, cb)
	if tprof do hy_tprof_report(m)
	if spec {
		// first speculated layer whose router picked an expert without a GPU address: its output is wrong, redo from there
		miss := -1
		for il in 0 ..< int(m.n_layer) {
			L := &m.layers[il]
			if L.dense || !L.gpu_ok || L.pinned do continue
			ids := cast([^]i32)&io_f[m.iof.ids + u32(L.mi) * m.ub * m.n_used]
			for i in 0 ..< int(m.n_used) do if L.tab[ids[i]] == 0 {miss = il; break}
			if miss >= 0 do break
		}
		if miss >= 0 {
			m.spec_redo += 1
			m.spec_clean = 0
			spec = false
			start = miss
			hy_begin(m, cb)
			hy_copy(m, cb, a.snap + u32(m.layers[miss].mi) * hc * D, a.res, hc * D, 0)
			continue redo
		}
		m.spec_tokens += 1
	}
	break
	}
	if tok_cpu == 0 do m.spec_clean += 1
	else do m.spec_clean = 0
	m.pos += T
	hy_token_end(m, T)
	if rows == 0 do return nil
	return slice.from_ptr(&io_f[m.iof.logits], int(n_rows * m.n_vocab))
}

@(private = "file")
hy_argmax :: proc(l: []f32) -> i32 {
	best, bi := l[0], 0
	for i in 1 ..< len(l) do if l[i] > best {best = l[i]; bi = i}
	return i32(bi)
}

// All prompt tokens in ubatch chunks; returns the logits of the last token (valid until the next call).
hy_prefill_logits :: proc(m: ^HyModel, toks: []i32) -> []f32 {
	i := 0
	last: []f32
	for i < len(toks) {
		n := min(int(m.ub), len(toks) - i)
		is_last := i + n == len(toks)
		last = hy_forward(m, toks[i:i + n], is_last ? 1 : 0)
		i += n
	}
	return last
}

hy_prefill :: proc(m: ^HyModel, toks: []i32) -> i32 {return hy_argmax(hy_prefill_logits(m, toks))}

hy_decode_logits :: proc(m: ^HyModel, tok: i32) -> []f32 {
	t := [1]i32{tok}
	return hy_forward(m, t[:], 1)
}

hy_decode :: proc(m: ^HyModel, tok: i32) -> i32 {return hy_argmax(hy_decode_logits(m, tok))}

// every row's logits of a token list (n * n_vocab floats, caller frees)
hy_prefill_all :: proc(m: ^HyModel, toks: []i32) -> []f32 {
	out := make([]f32, len(toks) * int(m.n_vocab))
	i := 0
	for i < len(toks) {
		n := min(int(m.ub), len(toks) - i)
		l := hy_forward(m, toks[i:i + n], 2)
		copy(out[i * int(m.n_vocab):], l)
		i += n
	}
	return out
}

@(private = "file")
hy_stats :: proc(m: ^HyModel) {
	c := &m.c
	if m.gpu_moe {
		tot := max(c.n_hit_vram + c.n_hit_host + c.n_cpu_pairs, 1)
		fmt.eprintfln("hy_v4_flash: gpu wait %.1f ms, cpu experts %.1f ms (%.1f distinct / CPU layer step); expert picks: %.1f%% VRAM, %.1f%% pinned host (PCIe), %.1f%% CPU; cache swaps %d (%d lookahead)",
			f64(m.gpu_ns) / 1e6, f64(m.cpu_ns) / 1e6, f64(m.n_cpu_experts) / f64(max(m.n_cpu_layers, 1)),
			100 * f64(c.n_hit_vram) / f64(tot), 100 * f64(c.n_hit_host) / f64(tot), 100 * f64(c.n_cpu_pairs) / f64(tot), c.swaps, c.la_swaps)
		fmt.eprintfln("hy_v4_flash: speculative tokens %d, redone %d", m.spec_tokens, m.spec_redo)
		m.spec_tokens, m.spec_redo = 0, 0
		c.n_hit_vram, c.n_hit_host, c.n_cpu_pairs = 0, 0, 0
		m.gpu_ns, m.cpu_ns, m.n_cpu_experts, m.n_cpu_layers = 0, 0, 0, 0
		return
	}
	if m.n_cpu_layers == 0 do return
	fmt.eprintfln("hy_v4_flash: gpu %.1f ms, cpu experts %.1f ms (%.1f distinct experts / layer step)", f64(m.gpu_ns) / 1e6, f64(m.cpu_ns) / 1e6, f64(m.n_cpu_experts) / f64(m.n_cpu_layers))
	m.gpu_ns, m.cpu_ns, m.n_cpu_experts, m.n_cpu_layers = 0, 0, 0, 0
}


// ---------------------------------------------------------------------------------------------------------------- GPU experts
//
// Routed experts run on the GPU from 64-bit device addresses (shaders/hy_v4_flash_moe.comp). An expert is one record
// [gate | up | down]; the per-layer expert table (u64 per expert, mapped, read by the shader) holds the record address:
//   * a VRAM cache slot            (hot experts, filled at load and re-balanced by background SDMA copies),
//   * the pinned host store        (layers that fit the pinned budget: the GPU reads them over PCIe, zero copy),
//   * 0                            (the CPU computes the pair from the mmap'd GGUF; only layers outside the pinned tier).
// Layers fully inside the pinned tier need no host round trip at all. The other layers sync once after the router
// (the host needs the ids), start the GPU experts, compute the non-resident pairs on the CPU in parallel, and meanwhile the
// lookahead predictor queues the experts the next layers probably need into spare VRAM slots (SDMA queue).
// Decode kernels that must stay bit-identical to the plain versions (greedy tokens flip on any float reorder here):
// hy_v4_flash_q8cm (Q8_0 matvec, same WMMA arithmetic as the coopmat GEMM; GOJO_HY_Q8CM=0 uses the GEMM), the f32 matvec,
// rms, q_abs and the attention combine keep their per-lane accumulation order and only add loads in flight / workgroups.
// Debug: GOJO_HY_TPROF=<pos> [GOJO_HY_TPROF_L0=<layer> GOJO_HY_TPROF_NTH=<rep> GOJO_HY_TPROF_DUMP=1] prints GPU time per
// dispatch kind of one decode token; GOJO_HY_LOGDUMP=<file> writes the raw logits of every decode step (compare runs with
// GOJO_HY_NOADAPT=1, which makes them reproducible).
// GOJO_HY_GPU_MOE=0: old all-CPU path. GOJO_HY_CPU_EXPS=1: no pinned tier, misses go to the CPU.
// GOJO_HY_PIN_MIB: pinned budget, GOJO_HY_NOADAPT=1: static cache, GOJO_HY_LA=0: no lookahead.

@(private = "file")
hy_moe_type_ok :: proc(t: u32) -> bool {return t == 16 || t == 17 || t == 18 || t == 21 || t == 22}

@(private = "file")
hy_read_u64 :: proc(path: string) -> (u64, bool) {
	data, err := os.read_entire_file_from_path(path, context.temp_allocator)
	if err != nil do return 0, false
	return strconv.parse_u64(strings.trim_space(string(data)), 10)
}

// free VRAM (all processes): amdgpu sysfs, else heap size minus what this process allocated
@(private = "file")
hy_vram_free :: proc(ctx: ^core.VkCtx) -> u64 {
	heap: u64 = 0
	for i in 0 ..< ctx.mem_props.memoryHeapCount {
		h := ctx.mem_props.memoryHeaps[i]
		if .DEVICE_LOCAL in h.flags do heap = max(heap, u64(h.size))
	}
	free_v := heap > u64(ctx.allocated) ? heap - u64(ctx.allocated) : 0
	for c in 0 ..< 8 {
		tot, ok1 := hy_read_u64(fmt.tprintf("/sys/class/drm/card%d/device/mem_info_vram_total", c))
		used, ok2 := hy_read_u64(fmt.tprintf("/sys/class/drm/card%d/device/mem_info_vram_used", c))
		if ok1 && ok2 && (tot > heap ? tot - heap : heap - tot) < (1 << 30) do return tot > used ? tot - used : 0
	}
	return free_v
}

// free GPU-visible host memory (GTT, all processes); 0 when sysfs does not say
@(private = "file")
hy_gtt_free :: proc(ctx: ^core.VkCtx) -> u64 {
	heap: u64 = 0
	for i in 0 ..< ctx.mem_props.memoryHeapCount {
		h := ctx.mem_props.memoryHeaps[i]
		if .DEVICE_LOCAL in h.flags do heap = max(heap, u64(h.size))
	}
	for c in 0 ..< 8 {
		vt, ok0 := hy_read_u64(fmt.tprintf("/sys/class/drm/card%d/device/mem_info_vram_total", c))
		tot, ok1 := hy_read_u64(fmt.tprintf("/sys/class/drm/card%d/device/mem_info_gtt_total", c))
		used, ok2 := hy_read_u64(fmt.tprintf("/sys/class/drm/card%d/device/mem_info_gtt_used", c))
		if ok0 && ok1 && ok2 && (vt > heap ? vt - heap : heap - vt) < (1 << 30) do return tot > used ? tot - used : 0
	}
	return 0
}

@(private = "file")
hy_mem_available :: proc() -> u64 {
	data, err := os.read_entire_file_from_path("/proc/meminfo", context.temp_allocator)
	if err != nil do return 0
	txt := string(data)
	for line in strings.split_lines_iterator(&txt) {
		if strings.has_prefix(line, "MemAvailable:") {
			f := strings.fields(line, context.temp_allocator)
			if len(f) >= 2 do return (strconv.parse_u64(f[1], 10) or_else 0) << 10
		}
	}
	return 0
}

@(private = "file")
hy_ent :: proc(mo: ^Hy_Moe_C, e: int) -> Hy_Pack_Ent {
	return Hy_Pack_Ent{
		g = ([^]u8)(rawptr(uintptr(rawptr(mo.gate)) + uintptr(u64(e) * mo.g_exp))),
		u = ([^]u8)(rawptr(uintptr(rawptr(mo.up)) + uintptr(u64(e) * mo.u_exp))),
		d = ([^]u8)(rawptr(uintptr(rawptr(mo.down)) + uintptr(u64(e) * mo.d_exp))),
		gs = mo.g_exp, us = mo.u_exp, ds = mo.d_exp,
	}
}

@(private = "file")
hy_moe_init :: proc(m: ^HyModel, cache_mib: int) {
	ctx := m.ctx
	c := &m.c
	t0 := time.tick_now()
	m.n_moe = int(m.n_layer - m.n_dense)
	ne := int(m.n_expert)
	c.n_moe, c.ne = m.n_moe, ne
	m.gpu_moe = os.get_env("GOJO_HY_GPU_MOE", context.temp_allocator) != "0"
	m.cpu_exps = os.get_env("GOJO_HY_CPU_EXPS", context.temp_allocator) == "1"
	m.spec_on = os.get_env("GOJO_HY_SPEC", context.temp_allocator) == "1"
	hy_spec_force = os.get_env("GOJO_HY_SPEC_FORCE", context.temp_allocator) == "1"
	if m.n_moe <= 0 do m.gpu_moe = false
	if !m.gpu_moe do return

	slot_bytes: u64 = 0
	n_ok := 0
	for il in int(m.n_dense) ..< int(m.n_layer) {
		L := &m.layers[il]
		mo := &L.moe
		L.gpu_ok = hy_moe_type_ok(mo.gt) && mo.gt == mo.ut && mo.g_exp == mo.u_exp && hy_moe_type_ok(mo.dt) && mo.K == 1536 && mo.F == 1536 && m.n_used * m.ub <= 4096
		L.u_off = mo.g_exp
		L.d_off = mo.g_exp + mo.u_exp
		L.rec = u64(core.align_up(int(mo.g_exp + mo.u_exp + mo.d_exp), 256))
		if L.gpu_ok {
			slot_bytes = max(slot_bytes, L.rec)
			n_ok += 1
		} else {
			fmt.eprintfln("hy_v4_flash: layer %d experts (types %d/%d/%d) are not GPU-capable: CPU experts", il, mo.gt, mo.ut, mo.dt)
		}
	}
	if n_ok == 0 {
		m.gpu_moe = false
		return
	}
	c.slot_bytes = slot_bytes

	// expert table + IQ grids
	c.etab = core.buffer_create(ctx, m.n_moe * ne * 8, .Device_Host, bda = true)
	etab_addr := core.buffer_address(ctx, c.etab)
	for i in 0 ..< m.n_moe * ne do (cast([^]u64)c.etab.mapped)[i] = 0
	for il in int(m.n_dense) ..< int(m.n_layer) {
		L := &m.layers[il]
		L.tab = cast([^]u64)&c.etab.mapped[L.mi * ne * 8]
		L.tab_addr = etab_addr + u64(L.mi * ne * 8)
	}
	{
		nw := int(hy_grid_words())
		tmp := make([]u32, nw)
		defer delete(tmp)
		hy_grid_fill(raw_data(tmp))
		c.grid = core.buffer_create(ctx, nw * 4, .Device, bda = true)
		c.grid_addr = core.buffer_address(ctx, c.grid)
		up: core.Uploader
		core.uploader_init(ctx, &up, 1 << 20)
		copy(core.uploader_alloc(ctx, &up, &c.grid, 0, nw * 4), slice.reinterpret([]u8, tmp))
		core.uploader_destroy(ctx, &up)
	}
	// pipelines, one per (type, stage): W_TYPE is a specialisation constant
	for il in int(m.n_dense) ..< int(m.n_layer) {
		L := &m.layers[il]
		if !L.gpu_ok do continue
		if m.p_gu[L.moe.gt].pipe == 0 do m.p_gu[L.moe.gt] = core.pipeline_create(ctx, "hy_moe_gu", SPV_HY_MOE, []u32{L.moe.gt, 0})
		if m.p_dn[L.moe.dt].pipe == 0 do m.p_dn[L.moe.dt] = core.pipeline_create(ctx, "hy_moe_dn", SPV_HY_MOE, []u32{L.moe.dt, 1})
	}
	m.p_comb = core.pipeline_create(ctx, "hy_moe_comb", SPV_HY_MOE, []u32{16, 2})

	// background copies: SDMA queue, timeline semaphore for the compute queue to wait on
	c.stage_max = 32
	c.max_swaps = c.stage_max
	c.staging = core.buffer_create(ctx, c.stage_max * int(slot_bytes), .Host)
	{
		cbai := vk.CommandBufferAllocateInfo{sType = .COMMAND_BUFFER_ALLOCATE_INFO, commandPool = ctx.xfer_pool, level = .PRIMARY, commandBufferCount = 1}
		_ = vk.AllocateCommandBuffers(ctx.device, &cbai, &c.xfer_cb)
		fci := vk.FenceCreateInfo{sType = .FENCE_CREATE_INFO}
		_ = vk.CreateFence(ctx.device, &fci, nil, &c.xfer_fence)
		sti := vk.SemaphoreTypeCreateInfo{sType = .SEMAPHORE_TYPE_CREATE_INFO, semaphoreType = .TIMELINE, initialValue = 0}
		sci := vk.SemaphoreCreateInfo{sType = .SEMAPHORE_CREATE_INFO, pNext = &sti}
		_ = vk.CreateSemaphore(ctx.device, &sci, nil, &c.xfer_sem)
	}

	// pinned host tier: whole layers, first layers first
	pin_budget: u64 = 0
	if !m.cpu_exps {
		host_heap: u64 = 0
		for i in 0 ..< ctx.mem_props.memoryHeapCount {
			h := ctx.mem_props.memoryHeaps[i]
			if .DEVICE_LOCAL not_in h.flags do host_heap = max(host_heap, u64(h.size))
		}
		avail := hy_mem_available()
		reserve := u64(16) << 30 // CPU expert working set, Engram rows, page cache of the GGUF, the OS
		pin_budget = min(host_heap / 10 * 8, avail > reserve ? avail - reserve : 0)
		// other GPU processes share the GTT: never pin more than what is left of it (command buffers, uploads need ~3 GiB)
		if gf := hy_gtt_free(ctx); gf > 0 do pin_budget = min(pin_budget, gf > (u64(3) << 30) ? gf - (u64(3) << 30) : 0)
		if v := os.get_env("GOJO_HY_PIN_MIB", context.temp_allocator); v != "" {
			// an override above ~90% of the GPU-visible host heap (GTT) loses the device at the first big submit
			pin_budget = min(u64(core.atoi(v)) << 20, host_heap / 10 * 9)
		}
		stage_b := u64(c.staging.size)
		pin_budget = pin_budget > stage_b ? pin_budget - stage_b : 0
	}
	remaining := pin_budget
	n_pinned := 0
	for il in int(m.n_dense) ..< int(m.n_layer) {
		L := &m.layers[il]
		if !L.gpu_ok || L.rec * u64(ne) > remaining do continue
		L.store = core.buffer_create(ctx, int(L.rec) * ne, .Host, bda = true, shared = true)
		L.store_addr = core.buffer_address(ctx, L.store)
		ents := make([]Hy_Pack_Ent, ne, context.temp_allocator)
		for e in 0 ..< ne do ents[e] = hy_ent(&L.moe, e)
		hy_cpu_pack(L.store.mapped, L.rec, raw_data(ents), i32(ne))
		for e in 0 ..< ne do L.tab[e] = L.store_addr + u64(e) * L.rec
		L.pinned = true
		remaining -= L.rec * u64(ne)
		m.pinned_bytes += L.rec * u64(ne)
		n_pinned += 1
	}

	// VRAM hot-expert cache
	nw := m.n_moe * ne
	c.slot_of = make([]i32, nw)
	c.state = make([]u8, nw)
	c.score = make([]f32, nw)
	c.cnt = make([]u32, nw)
	c.bw = make([]f32, m.n_moe)
	for &x in c.slot_of do x = -1
	for il in int(m.n_dense) ..< int(m.n_layer) {
		L := &m.layers[il]
		c.bw[L.mi] = !L.gpu_ok ? 0 : (L.pinned ? 1 : 8)
	}
	free_v := hy_vram_free(ctx)
	margin := u64(1536) << 20
	budget := free_v > margin ? free_v - margin : 0
	if cache_mib > 0 do budget = min(budget, u64(cache_mib) << 20)
	n_elig := n_ok * ne
	nslots := min(int(budget / slot_bytes), n_elig)
	n_spare := 0
	if os.get_env("GOJO_HY_NOADAPT", context.temp_allocator) != "1" && nslots < n_elig do n_spare = min(64, nslots / 16)
	n_fill := nslots - n_spare
	if nslots >= 8 {
		c.per_chunk = max(1, int((u64(1) << 30) / slot_bytes))
		c.addrs = make([]u64, nslots)
		c.owner = make([]i32, nslots)
		for &x in c.owner do x = -1
		for s := 0; s < nslots; s += c.per_chunk {
			ns := min(c.per_chunk, nslots - s)
			b := core.buffer_create(ctx, ns * int(slot_bytes), .Device, bda = true, shared = true)
			append(&c.bufs, b)
			base := core.buffer_address(ctx, b)
			for j in 0 ..< ns do c.addrs[s + j] = base + u64(j) * slot_bytes
		}
		// initial set: experts of the CPU layers first (a miss there costs a host round trip), then the pinned layers
		order := make([dynamic]int, 0, n_elig, context.temp_allocator)
		for pass in 0 ..< 2 {
			for il in int(m.n_dense) ..< int(m.n_layer) {
				L := &m.layers[il]
				if !L.gpu_ok || (pass == 0) == L.pinned do continue
				for e in 0 ..< ne do append(&order, L.mi * ne + e)
			}
		}
		up: core.Uploader
		core.uploader_init(ctx, &up, 64 << 20)
		ents := make([dynamic]Hy_Pack_Ent, 0, 16, context.temp_allocator)
		s := 0
		for s < n_fill {
			clear(&ents)
			ci := s / c.per_chunk
			n := min(16, n_fill - s, (ci + 1) * c.per_chunk - s)
			for j in 0 ..< n {
				w := order[s + j]
				L := &m.layers[int(m.n_dense) + w / ne]
				append(&ents, hy_ent(&L.moe, w % ne))
			}
			dst := core.uploader_alloc(ctx, &up, &c.bufs[ci], (s % c.per_chunk) * int(slot_bytes), n * int(slot_bytes))
			hy_cpu_pack(raw_data(dst), slot_bytes, raw_data(ents), i32(n))
			for j in 0 ..< n {
				w := order[s + j]
				L := &m.layers[int(m.n_dense) + w / ne]
				L.tab[w % ne] = c.addrs[s + j]
				c.slot_of[w] = i32(s + j)
				c.owner[s + j] = i32(w)
			}
			s += n
		}
		core.uploader_destroy(ctx, &up)
		for j in n_fill ..< nslots do append(&c.spare, j)
		m.vram_cache_bytes = u64(nslots) * slot_bytes
		c.on = true
	}
	// routing statistics for the predictor
	if m.n_moe > 1 do c.co = make([]u32, (m.n_moe - 1) * ne * ne)
	for &x in c.score do x = 1.0 / 512
	c.victims = make([dynamic]int, 0, 64)
	if os.get_env("GOJO_HY_NOADAPT", context.temp_allocator) == "1" do c.max_swaps = 0
	c.la_on = os.get_env("GOJO_HY_LA", context.temp_allocator) != "0"
	if v := os.get_env("GOJO_HY_MARGIN", context.temp_allocator); v != "" {
		hy_margin_plan = f32(core.atoi(v)) / 100
		hy_margin_la = hy_margin_plan
	}
	hy_dbg = os.get_env("GOJO_HY_DBG", context.temp_allocator) == "1"
	n_cpu_layers := 0
	for il in int(m.n_dense) ..< int(m.n_layer) do if !m.layers[il].pinned do n_cpu_layers += 1
	fmt.eprintfln("hy_v4_flash: GPU experts: %d/%d layers in the pinned host tier (%.2f GiB), %d layers with CPU misses, VRAM cache %d slots x %.2f MiB = %.2f GiB (%.1f%% of the experts, %d spare), free VRAM was %.2f GiB, %.2fs",
		n_pinned, m.n_moe, f64(m.pinned_bytes) / f64(1 << 30), n_cpu_layers, nslots, f64(slot_bytes) / f64(1 << 20), f64(m.vram_cache_bytes) / f64(1 << 30),
		100 * f64(nslots) / f64(max(n_elig, 1)), n_spare, f64(free_v) / f64(1 << 30), time.duration_seconds(time.tick_since(t0)))
}

@(private = "file")
hy_moe_destroy :: proc(m: ^HyModel) {
	c := &m.c
	for il in int(m.n_dense) ..< int(m.n_layer) do core.buffer_destroy(m.ctx, &m.layers[il].store)
	for &b in c.bufs do core.buffer_destroy(m.ctx, &b)
	delete(c.bufs)
	core.buffer_destroy(m.ctx, &c.staging)
	core.buffer_destroy(m.ctx, &c.grid)
	core.buffer_destroy(m.ctx, &c.etab)
	if c.xfer_fence != 0 do vk.DestroyFence(m.ctx.device, c.xfer_fence, nil)
	if c.xfer_sem != 0 do vk.DestroySemaphore(m.ctx.device, c.xfer_sem, nil)
	delete(c.addrs); delete(c.owner); delete(c.slot_of); delete(c.state); delete(c.score); delete(c.cnt); delete(c.co); delete(c.bw)
	delete(c.spare); delete(c.victims); delete(c.pending); delete(c.cand)
}

// -------------------------------------------------------------------------------- cache: publish / plan / lookahead

// A finished SDMA batch becomes visible: the table points at the new slots, victims fall back to the pinned store / the CPU.
// Only called while the compute queue is idle.
@(private = "file")
hy_cache_publish :: proc(m: ^HyModel) {
	c := &m.c
	if !c.busy do return
	if vk.GetFenceStatus(m.ctx.device, c.xfer_fence) != .SUCCESS do return
	_ = vk.ResetFences(m.ctx.device, 1, &c.xfer_fence)
	c.pub_value = c.xfer_value
	ne := c.ne
	for sw in c.pending {
		L := &m.layers[int(m.n_dense) + sw.w / ne]
		L.tab[sw.w % ne] = c.addrs[sw.slot]
		c.slot_of[sw.w] = i32(sw.slot)
		c.owner[sw.slot] = i32(sw.w)
		c.state[sw.w] = 0
		if sw.victim >= 0 {
			vl := &m.layers[int(m.n_dense) + sw.victim / ne]
			ve := sw.victim % ne
			vl.tab[ve] = vl.pinned ? vl.store_addr + u64(ve) * vl.rec : 0
			vs := int(c.slot_of[sw.victim])
			c.slot_of[sw.victim] = -1
			c.owner[vs] = -1
			c.state[sw.victim] = 0
			append(&c.spare, vs)
		}
		c.swaps += 1
	}
	clear(&c.pending)
	c.busy = false
}

// copies of the pending swaps on the SDMA queue (pinned layers: straight from the store; CPU layers: through staging)
@(private = "file")
hy_cache_start :: proc(m: ^HyModel) {
	c := &m.c
	ctx := m.ctx
	if len(c.pending) == 0 do return
	ne := c.ne
	ents := make([dynamic]Hy_Pack_Ent, 0, len(c.pending), context.temp_allocator)
	stage_idx := make([]int, len(c.pending), context.temp_allocator)
	for sw, i in c.pending {
		L := &m.layers[int(m.n_dense) + sw.w / ne]
		stage_idx[i] = -1
		if !L.pinned {
			stage_idx[i] = len(ents)
			append(&ents, hy_ent(&L.moe, sw.w % ne))
		}
	}
	if len(ents) > 0 do hy_cpu_pack(c.staging.mapped, c.slot_bytes, raw_data(ents), i32(len(ents)))
	cb := c.xfer_cb
	_ = vk.ResetCommandBuffer(cb, {})
	bi := vk.CommandBufferBeginInfo{sType = .COMMAND_BUFFER_BEGIN_INFO, flags = {.ONE_TIME_SUBMIT}}
	_ = vk.BeginCommandBuffer(cb, &bi)
	for sw, i in c.pending {
		L := &m.layers[int(m.n_dense) + sw.w / ne]
		src_buf := L.pinned ? L.store.buf : c.staging.buf
		src_off := L.pinned ? u64(sw.w % ne) * L.rec : u64(stage_idx[i]) * c.slot_bytes
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(src_off), dstOffset = vk.DeviceSize(u64(sw.slot % c.per_chunk) * c.slot_bytes), size = vk.DeviceSize(L.moe.g_exp + L.moe.u_exp + L.moe.d_exp)}
		vk.CmdCopyBuffer(cb, src_buf, c.bufs[sw.slot / c.per_chunk].buf, 1, &region)
		c.state[sw.w] = 1
		if sw.victim >= 0 do c.state[sw.victim] = 2
	}
	_ = vk.EndCommandBuffer(cb)
	cbv := cb
	c.xfer_value += 1
	tsi := vk.TimelineSemaphoreSubmitInfo{sType = .TIMELINE_SEMAPHORE_SUBMIT_INFO, signalSemaphoreValueCount = 1, pSignalSemaphoreValues = &c.xfer_value}
	si := vk.SubmitInfo{sType = .SUBMIT_INFO, pNext = &tsi, commandBufferCount = 1, pCommandBuffers = &cbv, signalSemaphoreCount = 1, pSignalSemaphores = &c.xfer_sem}
	_ = vk.QueueSubmit(ctx.xfer_queue, 1, &si, c.xfer_fence)
	c.busy = true
}

hy_margin_plan := f32(2.0) // a hot expert must beat the victim by this factor (background re-balance)
hy_margin_la := f32(1.6)   // same for the lookahead predictor
hy_dbg := false
hy_spec_force := false // test: speculate every decode token (redo path coverage)
HY_PACK_MAX :: 3           // CPU-layer experts (host pack = memcpy from the page cache) queued per batch

@(private = "file")
hy_benefit :: proc(c: ^Hy_Cache, w: int) -> f32 {return c.bw[w / c.ne] * c.score[w] * (1 - HY_DECAY)}

// Token (ubatch) end: decayed use counts, the layer-to-layer co-activation matrix, hit statistics; then re-balance the cache.
@(private = "file")
hy_token_end :: proc(m: ^HyModel, T: u32) {
	c := &m.c
	if !m.gpu_moe do return
	ne, topk := c.ne, int(m.n_used)
	io_f := cast([^]f32)m.io.mapped
	dec := math.pow(HY_DECAY, f32(T))
	for &s in c.score do s *= dec
	for mi in 0 ..< m.n_moe {
		L := &m.layers[int(m.n_dense) + mi]
		ids := cast([^]i32)&io_f[m.iof.ids + u32(mi) * m.ub * m.n_used]
		for i in 0 ..< int(T) * topk {
			e := int(ids[i])
			w := mi * ne + e
			c.score[w] += 1
			c.cnt[w] += 1
			if L.tab[e] == 0 do c.n_cpu_pairs += 1
			else if c.slot_of[w] >= 0 do c.n_hit_vram += 1
			else do c.n_hit_host += 1
		}
		if mi + 1 < m.n_moe {
			nxt := cast([^]i32)&io_f[m.iof.ids + u32(mi + 1) * m.ub * m.n_used]
			co := c.co[mi * ne * ne:]
			for t in 0 ..< int(T) do for k in 0 ..< topk {
				e := int(ids[t * topk + k])
				for k2 in 0 ..< topk do co[e * ne + int(nxt[t * topk + k2])] += 1
			}
		}
	}
	if !c.on || c.max_swaps == 0 do return
	hy_cache_publish(m)
	if hy_dbg do fmt.eprintfln("token_end: busy %v pending %d spare %d swaps %d", c.busy, len(c.pending), len(c.spare), c.swaps)
	hy_plan_global(m)
}

// pair the hottest non-resident experts with the coldest resident ones (spare slots receive the copies)
@(private = "file")
hy_plan_global :: proc(m: ^HyModel) {
	c := &m.c
	if c.busy || len(c.spare) == 0 || len(c.pending) > 0 do return
	n := min(len(c.spare), c.max_swaps, 24)
	hot := make([dynamic]int, 0, n, context.temp_allocator)
	cold := make([dynamic]int, 0, 64, context.temp_allocator)
	nw := c.n_moe * c.ne
	for w in 0 ..< nw {
		if c.state[w] != 0 || c.bw[w / c.ne] == 0 do continue
		b := hy_benefit(c, w)
		if c.slot_of[w] < 0 {
			if len(hot) < n || b > hy_benefit(c, hot[len(hot) - 1]) {
				if len(hot) < n do append(&hot, w)
				j := len(hot) - 1
				for j > 0 && hy_benefit(c, hot[j - 1]) < b {hot[j] = hot[j - 1]; j -= 1}
				hot[j] = w
			}
		} else {
			if len(cold) < 64 || b < hy_benefit(c, cold[len(cold) - 1]) {
				if len(cold) < 64 do append(&cold, w)
				j := len(cold) - 1
				for j > 0 && hy_benefit(c, cold[j - 1]) > b {cold[j] = cold[j - 1]; j -= 1}
				cold[j] = w
			}
		}
	}
	clear(&c.victims)
	append(&c.victims, ..cold[:])
	if hy_dbg do fmt.eprintfln("plan: hot %d cold %d spare %d  hot0 %.3g cold0 %.3g", len(hot), len(cold), len(c.spare), len(hot) > 0 ? hy_benefit(c, hot[0]) : -1, len(cold) > 0 ? hy_benefit(c, cold[0]) : -1)
	packs := 0
	for i in 0 ..< min(len(hot), len(cold)) {
		if hy_benefit(c, hot[i]) <= hy_benefit(c, cold[i]) * hy_margin_plan + 1e-5 do break
		if !m.layers[int(m.n_dense) + hot[i] / c.ne].pinned {
			if packs >= HY_PACK_MAX do continue
			packs += 1
		}
		append(&c.pending, Hy_Swap{w = hot[i], slot = pop(&c.spare), victim = cold[i]})
	}
	hy_cache_start(m)
}

// After the router of layer `il` (ids known): queue the experts the next layers probably use. Co-activation: the experts
// picked here vote for the ones picked by the next layer (counts of earlier tokens); every layer ahead also has its
// hotness. Copies run on the SDMA queue while the current layer computes.
@(private = "file")
hy_lookahead :: proc(m: ^HyModel, il: int, T: u32, ids: [^]i32) {
	c := &m.c
	if !c.on || !c.la_on || c.max_swaps == 0 || c.busy || len(c.spare) == 0 || len(c.pending) > 0 do return
	ne, topk := c.ne, int(m.n_used)
	mi := m.layers[il].mi
	used := make([dynamic]int, 0, 64, context.temp_allocator)
	seen := make([]bool, ne, context.temp_allocator)
	denom: f32 = 0
	for i in 0 ..< int(T) * topk {
		e := int(ids[i])
		if !seen[e] {seen[e] = true; append(&used, e); denom += f32(c.cnt[mi * ne + e])}
	}
	CandB :: struct {
		w: int,
		b: f32,
	}
	cands := make([dynamic]CandB, 0, 32, context.temp_allocator)
	for d in 1 ..= HY_LA {
		l2 := mi + d
		if l2 >= m.n_moe do break
		if c.bw[l2] == 0 do continue
		co: []u32
		if d == 1 && mi < m.n_moe - 1 do co = c.co[mi * ne * ne:]
		for f in 0 ..< ne {
			w := l2 * ne + f
			if c.state[w] != 0 || c.slot_of[w] >= 0 do continue
			q: f32 = 0
			if co != nil && denom > 0 {
				num: f32 = 0
				for e in used do num += f32(co[e * ne + f])
				q = min(1, num / denom)
			}
			b := c.bw[l2] * (4 * q + c.score[w] * (1 - HY_DECAY))
			if b <= 0.02 do continue
			append(&cands, CandB{w, b})
		}
	}
	if len(cands) == 0 do return
	slice.sort_by(cands[:], proc(a, b: CandB) -> bool {return a.b > b.b})
	vi := 0
	n := 0
	packs := 0
	for cd in cands {
		if n >= min(8, len(c.spare), c.max_swaps) do break
		if !m.layers[int(m.n_dense) + cd.w / ne].pinned {
			if packs >= HY_PACK_MAX do continue
			packs += 1
		}
		for vi < len(c.victims) && (c.state[c.victims[vi]] != 0 || c.slot_of[c.victims[vi]] < 0) do vi += 1
		if vi >= len(c.victims) do break
		v := c.victims[vi]
		if cd.b <= hy_benefit(c, v) * hy_margin_la + 1e-5 do break
		vi += 1
		c.state[v] = 2 // taken: not a victim of this batch twice
		append(&c.pending, Hy_Swap{w = cd.w, slot = pop(&c.spare), victim = v})
		n += 1
	}
	// the caller starts the copies (hy_cache_start) once the GPU is busy: packing the staged experts is a host memcpy
	c.la_swaps += u64(n)
}

// ---------------------------------------------------------------------------------------------------------------- GPU expert recording

@(private = "file")
HyMoePC :: struct {
	etab_lo, etab_hi, grid_lo, grid_hi:  u32,
	x_off, h_off, yp_off, y_off:         u32,
	ids_off, wts_off, ycpu_off:          u32,
	K, F, topk, T:                       u32,
	u_off, d_off:                        u32,
	limit:                               f32,
	flags:                               u32,
}

@(private = "file")
hy_moe_pc :: proc(m: ^HyModel, L: ^Hy_Layer, T: u32, flags: u32) -> HyMoePC {
	a := &m.act
	reg := u32(L.mi) * m.ub * m.n_used
	return HyMoePC{
		etab_lo = u32(L.tab_addr), etab_hi = u32(L.tab_addr >> 32), grid_lo = u32(m.c.grid_addr), grid_hi = u32(m.c.grid_addr >> 32),
		x_off = a.xl, h_off = a.moe_h, yp_off = a.moe_yp, y_off = a.yl,
		ids_off = m.iof.ids + reg, wts_off = m.iof.wts + reg, ycpu_off = m.iof.yl,
		K = m.lat, F = m.n_ff_exp, topk = m.n_used, T = T,
		u_off = u32(L.u_off), d_off = u32(L.d_off), limit = L.limit, flags = flags,
	}
}

// gate / up, then down; pairs whose expert is not GPU resident write nothing / zeros
@(private = "file")
hy_rec_moe_experts :: proc(m: ^HyModel, cb: vk.CommandBuffer, il: int, T: u32) {
	L := &m.layers[il]
	pc := hy_moe_pc(m, L, T, 0)
	pairs := T * m.n_used
	core.cmd_dispatch(cb, m.ctx, m.p_gu[L.moe.gt], m.n_ff_exp / 8, pairs, 1, slice.from_ptr(cast(^u32)&pc, size_of(HyMoePC) / 4))
	core.cmd_barrier(cb)
	core.cmd_dispatch(cb, m.ctx, m.p_dn[L.moe.dt], m.lat / 8, pairs, 1, slice.from_ptr(cast(^u32)&pc, size_of(HyMoePC) / 4))
	core.cmd_barrier(cb)
}

// y = sum over the picks (+ the CPU part): act.yl
@(private = "file")
hy_rec_moe_combine :: proc(m: ^HyModel, cb: vk.CommandBuffer, il: int, T: u32, with_cpu: bool) {
	L := &m.layers[il]
	pc := hy_moe_pc(m, L, T, with_cpu ? 1 : 0)
	core.cmd_dispatch(cb, m.ctx, m.p_comb, (T * m.lat + 383) / 384, 1, 1, slice.from_ptr(cast(^u32)&pc, size_of(HyMoePC) / 4))
	core.cmd_barrier(cb)
}

// ---------------------------------------------------------------------------------------------------------------- queue submit (waits for published SDMA copies)

@(private = "file")
hy_qsubmit :: proc(m: ^HyModel, cb: vk.CommandBuffer) {
	ctx := m.ctx
	cbv := cb
	si := vk.SubmitInfo{sType = .SUBMIT_INFO, commandBufferCount = 1, pCommandBuffers = &cbv}
	c := &m.c
	tsi: vk.TimelineSemaphoreSubmitInfo
	stage := vk.PipelineStageFlags{.COMPUTE_SHADER}
	wv := c.pub_value
	if c.pub_value > c.sem_waited && c.xfer_sem != 0 {
		tsi = {sType = .TIMELINE_SEMAPHORE_SUBMIT_INFO, waitSemaphoreValueCount = 1, pWaitSemaphoreValues = &wv}
		si.pNext = &tsi
		si.waitSemaphoreCount = 1
		si.pWaitSemaphores = &c.xfer_sem
		si.pWaitDstStageMask = &stage
		c.sem_waited = c.pub_value
	}
	if r := vk.QueueSubmit(ctx.queue, 1, &si, ctx.fence); r != .SUCCESS {
		fmt.eprintln("hy_v4_flash: queue submit failed:", r)
		os.exit(1)
	}
}

@(private = "file")
hy_qwait :: proc(m: ^HyModel) {
	ctx := m.ctx
	t0 := time.tick_now()
	r := vk.Result.NOT_READY
	for i := 0; i < 200000 && r == .NOT_READY; i += 1 do r = vk.GetFenceStatus(ctx.device, ctx.fence)
	if r == .NOT_READY do r = vk.WaitForFences(ctx.device, 1, &ctx.fence, true, 10_000_000_000)
	if r != .SUCCESS {
		fmt.eprintln("hy_v4_flash: fence wait failed:", r)
		os.exit(1)
	}
	_ = vk.ResetFences(ctx.device, 1, &ctx.fence)
	m.gpu_ns += i64(time.tick_diff(t0, time.tick_now()))
}

// ---------------------------------------------------------------------------------------------------------------- freeweights hook

// FreeWeights runs inside hy_rec_ffn_a / hy_rec_ffn_b (end of every layer, on all hc streams of every token):
//   freeweights_init     in hy_load before packing, freeweights_pack in hy_pack_side, freeweights_pipeline in hy_load,
//   freeweights_apply    after each layer's last hc_post. No dispatch is emitted without a direction map.

// ---------------------------------------------------------------------------------------------------------------- commands

cmd_hy_v4_flash_gen :: proc(ctx: ^core.VkCtx, a: core.Args) {
	m: HyModel
	if !hy_load(&m, ctx, a.model, a.n_ctx, a.ubatch_set ? a.ubatch : 0, a.threads, a.cache_mib) {os.exit(1)}
	defer hy_destroy(&m)

	tok: core.Tokenizer
	core.tokenizer_load(&tok, a.model)
	prompt := core.generic_parse_prompt(a)
	if a.prompt != "" && a.tokens == "" && a.file == "" && tok.loaded {
		// --prompt text: tokenize it here (the generic parser only reads token ids)
		enc := core.tok_encode(&tok, a.prompt, false)
		if len(enc) > 0 {
			delete(prompt)
			prompt = enc
		}
	}
	defer delete(prompt)

	reps := max(a.reps, 1)
	for rep in 0 ..< reps {
		hy_reset(&m)
		t0 := time.tick_now()
		next := hy_prefill(&m, prompt[:])
		t_pf := time.duration_seconds(time.tick_since(t0))
		out := make([dynamic]i32, 0, a.n_gen)
		defer delete(out)
		t1 := time.tick_now()
		// GOJO_HY_LOGDUMP=<file>: raw f32 logits of the prefill token and of every decode step (last rep), for bit-level comparisons
		dump_f: ^os.File
		if rep == reps - 1 {
			if p := os.get_env("GOJO_HY_LOGDUMP", context.temp_allocator); p != "" {
				dump_f, _ = os.open(p, {.Write, .Create, .Trunc})
			}
		}
		for step in 0 ..< a.n_gen {
			append(&out, next)
			if step + 1 < a.n_gen {
				if dump_f != nil {
					lg := hy_decode_logits(&m, next)
					os.write(dump_f, slice.to_bytes(lg))
					next = hy_argmax(lg)
				} else {
					next = hy_decode(&m, next)
				}
			}
		}
		if dump_f != nil do os.close(dump_f)
		t_gen := time.duration_seconds(time.tick_since(t1))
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
		fmt.eprintfln("rep %d: pp%d %.1f t/s (%.2fs) | tg%d %.2f t/s (%.2fs)", rep, len(prompt), f64(len(prompt)) / max(t_pf, 1e-9), t_pf, len(out), f64(len(out)) / max(t_gen, 1e-9), t_gen)
		hy_stats(&m)
	}
}

// KL divergence against a llama-perplexity --kl-divergence-base file (second half of each chunk scored).
cmd_hy_v4_flash_kld :: proc(ctx: ^core.VkCtx, a: core.Args) {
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

	m: HyModel
	if !hy_load(&m, ctx, a.model, a.n_ctx > 0 ? a.n_ctx : n_ctx, a.ubatch_set ? a.ubatch : 0, a.threads, a.cache_mib) {os.exit(1)}
	defer hy_destroy(&m)
	if int(m.n_vocab) != n_vocab {fmt.eprintfln("vocab mismatch: model %d, file %d", m.n_vocab, n_vocab); return}
	if int(m.n_ctx) < n_ctx {fmt.eprintfln("--ctx %d is smaller than the chunk length %d", m.n_ctx, n_ctx); return}
	use_pf := os.get_env("GOJO_KLD_DECODE", context.temp_allocator) == ""

	st: core.KLD_Stats
	t0 := time.tick_now()
	for c in 0 ..< n_chunk {
		hy_reset(&m)
		toks := tokens[c * n_ctx:][:n_ctx]
		if use_pf {
			all := hy_prefill_all(&m, toks[:n_ctx - 1])
			for i in first ..< n_ctx - 1 do core.kld_token(all[i * n_vocab:][:n_vocab], lp[c * per_chunk + (i - first) * nv:][:nv], int(toks[i + 1]), &st)
			delete(all)
		} else {
			for i in 0 ..< n_ctx - 1 {
				logits := hy_decode_logits(&m, toks[i])
				if i >= first do core.kld_token(logits, lp[c * per_chunk + (i - first) * nv:][:nv], int(toks[i + 1]), &st)
			}
		}
		fmt.eprintfln("chunk %d/%d  mean KLD %.6f  same top %.2f%%", c + 1, n_chunk, st.sum_kld / f64(st.count), 100 * f64(st.n_same_top) / f64(st.count))
	}
	dt := time.duration_seconds(time.tick_since(t0))
	N := f64(st.count)
	mean_kld := st.sum_kld / N
	sd_kld := math.sqrt(max(st.sum_kld2 / N - mean_kld * mean_kld, 0) / (N - 1))
	slice.sort(st.klds[:])
	q :: proc(v: []f32, p: f64) -> f32 {return v[min(int(p * f64(len(v) - 1) + 0.5), len(v) - 1)]}
	fmt.printfln("====== gojo-hy_v4_flash KL divergence vs %s ======", a.file)
	fmt.printfln("chunks: %d  tokens scored: %d  time: %.1fs", n_chunk, st.count, dt)
	fmt.printfln("PPL(gojo)        : %.4f", math.exp(st.sum_nll / N))
	fmt.printfln("PPL(base)        : %.4f", math.exp(st.sum_nll_base / N))
	fmt.printfln("Mean    KLD      : %.6f ± %.6f", mean_kld, sd_kld)
	fmt.printfln("99.0%%   KLD      : %.6f", q(st.klds[:], 0.99))
	fmt.printfln("Median  KLD      : %.6f", q(st.klds[:], 0.5))
	fmt.printfln("Same top p       : %.3f %%", 100 * f64(st.n_same_top) / N)
	hy_stats(&m)
}

cmd_hy_v4_flash_serve :: proc(ctx: ^core.VkCtx, a: core.Args) {
	m: HyModel
	if !hy_load(&m, ctx, a.model, a.n_ctx, a.ubatch_set ? a.ubatch : 0, a.threads, a.cache_mib) {os.exit(1)}
	defer hy_destroy(&m)
	tok: core.Tokenizer
	if !core.tokenizer_load(&tok, a.model) do return
	be := core.ServeBackend{
		userdata = &m,
		reset    = proc(ud: rawptr) {hy_reset((^HyModel)(ud))},
		prefill  = proc(ud: rawptr, toks: []i32) -> i32 {return hy_prefill((^HyModel)(ud), toks)},
		decode   = proc(ud: rawptr, tok: i32) -> i32 {return hy_decode((^HyModel)(ud), tok)},
		// host logits: the serve loop samples stochastically (temperature / top-p / top-k / min-p / penalties / seed)
		prefill_logits = proc(ud: rawptr, toks: []i32) -> []f32 {return hy_prefill_logits((^HyModel)(ud), toks)},
		decode_logits  = proc(ud: rawptr, id: i32) -> []f32 {return hy_decode_logits((^HyModel)(ud), id)},
		snap_save      = proc(ud: rawptr) -> bool {return hy_snap_save((^HyModel)(ud))},
		snap_restore   = proc(ud: rawptr) -> bool {return hy_snap_restore((^HyModel)(ud))},
	}
	core.serve_run(&tok, be, a.model, a.host, a.port, int(m.n_ctx), a.alias)
}

_ :: posix
