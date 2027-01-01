package gojo_core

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
import "core:strconv"
import "core:strings"
import "core:time"
import vk "vendor:vulkan"

foreign import generic_cpu "../../build/libgeneric_cpu.a"
@(default_calling_convention = "c")
foreign generic_cpu {
	gen_cpu_matmul :: proc(ty, M, N, K: u32, W: [^]u8, X: [^]f32, bias: [^]f32, Y: [^]f32, n_threads: i32) ---
}

SPV_GEN_MV   :: #load("../../build/shaders/generic_mv.spv")
SPV_GPTQ_MV  :: #load("../../build/shaders/gptq_mv.spv")
SPV_NQ_MV    :: #load("../../build/shaders/nanoquant_mv.spv")
SPV_GEN_OPS  :: #load("../../build/shaders/generic_ops.spv")
SPV_GEN_ATTN :: #load("../../build/shaders/generic_attn.spv")
SPV_GEN_ATTN_V2 :: #load("../../build/shaders/generic_attn_v2.spv")
SPV_QWEN35_GDN      :: #load("../../build/shaders/qwen35_gdn.spv")
SPV_QWEN35_GDN_CONV :: #load("../../build/shaders/qwen35_gdn_conv.spv")
SPV_QWEN35_OPS      :: #load("../../build/shaders/qwen35_ops.spv")

GenMat :: struct {
	byte_off: u64,
	type:     GGML_Type,
	N, K:     u32,
	bias_off: u32,    // f32 offset in weights (0xFFFFFFFF = none)
	host_w:   [^]u8,  // non-nil when layer is CPU-resident (zero-copy into GGUF mmap)
	host_b:   []f32,  // optional host-side f32 bias
	rank:     u32,    // NANOQUANT only: factorisation rank r (from the blob header)
	mt12:     u32,    // != 0: weight lives ONLY as a Pulsar MT12 packed tensor (index mt12-1 in GemmCtx.mt12); byte_off unused
	lora:     i32,    // != 0: runtime LoRA pairs of this projection (index - 1 into GenModel.lora_mats; lora.odin)
	eq:       u32,    // != 0: Magnitude Elastic EQ1..EQ8 (elastic.odin): 0x100 | bank-0 planes | bank-1 planes << 4; byte_off = repacked blocks
	eq_fac:   u32,    // Elastic: byte distance from byte_off to the F32 row factors (tensor scale * row scale * slice exponent)
}

GenQuirks :: struct {
	embed_scale:   f32,  // sqrt(n_embd) for gemma*, 1.0 otherwise
	embd_norm:     bool, // weightless RMSNorm right after token_embd (muse-glimmer)
	post_norm_eps: f32,  // eps for post_attention_norm / post_ffw_norm (1e-8 for muse-glimmer)
	logit_scale:   f32,  // final LM-head logit multiplier before softcap (muse-glimmer)
	attn_softcap:  f32,  // attention logit soft-capping (0 = off)
	final_softcap: f32,  // final output logit soft-capping (0 = off)
	swa_rope_base: f32,  // local/SWA RoPE base (defaults to rope_base)
	rope_neox:     bool, // true = half-split NeoX RoPE; false = interleaved Llama/Mistral/MuseGlimmer RoPE
	use_geglu:     bool, // true = GeGLU (gemma*); false = SwiGLU
	moe_sigmoid:      bool, // true = sigmoid router gating; false = softmax
	moe_norm_w:       bool, // true = renormalize top-K expert weights to sum to 1
	moe_w_scale:      f32,  // routed expert weight multiplier (default 1.0)
	is_bidirectional: bool, // true = non-causal / diffusion block attention (LLaDA, Dream, Gemma-4-Diffusion)
}

GenLayer :: struct {
	on_gpu:         bool,
	is_attn:        bool,
	is_swa:         bool,
	use_rope:       bool,
	is_moe:         bool,
	is_mla:         bool,
	is_gdn:         bool,
	attn_norm:      u32, // f32 offset in weights
	ffn_norm:       u32,
	post_attn_norm: u32, // 0xFFFFFFFF if none
	post_ffn_norm:  u32, // 0xFFFFFFFF if none
	// host-side norms/conv/KV/state (used when !on_gpu)
	h_attn_norm:      []f32,
	h_ffn_norm:       []f32,
	h_post_attn_norm: []f32,
	h_post_ffn_norm:  []f32,
	h_q_norm, h_k_norm: []f32,
	h_conv_w:         []f32,
	h_k_cache:        []f16,
	h_v_cache:        []f16,
	h_sc_state:       []f32,
	h_sc_bak:         []f32,
	// attention
	wq, wk, wv, wo: GenMat,
	wgate:          GenMat, // optional attention output gate (N == 0 if none)
	// Per-layer attention geometry (ext_attn archs such as infix-v1; every other arch: the GenModel-wide values)
	n_head, n_kv:   u32,
	hd_k, hd_v:     u32,    // key / value head width (q_norm / k_norm span hd_k)
	rot_dim:        u32,    // rotary dims (NeoX / GPT-J pairs over the first rot_dim of hd_k; the rest passes through)
	rope_base:      f32,    // RoPE theta of this layer
	sinks:          u32,    // f32 offset in weights of the learnable attention sinks [n_head] (0xFFFFFFFF = none)
	h_sinks:        []f32,  // host copy (CPU-resident layers)
	clamp_exp:      f32,    // SwiGLU clamp of the routed experts (0 = off)
	clamp_ffn:      f32,    // SwiGLU clamp of the dense FFN / shared expert (0 = off)
	q_norm, k_norm: u32,    // 0xFFFFFFFF if none
	k_off, v_off:   u32,    // f16 offsets in kvbuf
	kv_cap:         u32,
	hkv_on:         bool, // HorizonKV layer: kv_cap = budget slots (horizon_kv.odin)
	hkv_idx:        int,
	// shortconv
	in_proj:        GenMat,
	out_proj:       GenMat,
	conv_w:         u32, // f32 offset in weights
	state_off:      u32, // f32 offset in acts
	state_bak:      u32, // f32 backup offset in acts (speculative rollback)
	// dense ffn (SwiGLU / GeGLU)
	ffn_gate:       GenMat,
	ffn_up:         GenMat,
	ffn_down:       GenMat,
	// MoE ffn (always RAM-resident zero-copy in GGUF mmap so large MoEs run on 8 GB GPUs)
	h_router:       GenMat,
	h_exp_bias:     []f32,
	h_exp_gate:     []GenMat,
	h_exp_up:       []GenMat,
	h_exp_down:     []GenMat,
	has_shexp:      bool,
	h_shexp_gate:   GenMat,
	h_shexp_up:     GenMat,
	h_shexp_down:   GenMat,
	h_shexp_inp:    GenMat, // optional sigmoid gate on shared expert
	// GPU routed MoE (generic_gpu.odin): router + fused expert tensors live in VRAM (byte_off relative to GenModel.w_bda)
	moe_gpu:        bool,
	moe_cache:      bool,   // routed experts in the mmap'd GGUF, hot experts cached in this layer's VRAM slab (generic_ecache.odin)
	ec:             ^GenECache,
	g_router:       GenMat,
	g_exp_bias:     u32,    // f32 offset in weights (0xFFFFFFFF = none)
	g_e_gate, g_e_up, g_e_down: GenMat, // whole [n_expert, N, K] tensors; N / K are per expert
	g_e_stride:     [3]u32, // bytes per expert: gate, up, down
	g_sh_gate, g_sh_up, g_sh_down, g_sh_inp: GenMat,
	// Optional MLA / Gated DeltaNet layer state
	mla:            GenMLA,
	gdn:            GenGDN,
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
	swa_window:   u32,
	l_cache:      u32,
	n_expert:     u32,
	n_expert_used: u32,
	n_ff_exp:     u32,
	n_ff_shexp:   u32,
	q_lora_rank:  u32,
	kv_lora_rank: u32,
	qk_nope_hd:   u32,
	qk_rope_hd:   u32,
	v_hd_mla:     u32,
	has_mla:      bool,
	has_gdn:      bool,
	quirks:       GenQuirks,
	mx_exact:     bool,    // GOJO_MXFP4_EXACT=1: MXFP4 matmuls read f32 activations (generic_mv dequant) instead of Q8_1 dp4a
	ext_attn:     bool,    // per-layer head geometry / partial RoPE / attention sinks (infix-v1): generic_attn_v2 + per-layer fields
	p_attn2:      Pipeline,
	rope_freqs:   u32, // 0xFFFFFFFF if none
	h_rope_freqs: []f32,
	n_gpu:        u32, // layers [0 .. n_gpu - 1] on GPU; [n_gpu .. n_layer - 1] on CPU (dense layer-split)
	cap:          Buffer, // fw-extract: host-visible [n_layer, n_embd] f32 residual of the last token after each layer
	cap_on:       bool,   // fw-extract: record `cap` during generic_forward (off by default: zero cost)
	ec_up:        Uploader, // hot-expert cache miss uploads (generic_ecache.odin)
	tap_layers:   []int,  // DFlash 2 taps: the pre-layer residual of these (GPU-resident) layers is copied into tap_buf
	tap_buf:      Buffer, // .Device, interleaved [t][ti][n_embd] f32 (t < ubatch); empty unless generic_enable_taps
	cpu_threads:  i32,
	tok_embd:     GenMat,
	output_norm:  u32,
	output:       GenMat,
	layers:       []GenLayer,
	// host scratch buffers for CPU-offloaded dense layers & MoE experts
	hx, hxn, hq, hk, hv, hagate, hbcx, hmid, hop, hfg, hfu, hfh, hrouter, heout: []f32,
	weights, acts, kvbuf, params, io: Buffer,
	snap:         SnapBuf, // serve prefix checkpoint (generic_snap.odin)
	snap_eng:     int,     // engram seq_toks length at the checkpoint
	w_bda:        u64,
	act:          GenAct,
	p_mv, p_ops, p_attn: Pipeline,
	gpu_moe:      bool,     // at least one layer runs its routed MoE on the GPU (generic_gpu.odin)
	gpu_mla:      bool,     // at least one layer runs MLA on the GPU
	gemm_eq:      bool,     // Elastic (EQ1..EQ8) tensors present: m.gemm carries the RHT256 + trellis kernels, Elastic matmuls bypass use_gemm
	gemm_mx:      bool,     // .MXFP4 tensors present: m.gemm initialised for the DP4A path (use_gemm unset)
	p_moe_ops, p_moe_mx, p_mla: Pipeline,
	p_moe_mv:     map[u32]Pipeline, // generic_mv_moe per expert weight type
	moe_act:      GenMoeAct,
	mla_act:      GenMlaAct,
	p_gptq, p_nq: Pipeline, // GPTQ_4 / NANOQUANT matvec (quant_ext.odin); created only when the GGUF has such tensors
	qx_gptq, qx_nq, qx_rank: u32, // tensor counts and the largest NanoQuant rank
	qx_t:         u32, // f32 offset in acts of the [ubatch, qx_rank] NanoQuant intermediate
	tune:         GenTune, // Seismic-lite per-GPU matmul configs (generic_tune.odin)
	fw:           FreeWeights,
	engram:       EngramSidecar,
	work_cb:      vk.CommandBuffer,
	pos:          u32,
	// Opt-in (set before generic_load): route weight matmuls through gemm_mat (cooperative-matrix / dp4a kernels for
	// every GGUF quant type) instead of the generic_mv reference kernel. Used by the lfm3 universal-quant backend.
	use_gemm:     bool,
	ubatch_cap:   u32, // 0 => 64 (reference default); the gemm-backed path raises it for faster prefill
	gemm:         GemmCtx,
	// Optional weight-matmul override (set before generic_load). Called from gen_mv for every plain matmul; returns true
	// if it recorded the matmul itself (e.g. lfm3 --pulsar: fused MT12 kernel). x_off / y_off are f32 offsets in `acts`.
	mat_hook:      proc(data: rawptr, cb: vk.CommandBuffer, W: GenMat, x_addr, y_addr: u64, M: u32) -> bool,
	mat_hook_data: rawptr,
	acts_bda:      bool, // create `acts` with a device address (needed by mat_hook)
	xq, xd, xs:   u32, // Q8_1 activation scratch (f32 units in acts) for the Q4_K int8 kernels
	hkv_cfg:      HkvCfg,
	hkv:          ^HkvState, // non-nil: opt-in HorizonKV tiered KV cache (horizon_kv.odin)
	batch:        ^GenBatch, // shared-prefix multi-agent state (generic_batch.odin); nil until generic_batch_init
	dory:         ^Dory2, // non-nil: arch dory2 CPU path (generic_dory2.odin); all GPU members above stay unused
	// Multi-GPU layer-split (pipeline parallel, --devices): one GenModel per device; this one computes layers [lay_lo, lay_end).
	lay_lo, lay_end: u32,   // layer range of this model (single device: 0 .. n_gpu)
	pp_stage:     bool,     // this model is one stage of a pipeline (loads only its layers; n_gpu == n_layer)
	pp_embd:      bool,     // stage embeds tokens (first stage)
	pp_tail:      bool,     // stage runs output norm + lm_head (last stage)
	pp_in:        []f32,    // hidden state [M, n_embd] handed over by the previous stage (non-first stages)
	pp:           ^GenPP,   // head model only: all stages (pp.st[0] == this model)
	lora:         ^LoraSet,  // --lora adapters (nil: none; every LoRA branch below is skipped)
	lora_mats:    [dynamic][]^LoraPair,
	lora_tmp:     u32,      // f32 offset in acts of the LoRA stage-1 scratch
}

GenPP :: struct {
	st: []^GenModel,
}

// Set by main from --devices / --tensor-split (more than one device => layer-split).
gen_pp_devs:      [dynamic]^VkCtx
gen_tensor_split: [dynamic]f32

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

// Table of the model currently being loaded; layer projections (gen_pk_proj) register into it.
@(private = "file")
gen_mt12_cur: ^GemmMT12

// GGUF of the model being loaded (Elastic tensors find their .scale / .row_scale companions in it)
@(private = "file")
gen_eq_gguf: ^GGUF_File

// Layer projection: MT12-packed (no raw VRAM copy at all) when Pulsar applies, else the raw GGUF bytes.
@(private = "file")
gen_pk_proj :: proc(p: ^Packer, t: ^GGUF_Tensor, dry: bool, has_bias := false) -> GenMat {
	if !has_bias && gen_mt12_cur != nil && mt12_wants(gen_mt12_cur, t.type, u32(t.dims[1]), u32(t.dims[0])) {
		gm := GenMat{type = t.type, K = u32(t.dims[0]), N = u32(t.dims[1]), bias_off = 0xFFFFFFFF}
		if !dry do gm.mt12 = gemm_mt12_add(gen_mt12_cur, t.type, t.data, gm.N, gm.K)
		else do gm.mt12 = 0xFFFFFFFF
		return gm
	}
	return gen_pk_raw(p, t, dry)
}

gen_pk_raw :: proc(p: ^Packer, t: ^GGUF_Tensor, dry: bool, bias: ^GGUF_Tensor = nil) -> GenMat {
	if elastic_is(t) { // Magnitude Elastic EQ1..EQ8: repacked blocks + row factors, matmuls go through core.gemm
		if bias != nil do fmt.panicf("generic: Elastic tensor %s with a fused bias is not supported", t.name)
		return elastic_pack(p, gen_eq_gguf, t, dry)
	}
	gm := GenMat{type = t.type, K = u32(t.dims[0]), N = u32(t.dims[1]), bias_off = 0xFFFFFFFF}
	if t.type == .NANOQUANT do gm.rank = (cast(^u32)&t.data[20])^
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

gen_opt_t :: proc(g: ^GGUF_File, name: string) -> ^GGUF_Tensor {
	t, ok := &g.tensors[name]
	return ok ? t : nil
}

gen_tensor_to_f32 :: proc(t: ^GGUF_Tensor) -> []f32 {
	n := int(t.dims[0] * t.dims[1])
	dst := make([]f32, n)
	#partial switch t.type {
	case .F32:  copy(dst, slice.reinterpret([]f32, t.data)[:n])
	case .F16:
		src := slice.reinterpret([]f16, t.data)
		for i in 0 ..< n do dst[i] = f32(src[i])
	case .BF16:
		src := slice.reinterpret([]u16, t.data)
		for i in 0 ..< n do dst[i] = transmute(f32)(u32(src[i]) << 16)
	case:
		fmt.panicf("generic: unsupported f32 tensor type %v for %s", t.type, t.name)
	}
	return dst
}

gen_host_mat :: proc(t: ^GGUF_Tensor, bias: ^GGUF_Tensor = nil) -> GenMat {
	gm := GenMat{type = t.type, K = u32(t.dims[0]), N = u32(t.dims[1]), bias_off = 0xFFFFFFFF, host_w = raw_data(t.data)}
	if bias != nil do gm.host_b = gen_tensor_to_f32(bias)
	return gm
}

gen_load_moe_experts :: proc(g: ^GGUF_File, il: int, n_exp: u32, L: ^GenLayer) {
	tn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}
	L.h_router = gen_host_mat(gguf_tensor(g, tn(il, "ffn_gate_inp.weight")))
	if bt := gen_exp_bias_t(g, il); bt != nil do L.h_exp_bias = gen_tensor_to_f32(bt)
	L.h_exp_gate = make([]GenMat, n_exp)
	L.h_exp_up = make([]GenMat, n_exp)
	L.h_exp_down = make([]GenMat, n_exp)
	if gt := gen_opt_t(g, tn(il, "ffn_gate_exps.weight")); gt != nil {
		ut := gguf_tensor(g, tn(il, "ffn_up_exps.weight"))
		dt := gguf_tensor(g, tn(il, "ffn_down_exps.weight"))
		g_stride := len(gt.data) / int(n_exp)
		u_stride := len(ut.data) / int(n_exp)
		d_stride := len(dt.data) / int(n_exp)
		for e in 0 ..< int(n_exp) {
			L.h_exp_gate[e] = {type = gt.type, K = u32(gt.dims[0]), N = u32(gt.dims[1]), bias_off = 0xFFFFFFFF, host_w = &gt.data[e * g_stride]}
			L.h_exp_up[e]   = {type = ut.type, K = u32(ut.dims[0]), N = u32(ut.dims[1]), bias_off = 0xFFFFFFFF, host_w = &ut.data[e * u_stride]}
			L.h_exp_down[e] = {type = dt.type, K = u32(dt.dims[0]), N = u32(dt.dims[1]), bias_off = 0xFFFFFFFF, host_w = &dt.data[e * d_stride]}
		}
	} else {
		for e in 0 ..< int(n_exp) {
			L.h_exp_gate[e] = gen_host_mat(gguf_tensor(g, fmt.tprintf("blk.%d.ffn_gate.%d.weight", il, e)))
			L.h_exp_up[e]   = gen_host_mat(gguf_tensor(g, fmt.tprintf("blk.%d.ffn_up.%d.weight", il, e)))
			L.h_exp_down[e] = gen_host_mat(gguf_tensor(g, fmt.tprintf("blk.%d.ffn_down.%d.weight", il, e)))
		}
	}
	if sg := gen_opt_t(g, tn(il, "ffn_gate_shexp.weight")); sg != nil {
		L.has_shexp = true
		L.h_shexp_gate = gen_host_mat(sg)
		L.h_shexp_up   = gen_host_mat(gguf_tensor(g, tn(il, "ffn_up_shexp.weight")))
		L.h_shexp_down = gen_host_mat(gguf_tensor(g, tn(il, "ffn_down_shexp.weight")))
		if gi := gen_opt_t(g, tn(il, "ffn_gate_inp_shexp.weight")); gi != nil do L.h_shexp_inp = gen_host_mat(gi)
	}
}

@(private = "file")
gen_detect_quirks :: proc(g: ^GGUF_File, arch: string, n_embd: u32, rope_base: f32, eps: f32) -> (q: GenQuirks) {
	ak :: proc(arch, k: string) -> string {return fmt.tprintf("%s.%s", arch, k)}
	is_gemma := strings.has_prefix(arch, "gemma")
	is_muse := arch == "muse-glimmer"
	q.embed_scale   = is_gemma ? math.sqrt(f32(n_embd)) : 1.0
	q.embd_norm     = is_muse
	q.post_norm_eps = is_muse ? 1e-8 : eps
	q.logit_scale   = f32(gguf_f_opt(g, ak(arch, "logit_scale"), 1.0))
	q.attn_softcap  = f32(gguf_f_opt(g, ak(arch, "attn_logit_softcapping"), 0.0))
	q.final_softcap = f32(gguf_f_opt(g, ak(arch, "final_logit_softcapping"), 0.0))
	q.swa_rope_base = f32(gguf_f_opt(g, ak(arch, "rope.freq_base_swa"), arch == "lfm3" ? 10000.0 : f64(rope_base)))
	q.rope_neox     = arch != "llama" && arch != "mistral" && arch != "gptj" && arch != "falcon" && !is_muse
	q.use_geglu     = is_gemma
	q.moe_sigmoid   = gguf_u_opt(g, ak(arch, "expert_gating_func"), 1) == 2 || gen_is_infix(arch) // infix-v1 GGUFs carry no gating key: sigmoid + selection-only bias
	q.moe_w_scale   = f32(gguf_f_opt(g, ak(arch, "expert_weights_scale"), 1.0))
	q.moe_norm_w    = true
	if v, ok := g.kv[ak(arch, "expert_weights_norm")]; ok {
		if b, is_b := v.(bool); is_b do q.moe_norm_w = b
	}
	q.is_bidirectional = strings.contains(arch, "llada") || strings.contains(arch, "dream") || strings.contains(arch, "diffusion") || gguf_u_opt(g, ak(arch, "attention.causal"), 1) == 0
	return q
}

gen_layer_bytes :: proc(g: ^GGUF_File, il: int, is_attn: bool, is_moe: bool) -> int {
	tn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}
	tot := 0
	names: []string
	if is_attn {
		names = is_moe ? {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_gate.weight"} : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_gate.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}
	} else {
		names = is_moe ? {"shortconv.in_proj.weight", "shortconv.out_proj.weight"} : {"shortconv.in_proj.weight", "shortconv.out_proj.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}
	}
	for s in names {
		if t := gen_opt_t(g, tn(il, s)); t != nil do tot += tensor_gpu_bytes(t)
	}
	return tot + (1 << 20) // small margin for norms & alignment
}

vk_vram_bytes :: proc(ctx: ^VkCtx) -> int {
	best := 0
	for i in 0 ..< int(ctx.mem_props.memoryHeapCount) {
		h := ctx.mem_props.memoryHeaps[i]
		if .DEVICE_LOCAL in h.flags do best = max(best, int(h.size))
	}
	return best
}

@(private = "file")
gen_load_weights :: proc(m: ^GenModel, p: ^Packer, dry: bool) {
	g := &m.gguf
	tn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}

	// Phase 1: Pack all small F32 tensors (norms, biases, conv_w, rope_freqs, freeweights) FIRST
	// so every w_f32[] descriptor offset stays in the first few MiB (well below 4 GiB maxStorageBufferRange).
	m.output_norm = gen_pk_f32(p, gguf_tensor(g, "output_norm.weight"), dry)
	if rf := gen_opt_t(g, "rope_freqs.weight"); rf != nil {
		m.rope_freqs = gen_pk_f32(p, rf, dry)
		if !dry && (m.n_gpu < m.n_layer || m.has_mla) do m.h_rope_freqs = gen_tensor_to_f32(rf)
	} else {
		m.rope_freqs = 0xFFFFFFFF
	}
	for il in 0 ..< int(m.n_layer) {
		L := &m.layers[il]
		if !L.on_gpu do continue
		L.attn_norm = gen_pk_f32(p, gguf_tensor(g, tn(il, "attn_norm.weight")), dry)
		L.ffn_norm = gen_pk_f32(p, gguf_tensor(g, tn(il, "ffn_norm.weight")), dry)
		if t := gen_opt_t(g, tn(il, "post_attention_norm.weight")); t != nil do L.post_attn_norm = gen_pk_f32(p, t, dry)
		else do L.post_attn_norm = 0xFFFFFFFF
		if t := gen_opt_t(g, tn(il, "post_ffw_norm.weight")); t != nil do L.post_ffn_norm = gen_pk_f32(p, t, dry)
		else do L.post_ffn_norm = 0xFFFFFFFF
		if !L.is_mla && !L.is_gdn {
			if !L.is_attn {
				L.conv_w = gen_pk_f32(p, gguf_tensor(g, tn(il, "shortconv.conv.weight")), dry)
			} else {
				if t := gen_opt_t(g, tn(il, "attn_q_norm.weight")); t != nil do L.q_norm = gen_pk_f32(p, t, dry)
				else do L.q_norm = 0xFFFFFFFF
				if t := gen_opt_t(g, tn(il, "attn_k_norm.weight")); t != nil do L.k_norm = gen_pk_f32(p, t, dry)
				else do L.k_norm = 0xFFFFFFFF
				if t := gen_opt_t(g, tn(il, "attn_sinks.weight")); t != nil do L.sinks = gen_pk_f32(p, t, dry)
				if b := gen_opt_t(g, tn(il, "attn_q.bias")); b != nil do L.wq.bias_off = gen_pk_f32(p, b, dry)
				else do L.wq.bias_off = 0xFFFFFFFF
				if b := gen_opt_t(g, tn(il, "attn_k.bias")); b != nil do L.wk.bias_off = gen_pk_f32(p, b, dry)
				else do L.wk.bias_off = 0xFFFFFFFF
				if b := gen_opt_t(g, tn(il, "attn_v.bias")); b != nil do L.wv.bias_off = gen_pk_f32(p, b, dry)
				else do L.wv.bias_off = 0xFFFFFFFF
				if b := gen_opt_t(g, tn(il, "attn_output.bias")); b != nil do L.wo.bias_off = gen_pk_f32(p, b, dry)
				else do L.wo.bias_off = 0xFFFFFFFF
			}
		}
		if L.is_mla && L.mla.gpu do gen_gpu_pack_mla_norms(m, p, il, L, dry)
		if L.is_moe && (L.moe_gpu || L.moe_cache) do gen_gpu_pack_moe_norms(m, p, il, L, dry)
	}
	freeweights_pack(&m.fw, p, dry)
	if !dry do uploader_flush(m.ctx, &p.up)

	// Phase 2: Pack large quantized weight matrices (addressed via 64-bit BDA, no 4 GiB limit).
	need_embd := !m.pp_stage || m.pp_embd
	need_out := !m.pp_stage || m.pp_tail
	if need_embd do m.tok_embd = gen_pk_raw(p, gguf_tensor(g, "token_embd.weight"), dry)
	if ot := gen_opt_t(g, "output.weight"); ot != nil {
		if need_out do m.output = gen_pk_raw(p, ot, dry)
	} else if need_out {
		m.output = need_embd ? m.tok_embd : gen_pk_raw(p, gguf_tensor(g, "token_embd.weight"), dry) // tied embeddings
	}

	for il in 0 ..< int(m.n_layer) {
		L := &m.layers[il]
		if L.on_gpu {
			if L.is_mla {
				if L.mla.gpu do gen_gpu_pack_mla(m, p, il, L, dry)
				else if !dry do L.mla = gen_load_mla(g, il, m.n_ctx, m.q_lora_rank, m.kv_lora_rank, m.qk_nope_hd, m.qk_rope_hd, m.v_hd_mla)
			} else if L.is_gdn {
				if !dry {
					ak :: proc(arch, k: string) -> string {return fmt.tprintf("%s.%s", arch, k)}
					nkh := u32(gguf_u_opt(g, ak(m.arch, "ssm.group_count"), u64(m.n_kv)))
					nvh := u32(gguf_u_opt(g, ak(m.arch, "ssm.time_step_rank"), u64(m.n_head)))
					khd := u32(gguf_u_opt(g, ak(m.arch, "ssm.state_size"), u64(m.hd)))
					d_inner := u32(gguf_u_opt(g, ak(m.arch, "ssm.inner_size"), u64(nvh * khd)))
					vhd := nvh > 0 ? d_inner / nvh : khd
					dc := u32(gguf_u_opt(g, ak(m.arch, "ssm.conv_kernel"), 4))
					L.gdn = gen_load_gdn(g, il, nkh, nvh, khd, vhd, dc)
				}
			} else if !L.is_attn {
				L.in_proj = gen_pk_proj(p, gguf_tensor(g, tn(il, "shortconv.in_proj.weight")), dry)
				L.out_proj = gen_pk_proj(p, gguf_tensor(g, tn(il, "shortconv.out_proj.weight")), dry)
			} else {
				qb, kb, vb, ob := L.wq.bias_off, L.wk.bias_off, L.wv.bias_off, L.wo.bias_off
				L.wq = gen_pk_proj(p, gguf_tensor(g, tn(il, "attn_q.weight")), dry, qb != 0xFFFFFFFF); L.wq.bias_off = qb
				L.wk = gen_pk_proj(p, gguf_tensor(g, tn(il, "attn_k.weight")), dry, kb != 0xFFFFFFFF); L.wk.bias_off = kb
				L.wv = gen_pk_proj(p, gguf_tensor(g, tn(il, "attn_v.weight")), dry, vb != 0xFFFFFFFF); L.wv.bias_off = vb
				L.wo = gen_pk_proj(p, gguf_tensor(g, tn(il, "attn_output.weight")), dry, ob != 0xFFFFFFFF); L.wo.bias_off = ob
				if gt := gen_opt_t(g, tn(il, "attn_gate.weight")); gt != nil {
					L.wgate = gen_pk_proj(p, gt, dry)
				}
			}
			if !L.is_moe {
				L.ffn_gate = gen_pk_proj(p, gguf_tensor(g, tn(il, "ffn_gate.weight")), dry)
				L.ffn_up = gen_pk_proj(p, gguf_tensor(g, tn(il, "ffn_up.weight")), dry)
				L.ffn_down = gen_pk_proj(p, gguf_tensor(g, tn(il, "ffn_down.weight")), dry)
			} else if L.moe_gpu {
				gen_gpu_pack_moe(m, p, il, L, dry)
			} else if L.moe_cache {
				gen_gpu_pack_moe(m, p, il, L, dry, cached = true)
				if !dry {gen_ecache_init(m, il, L); gen_load_moe_experts(g, il, m.n_expert, L)} // host mats: CPU fallback for oversized steps
			} else if !dry {
				gen_load_moe_experts(g, il, m.n_expert, L)
			}
			if !dry do uploader_flush(m.ctx, &p.up)
		} else if !dry && !m.pp_stage {
			// CPU-resident dense layer: zero-copy pointers into GGUF mmap
			L.h_attn_norm = gen_tensor_to_f32(gguf_tensor(g, tn(il, "attn_norm.weight")))
			L.h_ffn_norm = gen_tensor_to_f32(gguf_tensor(g, tn(il, "ffn_norm.weight")))
			if t := gen_opt_t(g, tn(il, "post_attention_norm.weight")); t != nil do L.h_post_attn_norm = gen_tensor_to_f32(t)
			if t := gen_opt_t(g, tn(il, "post_ffw_norm.weight")); t != nil do L.h_post_ffn_norm = gen_tensor_to_f32(t)
			if L.is_mla {
				L.mla = gen_load_mla(g, il, m.n_ctx, m.q_lora_rank, m.kv_lora_rank, m.qk_nope_hd, m.qk_rope_hd, m.v_hd_mla)
			} else if L.is_gdn {
				ak :: proc(arch, k: string) -> string {return fmt.tprintf("%s.%s", arch, k)}
				nkh := u32(gguf_u_opt(g, ak(m.arch, "ssm.group_count"), u64(m.n_kv)))
				nvh := u32(gguf_u_opt(g, ak(m.arch, "ssm.time_step_rank"), u64(m.n_head)))
				khd := u32(gguf_u_opt(g, ak(m.arch, "ssm.state_size"), u64(m.hd)))
				d_inner := u32(gguf_u_opt(g, ak(m.arch, "ssm.inner_size"), u64(nvh * khd)))
				vhd := nvh > 0 ? d_inner / nvh : khd
				dc := u32(gguf_u_opt(g, ak(m.arch, "ssm.conv_kernel"), 4))
				L.gdn = gen_load_gdn(g, il, nkh, nvh, khd, vhd, dc)
			} else if !L.is_attn {
				L.in_proj = gen_host_mat(gguf_tensor(g, tn(il, "shortconv.in_proj.weight")))
				L.h_conv_w = gen_tensor_to_f32(gguf_tensor(g, tn(il, "shortconv.conv.weight")))
				L.out_proj = gen_host_mat(gguf_tensor(g, tn(il, "shortconv.out_proj.weight")))
			} else {
				L.wq = gen_host_mat(gguf_tensor(g, tn(il, "attn_q.weight")), gen_opt_t(g, tn(il, "attn_q.bias")))
				L.wk = gen_host_mat(gguf_tensor(g, tn(il, "attn_k.weight")), gen_opt_t(g, tn(il, "attn_k.bias")))
				L.wv = gen_host_mat(gguf_tensor(g, tn(il, "attn_v.weight")), gen_opt_t(g, tn(il, "attn_v.bias")))
				L.wo = gen_host_mat(gguf_tensor(g, tn(il, "attn_output.weight")), gen_opt_t(g, tn(il, "attn_output.bias")))
				if gt := gen_opt_t(g, tn(il, "attn_gate.weight")); gt != nil do L.wgate = gen_host_mat(gt)
				if t := gen_opt_t(g, tn(il, "attn_q_norm.weight")); t != nil do L.h_q_norm = gen_tensor_to_f32(t)
				if t := gen_opt_t(g, tn(il, "attn_k_norm.weight")); t != nil do L.h_k_norm = gen_tensor_to_f32(t)
				if t := gen_opt_t(g, tn(il, "attn_sinks.weight")); t != nil do L.h_sinks = gen_tensor_to_f32(t)
			}
			if !L.is_moe {
				L.ffn_gate = gen_host_mat(gguf_tensor(g, tn(il, "ffn_gate.weight")))
				L.ffn_up = gen_host_mat(gguf_tensor(g, tn(il, "ffn_up.weight")))
				L.ffn_down = gen_host_mat(gguf_tensor(g, tn(il, "ffn_down.weight")))
			} else {
				gen_load_moe_experts(g, il, m.n_expert, L)
			}
		}
	}
}

// Per-layer u32 GGUF key: scalar => replicated, array => element per layer, missing => `def`.
gen_u32_per_layer :: proc(g: ^GGUF_File, key: string, n_layer: u32, def: u32) -> []u32 {
	out := make([]u32, n_layer)
	for i in 0 ..< int(n_layer) do out[i] = def
	v, ok := g.kv[key]
	if !ok do return out
	#partial switch x in v {
	case u64: for i in 0 ..< int(n_layer) do out[i] = u32(x)
	case i64: for i in 0 ..< int(n_layer) do out[i] = u32(x)
	case []GGUF_Value: for i in 0 ..< min(len(x), int(n_layer)) do out[i] = u32(gv_int(x[i]))
	}
	return out
}

// Per-layer f32 GGUF key (scalar => replicated, array => per layer, missing => `def`).
gen_f32_per_layer :: proc(g: ^GGUF_File, key: string, n_layer: u32, def: f32) -> []f32 {
	out := make([]f32, n_layer)
	for i in 0 ..< int(n_layer) do out[i] = def
	v, ok := g.kv[key]
	if !ok do return out
	fv :: proc(v: GGUF_Value, def: f32) -> f32 {
		#partial switch x in v {
		case f64: return f32(x)
		case u64: return f32(x)
		case i64: return f32(x)
		}
		return def
	}
	#partial switch x in v {
	case []GGUF_Value: for i in 0 ..< min(len(x), int(n_layer)) do out[i] = fv(x[i], def)
	case:              for i in 0 ..< int(n_layer) do out[i] = fv(v, def)
	}
	return out
}

// MoE router selection-bias tensor: llama.cpp writes blk.N.exp_probs_b.bias; blk.N.ffn_exp_probs_b.bias is accepted as an alias.
gen_exp_bias_t :: proc(g: ^GGUF_File, il: int) -> ^GGUF_Tensor {
	if t := gen_opt_t(g, fmt.tprintf("blk.%d.exp_probs_b.bias", il)); t != nil do return t
	return gen_opt_t(g, fmt.tprintf("blk.%d.ffn_exp_probs_b.bias", il))
}

gen_is_infix :: proc(arch: string) -> bool {return arch == "infix-v1" || arch == "infix_v1"}

// Fill the per-layer attention geometry of every layer.  Non-infix archs get the model-wide values (identical math to the
// pre-per-layer code); infix-v1 reads key_length[_swa] / value_length[_swa] / rope.dimension_count[_swa] / head_count[_kv] arrays.
gen_setup_attn_geometry :: proc(m: ^GenModel, n_head_l: []u32) {
	g := &m.gguf
	ak :: proc(arch, k: string) -> string {return fmt.tprintf("%s.%s", arch, k)}
	n_kv_l := gen_u32_per_layer(g, ak(m.arch, "attention.head_count_kv"), m.n_layer, m.n_kv)
	defer delete(n_kv_l)
	infix := gen_is_infix(m.arch)
	hk := u32(gguf_u_opt(g, ak(m.arch, "attention.key_length"), u64(m.hd)))
	hk_swa := u32(gguf_u_opt(g, ak(m.arch, "attention.key_length_swa"), u64(hk)))
	hv := u32(gguf_u_opt(g, ak(m.arch, "attention.value_length"), u64(hk)))
	hv_swa := u32(gguf_u_opt(g, ak(m.arch, "attention.value_length_swa"), u64(hv)))
	rot := u32(gguf_u_opt(g, ak(m.arch, "rope.dimension_count"), u64(hk)))
	rot_swa := u32(gguf_u_opt(g, ak(m.arch, "rope.dimension_count_swa"), u64(rot)))
	clamp_exp := gen_f32_per_layer(g, ak(m.arch, "swiglu_clamp_exp"), m.n_layer, 0)
	clamp_shx := gen_f32_per_layer(g, ak(m.arch, "swiglu_clamp_shexp"), m.n_layer, 0)
	defer delete(clamp_exp)
	defer delete(clamp_shx)
	if infix {
		m.hd, m.n_kv = 0, 0
	}
	for il in 0 ..< int(m.n_layer) {
		L := &m.layers[il]
		swa := L.is_swa && m.swa_window > 0
		L.n_head = n_head_l[il]
		L.n_kv = (L.is_attn && n_kv_l[il] > 0) ? n_kv_l[il] : m.n_kv
		L.hd_k, L.hd_v, L.rot_dim = m.hd, m.hd, m.hd
		L.rope_base = swa ? m.quirks.swa_rope_base : m.rope_base
		L.sinks = 0xFFFFFFFF
		if infix {
			L.hd_k = swa ? hk_swa : hk
			L.hd_v = swa ? hv_swa : hv
			L.rot_dim = min(swa ? rot_swa : rot, L.hd_k)
			L.clamp_exp, L.clamp_ffn = clamp_exp[il], clamp_shx[il]
			if L.is_attn {
				m.hd = max(m.hd, max(L.hd_k, L.hd_v))
				m.n_kv = max(m.n_kv, L.n_kv)
			}
		}
	}
	if infix {
		m.ext_attn = true
	} else {
		for &L in m.layers do if L.is_attn && (L.n_head != m.n_head || L.n_kv != m.n_kv) do m.ext_attn = true
		for &L in m.layers do L.n_kv = L.is_attn ? L.n_kv : m.n_kv
	}
}

generic_load :: proc(m: ^GenModel, ctx: ^VkCtx, path: string, n_ctx: u32, ubatch: u32, gpu_layers: int = -1, threads: int = 0) -> bool {
	m.ctx = ctx
	ok: bool
	m.gguf, ok = gguf_open(path)
	if !ok do return false
	g := &m.gguf
	arch_v, has_arch := g.kv["general.architecture"]
	if !has_arch {fmt.eprintln("generic: missing general.architecture"); return false}
	m.arch = strings.clone(arch_v.(string))
	if m.arch == "dory2" {
		if len(lora_req) > 0 {fmt.eprintln("error: --lora does not support architecture dory2"); return false}
		return dory2_load(m, n_ctx, ubatch, threads)
	}
	if len(lora_req) > 0 {
		m.lora = lora_open(lora_req[:], m.arch)
		if m.lora == nil do return false
	}
	ak :: proc(arch, k: string) -> string {return fmt.tprintf("%s.%s", arch, k)}

	m.n_embd = u32(gguf_u(g, ak(m.arch, "embedding_length")))
	m.n_layer = u32(gguf_u(g, ak(m.arch, "block_count")))
	n_head_l := gen_u32_per_layer(g, ak(m.arch, "attention.head_count"), m.n_layer, 0)
	defer delete(n_head_l)
	for v in n_head_l do m.n_head = max(m.n_head, v)
	if m.n_head == 0 do fmt.panicf("generic: missing gguf key %s", ak(m.arch, "attention.head_count"))
	m.n_ff = u32(gguf_u_opt(g, ak(m.arch, "feed_forward_length"), 0))
	if m.n_ff == 0 {
		if gt := gen_opt_t(g, "blk.0.ffn_gate.weight"); gt != nil do m.n_ff = u32(gt.dims[1])
	}
	m.eps = f32(gguf_f_opt(g, ak(m.arch, "attention.layer_norm_rms_epsilon"), 1e-5))
	m.rope_base = f32(gguf_f_opt(g, ak(m.arch, "rope.freq_base"), 10000.0))
	m.swa_window = u32(gguf_u_opt(g, ak(m.arch, "attention.sliding_window"), 0))
	m.l_cache = u32(gguf_u_opt(g, ak(m.arch, "shortconv.l_cache"), 0))
	m.n_expert = u32(gguf_u_opt(g, ak(m.arch, "expert_count"), 0))
	m.n_expert_used = u32(gguf_u_opt(g, ak(m.arch, "expert_used_count"), 0))
	m.n_ff_exp = u32(gguf_u_opt(g, ak(m.arch, "expert_feed_forward_length"), u64(m.n_ff)))
	m.n_ff_shexp = u32(gguf_u_opt(g, ak(m.arch, "expert_shared_feed_forward_length"), u64(m.n_ff_exp)))
	if m.n_ff == 0 do m.n_ff = max(m.n_ff_exp, m.n_ff_shexp)
	m.quirks = gen_detect_quirks(g, m.arch, m.n_embd, m.rope_base, m.eps)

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
	// Per-layer RoPE pattern (e.g. muse-glimmer / cohere2 / exaone4 use RoPE only on SWA layers, NoPE on global)
	for il in 0 ..< int(m.n_layer) {
		m.layers[il].use_rope = (m.arch == "muse-glimmer" || m.arch == "cohere2" || m.arch == "exaone4") ? m.layers[il].is_swa : true
	}
	if rp_v, has_rp := g.kv[ak(m.arch, "attention.rope_pattern")]; has_rp {
		if arr, is_arr := rp_v.([]GGUF_Value); is_arr {
			for il in 0 ..< min(len(arr), int(m.n_layer)) do m.layers[il].use_rope = gv_int(arr[il]) != 0
		}
	}
	if m.n_expert > 0 {
		for il in 0 ..< int(m.n_layer) {
			m.layers[il].is_moe = gen_opt_t(g, fmt.tprintf("blk.%d.ffn_gate_inp.weight", il)) != nil
		}
	}
	// Detect MLA (DeepSeek) and Gated DeltaNet (linear attention / SSM) layers
	m.q_lora_rank = u32(gguf_u_opt(g, ak(m.arch, "attention.q_lora_rank"), 0))
	m.kv_lora_rank = u32(gguf_u_opt(g, ak(m.arch, "attention.kv_lora_rank"), 0))
	m.qk_rope_hd = u32(gguf_u_opt(g, ak(m.arch, "rope.dimension_count"), 64))
	qk_mla := u32(gguf_u_opt(g, ak(m.arch, "attention.key_length_mla"), u64(m.hd)))
	m.qk_nope_hd = qk_mla > m.qk_rope_hd ? (qk_mla - m.qk_rope_hd) : m.hd
	m.v_hd_mla = u32(gguf_u_opt(g, ak(m.arch, "attention.value_length_mla"), u64(m.hd)))
	for il in 0 ..< int(m.n_layer) {
		if m.kv_lora_rank > 0 && gen_opt_t(g, fmt.tprintf("blk.%d.attn_kv_a_mqa.weight", il)) != nil {
			m.layers[il].is_mla = true
			m.has_mla = true
		} else if gen_opt_t(g, fmt.tprintf("blk.%d.ssm_a", il)) != nil {
			m.layers[il].is_gdn = true
			m.has_gdn = true
		}
	}

	m.hd = u32(gguf_u_opt(g, ak(m.arch, "attention.key_length"), u64(m.n_embd / m.n_head)))
	gen_setup_attn_geometry(m, n_head_l)
	m.n_vocab = u32(gguf_tensor(g, "token_embd.weight").dims[1])
	m.n_ctx = n_ctx
	m.ubatch = min(ubatch, m.ubatch_cap > 0 ? m.ubatch_cap : 64) // keep generic activation memory modest
	m.cpu_threads = i32(threads)
	{
		ng, nn, mr := qx_scan(g)
		m.qx_gptq, m.qx_nq, m.qx_rank = u32(ng), u32(nn), u32(mr)
	}

	gen_eq_gguf = g
	defer gen_eq_gguf = nil
	m.gemm_eq = gen_has_elastic(g)
	if m.gemm_eq && eq_policy.vram_fit && !m.pp_stage {
		// --eq-vram-fit: step Elastic tensors down by bitplanes until weights + KV + activations fit this GPU (no CPU spill)
		if ts := elastic_tensors(g); len(ts) > 0 {
			defer delete(ts)
			ep := 0 // everything that is not an Elastic projection (norms, embeddings of other types, ...) plus the KV cache
			for _, &t in g.tensors do if !elastic_is(&t) do ep += len(t.data)
			kv := 2 * int(n_ctx) * int(m.n_kv) * int(m.hd) * 2 * int(m.n_layer)
			acts := int(m.ubatch) * (int(m.n_vocab) + 4 * int(m.n_ff) + 6 * int(m.n_embd) + 4 * int(m.n_head * m.hd)) * 4 + EQ_ROT_BYTES + (64 << 20)
			if !elastic_fit(ts[:], ep + kv + acts, max(elastic_vram_bytes(vk_vram_bytes(ctx)) - (768 << 20), 0)) {
				fmt.eprintln("generic: --eq-vram-fit: the model does not fit this GPU even at 1 plane a tensor (EQ1)")
			}
		}
	}
	if m.gemm_eq && m.pp_stage && eq_policy.vram_fit do fmt.eprintln("generic: --eq-vram-fit is ignored with --devices / --tensor-split (use --eq-max-bits)")

	// Decide GPU vs CPU dense layer-split (-ngl: -1 = auto-fit in VRAM minus 1.5 GiB reserve)
	if m.pp_stage {
		m.n_gpu = m.n_layer // every layer of the stage lives in this device's VRAM; other stages' layers are simply absent
	} else if gpu_layers >= 0 {
		m.n_gpu = u32(min(gpu_layers, int(m.n_layer)))
	} else {
		vram := vk_vram_bytes(ctx)
		reserve := 1536 << 20 // 1.5 GiB for OS, activations, KV cache, and drafter
		budget := max(vram - reserve, 0)
		used := tensor_gpu_bytes(gguf_tensor(g, "token_embd.weight"))
		if ot := gen_opt_t(g, "output.weight"); ot != nil do used += tensor_gpu_bytes(ot)
		ng: u32 = 0
		for il in 0 ..< int(m.n_layer) {
			lb := gen_layer_bytes(g, il, m.layers[il].is_attn, m.layers[il].is_moe)
			if used + lb <= budget {
				used += lb
				ng += 1
			} else {
				break
			}
		}
		m.n_gpu = ng
	}
	if m.pp_stage {
		for il in 0 ..< int(m.n_layer) do m.layers[il].on_gpu = u32(il) >= m.lay_lo && u32(il) < m.lay_end
	} else {
		for il in 0 ..< int(m.n_layer) do m.layers[il].on_gpu = u32(il) < m.n_gpu
		m.lay_lo, m.lay_end = 0, m.n_gpu
	}

	gen_gpu_plan(m)
	m.mx_exact = gen_env_on("GOJO_MXFP4_EXACT")
	m.gemm_mx = !m.use_gemm && !m.mx_exact && gen_has_mxfp4(g)
	
	freeweights_init(&m.fw, path, g, m.arch, m.n_embd, m.n_layer)

	// Pulsar MT12 (opt-out): lossless-packed Q4_0 projections (Q4_K with --pulsar) never get a raw VRAM copy.
	if m.use_gemm && pulsar_enabled() {
		gemm_mt12_init(&m.gemm.mt12, ctx)
		gen_mt12_cur = &m.gemm.mt12
	}
	defer gen_mt12_cur = nil

	// Pass 1 & 2: pack GPU layers into VRAM; CPU layers stay zero-copy in GGUF mmap
	p := Packer{ctx = ctx, dst = &m.weights}
	gen_load_weights(m, &p, true)
	wsize := align_up(p.off, 256)
	m.weights = buffer_create(ctx, max(wsize, 256), .Device, bda = true)
	m.w_bda = buffer_address(ctx, m.weights)
	t0 := time.now()
	p.off = 0
	uploader_init(ctx, &p.up, 64 << 20)
	gen_load_weights(m, &p, false)
	uploader_destroy(ctx, &p.up)
	if m.lora != nil do gen_lora_attach_all(m)
	if m.n_gpu == m.n_layer && m.n_expert == 0 && !m.has_mla && !m.has_gdn do gguf_close(&m.gguf)
	gemm_mt12_report(&m.gemm.mt12)
	fmt.eprintfln("generic [%s]: %dL (%d GPU + %d CPU%s) d=%d h=%d/%d hd=%d ff=%d V=%d | %.1f MiB VRAM in %.2fs",
		m.arch, m.n_layer, m.n_gpu, m.n_layer - m.n_gpu,
		m.n_expert > 0 ? fmt.tprintf(", MoE %d/%d %s", m.n_expert_used, m.n_expert, m.gpu_moe ? "GPU" : "RAM") : "",
		m.n_embd, m.n_head, m.n_kv, m.hd, m.n_ff, m.n_vocab,
		f64(wsize) / (1 << 20), time.duration_seconds(time.since(t0)))

	// KV cache (f16): GPU layers in kvbuf, CPU layers in host RAM
	hkv_ok := false
	if hkv_req.enabled && !m.pp_stage {
		m.hkv_cfg = hkv_make_cfg(hkv_req.budget, hkv_req.refresh, hkv_req.dir)
		hkv_ok = hkv_eligible(m, n_ctx)
		if hkv_ok && m.ext_attn {
			fmt.eprintln("hkv: --horizon-kv does not support per-layer attention geometry (ext_attn archs); using full KV")
			hkv_ok = false
		}
	}
	kvo: u32 = 0
	for &L in m.layers {
		if L.is_attn do L.kv_cap = (L.is_swa && m.swa_window > 0) ? min(m.swa_window + m.ubatch, n_ctx) : n_ctx
		if m.pp_stage && !L.on_gpu do continue
		if L.is_mla {
			// MLA keeps its own latent cache (GPU: in kvbuf; CPU: GenMLA.h_latent_kv), never the standard K / V rings
			if L.on_gpu && L.mla.gpu {L.mla.lat_off = kvo; kvo += n_ctx * (m.kv_lora_rank + m.qk_rope_hd)}
		} else if L.is_attn {
			L.kv_cap = (L.is_swa && m.swa_window > 0) ? min(m.swa_window + m.ubatch, n_ctx) : n_ctx
			if hkv_ok && !m.ext_attn && L.on_gpu && !(L.is_swa && m.swa_window > 0) {
				L.hkv_on = true
				L.kv_cap = u32(m.hkv_cfg.budget)
			}
			if L.on_gpu {
				L.k_off = kvo; kvo += L.kv_cap * L.n_kv * L.hd_k
				L.v_off = kvo; kvo += L.kv_cap * L.n_kv * L.hd_v
			} else {
				L.h_k_cache = make([]f16, L.kv_cap * L.n_kv * L.hd_k)
				L.h_v_cache = make([]f16, L.kv_cap * L.n_kv * L.hd_v)
			}
		} else if !L.on_gpu && m.l_cache > 1 {
			L.h_sc_state = make([]f32, m.n_embd * (m.l_cache - 1))
			L.h_sc_bak = make([]f32, m.n_embd * (m.l_cache - 1))
		}
	}
	m.kvbuf = buffer_create(ctx, max(int(kvo) * 2, 256), .Device)

	// Host scratch buffers if any layer is on CPU or uses RAM-resident MoE / MLA / GDN
	if m.n_gpu < m.n_layer || m.n_expert > 0 || m.has_mla || m.has_gdn {
		M := int(m.ubatch)
		max_ff := int(max(m.n_ff, max(m.n_ff_exp, m.n_ff_shexp)))
		m.hx = make([]f32, M * int(m.n_embd))
		m.hxn = make([]f32, M * int(m.n_embd))
		m.hq = make([]f32, M * int(m.n_head * m.hd))
		m.hk = make([]f32, M * int(m.n_kv * m.hd))
		m.hv = make([]f32, M * int(m.n_kv * m.hd))
		m.hagate = make([]f32, M * int(m.n_head * m.hd))
		m.hbcx = make([]f32, M * 3 * int(m.n_embd))
		m.hmid = make([]f32, M * int(max(m.n_embd, m.n_head * m.hd)))
		m.hop = make([]f32, M * int(m.n_embd))
		m.hfg = make([]f32, M * max_ff)
		m.hfu = make([]f32, M * max_ff)
		m.hfh = make([]f32, M * max_ff)
		if m.n_expert > 0 {
			m.hrouter = make([]f32, M * int(m.n_expert))
			m.heout = make([]f32, int(m.n_embd))
		}
	}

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
	a.agate = A(&o, M * m.n_head * m.hd)
	a.bcx = A(&o, M * 3 * m.n_embd)
	a.mid = A(&o, M * max(m.n_embd, m.n_head * m.hd))
	a.op_out = A(&o, M * m.n_embd)
	a.fgate = A(&o, M * m.n_ff)
	a.fup = A(&o, M * m.n_ff)
	a.fh = A(&o, M * m.n_ff)
	a.logits = A(&o, (!m.pp_stage || m.pp_tail) ? M * m.n_vocab : 0)
	if m.qx_rank > 0 do m.qx_t = A(&o, M * m.qx_rank * QX_KSPLIT_MAX)
	if m.lora != nil do m.lora_tmp = A(&o, M * m.lora.r_max * LORA_MAX_JOBS)
	if split := gen_tune_prepare(m); split > 0 do m.tune.split_off = A(&o, split)
	for &L in m.layers {
		if L.on_gpu && !L.is_attn && m.l_cache > 1 {
			L.state_off = A(&o, m.n_embd * (m.l_cache - 1))
			L.state_bak = A(&o, m.n_embd * (m.l_cache - 1))
		}
	}
	if m.use_gemm || m.gemm_mx {
		kmax := gen_gpu_kmax(m)
		rows_k := M * kmax
		if m.gpu_moe do rows_k = max(rows_k, M * m.n_expert_used * m.n_ff_exp) // down-projection input rows (one per routed slot)
		m.xq = A(&o, rows_k / 4)
		m.xd = A(&o, rows_k / 32)
		m.xs = A(&o, rows_k / 32)
	}
	gen_gpu_alloc_acts(m, &o)
	a.total = o
	m.acts = buffer_create(ctx, int(o) * 4, .Device, bda = m.acts_bda || m.gemm.mt12.active)
	if m.gemm.mt12.active do m.gemm.mt12.acts_addr = buffer_address(ctx, m.acts)
	m.params = buffer_create(ctx, 16 + int(M) * 4 + 256, .Device_Host)
	io_floats := (!m.pp_stage || m.pp_tail) ? M * m.n_vocab : M * m.n_embd
	m.io = buffer_create(ctx, max(int(io_floats), int(M * m.n_embd)) * 4, .Host)
	vk_bind_buffers(ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
	if m.lora != nil {
		lora_upload(m.lora, ctx, 1 << 17)
		m.lora.ring = true // every forward is recorded fresh and finished before the next
		lora_set_scratch(m.lora, m.lora_tmp, M * m.lora.r_max * LORA_MAX_JOBS)
		if !m.pp_stage do lora_report_unused(m.lora, " (CPU-evaluated MLA / Gated DeltaNet / MoE layers or tensors this model lacks)")
	}

	if m.use_gemm do gemm_init(&m.gemm, ctx, want_q4k = true, want_q8 = false, want_multi = true, exact = true, want_elastic = m.gemm_eq)
	else if m.gemm_mx do gemm_init(&m.gemm, ctx, want_q4k = false, want_q8 = false, want_multi = false, exact = true, want_mxfp4 = true, want_elastic = m.gemm_eq) // .MXFP4 -> dp4a
	else if m.gemm_eq do gemm_init(&m.gemm, ctx, want_q4k = false, want_q8 = false, want_multi = false, exact = true, want_elastic = true)
	has_iq := false
	for _, t in g.tensors do if gen_tune_is_iq(u32(t.type)) { has_iq = true; break }
	m.p_mv = pipeline_create(ctx, "generic_mv", has_iq ? SPV_GEN_MV_REF : SPV_GEN_MV_REF_FAST)
	if m.qx_gptq > 0 do m.p_gptq = pipeline_create(ctx, "gptq_mv", SPV_GPTQ_MV)
	if m.qx_nq > 0 do m.p_nq = pipeline_create(ctx, "nanoquant_mv", SPV_NQ_MV)
	m.p_ops = pipeline_create(ctx, "generic_ops", SPV_GEN_OPS)
	m.p_attn = pipeline_create(ctx, "generic_attn", SPV_GEN_ATTN)
	if m.ext_attn do m.p_attn2 = pipeline_create(ctx, "generic_attn_v2", SPV_GEN_ATTN_V2)
	gen_gpu_make_pipes(m)
	gen_tune_init(m, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
	freeweights_pipeline(&m.fw, ctx)
	if !m.pp_stage do engram_maybe_init(&m.engram, ctx, path, m.n_embd, ubatch)
	m.work_cb = cmd_alloc(ctx)
	if hkv_ok do hkv_init(m)
	generic_reset(m)
	return true
}

generic_reset :: proc(m: ^GenModel) {
	if m.dory != nil {dory2_reset(m); return}
	if m.pp != nil do for st in m.pp.st[1:] do generic_reset(st)
	snap_invalidate(&m.snap)
	engram_reset(&m.engram)
	m.pos = 0
	hkv_reset(m)
	cb := m.work_cb
	cmd_begin(m.ctx, cb, true)
	vk.CmdFillBuffer(cb, m.acts.buf, 0, vk.DeviceSize(m.acts.size), 0)
	vk.CmdFillBuffer(cb, m.kvbuf.buf, 0, vk.DeviceSize(m.kvbuf.size), 0)
	cmd_end(cb)
	submit_wait(m.ctx, cb)
	for &L in m.layers {
		if !L.on_gpu {
			if len(L.h_k_cache) > 0 do slice.zero(L.h_k_cache)
			if len(L.h_v_cache) > 0 do slice.zero(L.h_v_cache)
			if len(L.h_sc_state) > 0 do slice.zero(L.h_sc_state)
		}
		if L.is_mla && len(L.mla.h_latent_kv) > 0 do slice.zero(L.mla.h_latent_kv)
		if L.is_gdn {
			if len(L.gdn.conv_buf) > 0 do slice.zero(L.gdn.conv_buf)
			if len(L.gdn.state) > 0 do slice.zero(L.gdn.state)
		}
	}
}

gen_mv :: proc(m: ^GenModel, cb: vk.CommandBuffer, W: GenMat, x_off, y_off, M: u32, mode: u32 = 0, scale: f32 = 1.0) {
	gen_mv_base(m, cb, W, x_off, y_off, M, mode, scale)
	if W.lora != 0 && mode != 1 do gen_lora_apply(m, cb, W, x_off, y_off, M, scale)
}

// y[t] += scale * B (A x[t]) for every adapter attached to W (lora.odin); x rows are K apart, y rows N apart.
gen_lora_apply :: proc(m: ^GenModel, cb: vk.CommandBuffer, W: GenMat, x_off, y_off, M: u32, scale: f32 = 1.0) {
	pairs := m.lora_mats[W.lora - 1]
	jobs := make([]LoraJob, len(pairs), context.temp_allocator)
	for p, i in pairs do jobs[i] = LoraJob{pair = p, x_off = x_off, x_stride = W.K, y_off = y_off, y_stride = W.N, mult = scale}
	lora_record(m.lora, cb, jobs, M)
}

// Attach the adapters' pairs for GGUF tensor `name` to W (dims must match the base projection).
gen_lora_attach :: proc(m: ^GenModel, W: ^GenMat, name: string) {
	if m.lora == nil || W.N == 0 do return
	found := lora_find(m.lora, name)
	if len(found) == 0 do return
	keep := make([dynamic]^LoraPair)
	for p in found {
		if p.K != W.K || p.N != W.N {
			fmt.eprintfln("lora: %s: adapter has K=%d N=%d, the model has K=%d N=%d; skipped", name, p.K, p.N, W.K, W.N)
			p.used = false
			continue
		}
		append(&keep, p)
	}
	if len(keep) == 0 {delete(keep); return}
	append(&m.lora_mats, keep[:])
	W.lora = i32(len(m.lora_mats))
}

gen_lora_attach_all :: proc(m: ^GenModel) {
	tn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}
	// layers evaluated on the CPU cannot take a GPU LoRA delta
	if !m.pp_stage && m.n_gpu < m.n_layer {
		n := 0
		for pr in m.lora.pairs {
			var_il := -1
			if strings.has_prefix(pr.base, "blk.") {
				rest := pr.base[4:]
				if d := strings.index_byte(rest, '.'); d > 0 {
					if v, ok := strconv.parse_int(rest[:d]); ok do var_il = v
				}
			}
			if var_il >= int(m.n_gpu) do n += 1
		}
		if n > 0 {
			fmt.eprintfln("error: --lora has %d tensor pairs for layers that run on the CPU (-ngl %d of %d layers); keep every layer on the GPU", n, m.n_gpu, m.n_layer)
			os.exit(1)
		}
	}
	for il in int(m.lay_lo) ..< int(m.lay_end) {
		L := &m.layers[il]
		if !L.on_gpu do continue
		if L.is_mla {
			if L.mla.gpu {
				mla := &L.mla
				if m.q_lora_rank > 0 {
					gen_lora_attach(m, &mla.q_a, tn(il, "attn_q_a.weight"))
					gen_lora_attach(m, &mla.q_b, tn(il, "attn_q_b.weight"))
				} else do gen_lora_attach(m, &mla.q_b, tn(il, "attn_q.weight"))
				gen_lora_attach(m, &mla.kv_a, tn(il, "attn_kv_a_mqa.weight"))
				gen_lora_attach(m, &mla.kv_b, tn(il, "attn_kv_b.weight"))
				gen_lora_attach(m, &mla.wo, tn(il, "attn_output.weight"))
			}
		} else if L.is_gdn {
			// Gated DeltaNet projections run on the host
		} else if !L.is_attn {
			gen_lora_attach(m, &L.in_proj, tn(il, "shortconv.in_proj.weight"))
			gen_lora_attach(m, &L.out_proj, tn(il, "shortconv.out_proj.weight"))
		} else {
			gen_lora_attach(m, &L.wq, tn(il, "attn_q.weight"))
			gen_lora_attach(m, &L.wk, tn(il, "attn_k.weight"))
			gen_lora_attach(m, &L.wv, tn(il, "attn_v.weight"))
			gen_lora_attach(m, &L.wo, tn(il, "attn_output.weight"))
			gen_lora_attach(m, &L.wgate, tn(il, "attn_gate.weight"))
		}
		if !L.is_moe {
			gen_lora_attach(m, &L.ffn_gate, tn(il, "ffn_gate.weight"))
			gen_lora_attach(m, &L.ffn_up, tn(il, "ffn_up.weight"))
			gen_lora_attach(m, &L.ffn_down, tn(il, "ffn_down.weight"))
		} else if L.moe_gpu {
			gen_lora_attach(m, &L.g_sh_gate, tn(il, "ffn_gate_shexp.weight"))
			gen_lora_attach(m, &L.g_sh_up, tn(il, "ffn_up_shexp.weight"))
			gen_lora_attach(m, &L.g_sh_down, tn(il, "ffn_down_shexp.weight"))
			gen_lora_attach(m, &L.g_sh_inp, tn(il, "ffn_gate_inp_shexp.weight"))
		}
	}
}

gen_mv_base :: proc(m: ^GenModel, cb: vk.CommandBuffer, W: GenMat, x_off, y_off, M: u32, mode: u32 = 0, scale: f32 = 1.0) {
	addr := m.w_bda + W.byte_off
	if W.eq != 0 { // Magnitude Elastic: embedding gather (mode 1) or the fused RHT256 + trellis matmul (RHT256 shared by consecutive matmuls on one input)
		Wa := W
		Wa.byte_off = addr
		if mode == 1 {
			gemm_elastic_embed(&m.gemm, cb, Wa, y_off, M, 0, scale)
		} else {
			if mode != 0 || scale != 1.0 do fmt.panicf("generic: Elastic matmul with mode %d / scale %v is not supported", mode, scale)
			gemm_elastic(&m.gemm, cb, Wa, x_off, y_off, M)
		}
		cmd_barrier(cb)
		return
	}
	if W.type == .GPTQ_4 || W.type == .NANOQUANT {
		qx_record(m, cb, W, addr, x_off, y_off, M, mode, scale)
		return
	}
	if W.mt12 != 0 {
		gemm_mt12_record(&m.gemm.mt12, cb, W, x_off, y_off, M)
		cmd_barrier(cb)
		return
	}
	if m.mat_hook != nil && mode == 0 && scale == 1.0 && W.host_w == nil && W.bias_off == 0xFFFFFFFF {
		a0 := buffer_address(m.ctx, m.acts)
		if m.mat_hook(m.mat_hook_data, cb, W, a0 + u64(x_off) * 4, a0 + u64(y_off) * 4, M) {
			cmd_barrier(cb)
			return
		}
	}
	if ((m.use_gemm && !(m.mx_exact && W.type == .MXFP4)) || (W.type == .MXFP4 && m.gemm.has_mxfp4 && !m.mx_exact)) && mode == 0 && scale == 1.0 && W.host_w == nil && W.bias_off == 0xFFFFFFFF {
		Wa := W
		Wa.byte_off = addr
		gemm_mat_prep(&m.gemm, cb, Wa, x_off, m.xq, m.xd, m.xs, M)
		gemm_mat(&m.gemm, cb, Wa, x_off, m.xq, m.xd, m.xs, y_off, M)
		cmd_barrier(cb)
		return
	}
	p, cfg := m.p_mv, GEN_TUNE_REF
	if mode != 1 do p, cfg = gen_tune_select(m, W, M)
	gen_mv_record(m.ctx, cb, p, cfg, addr, u32(W.type), W.N, W.K, x_off, y_off, M, mode, scale, W.bias_off, m.tune.split_off)
	cmd_barrier(cb)
}

// GPTQ_4 / NANOQUANT matmul: y[t] (+)= scale * W x[t] for M tokens.  Embedding lookups (mode 1) are not supported.
@(private = "file")
qx_record :: proc(m: ^GenModel, cb: vk.CommandBuffer, W: GenMat, addr: u64, x_off, y_off, M, mode: u32, scale: f32) {
	if mode == 1 do fmt.panicf("generic: %v token embeddings are not supported (keep token_embd in F16 / Q8_0)", W.type)
	qx_dispatch(m.ctx, cb, m.p_gptq, m.p_nq, W.type, addr, W.N, W.K, W.rank, x_off, y_off, m.qx_t, M, mode, scale, W.bias_off)
}

gen_rmsnorm :: proc(m: ^GenModel, cb: vk.CommandBuffer, x_off, y_off, w_off, D, M: u32, add_off: u32 = 0, post_add: bool = false, eps: f32 = -1) {
	e := eps > 0 ? eps : m.eps
	push := [12]u32{0, x_off, add_off, y_off, w_off, 0xFFFFFFFF, D, 0, 0, post_add ? 1 : 0, f32w(e), 0}
	cmd_dispatch(cb, m.ctx, m.p_ops, 1, M, 1, push[:])
	cmd_barrier(cb)
}

gen_add :: proc(m: ^GenModel, cb: vk.CommandBuffer, a_off, b_off, c_off, N: u32, scale: f32 = 1.0) {
	push := [12]u32{1, a_off, b_off, c_off, 0xFFFFFFFF, 0xFFFFFFFF, N, 0, 0, 0, f32w(scale), 0}
	cmd_dispatch(cb, m.ctx, m.p_ops, (N + 255) / 256, 1, 1, push[:])
	cmd_barrier(cb)
}

cpu_rmsnorm :: proc(x, y, w: []f32, D, M: int, eps: f32, add_x: []f32 = nil) {
	for t in 0 ..< M {
		xr := x[t * D:(t + 1) * D]
		yr := y[t * D:(t + 1) * D]
		ss: f64 = 0
		for v in xr do ss += f64(v) * f64(v)
		inv := f32(1.0 / math.sqrt(ss / f64(D) + f64(eps)))
		if len(add_x) > 0 {
			ar := add_x[t * D:(t + 1) * D]
			for i in 0 ..< D do yr[i] = ar[i] + xr[i] * inv * (len(w) > 0 ? w[i] : 1.0)
		} else {
			for i in 0 ..< D do yr[i] = xr[i] * inv * (len(w) > 0 ? w[i] : 1.0)
		}
	}
}

cpu_rope :: proc(buf: []f32, norm_w, rope_freqs: []f32, n_heads, hd, M, pos0: int, neox: bool, use_rope: bool, base, eps: f32, rot := 0) {
	rd := rot > 0 ? rot : hd // rotary dims (partial RoPE: the tail of the head passes through)
	half_d := rd / 2
	for t in 0 ..< M {
		pos := pos0 + t
		for h in 0 ..< n_heads {
			row := buf[(t * n_heads + h) * hd:(t * n_heads + h + 1) * hd]
			if len(norm_w) > 0 {
				ss: f64 = 0
				for v in row do ss += f64(v) * f64(v)
				inv := f32(1.0 / math.sqrt(ss / f64(hd) + f64(eps)))
				for i in 0 ..< hd do row[i] *= inv * norm_w[i]
			}
			if !use_rope do continue
			for i in 0 ..< half_d {
				freq := math.pow(f64(base), -f64(2 * i) / f64(rd))
				if len(rope_freqs) > 0 do freq /= f64(rope_freqs[i])
				ang := f64(pos) * freq
				cs := f32(math.cos(ang))
				sn := f32(math.sin(ang))
				i0 := neox ? i : (2 * i)
				i1 := neox ? (i + half_d) : (2 * i + 1)
				x0, x1 := row[i0], row[i1]
				row[i0] = x0 * cs - x1 * sn
				row[i1] = x0 * sn + x1 * cs
			}
		}
	}
}

cpu_mm :: proc(m: ^GenModel, W: GenMat, X, Y: []f32, M: u32) {
	if W.type >= .Elastic1 && W.type <= .Elastic8 do fmt.panicf("generic: Elastic (EQ1..EQ8) weights run on the GPU only; pass --eq-vram-fit / --eq-max-bits N or -ngl %d", m.n_layer)
	if qx_is_ext(W.type) do fmt.panicf("generic: %v weights run on the GPU only; pass -ngl %d (all layers) or omit -ngl for auto-fit", W.type, m.n_layer)
	bptr: [^]f32 = len(W.host_b) > 0 ? raw_data(W.host_b) : nil
	gen_cpu_matmul(u32(W.type), M, W.N, W.K, W.host_w, raw_data(X), bptr, raw_data(Y), m.cpu_threads)
}

@(private = "file")
gen_cpu_moe_ffn :: proc(m: ^GenModel, L: ^GenLayer, x_in, y_out: []f32, M: int) {
	D := int(m.n_embd)
	n_exp := int(m.n_expert)
	n_used := int(m.n_expert_used)
	// Router logits: [M, n_exp]
	cpu_mm(m, L.h_router, x_in, m.hrouter, u32(M))
	slice.zero(y_out[:M * D])

	scores := make([]f32, n_exp, context.temp_allocator)
	probs := make([]f32, n_exp, context.temp_allocator)
	top_idx := make([]int, n_used, context.temp_allocator)
	top_w := make([]f32, n_used, context.temp_allocator)

	for t in 0 ..< M {
		rrow := m.hrouter[t * n_exp:(t + 1) * n_exp]
		if m.quirks.moe_sigmoid {
			for e in 0 ..< n_exp do probs[e] = 1.0 / (1.0 + math.exp(-rrow[e]))
		} else {
			mx := rrow[0]
			for e in 1 ..< n_exp do if rrow[e] > mx do mx = rrow[e]
			se: f64 = 0
			for e in 0 ..< n_exp {probs[e] = math.exp(rrow[e] - mx); se += f64(probs[e])}
			inv := f32(1.0 / se)
			for e in 0 ..< n_exp do probs[e] *= inv
		}
		for e in 0 ..< n_exp do scores[e] = probs[e] + (len(L.h_exp_bias) > 0 ? L.h_exp_bias[e] : 0)

		// Top-K selection
		for k in 0 ..< n_used {
			best_e := -1
			best_s: f32 = -1e30
			for e in 0 ..< n_exp {
				if scores[e] > best_s {best_s = scores[e]; best_e = e}
			}
			top_idx[k] = best_e
			top_w[k] = probs[best_e]
			scores[best_e] = -1e30
		}
		if m.quirks.moe_norm_w {
			wsum: f32 = 0
			for w in top_w do wsum += w
			if wsum > 0 do for &w in top_w do w /= wsum
		}
		for &w in top_w do w *= m.quirks.moe_w_scale

		xt := x_in[t * D:(t + 1) * D]
		yt := y_out[t * D:(t + 1) * D]
		for k in 0 ..< n_used {
			e := top_idx[k]
			w := top_w[k]
			nff := int(L.h_exp_gate[e].N)
			cpu_mm(m, L.h_exp_gate[e], xt, m.hfg[:nff], 1)
			cpu_mm(m, L.h_exp_up[e], xt, m.hfu[:nff], 1)
			for i in 0 ..< nff {
				g := m.hfg[i]
				u := m.hfu[i]
				if L.clamp_exp > 0 {g = min(g, L.clamp_exp); u = clamp(u, -L.clamp_exp, L.clamp_exp)}
				act := m.quirks.use_geglu ? (0.5 * g * (1.0 + f32(math.tanh(0.7978845608 * f64(g + 0.044715 * g * g * g))))) : (g / (1.0 + math.exp(-g)))
				m.hfh[i] = act * u
			}
			cpu_mm(m, L.h_exp_down[e], m.hfh[:nff], m.heout[:D], 1)
			for i in 0 ..< D do yt[i] += w * m.heout[i]
		}

		// Optional shared expert
		if L.has_shexp {
			nff := int(L.h_shexp_gate.N)
			cpu_mm(m, L.h_shexp_gate, xt, m.hfg[:nff], 1)
			cpu_mm(m, L.h_shexp_up, xt, m.hfu[:nff], 1)
			for i in 0 ..< nff {
				g := m.hfg[i]
				u := m.hfu[i]
				if L.clamp_ffn > 0 {g = min(g, L.clamp_ffn); u = clamp(u, -L.clamp_ffn, L.clamp_ffn)}
				act := m.quirks.use_geglu ? (0.5 * g * (1.0 + f32(math.tanh(0.7978845608 * f64(g + 0.044715 * g * g * g))))) : (g / (1.0 + math.exp(-g)))
				m.hfh[i] = act * u
			}
			cpu_mm(m, L.h_shexp_down, m.hfh[:nff], m.heout[:D], 1)
			sh_w: f32 = 1.0
			if L.h_shexp_inp.N > 0 {
				sg: [1]f32
				cpu_mm(m, L.h_shexp_inp, xt, sg[:], 1)
				sh_w = 1.0 / (1.0 + math.exp(-sg[0]))
			}
			for i in 0 ..< D do yt[i] += sh_w * m.heout[i]
		}
	}
}

@(private = "file")
gen_cpu_layer :: proc(m: ^GenModel, il: int, M: int) {
	L := &m.layers[il]
	D := int(m.n_embd)
	cpu_rmsnorm(m.hx, m.hxn, L.h_attn_norm, D, M, m.eps)

	if L.is_mla {
		gen_cpu_mla_attn(m, &L.mla, m.hxn, m.hop, M)
	} else if L.is_gdn {
		gen_cpu_gdn_layer(m, &L.gdn, m.hxn, m.hop, M)
	} else if !L.is_attn {
		cpu_mm(m, L.in_proj, m.hxn, m.hbcx, u32(M))
		Lc := int(m.l_cache)
		T := Lc - 1
		for t in 0 ..< M {
			row := m.hbcx[t * 3 * D:(t + 1) * 3 * D]
			out := m.hmid[t * D:(t + 1) * D]
			for d in 0 ..< D {
				bx := row[d] * row[2 * D + d]
				st := L.h_sc_state[d * T:(d + 1) * T]
				cw := L.h_conv_w[d * Lc:(d + 1) * Lc]
				y := bx * cw[T]
				for k in 0 ..< T do y += st[k] * cw[k]
				for k in 0 ..< T - 1 do st[k] = st[k + 1]
				if T > 0 do st[T - 1] = bx
				out[d] = row[D + d] * y
			}
		}
		cpu_mm(m, L.out_proj, m.hmid, m.hop, u32(M))
	} else {
		cpu_mm(m, L.wq, m.hxn, m.hq, u32(M))
		cpu_mm(m, L.wk, m.hxn, m.hk, u32(M))
		cpu_mm(m, L.wv, m.hxn, m.hv, u32(M))
		if L.wgate.N > 0 do cpu_mm(m, L.wgate, m.hxn, m.hagate, u32(M))

		base := L.rope_base
		rf: []f32 = (L.is_swa && m.swa_window > 0) ? nil : m.h_rope_freqs
		nh, nkv, hd, hdv := int(L.n_head), int(L.n_kv), int(L.hd_k), int(L.hd_v)
		rot := m.ext_attn ? int(L.rot_dim) : 0
		cpu_rope(m.hq, L.h_q_norm, rf, nh, hd, M, int(m.pos), m.quirks.rope_neox, L.use_rope, base, m.eps, rot)
		cpu_rope(m.hk, L.h_k_norm, rf, nkv, hd, M, int(m.pos), m.quirks.rope_neox, L.use_rope, base, m.eps, rot)

		kv_row := nkv * hd
		kv_row_v := nkv * hdv
		kv_cap := int(L.kv_cap)
		for t in 0 ..< M {
			slot := (int(m.pos) + t) % kv_cap
			for i in 0 ..< kv_row do L.h_k_cache[slot * kv_row + i] = f16(m.hk[t * kv_row + i])
			for i in 0 ..< kv_row_v do L.h_v_cache[slot * kv_row_v + i] = f16(m.hv[t * kv_row_v + i])
		}

		scale := f32(1.0 / math.sqrt(f64(hd)))
		swa := L.is_swa ? int(m.swa_window) : 0
		acc := make([]f32, hdv, context.temp_allocator)
		for t in 0 ..< M {
			end_pos := m.quirks.is_bidirectional ? (int(m.pos) + M - 1) : (int(m.pos) + t)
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
					vrow := L.h_v_cache[slot * kv_row_v + kvh * hdv:slot * kv_row_v + (kvh + 1) * hdv]
					dot: f32 = 0
					for i in 0 ..< hd do dot += qrow[i] * f32(krow[i])
					sc := dot * scale
					if m.quirks.attn_softcap > 0 do sc = m.quirks.attn_softcap * f32(math.tanh(f64(sc / m.quirks.attn_softcap)))
					m_new := max(mv, sc)
					alpha := math.exp(mv - m_new)
					pv := math.exp(sc - m_new)
					lv = lv * alpha + pv
					mv = m_new
					for i in 0 ..< hdv do acc[i] = acc[i] * alpha + pv * f32(vrow[i])
				}
				if len(L.h_sinks) > 0 { // learnable attention sink: extra softmax logit, zero value
					sk := L.h_sinks[h]
					m_new := max(mv, sk)
					alpha := math.exp(mv - m_new)
					lv = lv * alpha + math.exp(sk - m_new)
					for i in 0 ..< hdv do acc[i] *= alpha
					mv = m_new
				}
				inv_l: f32 = lv > 0 ? 1.0 / lv : 0
				head_gate := L.wgate.N == L.n_head
				gate: f32 = head_gate ? (1.0 / (1.0 + math.exp(-m.hagate[t * nh + h]))) : 1.0
				orow := m.hmid[(t * nh + h) * hdv:(t * nh + h + 1) * hdv]
				if L.wgate.N == L.n_head * L.hd_v {
					grow := m.hagate[(t * nh + h) * hdv:(t * nh + h + 1) * hdv]
					for i in 0 ..< hdv do orow[i] = acc[i] * inv_l / (1.0 + math.exp(-grow[i]))
				} else {
					for i in 0 ..< hdv do orow[i] = acc[i] * inv_l * gate
				}
			}
		}
		cpu_mm(m, L.wo, m.hmid, m.hop, u32(M))
	}

	if len(L.h_post_attn_norm) > 0 {
		cpu_rmsnorm(m.hop, m.hx, L.h_post_attn_norm, D, M, m.quirks.post_norm_eps, m.hx)
	} else {
		for i in 0 ..< M * D do m.hx[i] += m.hop[i]
	}

	// FFN (dense or MoE)
	cpu_rmsnorm(m.hx, m.hxn, L.h_ffn_norm, D, M, m.eps)
	if L.is_moe {
		gen_cpu_moe_ffn(m, L, m.hxn, m.hop, M)
	} else {
		cpu_mm(m, L.ffn_gate, m.hxn, m.hfg, u32(M))
		cpu_mm(m, L.ffn_up, m.hxn, m.hfu, u32(M))
		nff := int(m.n_ff)
		for i in 0 ..< M * nff {
			g := m.hfg[i]
			u := m.hfu[i]
			if L.clamp_ffn > 0 {g = min(g, L.clamp_ffn); u = clamp(u, -L.clamp_ffn, L.clamp_ffn)}
			act := m.quirks.use_geglu ? (0.5 * g * (1.0 + f32(math.tanh(0.7978845608 * f64(g + 0.044715 * g * g * g))))) : (g / (1.0 + math.exp(-g)))
			m.hfh[i] = act * u
		}
		cpu_mm(m, L.ffn_down, m.hfh, m.hop, u32(M))
	}

	if len(L.h_post_ffn_norm) > 0 {
		cpu_rmsnorm(m.hop, m.hx, L.h_post_ffn_norm, D, M, m.quirks.post_norm_eps, m.hx)
	} else {
		for i in 0 ..< M * D do m.hx[i] += m.hop[i]
	}

	// Always-on freeweights orthogonal projection on CPU-resident layer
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

// Execute a forward pass over `toks` (1 .. ubatch tokens) at `m.pos`.
// Returns logits: if `all_logits` is true, [len(toks) * n_vocab], else [n_vocab] for the last token.
// `spans` (optional) replace the token-embedding rows of positions [span.pos, span.pos + n_toks) with
// precomputed continuous embeddings (multimodal); `tok_base` is the prompt index of toks[0].
generic_forward :: proc(m: ^GenModel, toks: []i32, all_logits: bool, spans: []MM_Embed_Span = nil, tok_base: int = 0) -> []f32 {
	if m.pp != nil do return gen_pp_forward(m, toks, all_logits, spans, tok_base)
	return generic_forward_stage(m, toks, all_logits, spans, tok_base)
}

// One stage's forward (the whole model when there is a single device).
generic_forward_stage :: proc(m: ^GenModel, toks: []i32, all_logits: bool, spans: []MM_Embed_Span = nil, tok_base: int = 0) -> []f32 {
	if m.dory != nil do return dory2_forward(m, toks, all_logits)
	if m.hkv != nil && !m.hkv.in_chunk {
		if len(spans) > 0 do fmt.eprintln("hkv: multimodal embedding spans are not supported with --horizon-kv; ignoring them")
		return hkv_forward(m, toks, all_logits)
	}
	M := u32(len(toks))
	assert(M >= 1 && M <= m.ubatch)
	pw := ([^]u32)(m.params.mapped)
	pw[0] = m.pos
	pw[1] = M
	pw[2] = m.pos + M
	pw[3] = 0
	pt := ([^]i32)(&pw[4])
	for tok, i in toks do pt[i] = tok
	if m.hkv != nil do hkv_write_slots(m, pt, int(M))

	c := m.ctx
	a := &m.act
	cb := m.work_cb
	if len(m.tap_layers) > 0 do vk_bind_buffers(c, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io}) // the DFlash 2 drafter rebinds the set
	cmd_begin(c, cb, true)

	// 1. Token embeddings -> a.x [M, n_embd] (with optional arch embed_scale / embd_norm)
	if m.pp_stage && !m.pp_embd {
		// pipeline stage > 0: the hidden state arrives through the host-visible staging buffer
		n_x := int(M * m.n_embd)
		copy(slice.reinterpret([]f32, m.io.mapped[:n_x * 4]), m.pp_in[:n_x])
		rg := vk.BufferCopy{srcOffset = 0, dstOffset = vk.DeviceSize(a.x * 4), size = vk.DeviceSize(n_x * 4)}
		vk.CmdCopyBuffer(cb, m.io.buf, m.acts.buf, 1, &rg)
		ub := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.SHADER_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &ub, 0, nil, 0, nil)
	} else {
	gen_mv(m, cb, m.tok_embd, 0, a.x, M, mode = 1, scale = m.quirks.embed_scale)
	if m.quirks.embd_norm {
		gen_rmsnorm(m, cb, a.x, a.x, 0xFFFFFFFF, m.n_embd, M)
	}
	}
	// 1b. Multimodal: overwrite placeholder rows of a.x with the encoder embeddings (staged via the host io buffer,
	// then copied on-GPU; layers on GPU or CPU/hybrid both read a.x afterwards).
	if len(spans) > 0 {
		D := int(m.n_embd)
		io_f := slice.reinterpret([]f32, m.io.mapped[:int(M) * D * 4])
		barriered := false
		for sp in spans {
			lo := max(sp.pos, tok_base)
			hi := min(sp.pos + sp.n_toks, tok_base + int(M))
			if lo >= hi || len(sp.embeds) < (hi - sp.pos) * D do continue
			if !barriered {cmd_barrier(cb); barriered = true}
			copy(io_f[(lo - tok_base) * D:(hi - tok_base) * D], sp.embeds[(lo - sp.pos) * D:(hi - sp.pos) * D])
			rg := vk.BufferCopy{
				srcOffset = vk.DeviceSize((lo - tok_base) * D * 4),
				dstOffset = vk.DeviceSize((int(a.x) + (lo - tok_base) * D) * 4),
				size      = vk.DeviceSize((hi - lo) * D * 4),
			}
			vk.CmdCopyBuffer(cb, m.io.buf, m.acts.buf, 1, &rg)
		}
		if barriered do cmd_barrier(cb)
	}

	// 2a. GPU-resident layers [0 .. n_gpu - 1]
	engram_prepare(&m.engram, toks)
	for il in int(m.lay_lo) ..< int(m.lay_end) {
		if m.engram.enabled && il == m.engram.inj_layer do engram_record_dump(&m.engram, cb, a.x, M, 0)
		L := &m.layers[il]
		for tl, ti in m.tap_layers {
			if tl != il do continue
			regs: [256]vk.BufferCopy
			tap_w := u32(len(m.tap_layers)) * m.n_embd
			for t in 0 ..< M {
				regs[t] = vk.BufferCopy{
					srcOffset = vk.DeviceSize((a.x + t * m.n_embd) * 4),
					dstOffset = vk.DeviceSize((t * tap_w + u32(ti) * m.n_embd) * 4),
					size      = vk.DeviceSize(m.n_embd * 4),
				}
			}
			vk.CmdCopyBuffer(cb, m.acts.buf, m.tap_buf.buf, M, &regs[0])
			cmd_barrier(cb)
		}
		gen_rmsnorm(m, cb, a.x, a.xn, L.attn_norm, m.n_embd, M)

		if L.is_mla && L.mla.gpu {
			gen_gpu_mla(m, cb, L, M)
		} else if L.is_mla || L.is_gdn {
			// Run MLA or Gated DeltaNet on CPU (1 tiny M*n_embd transfer round-trip)
			xbytes := vk.DeviceSize(M * m.n_embd * 4)
			rd := vk.BufferCopy{srcOffset = vk.DeviceSize(a.xn * 4), dstOffset = 0, size = xbytes}
			vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &rd)
			hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
			vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
			cmd_end(cb)
			submit_wait(c, cb)

			n_x := int(M * m.n_embd)
			copy(m.hxn[:n_x], slice.reinterpret([]f32, m.io.mapped[:n_x * 4]))
			if L.is_mla do gen_cpu_mla_attn(m, &L.mla, m.hxn, m.hop, int(M))
			else do gen_cpu_gdn_layer(m, &L.gdn, m.hxn, m.hop, int(M))
			copy(slice.reinterpret([]f32, m.io.mapped[:n_x * 4]), m.hop[:n_x])

			cmd_begin(c, cb, true)
			ru := vk.BufferCopy{srcOffset = 0, dstOffset = vk.DeviceSize(a.op_out * 4), size = xbytes}
			vk.CmdCopyBuffer(cb, m.io.buf, m.acts.buf, 1, &ru)
			ub := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.SHADER_READ}}
			vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &ub, 0, nil, 0, nil)
		} else if !L.is_attn {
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

			base := L.rope_base
			rf := (L.is_swa && m.swa_window > 0) ? u32(0xFFFFFFFF) : m.rope_freqs
			rflags := (m.quirks.rope_neox ? u32(1) : u32(0)) | (!L.use_rope ? u32(2) : u32(0))
			rot_c: u32 = 0
			if m.ext_attn {rflags |= 16; rot_c = L.rot_dim} // bit 4: c_off = rotary dims (partial RoPE)
			pq := [12]u32{4, a.q, 0, rot_c, L.q_norm, rf, L.n_head, 0, L.hd_k, rflags, f32w(base), f32w(m.eps)}
			cmd_dispatch(cb, c, m.p_ops, L.n_head, M, 1, pq[:])
			pk := [12]u32{4, a.k, 0, rot_c, L.k_norm, rf, L.n_kv, 0, L.hd_k, rflags, f32w(base), f32w(m.eps)}
			cmd_dispatch(cb, c, m.p_ops, L.n_kv, M, 1, pk[:])
			cmd_barrier(cb)

			if m.ext_attn {
				pkv := [12]u32{9, a.k, a.v, L.k_off, L.v_off, 0xFFFFFFFF, L.n_kv * L.hd_k, L.n_kv * L.hd_v, L.kv_cap, 0, 0, 0}
				cmd_dispatch(cb, c, m.p_ops, (max(L.n_kv * L.hd_k, L.n_kv * L.hd_v) + 255) / 256, M, 1, pkv[:])
			} else {
				pkv := [12]u32{5, a.k, a.v, L.k_off, L.v_off, 0xFFFFFFFF, L.n_kv * L.hd_k, 0, L.kv_cap, L.hkv_on ? 1 : 0, 0, 0}
				cmd_dispatch(cb, c, m.p_ops, (L.n_kv * L.hd_k + 255) / 256, M, 1, pkv[:])
			}
			cmd_barrier(cb)

			head_gate := L.wgate.N == L.n_head
			if L.hkv_on {
				hkv_record_attn(m, cb, L, M, head_gate)
			} else {
			swa_arg := (L.is_swa ? m.swa_window : 0) | (m.quirks.is_bidirectional ? u32(0x80000000) : 0)
			if m.ext_attn {
				pa := [16]u32{
					a.q, L.n_head * L.hd_k, L.k_off, L.v_off, a.mid,
					head_gate ? a.agate : 0xFFFFFFFF, L.n_head,
					L.n_head, L.n_kv, L.hd_k, L.kv_cap, swa_arg,
					f32w(1.0 / math.sqrt(f32(L.hd_k))), f32w(m.quirks.attn_softcap),
					L.hd_v, L.sinks,
				}
				cmd_dispatch(cb, c, m.p_attn2, L.n_head, M, 1, pa[:])
			} else {
			pa := [14]u32{
				a.q, m.n_head * m.hd, L.k_off, L.v_off, a.mid,
				head_gate ? a.agate : 0xFFFFFFFF, m.n_head,
				m.n_head, m.n_kv, m.hd, L.kv_cap, swa_arg,
				f32w(1.0 / math.sqrt(f32(m.hd))), f32w(m.quirks.attn_softcap),
			}
			cmd_dispatch(cb, c, m.p_attn, m.n_head, M, 1, pa[:])
			}
			cmd_barrier(cb)
			}
			if L.wgate.N == L.n_head * L.hd_v {
				pg := [12]u32{7, a.mid, a.agate, a.mid, 0xFFFFFFFF, 0xFFFFFFFF, M * L.n_head * L.hd_v, 0, 0, 0, 0, 0}
				cmd_dispatch(cb, c, m.p_ops, (M * L.n_head * L.hd_v + 255) / 256, 1, 1, pg[:])
				cmd_barrier(cb)
			}
			gen_mv(m, cb, L.wo, a.mid, a.op_out, M)
		}

		// Post-attention residual (optional post_attn_norm)
		if L.post_attn_norm != 0xFFFFFFFF {
			gen_rmsnorm(m, cb, a.op_out, a.x, L.post_attn_norm, m.n_embd, M, add_off = a.x, post_add = true, eps = m.quirks.post_norm_eps)
		} else {
			gen_add(m, cb, a.x, a.op_out, a.x, M * m.n_embd)
		}

		// FFN (GPU dense, or RAM-offloaded MoE)
		gen_rmsnorm(m, cb, a.x, a.xn, L.ffn_norm, m.n_embd, M)
		if L.is_moe && L.moe_gpu {
			gen_gpu_moe(m, cb, L, M)
		} else if L.is_moe && L.moe_cache && gen_ecache_layer(m, cb, L, M) {
			// routed experts evaluated on the GPU from the hot-expert cache (cb was re-begun inside)
		} else if L.is_moe {
			xbytes := vk.DeviceSize(M * m.n_embd * 4)
			rd := vk.BufferCopy{srcOffset = vk.DeviceSize(a.xn * 4), dstOffset = 0, size = xbytes}
			vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &rd)
			hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
			vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
			cmd_end(cb)
			submit_wait(c, cb)

			n_x := int(M * m.n_embd)
			copy(m.hxn[:n_x], slice.reinterpret([]f32, m.io.mapped[:n_x * 4]))
			gen_cpu_moe_ffn(m, L, m.hxn, m.hop, int(M))
			copy(slice.reinterpret([]f32, m.io.mapped[:n_x * 4]), m.hop[:n_x])

			cmd_begin(c, cb, true)
			ru := vk.BufferCopy{srcOffset = 0, dstOffset = vk.DeviceSize(a.op_out * 4), size = xbytes}
			vk.CmdCopyBuffer(cb, m.io.buf, m.acts.buf, 1, &ru)
			ub := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.SHADER_READ}}
			vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &ub, 0, nil, 0, nil)
		} else {
			gen_mv(m, cb, L.ffn_gate, a.xn, a.fgate, M)
			gen_mv(m, cb, L.ffn_up, a.xn, a.fup, M)
			pact := [12]u32{m.quirks.use_geglu ? 3 : 2, a.fgate, a.fup, a.fh, 0xFFFFFFFF, 0xFFFFFFFF, m.n_ff, 0, 0, L.clamp_ffn > 0 ? 16 : 0, f32w(L.clamp_ffn), 0}
			cmd_dispatch(cb, c, m.p_ops, (m.n_ff + 255) / 256, M, 1, pact[:])
			cmd_barrier(cb)
			gen_mv(m, cb, L.ffn_down, a.fh, a.op_out, M)
		}

		if L.post_ffn_norm != 0xFFFFFFFF {
			gen_rmsnorm(m, cb, a.op_out, a.x, L.post_ffn_norm, m.n_embd, M, add_off = a.x, post_add = true, eps = m.quirks.post_norm_eps)
		} else {
			gen_add(m, cb, a.x, a.op_out, a.x, M * m.n_embd)
		}

		// Always-on freeweights orthogonal projection (0 dispatches if no map loaded)
		freeweights_apply(&m.fw, cb, c, il, a.x, m.n_embd, M)
		if m.cap_on {
			cmd_barrier(cb)
			rg := vk.BufferCopy{
				srcOffset = vk.DeviceSize((int(a.x) + int(M - 1) * int(m.n_embd)) * 4),
				dstOffset = vk.DeviceSize(il * int(m.n_embd) * 4),
				size      = vk.DeviceSize(m.n_embd * 4),
			}
			vk.CmdCopyBuffer(cb, m.acts.buf, m.cap.buf, 1, &rg)
		}
		if m.engram.enabled && il == m.engram.inj_layer {
			engram_record_dump(&m.engram, cb, a.x, M, 1)
			engram_record_inject(&m.engram, cb, a.x, M)
		}
	}

	// 2b. CPU-offloaded dense layers [n_gpu .. n_layer - 1] (only 1 PCIe round-trip per step!)
	if m.n_gpu < m.n_layer {
		xbytes := vk.DeviceSize(M * m.n_embd * 4)
		r_down := vk.BufferCopy{srcOffset = vk.DeviceSize(a.x * 4), dstOffset = 0, size = xbytes}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &r_down)
		hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
		cmd_end(cb)
		submit_wait(c, cb)

		n_x := int(M * m.n_embd)
		copy(m.hx[:n_x], slice.reinterpret([]f32, m.io.mapped[:n_x * 4]))
		for il in int(m.n_gpu) ..< int(m.n_layer) {
			gen_cpu_layer(m, il, int(M))
			if m.cap_on {
				D := int(m.n_embd)
				copy(slice.reinterpret([]f32, m.cap.mapped[:int(m.n_layer) * D * 4])[il * D:(il + 1) * D], m.hx[(int(M) - 1) * D:int(M) * D])
			}
		}
		copy(slice.reinterpret([]f32, m.io.mapped[:n_x * 4]), m.hx[:n_x])

		cmd_begin(c, cb, true)
		r_up := vk.BufferCopy{srcOffset = 0, dstOffset = vk.DeviceSize(a.x * 4), size = xbytes}
		vk.CmdCopyBuffer(cb, m.io.buf, m.acts.buf, 1, &r_up)
		ub := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.SHADER_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &ub, 0, nil, 0, nil)
	}

	// 2c. Pipeline stage without the lm_head: hand the hidden state to the next stage through the staging buffer
	if m.pp_stage && !m.pp_tail {
		n_x := int(M * m.n_embd)
		cmd_barrier(cb)
		rg := vk.BufferCopy{srcOffset = vk.DeviceSize(a.x * 4), dstOffset = 0, size = vk.DeviceSize(n_x * 4)}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &rg)
		hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
		cmd_end(cb)
		submit_wait(c, cb)
		m.pos += M
		return slice.reinterpret([]f32, m.io.mapped[:n_x * 4])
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
	engram_flush_dump(&m.engram, M)
	m.pos += M
	n_out := int(all_logits ? M * m.n_vocab : m.n_vocab)
	out := slice.reinterpret([]f32, m.io.mapped[:n_out * 4])
	if m.quirks.logit_scale != 1.0 {
		ls := m.quirks.logit_scale
		for &v in out do v *= ls
	}
	if m.quirks.final_softcap > 0 {
		cap := m.quirks.final_softcap
		for &v in out do v = cap * f32(math.tanh(f64(v / cap)))
	}
	return out
}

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
	gen_save_state_one(m, restore)
	if m.pp != nil do for st in m.pp.st[1:] do gen_save_state_one(st, restore)
}

@(private = "file")
gen_save_state_one :: proc(m: ^GenModel, restore: bool) {
	if m.l_cache <= 1 do return
	sz := vk.DeviceSize(m.n_embd * (m.l_cache - 1) * 4)
	cb := m.work_cb
	cmd_begin(m.ctx, cb, true)
	any_sc := false
	for &L in m.layers {
		if L.is_attn do continue
		if L.on_gpu {
			any_sc = true
			src := restore ? L.state_bak : L.state_off
			dst := restore ? L.state_off : L.state_bak
			r := vk.BufferCopy{srcOffset = vk.DeviceSize(src) * 4, dstOffset = vk.DeviceSize(dst) * 4, size = sz}
			vk.CmdCopyBuffer(cb, m.acts.buf, m.acts.buf, 1, &r)
		} else {
			if restore do copy(L.h_sc_state, L.h_sc_bak)
			else do copy(L.h_sc_bak, L.h_sc_state)
		}
	}
	cmd_end(cb)
	if any_sc do submit_wait(m.ctx, cb)
}

// ---------------------------------------------------------------------------------------------------------------------
// Multi-GPU layer-split (pipeline parallel).  One GenModel (= one stage) per device; stage s computes the contiguous layer
// range [bounds[s], bounds[s+1]).  The first stage embeds, the last stage runs the output norm + lm_head, and only the
// [M, n_embd] f32 hidden state crosses a stage boundary (device -> host-visible staging -> next device).
// The single-device path never touches any of this: `m.pp` stays nil.
// ---------------------------------------------------------------------------------------------------------------------

// Layer boundaries (len N + 1) for N devices; weights default to each device's VRAM.
gen_pp_plan :: proc(n_layer: int, devs: []^VkCtx, weights: []f32) -> []int {
	n := len(devs)
	w := make([]f64, n, context.temp_allocator)
	tot: f64 = 0
	for i in 0 ..< n {
		w[i] = len(weights) == n ? f64(weights[i]) : f64(vk_vram_bytes(devs[i]))
		tot += w[i]
	}
	b := make([]int, n + 1)
	cum: f64 = 0
	for i in 1 ..< n {
		cum += w[i - 1]
		v := int(math.round(f64(n_layer) * cum / tot))
		b[i] = clamp(v, b[i - 1] + 1, n_layer - (n - i))
	}
	b[n] = n_layer
	return b
}

gen_load_any :: proc(m: ^GenModel, ctx: ^VkCtx, path: string, n_ctx: u32, ubatch: u32, gpu_layers: int = -1, threads: int = 0) -> bool {
	if len(gen_pp_devs) > 1 && gen_pp_devs[0] == ctx do return generic_load_pp(m, gen_pp_devs[:], path, n_ctx, ubatch, gpu_layers, threads)
	return generic_load(m, ctx, path, n_ctx, ubatch, gpu_layers, threads)
}

generic_load_pp :: proc(m: ^GenModel, devs: []^VkCtx, path: string, n_ctx: u32, ubatch: u32, gpu_layers: int, threads: int) -> bool {
	N := len(devs)
	g, ok := gguf_open(path)
	if !ok do return false
	arch := "?"
	if v, has := g.kv["general.architecture"]; has do arch = strings.clone(v.(string), context.temp_allocator)
	n_layer := int(gguf_u(&g, fmt.tprintf("%s.block_count", arch)))
	gguf_close(&g)
	switch {
	case arch == "dory2":    fmt.eprintln("generic: --devices (layer-split) does not support arch dory2"); return false
	case n_layer < N:        fmt.eprintfln("generic: --devices needs at least one layer per device (%d layers, %d devices)", n_layer, N); return false
	case m.mat_hook != nil:  fmt.eprintln("generic: --devices does not support a matmul hook backend"); return false
	case hkv_req.enabled:    fmt.eprintln("generic: --devices does not support --horizon-kv"); return false
	}
	for d in devs[1:] {
		if d.props.vendorID != devs[0].props.vendorID || d.props.driverVersion != devs[0].props.driverVersion {
			fmt.eprintln("generic: --devices needs devices of one vendor / driver (device-level entry points are shared)")
			return false
		}
	}
	if gpu_layers >= 0 do fmt.eprintln("generic: -ngl is ignored with --devices (all layers live on the GPUs)")
	bounds := gen_pp_plan(n_layer, devs, gen_tensor_split[:])
	defer delete(bounds)

	st := make([]^GenModel, N)
	st[0] = m
	for s in 0 ..< N {
		sm := m
		if s > 0 {
			sm = new(GenModel)
			sm.use_gemm, sm.ubatch_cap, sm.acts_bda = m.use_gemm, m.ubatch_cap, m.acts_bda
			st[s] = sm
		}
		sm.pp_stage = true
		sm.pp_embd = s == 0
		sm.pp_tail = s == N - 1
		sm.lay_lo, sm.lay_end = u32(bounds[s]), u32(bounds[s + 1])
		fmt.eprintfln("generic: stage %d/%d on %s: layers [%d, %d)%s%s", s, N, devs[s].device_name, bounds[s], bounds[s + 1], sm.pp_embd ? " +embed" : "", sm.pp_tail ? " +lm_head" : "")
		if !generic_load(sm, devs[s], path, n_ctx, ubatch, -1, threads) {
			for x in st[1:s] do if x != nil {generic_destroy(x); free(x)}
			if s > 0 do generic_destroy(m)
			delete(st)
			return false
		}
	}
	m.pp = new(GenPP)
	m.pp.st = st
	return true
}

@(private = "file")
gen_pp_forward :: proc(m: ^GenModel, toks: []i32, all_logits: bool, spans: []MM_Embed_Span, tok_base: int) -> []f32 {
	pos0 := m.pos // callers roll `m.pos` back for speculative verify; every stage follows the head
	x := generic_forward_stage(m, toks, false, spans, tok_base)
	for st in m.pp.st[1:] {
		st.pos = pos0
		st.pp_in = x
		x = generic_forward_stage(st, toks, all_logits)
	}
	return x
}

// DFlash 2 taps: copy the pre-layer residual of each tap layer (all GPU-resident) into m.tap_buf [t][ti][n_embd].
generic_enable_taps :: proc(m: ^GenModel, tap_layers: []int) -> bool {
	assert(m.ubatch <= 256, "generic taps: ubatch must be <= 256")
	for tl in tap_layers {
		if tl < 0 || tl >= int(m.n_layer) || !m.layers[tl].on_gpu {
			fmt.eprintfln("generic: DFlash 2 tap layer %d is not a GPU-resident layer", tl)
			return false
		}
	}
	m.tap_layers = tap_layers
	if len(tap_layers) > 0 do m.tap_buf = buffer_create(m.ctx, int(m.ubatch) * len(tap_layers) * int(m.n_embd) * 4, .Device)
	return true
}

generic_destroy :: proc(m: ^GenModel) {
	if m.dory != nil {dory2_destroy(m); return}
	if m.pp != nil {
		for st in m.pp.st[1:] {generic_destroy(st); free(st)}
		delete(m.pp.st)
		free(m.pp)
		m.pp = nil
	}
	snap_destroy(m.ctx, &m.snap)
	generic_batch_destroy(m)
	hkv_destroy(m)
	engram_destroy(&m.engram)
	gen_tune_destroy(m)
	gen_ecache_destroy(m)
	gen_gpu_destroy(m)
	if m.lora != nil {lora_destroy(m.lora); m.lora = nil}
	gemm_mt12_destroy(&m.gemm.mt12)
	buffer_destroy(m.ctx, &m.weights)
	buffer_destroy(m.ctx, &m.acts)
	buffer_destroy(m.ctx, &m.kvbuf)
	buffer_destroy(m.ctx, &m.params)
	buffer_destroy(m.ctx, &m.io)
	if m.cap.size > 0 do buffer_destroy(m.ctx, &m.cap)
	if m.tap_buf.size > 0 do buffer_destroy(m.ctx, &m.tap_buf)
	if m.n_gpu < m.n_layer || m.n_expert > 0 || m.has_mla || m.has_gdn do gguf_close(&m.gguf)
}

generic_parse_prompt :: proc(a: Args) -> [dynamic]i32 {
	return gen_parse_prompt(a)
}

// Run --generic on `prompt` for `n_gen` greedy steps, returning reference tokens, reference logits [n_gen * V],
// and generic decode t/s, then freeing all generic VRAM so a specialized arch can load cleanly on the same GPU.
generic_verify_ref :: proc(ctx: ^VkCtx, a: Args, prompt: []i32, n_gen: int) -> (ref_toks: []i32, ref_logits: []f32, gen_tps: f64, n_vocab: int, ok: bool) {
	n_ctx := a.n_ctx > 0 ? a.n_ctx : max(len(prompt) + n_gen + 16, 512)
	m: GenModel
	if !gen_load_any(&m, ctx, a.model, u32(n_ctx), u32(a.ubatch), a.gpu_layers, a.threads) do return
	defer generic_destroy(&m)

	V := int(m.n_vocab)
	logits: []f32
	for off := 0; off < len(prompt); off += int(m.ubatch) {
		end := min(off + int(m.ubatch), len(prompt))
		logits = generic_forward(&m, prompt[off:end], false)
	}
	ref_toks = make([]i32, n_gen)
	ref_logits = make([]f32, n_gen * V)
	copy(ref_logits[:V], logits[:V])
	tok := i32(gen_argmax(logits[:V]))
	ref_toks[0] = tok

	t0 := time.tick_now()
	for step in 1 ..< n_gen {
		tk := [1]i32{tok}
		logits = generic_forward(&m, tk[:], false)
		copy(ref_logits[step * V:(step + 1) * V], logits[:V])
		tok = i32(gen_argmax(logits[:V]))
		ref_toks[step] = tok
	}
	dt := time.duration_seconds(time.tick_since(t0))
	gen_tps = n_gen > 1 && dt > 0 ? f64(n_gen - 1) / dt : 0
	return ref_toks, ref_logits, gen_tps, V, true
}

generic_prefill_embeds :: proc(g: ^GenModel, toks: []i32, spans: []MM_Embed_Span) -> i32 {
	logits: []f32
	for off := 0; off < len(toks); off += int(g.ubatch) {
		end := min(off + int(g.ubatch), len(toks))
		logits = generic_forward(g, toks[off:end], false, spans, off)
	}
	return i32(gen_argmax(logits))
}

// /v1/embeddings backend: residual stream of the last token (or every token) after layer `layer` (< 0: the last layer).
// The capture hook records only a forward's last row, so all_tokens runs one forward per token. The capture buffer is
// allocated on first use; the result lives in the temp allocator. The caller resets the backend afterwards.
generic_prefill_hidden :: proc(m: ^GenModel, toks: []i32, layer: int, all_tokens: bool) -> (hidden: []f32, n_toks: int, ok: bool) {
	n := len(toks)
	if n == 0 || layer >= int(m.n_layer) || m.pp != nil do return
	il := layer < 0 ? int(m.n_layer) - 1 : layer
	D := int(m.n_embd)
	if m.cap.size == 0 do m.cap = buffer_create(m.ctx, int(m.n_layer) * D * 4, .Host)
	m.cap_on = true
	defer m.cap_on = false
	cap := (cast([^]f32)m.cap.mapped)[:int(m.n_layer) * D]
	rows := all_tokens ? n : 1
	out := make([]f32, rows * D, context.temp_allocator)
	if all_tokens {
		for i in 0 ..< n {
			_ = generic_forward(m, toks[i:i + 1], false)
			copy(out[i * D:][:D], cap[il * D:][:D])
		}
	} else {
		for off := 0; off < n; off += int(m.ubatch) do _ = generic_forward(m, toks[off:min(off + int(m.ubatch), n)], false)
		copy(out, cap[il * D:][:D])
	}
	return out, rows, true
}

cmd_generic_serve :: proc(ctx: ^VkCtx, a: Args, mm: ServeMM = {}) {
	tok: Tokenizer
	if !tokenizer_load(&tok, a.model) do return
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : 4096)
	m: GenModel
	if !gen_load_any(&m, ctx, a.model, n_ctx, u32(a.ubatch), a.gpu_layers, a.threads) do return
	be := ServeBackend{
		userdata = &m,
		reset    = proc(ud: rawptr) {generic_reset((^GenModel)(ud))},
		prefill  = proc(ud: rawptr, toks: []i32) -> i32 {
			gm := (^GenModel)(ud)
			logits: []f32
			for off := 0; off < len(toks); off += int(gm.ubatch) {
				end := min(off + int(gm.ubatch), len(toks))
				logits = generic_forward(gm, toks[off:end], false)
			}
			return i32(gen_argmax(logits))
		},
		prefill_embeds = proc(ud: rawptr, toks: []i32, spans: []MM_Embed_Span) -> i32 {
			return generic_prefill_embeds((^GenModel)(ud), toks, spans)
		},
		decode   = proc(ud: rawptr, id: i32) -> i32 {
			gm := (^GenModel)(ud)
			tk := [1]i32{id}
			return i32(gen_argmax(generic_forward(gm, tk[:], false)))
		},
		prefill_logits = proc(ud: rawptr, toks: []i32) -> []f32 {
			gm := (^GenModel)(ud)
			logits: []f32
			for off := 0; off < len(toks); off += int(gm.ubatch) {
				end := min(off + int(gm.ubatch), len(toks))
				logits = generic_forward(gm, toks[off:end], false)
			}
			return logits
		},
		decode_logits = proc(ud: rawptr, id: i32) -> []f32 {
			tk := [1]i32{id}
			return generic_forward((^GenModel)(ud), tk[:], false)
		},
		prefill_embeds_logits = proc(ud: rawptr, toks: []i32, spans: []MM_Embed_Span) -> []f32 {
			gm := (^GenModel)(ud)
			logits: []f32
			for off := 0; off < len(toks); off += int(gm.ubatch) {
				end := min(off + int(gm.ubatch), len(toks))
				logits = generic_forward(gm, toks[off:end], false, spans, off)
			}
			return logits
		},
		mm = mm,
		n_embd = int(m.n_embd),
		n_layer = int(m.n_layer),
		prefill_hidden = proc(ud: rawptr, toks: []i32, layer: int, all_tokens: bool) -> ([]f32, int, bool) {
			return generic_prefill_hidden((^GenModel)(ud), toks, layer, all_tokens)
		},
	}
	// Prefix-cache hooks: pure-attention models rewind (rewind itself refuses ring-wrapped / unsupported states at runtime),
	// short-conv hybrids checkpoint right after prompt prefill.
	if generic_snap_supported(&m) {
		if generic_is_recurrent(&m) {
			be.snap_save = proc(ud: rawptr) -> bool {return generic_snap_save((^GenModel)(ud))}
			be.snap_restore = proc(ud: rawptr) -> bool {return generic_snap_restore((^GenModel)(ud))}
		} else {
			be.rewind = proc(ud: rawptr, new_pos: int) -> bool {return generic_rewind((^GenModel)(ud), new_pos)}
		}
	}
	if m.hkv == nil && m.pp == nil { // snapshots / shared-prefix batching need the full per-position KV
		be.kv_save = generic_kv_save
		be.kv_load = generic_kv_load
		be.kv_fp = generic_kv_fingerprint(&m)
	}
	// --parallel N: shared-prefix multi-agent batch hooks (dense / ShortConv models fully on the GPU)
	if serve_parallel > 1 && m.hkv == nil && m.pp == nil && generic_batch_init(&m, u32(serve_parallel), u32(min(int(n_ctx), 1024))) {
		be.batch_max = serve_parallel
		be.batch_prefill_prefix = proc(ud: rawptr, prefix: []i32) -> bool {return generic_batch_prefill_prefix((^GenModel)(ud), prefix)}
		be.batch_step = proc(ud: rawptr, toks: []i32, out: []f32) -> bool {return generic_batch_step((^GenModel)(ud), toks, out)}
		be.batch_reset = proc(ud: rawptr) {generic_batch_reset_tails((^GenModel)(ud))}
	}
	serve_run(&tok, be, a.model, a.host, a.port, int(n_ctx), a.alias)
}

cmd_generic_gen :: proc(ctx: ^VkCtx, a: Args) {
	prompt := gen_parse_prompt(a)
	defer delete(prompt)
	n_ctx := a.n_ctx > 0 ? a.n_ctx : max(len(prompt) + a.n_gen + 16, 512)
	m: GenModel
	if !gen_load_any(&m, ctx, a.model, u32(n_ctx), u32(a.ubatch), a.gpu_layers, a.threads) do return

	t_pf := time.now()
	logits: []f32
	for off := 0; off < len(prompt); off += int(m.ubatch) {
		end := min(off + int(m.ubatch), len(prompt))
		logits = generic_forward(&m, prompt[off:end], false)
	}
	pf_ms := time.duration_milliseconds(time.since(t_pf))

	// GOJO_GEN_LOGDUMP=<file>: raw f32 logits of the prefill token and of every plain decode step (parity checks)
	dump_path := os.get_env("GOJO_GEN_LOGDUMP", context.temp_allocator)
	dump: [dynamic]u8
	defer delete(dump)
	dump_add :: proc(d: ^[dynamic]u8, lg: []f32) {append(d, ..slice.reinterpret([]u8, lg))}
	if dump_path != "" do dump_add(&dump, logits)
	tok := i32(gen_argmax(logits))
	hist := make([dynamic]i32, 0, len(prompt) + a.n_gen)
	defer delete(hist)
	append(&hist, ..prompt[:])
	append(&hist, tok)
	gen_toks := make([dynamic]i32, 0, a.n_gen)
	defer delete(gen_toks)
	append(&gen_toks, tok)

	n_draft_prop, n_draft_acc: int
	max_draft := (m.dory != nil || m.hkv != nil) ? 0 : min(a.draft, int(m.ubatch) - 1) // dory2: recurrent state has no rollback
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
			if dump_path != "" do dump_add(&dump, lg)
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
	if dump_path != "" do _ = os.write_entire_file(dump_path, dump[:])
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
	if !gen_load_any(&m, ctx, a.model, u32(n_ctx), u32(min(a.ubatch, n_ctx)), a.gpu_layers, a.threads) do return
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
