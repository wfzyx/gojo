package gojo_models

// LFM2-MoE (LFM2.5-24B-A2B) with routed experts offloaded to host RAM.
//
// Memory tiers:
//   * VRAM: every dense weight (conv/attention operators, the 2 leading dense FFNs, routers, embedding/LM head),
//     KV cache, activations, and an expert cache of fixed-size slots holding a hot subset of the experts.
//   * pinned host RAM: every expert, repacked, one allocation per MoE layer. The CPU computes experts from it,
//     and the cache is filled from it by DMA.
// Per decode step the GPU routes each MoE layer, posts the selection to a host mailbox, computes the experts that
// are resident in the cache, and only at the very end of the layer (moe_combine) waits for the CPU's share.
//
// GSQ-RCO mixed-precision GGUFs (any of Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q4_0, Q8_0, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS):
//   * The all-Q4_0 / Q6_K-embedding layout above stays the fast path (repacked weights, fused shaders, zero change).
//   * Dense weights: if any dense projection is not Q4_0 (or the embedding is not Q6_K) the whole dense stack keeps its
//     raw GGUF bytes in <= 2 GiB BDA VRAM chunks and runs through core.gemm_mat (m2_record_decode_gen), reusing the
//     router / expert / combine shaders and the generic ops (rmsnorm, add, swiglu, short conv).
//   * Experts: a MoE layer whose gate/up/down are not all Q4_0 keeps raw GGUF rows in pinned host RAM (any type per
//     tensor) and is computed entirely by the CPU workers (cpu/lfm2moe_cpu.c raw mode); it never enters the GPU cache.
//   * Either of those disables batched prefill (it relies on repacked Q4_0 tiles): prompts go through the decode graph.

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:time"
import vk "vendor:vulkan"
import "core:strings"
import core "../core"

foreign import moecpu "../../build/liblfm2moe_cpu.a"

Moe_Cpu_Cfg :: struct {
	nlayers, ne, K, F:                              i32,
	io:                                             [^]u32,
	resp_io:                                        [^]u32,
	req_base, req_stride, resp_base, resp_stride:   u32,
	exp_ptr:                                        [^][^]u8,
	tbl:                                            [^]u64,
	gu_d, dn_qs, dn_d:                              u32,
	nthreads:                                       i32,
	cpus:                                           [^]i32,
	lay:                                            [^]u32, // [nlayers * 6]: raw, gate_ty, up_ty, dn_ty, up_off, dn_off (nil: all repacked Q4_0)
}

@(default_calling_convention = "c")
foreign moecpu {
	moe_cpu_start :: proc(cfg: ^Moe_Cpu_Cfg) -> i32 ---
	moe_cpu_go :: proc(seq: u32) ---
	moe_cpu_wait :: proc(seq: u32) ---
	moe_cpu_stop :: proc() ---
	moe_cpu_stats :: proc(experts, layers, ns: ^u64) ---
	moe_cpu_stats_reset :: proc() ---
	moe_cpu_phases :: proc(ph: ^[5]u64) ---
}

M2_EMBD :: 2048
M2_HEAD :: 32
M2_KV :: 8
M2_HD :: 64
M2_QKV :: M2_EMBD + 2 * M2_KV * M2_HD // 3072
M2_NE :: 64
M2_TOPK :: 4
M2_FE :: 1536 // expert FFN width
M2_ATT_SPLITS :: 16
M2_SEL :: 128 // per-layer router scratch (f32 units): logits[64], ids[4], w[4], ncpu, counter
MB_STRIDE :: 2112 // mailbox record (u32 units): header 16 + vector 2048 + pad
TBL_BYTE :: 32768 // address table position inside the params buffer
RESP_BYTE :: 65536 // CPU -> GPU response records inside the params buffer

// repacked expert record (bytes): [gate;up] qs | [gate;up] d | down qs | down d
EXP_GU_D :: 2 * M2_FE * (M2_EMBD / 32) * 16
EXP_DN_QS :: EXP_GU_D + 2 * M2_FE * (M2_EMBD / 32) * 2
EXP_DN_D :: EXP_DN_QS + M2_EMBD * (M2_FE / 32) * 16
EXP_BYTES :: EXP_DN_D + M2_EMBD * (M2_FE / 32) * 2

M2Layer :: struct {
	is_attn, is_moe:   bool,
	li:                u32, // MoE layer index
	attn_norm, ffn_norm: u32,
	in_proj, out_proj: core.Q4Mat,
	// raw-GGUF dense weights (MoeModel.dense_gen): GPU addresses of the original tensor bytes, any quant type
	g_in, g_out, g_q, g_k, g_v, g_wo, g_gate, g_up, g_down: core.GenMat,
	conv_w:            u32,
	qkv, wo:           core.Q4Mat,
	q_norm, k_norm:    u32,
	gateup, down:      core.Q4Mat, // dense FFN
	n_ff:              u32,
	router_w, router_b: u32,
	k_off, v_off, cap: u32,
	state_off:         u32,
	sel_off:           u32,
}

M2Shaders :: struct {
	conv_in_first, conv_in, qkv_first, qkv, copy, dense_gateup, dense_down, head, embed: core.Pipeline,
	attn, attn_comb, router, exp_gateup, exp_down, combine: core.Pipeline,
	g_mv, g_ops: core.Pipeline, // dense_gen: embedding gather (generic_mv) and generic ops (norm / add / swiglu / short conv)
}

M2Act :: struct {
	res:     [2]u32,
	op_out, mid, qkv, part, ffn_h, ffn_out, xn, moe_h, ypart, logits, scratch: u32,
	gxn, gbcx, gfg, gfu, gfh, gxq, gxd, gxs: u32, // dense_gen scratch (normed x, in_proj out, gate/up/hidden, Q8_1 activations)
	total:   u32,
}

MoeModel :: struct {
	ctx:          ^core.VkCtx,
	gguf:         core.GGUF_File,
	n_layer:      int,
	n_moe:        int,
	layers:       []M2Layer,
	tok_embd:     core.Q6Mat,
	g_embd:       core.GenMat,    // dense_gen: raw token_embd (embedding lookup + tied LM head), any quant type
	dense_gen:    bool,           // dense stack runs on raw GGUF weights through core.gemm_mat
	force_decode: bool,           // no batched prefill (dense_gen or any raw-expert layer)
	gemm:         core.GemmCtx,
	w_chunks:     [dynamic]core.Buffer, // dense_gen: <= 2 GiB BDA VRAM chunks of raw tensors
	exp_raw:      []bool,         // per MoE layer: experts kept as raw GGUF rows (CPU only)
	exp_rec:      []int,          // per MoE layer: expert record bytes (EXP_BYTES for repacked Q4_0)
	lay:          []u32,          // per MoE layer CPU record description (see Moe_Cpu_Cfg.lay)
	output_norm:  u32,
	eps:          f32,
	rope_base:    f32,
	n_ctx:        u32,
	weights, acts, kvbuf, params, io: core.Buffer,
	snap: core.SnapBuf, // serve prefix checkpoint: short-conv state of every conv layer
	act:          M2Act,
	sh:           M2Shaders,
	// expert tiers
	store:        []core.Buffer,  // per MoE layer: 64 expert records, pinned host memory
	exp_host:     [][^]u8,   // [n_moe * 64] host address of each record
	tbl:          []u64,     // [n_moe * 64] host mirror of the GPU address table (0 = CPU)
	tbl_gpu:      [^]u64,    // the GPU table (inside params)
	cache:        []core.Buffer,  // VRAM chunks of slots
	slot_addr:    []u64,
	slot_owner:   []i32,     // li * 64 + e, or -1
	n_slots:      int,
	cpu_threads:  int,
	step:         u32,
	decode_cb, work_cb: vk.CommandBuffer,
	pos:          u32,
	bias_host:    []f32,     // [n_moe * 64] router selection bias (initial placement prior)
	counts:       []u64,     // [n_moe * 64] routing counts (profile)
	lookups, hits: u64,      // expert selections seen by moe_decode / how many were resident
	// adaptive cache (decayed usage scores, background DMA into spare slots)
	score:        []f32,     // [n_moe * 64]
	slot_of:      []i32,     // [n_moe * 64] slot index or -1
	spare:        [dynamic]int,
	pending:      [dynamic]Swap,
	xfer_cb:      vk.CommandBuffer,
	xfer_fence:   vk.Fence,
	xfer_sem:     vk.Semaphore, // timeline: value = copy batches submitted
	xfer_value:   u64,
	xfer_busy:    bool,
	wait_value:   u64,       // decode submissions wait for this value (published copies: memory dependency)
	swaps:        u64,
	adapt:        bool,
	decay, margin: f32,
	pf:           M2Batch,   // batched prefill
	xfer_bw:      f64,       // measured host -> VRAM expert copy rate (bytes/s)
	step_s:       f64,       // decode step wall time (moving average)
}

Swap :: struct {
	w:      i32, // expert being brought in (li * 64 + e)
	slot:   int, // spare slot it is copied into
	victim: i32, // expert evicted when the copy is published (-1: none)
}

@(private = "file")
fail :: proc(msg: string, args: ..any) -> bool {
	fmt.eprintfln(msg, ..args)
	return false
}

// True when the dense stack cannot use the repacked Q4_0 / Q6_K fast path.
@(private = "file")
m2_dense_needs_generic :: proc(m: ^MoeModel) -> bool {
	g := &m.gguf
	chk :: proc(g: ^core.GGUF_File, il: int, s: string) -> bool {
		t := core.gen_opt_t(g, fmt.tprintf("blk.%d.%s", il, s))
		return t != nil && t.type != .Q4_0
	}
	if core.gguf_tensor(g, "token_embd.weight").type != .Q6_K do return true
	for il in 0 ..< m.n_layer {
		L := &m.layers[il]
		if L.is_attn {
			for s in ([4]string{"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"}) do if chk(g, il, s) do return true
		} else {
			for s in ([2]string{"shortconv.in_proj.weight", "shortconv.out_proj.weight"}) do if chk(g, il, s) do return true
		}
		if !L.is_moe {
			for s in ([3]string{"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) do if chk(g, il, s) do return true
		}
	}
	return false
}

// dense_gen: upload the raw bytes of every dense projection (and token_embd) into <= 2 GiB BDA VRAM chunks.
@(private = "file")
m2_pack_raw :: proc(m: ^MoeModel, up: ^core.Uploader) -> int {
	g := &m.gguf
	n :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}
	Item :: struct {
		dst: ^core.GenMat,
		t:   ^core.GGUF_Tensor,
		off: int,
	}
	items := make([dynamic]Item, 0, 3 + m.n_layer * 5)
	defer delete(items)
	add :: proc(items: ^[dynamic]Item, g: ^core.GGUF_File, dst: ^core.GenMat, name: string) {
		append(items, Item{dst, core.gguf_tensor(g, name), 0})
	}
	add(&items, g, &m.g_embd, "token_embd.weight")
	for il in 0 ..< m.n_layer {
		L := &m.layers[il]
		if L.is_attn {
			add(&items, g, &L.g_q, n(il, "attn_q.weight"))
			add(&items, g, &L.g_k, n(il, "attn_k.weight"))
			add(&items, g, &L.g_v, n(il, "attn_v.weight"))
			add(&items, g, &L.g_wo, n(il, "attn_output.weight"))
		} else {
			add(&items, g, &L.g_in, n(il, "shortconv.in_proj.weight"))
			add(&items, g, &L.g_out, n(il, "shortconv.out_proj.weight"))
		}
		if !L.is_moe {
			add(&items, g, &L.g_gate, n(il, "ffn_gate.weight"))
			add(&items, g, &L.g_up, n(il, "ffn_up.weight"))
			add(&items, g, &L.g_down, n(il, "ffn_down.weight"))
		}
	}
	MAX_CHUNK :: 2 << 30
	total := 0
	i := 0
	for i < len(items) {
		j := i
		sz := 0
		for j < len(items) {
			nb := core.align_up(len(items[j].t.data), 256)
			if j > i && sz + nb > MAX_CHUNK do break
			items[j].off = sz
			sz += nb
			j += 1
		}
		buf := core.buffer_create(m.ctx, max(sz, 256), .Device, bda = true)
		bda := core.buffer_address(m.ctx, buf)
		append(&m.w_chunks, buf)
		chunk_ptr := &m.w_chunks[len(m.w_chunks) - 1]
		for k in i ..< j {
			t := items[k].t
			items[k].dst^ = core.GenMat{
				type = t.type,
				K = u32(t.dims[0]),
				N = u32(t.dims[1]),
				byte_off = bda + u64(items[k].off),
				bias_off = 0xFFFFFFFF,
			}
			for o := 0; o < len(t.data); o += 32 << 20 {
				nb := min(32 << 20, len(t.data) - o)
				dst := core.uploader_alloc(m.ctx, up, chunk_ptr, items[k].off + o, nb)
				copy(dst, t.data[o:][:nb])
			}
		}
		core.uploader_flush(m.ctx, up)
		total += sz
		i = j
	}
	return total
}

@(private = "file")
m2_load_dense :: proc(m: ^MoeModel, p: ^core.Packer, dry: bool) {
	g := &m.gguf
	T :: proc(g: ^core.GGUF_File, name: string) -> ^core.GGUF_Tensor {return core.gguf_tensor(g, name)}
	n :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}
	gen := m.dense_gen // projections stay raw (m2_pack_raw); only the f32 tensors are packed here
	m.output_norm = core.pk_f32(p, T(g, "token_embd_norm.weight"), dry)
	for il in 0 ..< m.n_layer {
		L := &m.layers[il]
		L.attn_norm = core.pk_f32(p, T(g, n(il, "attn_norm.weight")), dry)
		L.ffn_norm = core.pk_f32(p, T(g, n(il, "ffn_norm.weight")), dry)
		if L.is_attn {
			L.q_norm = core.pk_f32(p, T(g, n(il, "attn_q_norm.weight")), dry)
			L.k_norm = core.pk_f32(p, T(g, n(il, "attn_k_norm.weight")), dry)
			if !gen {
				L.qkv = core.pk_q4(p, {T(g, n(il, "attn_q.weight")), T(g, n(il, "attn_k.weight")), T(g, n(il, "attn_v.weight"))}, dry)
				L.wo = core.pk_q4(p, {T(g, n(il, "attn_output.weight"))}, dry)
			}
		} else {
			L.conv_w = core.pk_f32(p, T(g, n(il, "shortconv.conv.weight")), dry)
			if !gen {
				L.in_proj = core.pk_q4(p, {T(g, n(il, "shortconv.in_proj.weight"))}, dry)
				L.out_proj = core.pk_q4(p, {T(g, n(il, "shortconv.out_proj.weight"))}, dry)
			}
		}
		if L.is_moe {
			L.router_w = core.pk_f32(p, T(g, n(il, "ffn_gate_inp.weight")), dry)
			L.router_b = core.pk_f32(p, T(g, n(il, "exp_probs_b.bias")), dry)
		} else if gen {
			L.n_ff = u32(T(g, n(il, "ffn_down.weight")).dims[0])
		} else {
			L.gateup = core.pk_q4(p, {T(g, n(il, "ffn_gate.weight")), T(g, n(il, "ffn_up.weight"))}, dry)
			L.down = core.pk_q4(p, {T(g, n(il, "ffn_down.weight"))}, dry)
			L.n_ff = L.down.K
		}
		if !dry do core.uploader_flush(m.ctx, &p.up)
	}
	if !gen do m.tok_embd = core.pk_q6(p, T(g, "token_embd.weight"), dry)
}

// Row types the CPU workers can decode (gsq_dequant_row in cpu/lfm2moe_cpu.c) with `k` elements per row.
@(private = "file")
m2_cpu_type_ok :: proc(t: core.GGML_Type, k: int) -> bool {
	#partial switch t {
	case .F32, .F16, .BF16, .Q4_0, .Q8_0, .IQ4_NL, .Q2_K, .Q3_K, .Q4_K, .Q5_K, .Q6_K, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S, .IQ4_XS:
		e, _ := core.ggml_block_size(t)
		return k % e == 0
	}
	return false
}

@(private = "file")
m2_row_bytes :: proc(t: core.GGML_Type, k: int) -> int {
	e, b := core.ggml_block_size(t)
	return k / e * b
}

// Per MoE layer: the three expert tensors, whether they stay raw GGUF rows (any type but all-Q4_0), and the record size.
@(private = "file")
m2_expert_plan :: proc(m: ^MoeModel, il: int) -> (gate, up, down: ^core.GGUF_Tensor, raw: bool, rec: int, ok: bool) {
	g := &m.gguf
	gate = core.gguf_tensor(g, fmt.tprintf("blk.%d.ffn_gate_exps.weight", il))
	up = core.gguf_tensor(g, fmt.tprintf("blk.%d.ffn_up_exps.weight", il))
	down = core.gguf_tensor(g, fmt.tprintf("blk.%d.ffn_down_exps.weight", il))
	if gate.dims[0] != M2_EMBD || gate.dims[1] != M2_FE || gate.dims[2] != M2_NE do return gate, up, down, false, 0, fail("%s: unexpected shape", gate.name)
	if up.dims[0] != M2_EMBD || up.dims[1] != M2_FE || up.dims[2] != M2_NE do return gate, up, down, false, 0, fail("%s: unexpected shape", up.name)
	if down.dims[0] != M2_FE || down.dims[1] != M2_EMBD || down.dims[2] != M2_NE do return gate, up, down, false, 0, fail("%s: unexpected shape", down.name)
	raw = gate.type != .Q4_0 || up.type != .Q4_0 || down.type != .Q4_0
	if !raw do return gate, up, down, false, EXP_BYTES, true
	if !m2_cpu_type_ok(gate.type, M2_EMBD) || !m2_cpu_type_ok(up.type, M2_EMBD) || !m2_cpu_type_ok(down.type, M2_FE) {
		return gate, up, down, true, 0, fail("blk.%d experts: unsupported quant types gate=%v up=%v down=%v", il, gate.type, up.type, down.type)
	}
	pg := M2_FE * m2_row_bytes(gate.type, M2_EMBD)
	pu := M2_FE * m2_row_bytes(up.type, M2_EMBD)
	pd := M2_EMBD * m2_row_bytes(down.type, M2_FE)
	if len(gate.data) != M2_NE * pg || len(up.data) != M2_NE * pu || len(down.data) != M2_NE * pd {
		return gate, up, down, true, 0, fail("blk.%d experts: tensor sizes do not match their types", il)
	}
	return gate, up, down, true, pg + pu + pd, true
}

// Copy one MoE layer's experts from the GGUF straight into its pinned host allocation: repacked Q4_0 records
// (GPU-cacheable) or, for raw layers, [gate rows][up rows][down rows] per expert in the original GGUF row layout.
@(private = "file")
m2_load_experts :: proc(m: ^MoeModel, il: int, dst: [^]u8) {
	gate, up, down, raw, rec_bytes, _ := m2_expert_plan(m, il)
	if raw {
		pg, pu, pd := len(gate.data) / M2_NE, len(up.data) / M2_NE, len(down.data) / M2_NE
		for e in 0 ..< M2_NE {
			rec := dst[e * rec_bytes:]
			mem.copy(&rec[0], &gate.data[e * pg], pg)
			mem.copy(&rec[pg], &up.data[e * pu], pu)
			mem.copy(&rec[pg + pu], &down.data[e * pd], pd)
		}
		return
	}
	rp :: proc(src: []u8, rows, nb: int, qs: [^]u8, d: [^]u8) {
		for r in 0 ..< rows {
			for b in 0 ..< nb {
				s := src[(r * nb + b) * 18:]
				mem.copy(&d[(r * nb + b) * 2], &s[0], 2)
				mem.copy(&qs[(r * nb + b) * 16], &s[2], 16)
			}
		}
	}
	nbk := M2_EMBD / 32
	nbf := M2_FE / 32
	per_gu := M2_FE * nbk * 18
	per_dn := M2_EMBD * nbf * 18
	for e in 0 ..< M2_NE {
		rec := dst[e * EXP_BYTES:]
		rp(gate.data[e * per_gu:][:per_gu], M2_FE, nbk, rec, rec[EXP_GU_D:])
		rp(up.data[e * per_gu:][:per_gu], M2_FE, nbk, rec[M2_FE * nbk * 16:], rec[EXP_GU_D + M2_FE * nbk * 2:])
		rp(down.data[e * per_dn:][:per_dn], M2_EMBD, nbf, rec[EXP_DN_QS:], rec[EXP_DN_D:])
	}
}

moe_load :: proc(m: ^MoeModel, ctx: ^core.VkCtx, path: string, n_ctx: u32, cache_mib: int, cpu_threads: int, ubatch: u32 = 512) -> bool {
	m.ctx = ctx
	ok: bool
	m.gguf, ok = core.gguf_open(path)
	if !ok do return false
	g := &m.gguf
	arch := g.kv["general.architecture"].(string)
	if arch != "lfm2moe" do return fail("unsupported architecture %s", arch)
	if core.gguf_u(g, "lfm2moe.embedding_length") != M2_EMBD do return fail("unexpected embedding length")
	if core.gguf_u(g, "lfm2moe.expert_count") != M2_NE || core.gguf_u(g, "lfm2moe.expert_used_count") != M2_TOPK do return fail("unexpected expert config")
	if core.gguf_u(g, "lfm2moe.expert_feed_forward_length") != M2_FE do return fail("unexpected expert width")
	if core.gguf_u(g, "lfm2moe.shortconv.l_cache") != 3 do return fail("unexpected conv length")
	if core.gguf_u(g, "lfm2moe.expert_gating_func") != 2 do return fail("expected sigmoid gating")
	m.n_layer = int(core.gguf_u(g, "lfm2moe.block_count"))
	m.eps = f32(core.gguf_f(g, "lfm2moe.attention.layer_norm_rms_epsilon"))
	m.rope_base = f32(core.gguf_f(g, "lfm2moe.rope.freq_base"))
	n_dense := int(core.gguf_u(g, "lfm2moe.leading_dense_block_count"))
	kvh := core.gguf_arr(g, "lfm2moe.attention.head_count_kv")
	m.layers = make([]M2Layer, m.n_layer)
	for il in 0 ..< m.n_layer {
		L := &m.layers[il]
		L.is_attn = core.gv_int(kvh[il]) != 0
		L.is_moe = il >= n_dense
		if L.is_moe {L.li = u32(m.n_moe); m.n_moe += 1}
	}
	m.n_ctx = n_ctx
	m.cpu_threads = cpu_threads

	// dense weights -> VRAM: repacked Q4_0 / Q6_K fast path, or raw GGUF bytes + core.gemm_mat for mixed-quant GGUFs
	m.dense_gen = m2_dense_needs_generic(m)
	if m.dense_gen {
		if core.gguf_tensor(g, "token_embd.weight").dims[1] != N_VOCAB do return fail("unexpected vocabulary size")
		fmt.eprintln("lfm2moe: non-Q4_0 dense weights -> raw GGUF projections via core.gemm_mat")
	}
	p := core.Packer{ctx = ctx, dst = &m.weights}
	m2_load_dense(m, &p, true)
	wsize := core.align_up(p.off, 256)
	m.weights = core.buffer_create(ctx, wsize, .Device)
	t0 := time.now()
	p.off = 0
	core.uploader_init(ctx, &p.up, 64 << 20)
	m2_load_dense(m, &p, false)
	raw_bytes := 0
	if m.dense_gen do raw_bytes = m2_pack_raw(m, &p.up)
	core.uploader_destroy(ctx, &p.up)
	wsize += raw_bytes

	// experts -> pinned host memory, one allocation per MoE layer
	m.store = make([]core.Buffer, m.n_moe)
	m.exp_host = make([][^]u8, m.n_moe * M2_NE)
	m.tbl = make([]u64, m.n_moe * M2_NE)
	m.exp_raw = make([]bool, m.n_moe)
	m.exp_rec = make([]int, m.n_moe)
	m.lay = make([]u32, m.n_moe * 6)
	expert_bytes := 0
	n_raw := 0
	for il in 0 ..< m.n_layer {
		L := m.layers[il]
		if !L.is_moe do continue
		gate, up, down, raw, rec_bytes, ok := m2_expert_plan(m, il)
		if !ok do return false
		li := int(L.li)
		m.exp_raw[li] = raw
		m.exp_rec[li] = rec_bytes
		if raw {
			n_raw += 1
			pg, pu := len(gate.data) / M2_NE, len(up.data) / M2_NE
			m.lay[li * 6 + 0] = 1
			m.lay[li * 6 + 1] = u32(gate.type)
			m.lay[li * 6 + 2] = u32(up.type)
			m.lay[li * 6 + 3] = u32(down.type)
			m.lay[li * 6 + 4] = u32(pg)
			m.lay[li * 6 + 5] = u32(pg + pu)
		}
		m.store[li] = core.buffer_create(ctx, M2_NE * rec_bytes, .Host, true, true)
		base := m.store[li].mapped
		m2_load_experts(m, il, base)
		for e in 0 ..< M2_NE do m.exp_host[li * M2_NE + e] = base[e * rec_bytes:]
		expert_bytes += M2_NE * rec_bytes
	}
	m.force_decode = m.dense_gen || n_raw > 0
	if n_raw > 0 do fmt.eprintfln("lfm2moe: %d/%d MoE layers keep raw GGUF experts (CPU only, not cached in VRAM)", n_raw, m.n_moe)
	if m.force_decode do fmt.eprintln("lfm2moe: mixed-quant model: prompts run through the decode graph (no batched prefill)")
	m.bias_host = make([]f32, m.n_moe * M2_NE)
	m.counts = make([]u64, m.n_moe * M2_NE)
	for il in 0 ..< m.n_layer {
		L := m.layers[il]
		if !L.is_moe do continue
		t := core.gguf_tensor(g, fmt.tprintf("blk.%d.exp_probs_b.bias", il))
		mem.copy(&m.bias_host[int(L.li) * M2_NE], raw_data(t.data), M2_NE * 4)
	}
	core.gguf_close(&m.gguf)
	fmt.eprintfln("weights: %.1f MiB dense in VRAM, %.1f MiB of experts in pinned RAM, loaded in %.2fs",
		f64(wsize) / (1 << 20), f64(expert_bytes) / (1 << 20), time.duration_seconds(time.since(t0)))

	// KV cache (f16): full-context attention layers
	kvo: u32 = 0
	for &L in m.layers {
		if !L.is_attn do continue
		L.cap = n_ctx
		L.k_off = kvo; kvo += n_ctx * M2_KV * M2_HD
		L.v_off = kvo; kvo += n_ctx * M2_KV * M2_HD
	}
	m.kvbuf = core.buffer_create(ctx, int(kvo) * 2, .Device)

	// activations (f32 units)
	a := &m.act
	o: u32 = 0
	A :: proc(o: ^u32, n: u32) -> u32 {r := o^; o^ += (n + 63) &~ 63; return r}
	a.res[0] = A(&o, M2_EMBD)
	a.res[1] = A(&o, M2_EMBD)
	a.op_out = A(&o, M2_EMBD)
	a.mid = A(&o, M2_EMBD)
	a.qkv = A(&o, M2_QKV)
	a.part = A(&o, M2_HEAD * M2_ATT_SPLITS * 68)
	max_ff: u32 = 0
	for L in m.layers do max_ff = max(max_ff, L.n_ff)
	a.ffn_h = A(&o, max(max_ff, 1))
	a.ffn_out = A(&o, M2_EMBD)
	a.xn = A(&o, M2_EMBD)
	a.moe_h = A(&o, M2_TOPK * M2_FE)
	a.ypart = A(&o, M2_TOPK * M2_EMBD)
	a.logits = A(&o, N_VOCAB)
	a.scratch = A(&o, M2_EMBD)
	if m.dense_gen {
		a.gxn = A(&o, M2_EMBD)
		a.gbcx = A(&o, 3 * M2_EMBD)
		a.gfg = A(&o, max(max_ff, 1))
		a.gfu = A(&o, max(max_ff, 1))
		a.gfh = A(&o, max(max_ff, 1))
		max_k := max(max_ff, M2_EMBD)
		a.gxq = A(&o, max_k / 4)
		a.gxd = A(&o, max_k / 32)
		a.gxs = A(&o, max_k / 32)
	}
	for &L in m.layers {
		if !L.is_attn do L.state_off = A(&o, M2_EMBD * 2)
		if L.is_moe do L.sel_off = A(&o, M2_SEL)
	}
	m2_batch_layout(m, &o, ubatch)
	a.total = o
	m.acts = core.buffer_create(ctx, int(o) * 4, .Device)
	ptbl_byte := RESP_BYTE + m.n_moe * MB_STRIDE * 4 // 8-aligned
	m.pf.ptbl = u32(ptbl_byte / 8)
	m.params = core.buffer_create(ctx, ptbl_byte + m.n_moe * M2_NE * 8, .Device_Host_Mb)
	m.tbl_gpu = ([^]u64)(&m.params.mapped[TBL_BYTE])
	m.pf.io_cnt = u32(N_VOCAB + m.n_moe * MB_STRIDE)
	m.io = core.buffer_create(ctx, (N_VOCAB + m.n_moe * MB_STRIDE + m.n_moe * 128) * 4, .Host_Mb)
	core.vk_bind_buffers(ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
	m.work_cb = core.cmd_alloc(ctx)

	// expert cache in VRAM
	m.adapt = os.get_env("GOJO_NOADAPT", context.temp_allocator) == ""
	m.decay, m.margin = 0.99, 0.5
	if v := os.get_env("GOJO_DECAY", context.temp_allocator); v != "" do m.decay = f32(strconv.parse_f64(v) or_else 0.99)
	if v := os.get_env("GOJO_MARGIN", context.temp_allocator); v != "" do m.margin = f32(strconv.parse_f64(v) or_else 0.5)
	if v := os.get_env("GOJO_SPARE", context.temp_allocator); v != "" do MOE_SPARE = core.atoi(v)
	{
		cbai := vk.CommandBufferAllocateInfo{sType = .COMMAND_BUFFER_ALLOCATE_INFO, commandPool = ctx.xfer_pool, level = .PRIMARY, commandBufferCount = 1}
		_ = vk.AllocateCommandBuffers(ctx.device, &cbai, &m.xfer_cb)
		fci := vk.FenceCreateInfo{sType = .FENCE_CREATE_INFO}
		_ = vk.CreateFence(ctx.device, &fci, nil, &m.xfer_fence)
		sti := vk.SemaphoreTypeCreateInfo{sType = .SEMAPHORE_TYPE_CREATE_INFO, semaphoreType = .TIMELINE, initialValue = 0}
		sci := vk.SemaphoreCreateInfo{sType = .SEMAPHORE_CREATE_INFO, pNext = &sti}
		_ = vk.CreateSemaphore(ctx.device, &sci, nil, &m.xfer_sem)
	}
	m2_batch_stage(m)
	if !moe_cache_init(m, cache_mib) do return false

	m2_pipelines(m)
	m2_batch_pipelines(m)
	m.decode_cb = core.cmd_alloc(ctx)
	m2_record_decode(m, m.decode_cb)
	moe_reset(m)

	// CPU workers: one per physical core (the first SMT sibling of each core, from sysfs; numbering differs
	// between machines: 0-1 are siblings on the laptop, 0 and 12 on the tower)
	cpus: []i32
	{
		firsts := make([dynamic]i32, context.temp_allocator)
		for c in 0 ..< 256 {
			data, err := os.read_entire_file_from_path(fmt.tprintf("/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c), context.temp_allocator)
			if err != nil do break
			first: i32 = 0
			for ch in data {
				if ch < '0' || ch > '9' do break
				first = first * 10 + i32(ch - '0')
			}
			if first == i32(c) do append(&firsts, first)
		}
		nt := cpu_threads > 0 ? cpu_threads : max(len(firsts), 1)
		cpus = make([]i32, nt)
		for i in 0 ..< nt do cpus[i] = i < len(firsts) ? firsts[i] : i32(i)
		m.cpu_threads = nt
		fmt.eprintfln("CPU workers pinned to cpus %v", cpus)
	}
	cfg := Moe_Cpu_Cfg {
		nlayers = i32(m.n_moe), ne = M2_NE, K = M2_EMBD, F = M2_FE,
		io = ([^]u32)(m.io.mapped),
		req_base = N_VOCAB, req_stride = MB_STRIDE,
		resp_io = ([^]u32)(m.params.mapped), resp_base = RESP_BYTE / 4, resp_stride = MB_STRIDE,
		exp_ptr = raw_data(m.exp_host), tbl = raw_data(m.tbl),
		gu_d = EXP_GU_D, dn_qs = EXP_DN_QS, dn_d = EXP_DN_D,
		nthreads = i32(len(cpus)), cpus = raw_data(cpus),
		lay = raw_data(m.lay),
	}
	if r := moe_cpu_start(&cfg); r != 0 do return fail("moe_cpu_start failed: %d", r)
	return true
}

moe_destroy :: proc(m: ^MoeModel) {
	core.snap_destroy(m.ctx, &m.snap)
	moe_cpu_stop()
	for &ch in m.w_chunks do core.buffer_destroy(m.ctx, &ch)
	delete(m.w_chunks)
}


// ---------------------------------------------------------------- expert cache

// Allocate the VRAM slots and fill them with an initial hot set.
//  * with a routing profile (GOJO_MOE_PROFILE=file of u64 counts [n_moe][64]): the globally most used experts,
//    so layers with flatter routing get more slots;
//  * without one: an equal share per layer, highest selection bias first (on LFM2.5-24B-A2B this ranks usage
//    better than the opposite order: 61% vs 46% hits on a chat prompt with a fixed cache of 53% of the experts).
moe_cache_init :: proc(m: ^MoeModel, cache_mib: int) -> bool {
	ctx := m.ctx
	budget := cache_mib << 20
	if cache_mib < 0 {
		heap: u64 = 0
		for i in 0 ..< ctx.mem_props.memoryHeapCount {
			h := ctx.mem_props.memoryHeaps[i]
			if .DEVICE_LOCAL in h.flags do heap = max(heap, u64(h.size))
		}
		budget = int(heap) - ctx.allocated - (900 << 20)
	}
	n_cacheable := 0 // experts of repacked Q4_0 layers (raw-GGUF layers never enter the VRAM cache)
	for li in 0 ..< m.n_moe do if !m.exp_raw[li] do n_cacheable += M2_NE
	m.n_slots = clamp(budget / EXP_BYTES, 0, n_cacheable)
	per_chunk := (2 << 30) / EXP_BYTES
	n_chunks := (m.n_slots + per_chunk - 1) / per_chunk
	m.cache = make([]core.Buffer, n_chunks)
	m.slot_addr = make([]u64, m.n_slots)
	m.slot_owner = make([]i32, m.n_slots)
	for c in 0 ..< n_chunks {
		ns := min(per_chunk, m.n_slots - c * per_chunk)
		m.cache[c] = core.buffer_create(ctx, ns * EXP_BYTES, .Device, true, true)
		base := core.buffer_address(ctx, m.cache[c])
		for s in 0 ..< ns do m.slot_addr[c * per_chunk + s] = base + u64(s * EXP_BYTES)
	}
	for &o in m.slot_owner do o = -1
	fmt.eprintfln("expert cache: %d slots, %.1f MiB, %.1f%% of all experts", m.n_slots, f64(m.n_slots * EXP_BYTES) / (1 << 20), 100 * f64(m.n_slots) / f64(m.n_moe * M2_NE))

	want := make([dynamic]i32, 0, m.n_slots, context.temp_allocator)
	score := make([]f64, m.n_moe * M2_NE, context.temp_allocator)
	prof_path := os.get_env("GOJO_MOE_PROFILE", context.temp_allocator)
	prof, perr := os.read_entire_file_from_path(prof_path, context.temp_allocator)
	if prof_path != "" && perr == nil && len(prof) == len(score) * 8 {
		counts := ([^]u64)(raw_data(prof))[:len(score)]
		for c, i in counts do score[i] = f64(c)
		fmt.eprintln("expert cache: initial set from profile", prof_path)
	} else {
		// per-layer bias rank, interleaved across layers so every layer gets an equal share
		for li in 0 ..< m.n_moe {
			for e in 0 ..< M2_NE {
				b := m.bias_host[li * M2_NE + e]
				rank := 0
				for e2 in 0 ..< M2_NE {
					b2 := m.bias_host[li * M2_NE + e2]
					if b2 < b || (b2 == b && e2 < e) do rank += 1
				}
				score[li * M2_NE + e] = f64(rank) // measured on LFM2.5-24B: the highest-bias experts are the most used
			}
		}
	}
	idx := make([]int, len(score), context.temp_allocator)
	for i in 0 ..< len(idx) do idx[i] = i
	context.user_ptr = &score
	slice.sort_by(idx, proc(a, b: int) -> bool {
		s := (^[]f64)(context.user_ptr)^
		return s[a] > s[b] || (s[a] == s[b] && a < b)
	})
	n_spare := m.adapt ? min(MOE_SPARE, m.n_slots / 8) : 0
	for i in 0 ..< len(idx) {
		if len(want) >= m.n_slots - n_spare do break
		if !m.exp_raw[idx[i] / M2_NE] do append(&want, i32(idx[i]))
	}
	moe_cache_place(m, want[:])
	for i in m.n_slots - n_spare ..< m.n_slots do append(&m.spare, i)
	m.score = make([]f32, m.n_moe * M2_NE)
	for w in want do m.score[w] = 0.5 // resident: a small prior, so experts the text actually uses can displace them
	return true
}

MOE_SPARE := 4

// After a decode step (GPU idle): publish a finished background copy batch, then plan and start the next one.
moe_cache_update :: proc(m: ^MoeModel) {
	if !m.adapt do return
	ctx := m.ctx
	if m.xfer_busy {
		if vk.GetFenceStatus(ctx.device, m.xfer_fence) != .SUCCESS do return
		_ = vk.ResetFences(ctx.device, 1, &m.xfer_fence)
		for sw in m.pending {
			if sw.victim >= 0 {
				vs := int(m.slot_of[sw.victim])
				m.tbl[sw.victim] = 0
				m.tbl_gpu[sw.victim] = 0
				m.slot_of[sw.victim] = -1
				m.slot_owner[vs] = -1
				append(&m.spare, vs)
			}
			m.tbl[sw.w] = m.slot_addr[sw.slot]
			m.tbl_gpu[sw.w] = m.slot_addr[sw.slot]
			m.slot_of[sw.w] = i32(sw.slot)
			m.slot_owner[sw.slot] = sw.w
			m.swaps += 1
		}
		clear(&m.pending)
		m.xfer_busy = false
		m.wait_value = m.xfer_value
	}
	// plan: hottest non-resident vs coldest resident, one pair per spare slot
	n := len(m.spare)
	if n == 0 do return
	taken := make([]bool, len(m.score), context.temp_allocator)
	for k in 0 ..< n {
		best, worst := -1, -1
		for w in 0 ..< len(m.score) {
			if taken[w] do continue
			if m.slot_of[w] < 0 {
				if m.exp_raw[w / M2_NE] do continue // raw-GGUF experts have no cache-slot format
				if best < 0 || m.score[w] > m.score[best] do best = w
			} else {
				if worst < 0 || m.score[w] < m.score[worst] do worst = w
			}
		}
		if best < 0 || worst < 0 || m.score[best] <= m.score[worst] + m.margin do break
		taken[best], taken[worst] = true, true
		append(&m.pending, Swap{w = i32(best), slot = -1, victim = i32(worst)})
	}
	if len(m.pending) == 0 do return
	per_chunk := (2 << 30) / EXP_BYTES
	cb := m.xfer_cb
	core.cmd_begin(ctx, cb, true)
	for &sw in m.pending {
		sw.slot = pop(&m.spare)
		li := int(sw.w) / M2_NE
		e := int(sw.w) % M2_NE
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(e * EXP_BYTES), dstOffset = vk.DeviceSize((sw.slot % per_chunk) * EXP_BYTES), size = EXP_BYTES}
		vk.CmdCopyBuffer(cb, m.store[li].buf, m.cache[sw.slot / per_chunk].buf, 1, &region)
	}
	core.cmd_end(cb)
	cbv := cb
	m.xfer_value += 1
	tsi := vk.TimelineSemaphoreSubmitInfo{sType = .TIMELINE_SEMAPHORE_SUBMIT_INFO, signalSemaphoreValueCount = 1, pSignalSemaphoreValues = &m.xfer_value}
	si := vk.SubmitInfo{sType = .SUBMIT_INFO, pNext = &tsi, commandBufferCount = 1, pCommandBuffers = &cbv, signalSemaphoreCount = 1, pSignalSemaphores = &m.xfer_sem}
	_ = vk.QueueSubmit(ctx.xfer_queue, 1, &si, m.xfer_fence)
	m.xfer_busy = true
}

// Fill slots [0, len(want)) with the given experts (DMA from the pinned store) and publish the address table.
moe_cache_place :: proc(m: ^MoeModel, want: []i32) {
	ctx := m.ctx
	per_chunk := (2 << 30) / EXP_BYTES
	for &t in m.tbl do t = 0
	if m.slot_of == nil do m.slot_of = make([]i32, len(m.tbl))
	for &x in m.slot_of do x = -1
	cb := m.work_cb
	core.cmd_begin(ctx, cb, true)
	for w, s in want {
		li := int(w) / M2_NE
		e := int(w) % M2_NE
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(e * EXP_BYTES), dstOffset = vk.DeviceSize((s % per_chunk) * EXP_BYTES), size = EXP_BYTES}
		vk.CmdCopyBuffer(cb, m.store[li].buf, m.cache[s / per_chunk].buf, 1, &region)
		m.slot_owner[s] = w
		m.slot_of[w] = i32(s)
		m.tbl[w] = m.slot_addr[s]
	}
	core.cmd_end(cb)
	t0 := time.tick_now()
	core.submit_wait(ctx, cb)
	dt := time.duration_seconds(time.tick_since(t0))
	if len(want) >= 16 do m.xfer_bw = f64(len(want) * EXP_BYTES) / dt
	fmt.eprintfln("expert cache: %d experts uploaded in %.2fs (%.1f GB/s)", len(want), dt, f64(len(want) * EXP_BYTES) / dt / 1e9)
	mem.copy(m.tbl_gpu, raw_data(m.tbl), len(m.tbl) * 8)
}

// ---------------------------------------------------------------- graph

SPV_MV_Q4H_M :: #load("../../build/shaders/matvec_q4h.spv")
SPV_MV_Q6_M :: #load("../../build/shaders/matvec_q6k.spv")
SPV_EMBED_M :: #load("../../build/shaders/embed_q6k.spv")
SPV_ATTN64 :: #load("../../build/shaders/attn_dec64.spv")
SPV_ATTN_COMB64 :: #load("../../build/shaders/attn_comb64.spv")
SPV_MOE_ROUTER :: #load("../../build/shaders/lfm2moe_router.spv")
SPV_MOE_EXPERT :: #load("../../build/shaders/lfm2moe_expert.spv")
SPV_MOE_COMBINE :: #load("../../build/shaders/lfm2moe_combine.spv")

MOE_GX_GU: u32 = 48
MOE_GX_DN: u32 = 64

@(private = "file")
m2_pipelines :: proc(m: ^MoeModel) {
	c := m.ctx
	s := &m.sh
	if v := os.get_env("GOJO_GX_GU", context.temp_allocator); v != "" do MOE_GX_GU = u32(core.atoi(v))
	if v := os.get_env("GOJO_GX_DN", context.temp_allocator); v != "" do MOE_GX_DN = u32(core.atoi(v))
	max_ff: u32 = 2048
	for L in m.layers do max_ff = max(max_ff, L.n_ff)
	if m.dense_gen {
		// raw-GGUF dense stack: gemm_mat kernels + generic ops; the fused Q4_0 / Q6_K matvecs are not needed
		core.gemm_init(&m.gemm, c, want_q4k = true, want_multi = true)
		s.g_mv = core.pipeline_create(c, "m2g_mv", core.SPV_GEN_MV)
		s.g_ops = core.pipeline_create(c, "m2g_ops", core.SPV_GEN_OPS)
		s.attn = core.pipeline_create(c, "attn", SPV_ATTN64, nil, 32)
		s.attn_comb = core.pipeline_create(c, "attn_comb", SPV_ATTN_COMB64, nil, 32)
		s.router = core.pipeline_create(c, "router", SPV_MOE_ROUTER, {3, 0, 2048}, 32)
		s.exp_gateup = core.pipeline_create(c, "exp_gateup", SPV_MOE_EXPERT, {0, 0, 2048, 1}, 32)
		s.exp_down = core.pipeline_create(c, "exp_down", SPV_MOE_EXPERT, {0, 1, M2_FE, 1}, 32)
		s.combine = core.pipeline_create(c, "combine", SPV_MOE_COMBINE, nil, 32)
		fmt.eprintfln("lfm2moe: dense gemm=%s (multi-quant)", core.gemm_q4k_name(&m.gemm))
		return
	}
	// matvec spec: PRO, EPI, KMAX, RPW, KSPLIT
	s.conv_in_first = core.pipeline_create(c, "conv_in", SPV_MV_Q4H_M, {1, 4, 2048, 1, 1}, 32)
	s.conv_in = core.pipeline_create(c, "conv_in", SPV_MV_Q4H_M, {3, 4, 2048, 1, 1}, 32)
	s.qkv_first = core.pipeline_create(c, "qkv", SPV_MV_Q4H_M, {1, 0, 2048, 2, 1}, 32)
	s.qkv = core.pipeline_create(c, "qkv", SPV_MV_Q4H_M, {3, 0, 2048, 2, 1}, 32)
	s.copy = core.pipeline_create(c, "out_proj", SPV_MV_Q4H_M, {0, 0, 2048, 2, 1}, 32)
	s.dense_gateup = core.pipeline_create(c, "dense_gateup", SPV_MV_Q4H_M, {3, 1, 2048, 1, 1}, 32)
	s.dense_down = core.pipeline_create(c, "dense_down", SPV_MV_Q4H_M, {0, 0, max_ff, 2, 8}, 32)
	s.head = core.pipeline_create(c, "lm_head", SPV_MV_Q6_M, {3, 0, 2048, 4}, 32)
	s.embed = core.pipeline_create(c, "embed", SPV_EMBED_M, nil, 32)
	s.attn = core.pipeline_create(c, "attn", SPV_ATTN64, nil, 32)
	s.attn_comb = core.pipeline_create(c, "attn_comb", SPV_ATTN_COMB64, nil, 32)
	s.router = core.pipeline_create(c, "router", SPV_MOE_ROUTER, {3, 0, 2048}, 32)
	s.exp_gateup = core.pipeline_create(c, "exp_gateup", SPV_MOE_EXPERT, {0, 0, 2048, 1}, 32)
	s.exp_down = core.pipeline_create(c, "exp_down", SPV_MOE_EXPERT, {0, 1, M2_FE, 1}, 32)
	s.combine = core.pipeline_create(c, "combine", SPV_MOE_COMBINE, nil, 32)
}

@(private = "file")
m2_mv :: proc(m: ^MoeModel, cb: vk.CommandBuffer, p: core.Pipeline, W: core.Q4Mat, logical_n, rows_per_wg: u32, in_off, delta_off, prew, res_out, out_off: u32, convw: u32 = 0, state: u32 = 0) {
	push := [16]u32{W.K, logical_n, W.qs_off, W.d_off, in_off, delta_off, 0, prew, res_out, out_off, convw, state, 0, 0, 0, core.f32w(m.eps)}
	tiles := (logical_n + rows_per_wg - 1) / rows_per_wg
	core.cmd_dispatch(cb, m.ctx, p, min(tiles, MV_GRID), 1, 1, push[:])
	core.cmd_barrier(cb)
}

mb_req :: proc(m: ^MoeModel, li: u32) -> u32 {return N_VOCAB + li * MB_STRIDE}
mb_resp :: proc(m: ^MoeModel, li: u32) -> u32 {return RESP_BYTE / 4 + li * MB_STRIDE} // params buffer, u32 units
tbl_off :: proc(li: u32) -> u32 {return TBL_BYTE / 8 + li * M2_NE}

// ---- dense_gen decode graph: every dense projection is a core.gemm_mat over raw GGUF weights (any quant type). The
// residual stream stays in a.res[cur] (f32, fully updated after each sub-block); norms / adds / swiglu / the short
// conv are generic ops; attention, router, expert and combine shaders are the same as the fast path.

@(private = "file")
m2g_mm :: proc(m: ^MoeModel, cb: vk.CommandBuffer, W: core.GenMat, x_off, y_off: u32) {
	a := &m.act
	core.gemm_mat_prep(&m.gemm, cb, W, x_off, a.gxq, a.gxd, a.gxs, 1)
	core.gemm_mat(&m.gemm, cb, W, x_off, a.gxq, a.gxd, a.gxs, y_off, 1)
	core.cmd_barrier(cb)
}

@(private = "file")
m2g_norm :: proc(m: ^MoeModel, cb: vk.CommandBuffer, x_off, y_off, w_off: u32) {
	pc := [12]u32{0, x_off, 0, y_off, w_off, 0xFFFFFFFF, M2_EMBD, 0, 0, 0, core.f32w(m.eps), 0}
	core.cmd_dispatch(cb, m.ctx, m.sh.g_ops, 1, 1, 1, pc[:])
	core.cmd_barrier(cb)
}

@(private = "file")
m2g_add :: proc(m: ^MoeModel, cb: vk.CommandBuffer, a_off, b_off, c_off: u32) {
	pc := [12]u32{1, a_off, b_off, c_off, 0xFFFFFFFF, 0xFFFFFFFF, M2_EMBD, 0, 0, 0, core.f32w(1.0), 0}
	core.cmd_dispatch(cb, m.ctx, m.sh.g_ops, M2_EMBD / 256, 1, 1, pc[:])
	core.cmd_barrier(cb)
}

@(private = "file")
m2_record_decode_gen :: proc(m: ^MoeModel, cb: vk.CommandBuffer) {
	c := m.ctx
	a := &m.act
	core.cmd_begin(c, cb, false)
	{
		// embedding row gather (token id from params) straight from the raw token_embd bytes
		E := m.g_embd
		pe := [12]u32{u32(E.byte_off), u32(E.byte_off >> 32), u32(E.type), E.N, E.K, 0, a.res[0], 1, 0, 0, core.f32w(1.0), 0xFFFFFFFF}
		core.cmd_dispatch(cb, c, m.sh.g_mv, 1, 1, 1, pe[:])
		core.cmd_barrier(cb)
	}
	cur := 0
	for il in 0 ..< m.n_layer {
		L := &m.layers[il]
		m2g_norm(m, cb, a.res[cur], a.gxn, L.attn_norm)
		if !L.is_attn {
			m2g_mm(m, cb, L.g_in, a.gxn, a.gbcx)
			// short conv (generic op 6): in_proj = [B | C | x], l_cache 3, rolling state [2048][2] at state_off
			pc := [12]u32{6, a.gbcx, 0, a.mid, L.conv_w, 0xFFFFFFFF, M2_EMBD, 3, 0, L.state_off, core.f32w(m.eps), 0}
			core.cmd_dispatch(cb, c, m.sh.g_ops, M2_EMBD / 256, 1, 1, pc[:])
			core.cmd_barrier(cb)
			m2g_mm(m, cb, L.g_out, a.mid, a.op_out)
		} else {
			m2g_mm(m, cb, L.g_q, a.gxn, a.qkv)
			m2g_mm(m, cb, L.g_k, a.gxn, a.qkv + M2_EMBD)
			m2g_mm(m, cb, L.g_v, a.gxn, a.qkv + M2_EMBD + M2_KV * M2_HD)
			push := [12]u32{a.qkv, L.q_norm, L.k_norm, L.k_off, L.v_off, L.cap, a.part, M2_ATT_SPLITS, core.f32w(m.rope_base), core.f32w(m.eps), core.f32w(1.0 / math.sqrt(f32(M2_HD))), 0}
			core.cmd_dispatch(cb, c, m.sh.attn, M2_KV, M2_ATT_SPLITS, 1, push[:])
			core.cmd_barrier(cb)
			pc := [4]u32{a.part, M2_ATT_SPLITS, a.mid, 0}
			core.cmd_dispatch(cb, c, m.sh.attn_comb, M2_HEAD, 1, 1, pc[:])
			core.cmd_barrier(cb)
			m2g_mm(m, cb, L.g_wo, a.mid, a.op_out)
		}
		if !L.is_moe {
			m2g_add(m, cb, a.res[cur], a.op_out, a.res[cur])
			m2g_norm(m, cb, a.res[cur], a.gxn, L.ffn_norm)
			m2g_mm(m, cb, L.g_gate, a.gxn, a.gfg)
			m2g_mm(m, cb, L.g_up, a.gxn, a.gfu)
			pact := [12]u32{2, a.gfg, a.gfu, a.gfh, 0xFFFFFFFF, 0xFFFFFFFF, L.n_ff, 0, 0, 0, 0, 0}
			core.cmd_dispatch(cb, c, m.sh.g_ops, (L.n_ff + 255) / 256, 1, 1, pact[:])
			core.cmd_barrier(cb)
			m2g_mm(m, cb, L.g_down, a.gfh, a.ffn_out)
			m2g_add(m, cb, a.res[cur], a.ffn_out, a.res[cur])
		} else {
			nxt := 1 - cur
			li := L.li
			tb := tbl_off(li)
			// router: res[nxt] = res[cur] + op_out, xn = norm(res[nxt]) * ffn_norm, top-k selection + CPU mailbox post
			rp := [16]u32{M2_EMBD, M2_NE, L.router_w, L.router_b, a.res[cur], a.op_out, 0, L.ffn_norm, a.res[nxt], L.sel_off, a.xn, mb_req(m, li), tb, 0, 0, core.f32w(m.eps)}
			core.cmd_dispatch(cb, c, m.sh.router, M2_NE / 8, 1, 1, rp[:])
			core.cmd_barrier(cb)
			gp := [12]u32{M2_EMBD, M2_FE, 0, EXP_GU_D, a.xn, 0, a.moe_h, M2_FE, L.sel_off, M2_NE, tb, 0}
			core.cmd_dispatch(cb, c, m.sh.exp_gateup, MOE_GX_GU, M2_TOPK, 1, gp[:])
			core.cmd_barrier(cb)
			dp := [12]u32{M2_FE, M2_EMBD, EXP_DN_QS, EXP_DN_D, a.moe_h, M2_FE, a.ypart, M2_EMBD, L.sel_off, M2_NE, tb, 0}
			core.cmd_dispatch(cb, c, m.sh.exp_down, MOE_GX_DN, M2_TOPK, 1, dp[:])
			core.cmd_barrier(cb)
			cp := [8]u32{a.ypart, M2_EMBD, a.ffn_out, L.sel_off, M2_NE, tb, mb_resp(m, li), M2_EMBD}
			core.cmd_dispatch(cb, c, m.sh.combine, M2_EMBD / 256, 1, 1, cp[:])
			core.cmd_barrier(cb)
			cur = nxt
			m2g_add(m, cb, a.res[cur], a.ffn_out, a.res[cur])
		}
	}
	// final norm (token_embd_norm) + tied LM head over the raw token_embd
	m2g_norm(m, cb, a.res[cur], a.gxn, m.output_norm)
	m2g_mm(m, cb, m.g_embd, a.gxn, a.logits)
	region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.logits * 4), dstOffset = 0, size = N_VOCAB * 4}
	vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE, .SHADER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER, .COMPUTE_SHADER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	core.cmd_end(cb)
}

@(private = "file")
m2_record_decode :: proc(m: ^MoeModel, cb: vk.CommandBuffer) {
	if m.dense_gen {
		m2_record_decode_gen(m, cb)
		return
	}
	c := m.ctx
	a := &m.act
	core.cmd_begin(c, cb, false)
	if core.prof.enabled {
		vk.CmdResetQueryPool(cb, c.query_pool, 0, 1024)
		vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, c.query_pool, 0)
		core.prof.names[0] = "start"
		core.prof.n = 1
	}
	{
		E := m.tok_embd
		push := [7]u32{E.K, E.ql_off, E.qh_off, E.sc_off, E.d_off, a.res[0], 0}
		core.cmd_dispatch(cb, c, m.sh.embed, 1, 1, 1, push[:])
		core.cmd_barrier(cb)
	}
	cur := 0
	for il in 0 ..< m.n_layer {
		L := &m.layers[il]
		first := il == 0
		nxt := 1 - cur
		// ---- operator: x = rmsnorm(residual (+ previous ffn_out)) * attn_norm
		if !L.is_attn {
			p := first ? m.sh.conv_in_first : m.sh.conv_in
			m2_mv(m, cb, p, L.in_proj, M2_EMBD, 8, a.res[cur], a.ffn_out, L.attn_norm, a.res[nxt], a.mid, L.conv_w, L.state_off)
			m2_mv(m, cb, m.sh.copy, L.out_proj, M2_EMBD, 16, a.mid, 0, 0, 0, a.op_out)
		} else {
			p := first ? m.sh.qkv_first : m.sh.qkv
			m2_mv(m, cb, p, L.qkv, M2_QKV, 16, a.res[cur], a.ffn_out, L.attn_norm, a.res[nxt], a.qkv)
			push := [12]u32{a.qkv, L.q_norm, L.k_norm, L.k_off, L.v_off, L.cap, a.part, M2_ATT_SPLITS, core.f32w(m.rope_base), core.f32w(m.eps), core.f32w(1.0 / math.sqrt(f32(M2_HD))), 0}
			core.cmd_dispatch(cb, c, m.sh.attn, M2_KV, M2_ATT_SPLITS, 1, push[:])
			core.cmd_barrier(cb)
			pc := [4]u32{a.part, M2_ATT_SPLITS, a.mid, 0}
			core.cmd_dispatch(cb, c, m.sh.attn_comb, M2_HEAD, 1, 1, pc[:])
			core.cmd_barrier(cb)
			m2_mv(m, cb, m.sh.copy, L.wo, M2_EMBD, 16, a.mid, 0, 0, 0, a.op_out)
		}
		if !first do cur = nxt
		nxt = 1 - cur
		// ---- FFN: residual += op_out ; x = rmsnorm(residual) * ffn_norm
		if !L.is_moe {
			m2_mv(m, cb, m.sh.dense_gateup, L.gateup, L.n_ff, 8, a.res[cur], a.op_out, L.ffn_norm, a.res[nxt], a.ffn_h)
			m2_mv(m, cb, m.sh.dense_down, L.down, M2_EMBD, 2, a.ffn_h, 0, 0, 0, a.ffn_out)
		} else {
			li := L.li
			tb := tbl_off(li)
			rp := [16]u32{M2_EMBD, M2_NE, L.router_w, L.router_b, a.res[cur], a.op_out, 0, L.ffn_norm, a.res[nxt], L.sel_off, a.xn, mb_req(m, li), tb, 0, 0, core.f32w(m.eps)}
			core.cmd_dispatch(cb, c, m.sh.router, M2_NE / 8, 1, 1, rp[:])
			core.cmd_barrier(cb)
			gp := [12]u32{M2_EMBD, M2_FE, 0, EXP_GU_D, a.xn, 0, a.moe_h, M2_FE, L.sel_off, M2_NE, tb, 0}
			core.cmd_dispatch(cb, c, m.sh.exp_gateup, MOE_GX_GU, M2_TOPK, 1, gp[:])
			core.cmd_barrier(cb)
			dp := [12]u32{M2_FE, M2_EMBD, EXP_DN_QS, EXP_DN_D, a.moe_h, M2_FE, a.ypart, M2_EMBD, L.sel_off, M2_NE, tb, 0}
			core.cmd_dispatch(cb, c, m.sh.exp_down, MOE_GX_DN, M2_TOPK, 1, dp[:])
			core.cmd_barrier(cb)
			cp := [8]u32{a.ypart, M2_EMBD, a.ffn_out, L.sel_off, M2_NE, tb, mb_resp(m, li), M2_EMBD}
			core.cmd_dispatch(cb, c, m.sh.combine, M2_EMBD / 256, 1, 1, cp[:])
			core.cmd_barrier(cb)
		}
		cur = nxt
	}
	{
		E := m.tok_embd
		push := [16]u32{E.K, E.N, E.ql_off, E.qh_off, a.res[cur], a.ffn_out, 0, m.output_norm, a.scratch, a.logits, E.sc_off, E.d_off, 0, 0, 0, core.f32w(m.eps)}
		core.cmd_dispatch(cb, c, m.sh.head, (E.N + 31) / 32, 1, 1, push[:])
		core.cmd_barrier(cb)
	}
	region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.logits * 4), dstOffset = 0, size = N_VOCAB * 4}
	vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE, .SHADER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER, .COMPUTE_SHADER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	core.cmd_end(cb)
}

// Re-record the decode graph (after a profiled prefill reused the timestamp queries and their names).
moe_rerecord_decode :: proc(m: ^MoeModel) {
	m2_record_decode(m, m.decode_cb)
}

moe_reset :: proc(m: ^MoeModel) {
	cb := m.work_cb
	core.cmd_begin(m.ctx, cb, true)
	vk.CmdFillBuffer(cb, m.acts.buf, 0, vk.DeviceSize(vk.WHOLE_SIZE), 0)
	vk.CmdFillBuffer(cb, m.kvbuf.buf, 0, vk.DeviceSize(vk.WHOLE_SIZE), 0)
	core.cmd_end(cb)
	core.submit_wait(m.ctx, cb)
	m.pos = 0
	core.snap_invalidate(&m.snap)
}

// Serve prefix checkpoint: attention KV is flat per absolute position (cap = n_ctx), so only the conv state is copied.
moe_snap_save :: proc(m: ^MoeModel) -> bool {
	if len(m.snap.regions) == 0 {
		for L in m.layers do if !L.is_attn do core.snap_add_acts(&m.snap, L.state_off, M2_EMBD * 2)
	}
	return core.snap_save_regions(m.ctx, m.work_cb, &m.snap, &m.acts, &m.kvbuf, m.pos)
}

moe_snap_restore :: proc(m: ^MoeModel) -> bool {
	pos, ok := core.snap_restore_regions(m.ctx, m.work_cb, &m.snap, &m.acts, &m.kvbuf)
	if ok do m.pos = pos
	return ok
}

// Decode one token; logits land in m.io (host).
moe_decode :: proc(m: ^MoeModel, tok: i32) -> []f32 {
	p := m.params.mapped
	m.step += 1
	(cast(^u32)&p[0])^ = m.pos
	(cast(^u32)&p[4])^ = 1
	(cast(^u32)&p[8])^ = m.pos + 1
	(cast(^u32)&p[12])^ = m.step
	(cast(^i32)&p[16])^ = tok
	t0 := time.tick_now()
	moe_cpu_go(m.step)
	moe_submit_wait(m)
	moe_cpu_wait(m.step)
	m.pos += 1
	dt := time.duration_seconds(time.tick_since(t0))
	m.step_s = m.step_s == 0 ? dt : 0.9 * m.step_s + 0.1 * dt
	// routing statistics from the mailbox (the router posts its selection for every layer)
	io := ([^]u32)(m.io.mapped)
	if m.adapt do for &x in m.score do x *= m.decay
	for li in 0 ..< u32(m.n_moe) {
		r := io[mb_req(m, li):]
		for k in 0 ..< M2_TOPK {
			w := int(li) * M2_NE + int(r[2 + k])
			m.counts[w] += 1
			m.lookups += 1
			if m.tbl[w] != 0 do m.hits += 1
			if m.adapt do m.score[w] += 1
		}
	}
	moe_cache_update(m)
	return ([^]f32)(m.io.mapped)[:N_VOCAB]
}

// submit the decode step; on a stall, print the mailbox state of every MoE layer before exiting
@(private = "file")
moe_submit_wait :: proc(m: ^MoeModel) {
	ctx := m.ctx
	cbv := m.decode_cb
	si := vk.SubmitInfo{sType = .SUBMIT_INFO, commandBufferCount = 1, pCommandBuffers = &cbv}
	wstage := vk.PipelineStageFlags{.COMPUTE_SHADER}
	tsi := vk.TimelineSemaphoreSubmitInfo{sType = .TIMELINE_SEMAPHORE_SUBMIT_INFO, waitSemaphoreValueCount = 1, pWaitSemaphoreValues = &m.wait_value}
	if m.wait_value > 0 {
		si.pNext = &tsi
		si.waitSemaphoreCount = 1
		si.pWaitSemaphores = &m.xfer_sem
		si.pWaitDstStageMask = &wstage
	}
	_ = vk.QueueSubmit(ctx.queue, 1, &si, ctx.fence)
	r := vk.Result.NOT_READY
	for i := 0; i < 200000 && r == .NOT_READY; i += 1 do r = vk.GetFenceStatus(ctx.device, ctx.fence)
	if r == .NOT_READY do r = vk.WaitForFences(ctx.device, 1, &ctx.fence, true, 3_000_000_000)
	if r != .SUCCESS {
		io := ([^]u32)(m.io.mapped)
		fmt.eprintfln("decode step %d stalled (%v); mailbox [layer: req seq/ncpu ids | resp seq]:", m.step, r)
		for li in 0 ..< u32(m.n_moe) {
			q := io[mb_req(m, li):]
			pr := ([^]u32)(m.params.mapped)
			fmt.eprintfln("  %2d: %d/%d %d,%d,%d,%d | %d", li, q[0], q[1], q[2], q[3], q[4], q[5], pr[mb_resp(m, li)])
		}
		os.exit(1)
	}
	_ = vk.ResetFences(ctx.device, 1, &ctx.fence)
}

moe_stats_print :: proc(m: ^MoeModel) {
	ex, ly, ns: u64
	moe_cpu_stats(&ex, &ly, &ns)
	fmt.eprintfln("expert hit rate %.2f%% (%d/%d); CPU: %d experts in %d layer calls, %.1f us/call; %d cache swaps",
		100 * f64(m.hits) / f64(max(m.lookups, 1)), m.hits, m.lookups, ex, ly, f64(ns) / 1000 / f64(max(ly, 1)), m.swaps)
	ph: [5]u64
	moe_cpu_phases(&ph)
	d := 1000 * f64(max(ly, 1))
	fmt.eprintfln("  CPU call phases (thread 0, us): quantize %.1f, gate/up %.1f, barrier %.1f, down %.1f, barrier+publish %.1f; %.2f experts/call",
		f64(ph[0]) / d, f64(ph[1]) / d, f64(ph[2]) / d, f64(ph[3]) / d, f64(ph[4]) / d, f64(ex) / f64(max(ly, 1)))
}

// ============================================================================
// Merged from lfm2moe_prefill.odin
// ============================================================================

// Batched prefill for LFM2-MoE: ubatches of tokens through tensor-core GEMMs.
//
// Dense operators run as GEMMs over the ubatch. Each MoE layer routes every token, then groups the selections per
// expert: a token's normed input is gathered into its expert's segment of a packed matrix, both expert GEMMs run
// once per (expert, row tile), and a combine step scatters the weighted outputs back to the tokens. The expert
// GEMMs read each expert through a 64-bit address from the prefill table: its VRAM cache slot if resident,
// otherwise its pinned host record directly (zero-copy over PCIe, measured at the full ~10.4 GB/s of the link on
// the laptop, the same as the copy engine). Each non-resident expert used in the ubatch then crosses the bus once
// per row tile, so large ubatches amortize it.


SPV_CONV3_B :: #load("../../build/shaders/conv3_b.spv")
SPV_QKROPE64_B :: #load("../../build/shaders/qkrope64_b.spv")
SPV_ATTN_PRE64 :: #load("../../build/shaders/attn_pre64.spv")
SPV_ROUTER_B :: #load("../../build/shaders/router_b.spv")
SPV_MOE_GATHER :: #load("../../build/shaders/lfm2moe_gather.spv")
SPV_MOE_COMBINE_B :: #load("../../build/shaders/lfm2moe_combine_b.spv")
SPV_MM_EXP :: #load("../../build/shaders/mm_exp.spv")

PF_MIN := -1 // >= 0: prompts shorter than this go through the decode path; -1: decide per prompt from measured rates
PF_TOK_S :: 1.0 / 3000 // batched compute per token (s), a rough floor: the staging copies dominate when offloading
PF_EXP_FM: u32 = 2 // expert GEMM row tile = 32 * FM
PF_LM_ROWS :: 32 // LM-head rows per GEMM when every row's logits are requested

M2Batch :: struct {
	ub, rows:     u32, // max tokens per ubatch; rows allocated (padded to the GEMM tiles)
	g_rows:       u32, // rows of the gathered expert matrices
	res, x, big, mid, q, op, ffh, ffo, sel, cnt, xg, hg, yg, lm: u32, // f32 units
	ptbl:         u32, // u64 index of the prefill address table inside params
	io_cnt:       u32, // u32 index of the routing counts copied to io
	store_addr:   []u64,
	norm1, norm3, mm_f32, mm_sw, mm6: core.Pipeline,
	conv, conv_state, qkrope, attn, router, gather, combine, exp_gu, exp_dn: core.Pipeline,
	all_out:      core.Buffer, // host: every row's logits (allocated on first use)
	stage:        core.Buffer, // VRAM ring of staging slots for non-resident experts, filled by the transfer queue
	n_stage:      int,
	stage_addr:   u64,
	ring_start:   []int,  // per MoE layer: ring position of its first staged expert (within the ubatch)
	ring_n:       []int,  // per MoE layer: experts staged
	ring_wait:    []int,  // per MoE layer: MoE layer whose expert GEMMs must finish before the copy (-1: none)
	ccb:          []vk.CommandBuffer, // compute segments
	tcb:          []vk.CommandBuffer, // transfer segments, one per MoE layer
	csem, tsem:   vk.Semaphore,       // timelines: compute segments done / layer copies done
	cval, tval:   u64,
}

// VRAM staging slots (allocated before the expert cache, which takes what is left)
PF_STAGE := 48

m2_batch_stage :: proc(m: ^MoeModel) {
	b := &m.pf
	ctx := m.ctx
	if v := os.get_env("GOJO_STAGE", context.temp_allocator); v != "" do PF_STAGE = core.atoi(v)
	b.n_stage = m.force_decode ? 0 : PF_STAGE // mixed-quant: no batched prefill, so no staging ring
	b.ring_start = make([]int, m.n_moe)
	b.ring_n = make([]int, m.n_moe)
	b.ring_wait = make([]int, m.n_moe)
	b.ccb = make([]vk.CommandBuffer, 2 * m.n_moe + 2)
	b.tcb = make([]vk.CommandBuffer, m.n_moe)
	for &cb in b.ccb do cb = core.cmd_alloc(ctx)
	cbai := vk.CommandBufferAllocateInfo{sType = .COMMAND_BUFFER_ALLOCATE_INFO, commandPool = ctx.xfer_pool, level = .PRIMARY, commandBufferCount = u32(m.n_moe)}
	_ = vk.AllocateCommandBuffers(ctx.device, &cbai, raw_data(b.tcb))
	for sem in ([]^vk.Semaphore{&b.csem, &b.tsem}) {
		sti := vk.SemaphoreTypeCreateInfo{sType = .SEMAPHORE_TYPE_CREATE_INFO, semaphoreType = .TIMELINE, initialValue = 0}
		sci := vk.SemaphoreCreateInfo{sType = .SEMAPHORE_CREATE_INFO, pNext = &sti}
		_ = vk.CreateSemaphore(ctx.device, &sci, nil, sem)
	}
	if b.n_stage == 0 do return
	b.stage = core.buffer_create(ctx, b.n_stage * EXP_BYTES, .Device, true, true)
	b.stage_addr = core.buffer_address(ctx, b.stage)
}

// Plan the staging ring for the current residency and point the prefill table at it: each MoE layer stages up
// to n_stage of its non-resident experts at consecutive ring positions (any further ones are read zero-copy);
// a layer's copies may start once the expert GEMMs of every layer that last used those slots are done.
@(private = "file")
pf_plan :: proc(m: ^MoeModel) {
	b := &m.pf
	R := b.n_stage
	pos := 0
	for li in 0 ..< m.n_moe {
		b.ring_start[li] = pos
		k := 0
		for e in 0 ..< M2_NE {
			w := li * M2_NE + e
			addr := m.tbl[w]
			if addr == 0 && k < R {addr = b.stage_addr + u64(((pos + k) % R) * EXP_BYTES); k += 1}
			if addr == 0 do addr = b.store_addr[li] + u64(e * EXP_BYTES)
			m.tbl_gpu[int(b.ptbl) - TBL_BYTE / 8 + w] = addr
		}
		b.ring_n[li] = k
		// positions [pos + k - R, ...) were last held by earlier layers: wait for the last one holding any of
		// positions < pos + k - R... i.e. the latest layer j whose range starts below pos + k - R
		b.ring_wait[li] = -1
		for j := li - 1; j >= 0; j -= 1 do if b.ring_n[j] > 0 && b.ring_start[j] < pos + k - R {b.ring_wait[li] = j; break}
		pos += k
	}
}

// Reserve the batch activations (called from moe_load while laying out the activation buffer).
m2_batch_layout :: proc(m: ^MoeModel, o: ^u32, ub: u32) {
	b := &m.pf
	A :: proc(o: ^u32, n: u32) -> u32 {r := o^; o^ += (n + 63) &~ 63; return r}
	b.ub = ub
	b.rows = (ub + 127) / 128 * 128
	R := b.rows
	max_ff: u32 = 0
	for L in m.layers do max_ff = max(max_ff, L.n_ff)
	b.g_rows = 4 * R + M2_NE * 16 + 128
	b.res = A(o, R * M2_EMBD)
	b.x = A(o, R * M2_EMBD / 2)
	b.mid = A(o, R * M2_EMBD / 2)
	b.q = A(o, R * M2_EMBD / 2)
	b.op = A(o, R * M2_EMBD)
	b.ffo = A(o, R * M2_EMBD)
	b.sel = A(o, R * 12)
	b.cnt = A(o, u32(m.n_moe) * 128)
	// big (in_proj / qkv output) and yg (expert outputs) are never live at the same time; nor are ffh (dense FFN
	// hidden) and xg + hg (expert inputs / hidden)
	u1 := max(R * 3 * M2_EMBD, b.g_rows * M2_EMBD)
	b.big = A(o, u1)
	b.yg = b.big
	u2 := max(R * max_ff / 2, b.g_rows * M2_EMBD / 2 + b.g_rows * M2_FE / 2)
	b.ffh = A(o, u2)
	b.xg = b.ffh
	b.hg = b.xg + b.g_rows * M2_EMBD / 2
	b.lm = A(o, PF_LM_ROWS * N_VOCAB)
}

m2_batch_pipelines :: proc(m: ^MoeModel) {
	c := m.ctx
	b := &m.pf
	if v := os.get_env("GOJO_PF_MIN", context.temp_allocator); v != "" do PF_MIN = core.atoi(v)
	if v := os.get_env("GOJO_PF_FM", context.temp_allocator); v != "" do PF_EXP_FM = u32(core.atoi(v))
	b.norm1 = core.pipeline_create(c, "pf_norm", SPV_RMSNORM_B, {1}, 32)
	b.norm3 = core.pipeline_create(c, "pf_norm", SPV_RMSNORM_B, {3}, 32)
	// mm_q spec: EPI, ACC16, WARPS_M, WQ6, FM, NT, FN
	b.mm_f32 = core.pipeline_create(c, "pf_mm", SPV_MM_Q, {0, 1, 2, 0, 4, 128, 4}, 32)
	b.mm_sw = core.pipeline_create(c, "pf_mm_swiglu", SPV_MM_Q, {2, 1, 2, 0, 4, 128, 4}, 32)
	b.mm6 = core.pipeline_create(c, "pf_lm_head", SPV_MM_Q, {0, 1, 2, 1, 1, 128, 4}, 32)
	b.conv = core.pipeline_create(c, "pf_conv", SPV_CONV3_B, {0}, 32)
	b.conv_state = core.pipeline_create(c, "pf_conv", SPV_CONV3_B, {1}, 32)
	b.qkrope = core.pipeline_create(c, "pf_qkrope", SPV_QKROPE64_B, nil, 32)
	b.attn = core.pipeline_create(c, "pf_attn", SPV_ATTN_PRE64, nil, 32)
	b.router = core.pipeline_create(c, "pf_router", SPV_ROUTER_B, nil, 32)
	b.gather = core.pipeline_create(c, "pf_gather", SPV_MOE_GATHER, nil, 32)
	b.combine = core.pipeline_create(c, "pf_combine", SPV_MOE_COMBINE_B, nil, 32)
	b.exp_gu = core.pipeline_create(c, "pf_exp_gateup", SPV_MM_EXP, {2, 0, 2, 0, PF_EXP_FM, 128, 4}, 32)
	b.exp_dn = core.pipeline_create(c, "pf_exp_down", SPV_MM_EXP, {0, 0, 2, 0, PF_EXP_FM, 128, 4}, 32)
	b.store_addr = make([]u64, m.n_moe)
	for li in 0 ..< m.n_moe do b.store_addr[li] = core.buffer_address(m.ctx, m.store[li])
}

@(private = "file")
pf_gemm :: proc(m: ^MoeModel, cb: vk.CommandBuffer, p: core.Pipeline, W: core.Q4Mat, n_logical, M: u32, a_off_h, lda, c_off, ldc: u32, pair := false) {
	push := [12]u32{M, n_logical, W.K, a_off_h, lda, c_off, ldc, W.qs_off, W.d_off, 0, 0, 0}
	ncols := pair ? 2 * n_logical : n_logical
	core.cmd_dispatch(cb, m.ctx, p, (ncols + 127) / 128, (M + 127) / 128, 1, push[:])
	core.cmd_barrier(cb)
}

@(private = "file")
pf_norm :: proc(m: ^MoeModel, cb: vk.CommandBuffer, p: core.Pipeline, n: u32, in_off, delta_off, prew, res_out, x_off_h: u32) {
	push := [8]u32{in_off, delta_off, 0, prew, res_out, x_off_h, 0, core.f32w(m.eps)}
	core.cmd_dispatch(cb, m.ctx, p, n, 1, 1, push[:])
	core.cmd_barrier(cb)
}

Seg :: struct {
	cb:      vk.CommandBuffer,
	wait_t:  u64, // transfer timeline value to wait for (0: none)
	sig_c:   u64, // compute timeline value to signal (0: none)
}

// Record one ubatch of n tokens (ids already in params, positions m.pos ..) as compute segments: before each MoE
// layer's expert GEMMs a new segment starts that waits for that layer's staging copies; it signals when the
// layer's expert GEMMs are done (the ring slots can be refilled). Transfer segments are recorded alongside.
@(private = "file")
m2_record_batch :: proc(m: ^MoeModel, n: u32, all_logits: bool, segs: ^[dynamic]Seg) {
	c := m.ctx
	b := &m.pf
	a := &m.act
	nseg := 0
	cb := b.ccb[0]
	core.cmd_begin(c, cb, true)
	if core.prof.enabled {
		vk.CmdResetQueryPool(cb, c.query_pool, 0, 1024)
		vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, c.query_pool, 0)
		core.prof.names[0] = "start"
		core.prof.n = 1
	}
	split :: proc(b: ^M2Batch, segs: ^[dynamic]Seg, cb: ^vk.CommandBuffer, nseg: ^int, wait_t, sig_c_next: u64, ctx: ^core.VkCtx) {
		// close the current segment (its signal was set when opened), open the next one
		core.cmd_end(cb^)
		nseg^ += 1
		cb^ = b.ccb[nseg^]
		core.cmd_begin(ctx, cb^, true)
		append(segs, Seg{cb = cb^, wait_t = wait_t})
	}
	append(segs, Seg{cb = cb})
	vk.CmdFillBuffer(cb, m.acts.buf, vk.DeviceSize(b.cnt) * 4, vk.DeviceSize(m.n_moe * 128 * 4), 0)
	core.cmd_barrier(cb)
	{
		E := m.tok_embd
		push := [7]u32{E.K, E.ql_off, E.qh_off, E.sc_off, E.d_off, b.res, 0}
		core.cmd_dispatch(cb, c, m.sh.embed, n, 1, 1, push[:])
		core.cmd_barrier(cb)
	}
	ytiles := (n + 32 * PF_EXP_FM - 1) / (32 * PF_EXP_FM)
	for il in 0 ..< m.n_layer {
		L := &m.layers[il]
		if il == 0 do pf_norm(m, cb, b.norm1, n, b.res, 0, L.attn_norm, 0, b.x * 2)
		else do pf_norm(m, cb, b.norm3, n, b.res, b.ffo, L.attn_norm, b.res, b.x * 2)
		if !L.is_attn {
			pf_gemm(m, cb, b.mm_f32, L.in_proj, 3 * M2_EMBD, n, b.x * 2, M2_EMBD, b.big, 3 * M2_EMBD)
			push := [5]u32{b.big, b.mid * 2, L.conv_w, L.state_off, n}
			core.cmd_dispatch(cb, c, b.conv, n * M2_EMBD / 256, 1, 1, push[:])
			core.cmd_barrier(cb)
			core.cmd_dispatch(cb, c, b.conv_state, M2_EMBD / 256, 1, 1, push[:])
			core.cmd_barrier(cb)
			pf_gemm(m, cb, b.mm_f32, L.out_proj, M2_EMBD, n, b.mid * 2, M2_EMBD, b.op, M2_EMBD)
		} else {
			pf_gemm(m, cb, b.mm_f32, L.qkv, M2_QKV, n, b.x * 2, M2_EMBD, b.big, M2_QKV)
			qp := [12]u32{b.big, L.q_norm, L.k_norm, L.k_off, L.v_off, L.cap, b.q * 2, 0, core.f32w(m.rope_base), core.f32w(m.eps), core.f32w(1.0 / math.sqrt(f32(M2_HD))), 0}
			core.cmd_dispatch(cb, c, b.qkrope, n, 48, 1, qp[:])
			core.cmd_barrier(cb)
			ap := [8]u32{b.q * 2, L.k_off, L.v_off, L.cap, b.mid * 2, n, 0, 0}
			core.cmd_dispatch(cb, c, b.attn, (n + 15) / 16, M2_KV, 1, ap[:])
			core.cmd_barrier(cb)
			pf_gemm(m, cb, b.mm_f32, L.wo, M2_EMBD, n, b.mid * 2, M2_EMBD, b.op, M2_EMBD)
		}
		pf_norm(m, cb, b.norm3, n, b.res, b.op, L.ffn_norm, b.res, b.x * 2)
		if !L.is_moe {
			pf_gemm(m, cb, b.mm_sw, L.gateup, L.n_ff, n, b.x * 2, M2_EMBD, b.ffh * 2, L.n_ff, pair = true)
			pf_gemm(m, cb, b.mm_f32, L.down, M2_EMBD, n, b.ffh * 2, L.n_ff, b.ffo, M2_EMBD)
		} else {
			li := int(L.li)
			if b.ring_n[li] > 0 {
				// transfer segment: this layer's staged experts into their ring slots
				tc := b.tcb[li]
				core.cmd_begin(c, tc, true)
				k := 0
				for e in 0 ..< M2_NE {
					w := li * M2_NE + e
					if m.tbl[w] != 0 || k >= b.ring_n[li] do continue
					slot := (b.ring_start[li] + k) % b.n_stage
					region := vk.BufferCopy{srcOffset = vk.DeviceSize(e * EXP_BYTES), dstOffset = vk.DeviceSize(slot * EXP_BYTES), size = EXP_BYTES}
					vk.CmdCopyBuffer(tc, m.store[li].buf, b.stage.buf, 1, &region)
					k += 1
				}
				core.cmd_end(tc)
			}
			cnt := b.cnt + L.li * 128
			rp := [9]u32{M2_EMBD, M2_NE, L.router_w, L.router_b, b.res, L.ffn_norm, b.sel, cnt, core.f32w(m.eps)}
			core.cmd_dispatch(cb, c, b.router, n, 1, 1, rp[:])
			core.cmd_barrier(cb)
			gp := [4]u32{b.x * 2, b.xg * 2, b.sel, cnt}
			core.cmd_dispatch(cb, c, b.gather, n, 1, 1, gp[:])
			core.cmd_barrier(cb)
			if b.ring_n[li] > 0 do split(b, segs, &cb, &nseg, b.tval + u64(li) + 1, 0, c)
			segs[len(segs) - 1].sig_c = b.cval + u64(li) + 1
			tbl := b.ptbl + L.li * M2_NE
			up := [12]u32{M2_FE, M2_EMBD, b.xg * 2, b.hg * 2, M2_EMBD, M2_FE, cnt, tbl, 0, EXP_GU_D, 0, 0}
			core.cmd_dispatch(cb, c, b.exp_gu, 2 * M2_FE / 128, ytiles, M2_NE, up[:])
			core.cmd_barrier(cb)
			dp := [12]u32{M2_EMBD, M2_FE, b.hg * 2, b.yg, M2_FE, M2_EMBD, cnt, tbl, EXP_DN_QS, EXP_DN_D, 0, 0}
			core.cmd_dispatch(cb, c, b.exp_dn, M2_EMBD / 128, ytiles, M2_NE, dp[:])
			core.cmd_barrier(cb)
			// the ring slots are free once the expert GEMMs are done: end the segment here (it signals)
			split(b, segs, &cb, &nseg, 0, 0, c)
			cp := [4]u32{b.yg, b.ffo, b.sel, cnt}
			core.cmd_dispatch(cb, c, b.combine, n, 1, 1, cp[:])
			core.cmd_barrier(cb)
		}
	}
	E := m.tok_embd
	if !all_logits {
		push := [16]u32{E.K, E.N, E.ql_off, E.qh_off, b.res + (n - 1) * M2_EMBD, b.ffo + (n - 1) * M2_EMBD, 0, m.output_norm, a.scratch, a.logits, E.sc_off, E.d_off, 0, 0, 0, core.f32w(m.eps)}
		core.cmd_dispatch(cb, c, m.sh.head, (E.N + 31) / 32, 1, 1, push[:])
		core.cmd_barrier(cb)
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.logits * 4), dstOffset = 0, size = N_VOCAB * 4}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
	} else {
		pf_norm(m, cb, b.norm3, n, b.res, b.ffo, m.output_norm, b.res, b.x * 2)
		for r0: u32 = 0; r0 < n; r0 += PF_LM_ROWS {
			rows := min(PF_LM_ROWS, n - r0)
			push := [12]u32{rows, E.N, E.K, b.x * 2 + r0 * M2_EMBD, E.K, b.lm, N_VOCAB, E.ql_off, E.d_off, E.qh_off, E.sc_off, 0}
			core.cmd_dispatch(cb, c, b.mm6, (E.N + 127) / 128, 1, 1, push[:])
			core.cmd_barrier(cb)
			region := vk.BufferCopy{srcOffset = vk.DeviceSize(b.lm) * 4, dstOffset = vk.DeviceSize(r0) * N_VOCAB * 4, size = vk.DeviceSize(rows) * N_VOCAB * 4}
			vk.CmdCopyBuffer(cb, m.acts.buf, b.all_out.buf, 1, &region)
			core.cmd_barrier(cb)
		}
	}
	region := vk.BufferCopy{srcOffset = vk.DeviceSize(b.cnt) * 4, dstOffset = vk.DeviceSize(b.io_cnt) * 4, size = vk.DeviceSize(m.n_moe * 128 * 4)}
	vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE, .SHADER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER, .COMPUTE_SHADER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	core.cmd_end(cb)
}

// Prefill `toks` at m.pos. Returns the last token's logits, or (all_logits) every token's logits, row-major.
moe_prefill :: proc(m: ^MoeModel, toks: []i32, all_logits := false) -> []f32 {
	b := &m.pf
	if m.force_decode {
		// mixed-quant model: batched prefill needs repacked Q4_0 weights / experts, so run the decode graph per token
		assert(int(m.pos) + len(toks) <= int(m.n_ctx), "prompt exceeds the context")
		logits: []f32
		out: [dynamic]f32
		if all_logits do reserve(&out, len(toks) * N_VOCAB)
		for t in toks {
			logits = moe_decode(m, t)
			if all_logits do append(&out, ..logits)
		}
		if all_logits do return out[:]
		return logits
	}
	pf_plan(m)
	use_decode := false
	if PF_MIN >= 0 {
		use_decode = len(toks) < PF_MIN
	} else {
		// batched: every ubatch stages the layers' non-resident experts (zero-copy overflow at ~1/4 the rate);
		// decode: one step per token. The crossover was ~80 tokens on the laptop (PCIe 4.0 x8), ~25 on the tower (x16).
		staged, over := 0, 0
		for li in 0 ..< m.n_moe {
			staged += b.ring_n[li]
			for e in 0 ..< M2_NE do if m.tbl[li * M2_NE + e] == 0 do over += 1
		}
		over -= staged
		bw := m.xfer_bw > 0 ? m.xfer_bw : 8e9
		n_ub := (len(toks) + int(b.ub) - 1) / int(b.ub)
		est_b := f64(n_ub) * f64((staged + 4 * over) * EXP_BYTES) / bw + f64(len(toks)) * PF_TOK_S
		est_d := f64(len(toks)) * (m.step_s > 0 ? m.step_s : 0.012)
		use_decode = est_d < est_b
	}
	if use_decode && !all_logits {
		logits: []f32
		for t in toks do logits = moe_decode(m, t)
		return logits
	}
	ctx := m.ctx
	assert(int(m.pos) + len(toks) <= int(m.n_ctx), "prompt exceeds the context")
	if all_logits && b.all_out.buf == 0 do b.all_out = core.buffer_create(ctx, int(b.ub) * N_VOCAB * 4, .Host)
	out: [dynamic]f32
	if all_logits do reserve(&out, len(toks) * N_VOCAB)
	io := ([^]u32)(m.io.mapped)
	for start := 0; start < len(toks); start += int(b.ub) {
		n := u32(min(int(b.ub), len(toks) - start))
		p := m.params.mapped
		(cast(^u32)&p[0])^ = m.pos
		(cast(^u32)&p[4])^ = n
		(cast(^u32)&p[8])^ = m.pos + n
		for i in 0 ..< int(n) do (cast(^i32)&p[16 + 4 * i])^ = toks[start + i]
		segs := make([dynamic]Seg, context.temp_allocator)
		m2_record_batch(m, n, all_logits, &segs)
		pf_submit(m, segs[:])
		m.pos += n
		// routing counts feed the cache scores and the profile
		for li in 0 ..< m.n_moe do for e in 0 ..< M2_NE {
			cn := io[int(b.io_cnt) + li * 128 + e]
			w := li * M2_NE + e
			m.counts[w] += u64(cn)
			if m.adapt do m.score[w] += f32(cn)
		}
		if all_logits do append(&out, ..([^]f32)(b.all_out.mapped)[:int(n) * N_VOCAB])
	}
	moe_cache_update(m)
	if all_logits do return out[:]
	return ([^]f32)(m.io.mapped)[:N_VOCAB]
}

// Submit one ubatch: the layers' staging copies on the transfer queue, the compute segments on the compute queue,
// ordered by the two timelines; wait for the last segment.
@(private = "file")
pf_submit :: proc(m: ^MoeModel, segs: []Seg) {
	b := &m.pf
	ctx := m.ctx
	n_moe := m.n_moe
	// transfer: copy li signals tval + li + 1, after the expert GEMMs of ring_wait[li] (cval + j + 1)
	tsis := make([]vk.SubmitInfo, n_moe, context.temp_allocator)
	ttis := make([]vk.TimelineSemaphoreSubmitInfo, n_moe, context.temp_allocator)
	twv := make([]u64, n_moe, context.temp_allocator)
	tsv := make([]u64, n_moe, context.temp_allocator)
	tstage := make([]vk.PipelineStageFlags, n_moe, context.temp_allocator)
	nt := 0
	for li in 0 ..< n_moe {
		if b.ring_n[li] == 0 do continue
		tsv[nt] = b.tval + u64(li) + 1
		ttis[nt] = {sType = .TIMELINE_SEMAPHORE_SUBMIT_INFO, signalSemaphoreValueCount = 1, pSignalSemaphoreValues = &tsv[nt]}
		tsis[nt] = {sType = .SUBMIT_INFO, pNext = &ttis[nt], commandBufferCount = 1, pCommandBuffers = &b.tcb[li], signalSemaphoreCount = 1, pSignalSemaphores = &b.tsem}
		if j := b.ring_wait[li]; j >= 0 {
			twv[nt] = b.cval + u64(j) + 1
			tstage[nt] = {.TRANSFER}
			ttis[nt].waitSemaphoreValueCount = 1
			ttis[nt].pWaitSemaphoreValues = &twv[nt]
			tsis[nt].waitSemaphoreCount = 1
			tsis[nt].pWaitSemaphores = &b.csem
			tsis[nt].pWaitDstStageMask = &tstage[nt]
		}
		nt += 1
	}
	if nt > 0 do if r := vk.QueueSubmit(ctx.xfer_queue, u32(nt), raw_data(tsis), 0); r != .SUCCESS {fmt.eprintln("staging submit failed:", r); os.exit(1)}
	// compute segments
	ns := len(segs)
	csis := make([]vk.SubmitInfo, ns, context.temp_allocator)
	ctis := make([]vk.TimelineSemaphoreSubmitInfo, ns, context.temp_allocator)
	cwv := make([]u64, 2 * ns, context.temp_allocator)
	cws := make([]vk.Semaphore, 2 * ns, context.temp_allocator)
	cst := make([]vk.PipelineStageFlags, 2 * ns, context.temp_allocator)
	csv := make([]u64, ns, context.temp_allocator)
	cbs := make([]vk.CommandBuffer, ns, context.temp_allocator)
	for sg, i in segs {
		cbs[i] = sg.cb
		csis[i] = {sType = .SUBMIT_INFO, pNext = &ctis[i], commandBufferCount = 1, pCommandBuffers = &cbs[i]}
		ctis[i] = {sType = .TIMELINE_SEMAPHORE_SUBMIT_INFO}
		nw := 0
		if sg.wait_t > 0 {cws[2 * i] = b.tsem; cwv[2 * i] = sg.wait_t; cst[2 * i] = {.COMPUTE_SHADER}; nw += 1}
		if i == 0 && m.wait_value > 0 {cws[2 * i + nw] = m.xfer_sem; cwv[2 * i + nw] = m.wait_value; cst[2 * i + nw] = {.COMPUTE_SHADER}; nw += 1}
		if nw > 0 {
			csis[i].waitSemaphoreCount = u32(nw)
			csis[i].pWaitSemaphores = &cws[2 * i]
			csis[i].pWaitDstStageMask = &cst[2 * i]
			ctis[i].waitSemaphoreValueCount = u32(nw)
			ctis[i].pWaitSemaphoreValues = &cwv[2 * i]
		}
		if sg.sig_c > 0 {
			csv[i] = sg.sig_c
			csis[i].signalSemaphoreCount = 1
			csis[i].pSignalSemaphores = &b.csem
			ctis[i].signalSemaphoreValueCount = 1
			ctis[i].pSignalSemaphoreValues = &csv[i]
		}
	}
	r := vk.QueueSubmit(ctx.queue, u32(ns), raw_data(csis), ctx.fence)
	if r == .SUCCESS do r = vk.WaitForFences(ctx.device, 1, &ctx.fence, true, 60_000_000_000)
	if r != .SUCCESS {fmt.eprintln("prefill submission failed:", r); os.exit(1)}
	_ = vk.ResetFences(ctx.device, 1, &ctx.fence)
	b.cval += u64(n_moe)
	b.tval += u64(n_moe)
}

// Submit a command buffer on the compute queue (waiting for published cache copies) and wait for it.
moe_submit :: proc(m: ^MoeModel, cb: vk.CommandBuffer) {
	ctx := m.ctx
	cbv := cb
	si := vk.SubmitInfo{sType = .SUBMIT_INFO, commandBufferCount = 1, pCommandBuffers = &cbv}
	wstage := vk.PipelineStageFlags{.COMPUTE_SHADER}
	tsi := vk.TimelineSemaphoreSubmitInfo{sType = .TIMELINE_SEMAPHORE_SUBMIT_INFO, waitSemaphoreValueCount = 1, pWaitSemaphoreValues = &m.wait_value}
	if m.wait_value > 0 {
		si.pNext = &tsi
		si.waitSemaphoreCount = 1
		si.pWaitSemaphores = &m.xfer_sem
		si.pWaitDstStageMask = &wstage
	}
	r := vk.QueueSubmit(ctx.queue, 1, &si, ctx.fence)
	if r == .SUCCESS do r = vk.WaitForFences(ctx.device, 1, &ctx.fence, true, 60_000_000_000)
	if r != .SUCCESS {fmt.eprintln("prefill submission failed:", r); os.exit(1)}
	_ = vk.ResetFences(ctx.device, 1, &ctx.fence)
}

// ============================================================================
// Merged from lfm2moe_cmd.odin
// ============================================================================

// Commands for the MoE (expert offload) model.


MOE_BOS :: 124894 // <|startoftext|>

// MoE prefill ubatch: 2048 unless -ub is given (each ubatch stages the non-resident experts once, so bigger
// ubatches amortize PCIe: pp2048 1370 -> 2455 t/s on the laptop for 19 fewer cache slots)
moe_ubatch :: proc(a: core.Args) -> u32 {return a.ubatch_set ? u32(a.ubatch) : 2048}

@(private = "file")
read_tokens :: proc(a: core.Args) -> []i32 {
	src := a.tokens
	if src == "" && a.file != "" {
		data, err := os.read_entire_file_from_path(a.file, context.allocator)
		if err != nil {fmt.eprintln("cannot read", a.file); return nil}
		src = strings.trim_space(string(data))
	}
	toks: [dynamic]i32
	for s in strings.split(src, ",") do if len(strings.trim_space(s)) > 0 do append(&toks, i32(core.atoi(strings.trim_space(s))))
	return toks[:]
}

// Greedy generation from a token prompt (prompt fed through the decode path), with timing and cache statistics.
cmd_moe_gen :: proc(ctx: ^core.VkCtx, a: core.Args) {
	m: MoeModel
	if os.get_env("GOJO_PROF", context.temp_allocator) != "" do core.prof.enabled = true
	n_ctx := a.n_ctx > 0 ? a.n_ctx : 4096
	if !moe_load(&m, ctx, a.model, u32(n_ctx), a.cache_mib, a.threads, moe_ubatch(a)) do return
	defer moe_destroy(&m)
	prompt := read_tokens(a)
	if len(prompt) == 0 do prompt = []i32{1}
	reps := max(a.reps, 1)
	for rep in 0 ..< reps {
		moe_reset(&m)
		m.hits, m.lookups = 0, 0
		moe_cpu_stats_reset()
		t0 := time.tick_now()
		logits := moe_prefill(&m, prompt)
		if core.prof.enabled {
			if os.get_env("GOJO_PROF_PF", context.temp_allocator) != "" do moe_prof_report(&m)
			moe_rerecord_decode(&m) // the prefill recording took over the timestamp queries
		}
		tp := time.duration_seconds(time.tick_since(t0))
		out: [dynamic]i32
		defer delete(out)
		t1 := time.tick_now()
		for _ in 0 ..< a.n_gen {
			best := i32(slice.max_index(logits))
			append(&out, best)
			logits = moe_decode(&m, best)
		}
		tg := time.duration_seconds(time.tick_since(t1))
		if core.prof.enabled do moe_prof_report(&m)
		fmt.eprintfln("rep %d: prompt %d tok %.1f t/s | gen %d tok %.2f t/s", rep, len(prompt), f64(len(prompt)) / tp, a.n_gen, f64(a.n_gen) / tg)
		moe_stats_print(&m)
		if rep == reps - 1 do fmt.println(out[:])
	}
	if path := os.get_env("GOJO_MOE_PROFILE_OUT", context.temp_allocator); path != "" {
		_ = os.write_entire_file(path, slice.to_bytes(m.counts))
		fmt.eprintln("routing profile written to", path)
	}
}

// KL divergence against a llama-perplexity --kl-divergence-base file, scoring the second half of each chunk.
cmd_moe_kld :: proc(ctx: ^core.VkCtx, a: core.Args) {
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
	m: MoeModel
	if !moe_load(&m, ctx, a.model, u32(n_ctx), a.cache_mib, a.threads, moe_ubatch(a)) do return
	defer moe_destroy(&m)
	batched := os.get_env("GOJO_KLD_DECODE", context.temp_allocator) == ""
	st: core.KLD_Stats
	t0 := time.tick_now()
	for c in 0 ..< n_chunk {
		moe_reset(&m)
		toks := tokens[c * n_ctx:][:n_ctx]
		// llama-perplexity evaluates every chunk with its first token replaced by BOS (when the vocab adds BOS; the
		// file's first token is then BOS); the base file keeps the original tokens
		if tokens[0] == MOE_BOS do toks[0] = MOE_BOS
		if batched {
			all := moe_prefill(&m, toks[:n_ctx - 1], true)
			for i in first ..< n_ctx - 1 do core.kld_token(all[i * N_VOCAB:][:N_VOCAB], lp[c * per_chunk + (i - first) * nv:][:nv], int(toks[i + 1]), &st)
			delete(all)
		} else {
			for i in 0 ..< n_ctx - 1 {
				logits := moe_decode(&m, toks[i])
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
	fmt.printfln("====== gojo-moe KL divergence vs %s ======", a.file)
	fmt.printfln("chunks: %d  tokens scored: %d  time: %.1fs", n_chunk, st.count, dt)
	fmt.printfln("PPL(gojo)        : %.4f", math.exp(st.sum_nll / N))
	fmt.printfln("PPL(base)        : %.4f", math.exp(st.sum_nll_base / N))
	fmt.printfln("Mean    KLD      : %.6f ± %.6f", mean_kld, sd_kld)
	fmt.printfln("99.0%%   KLD      : %.6f", q(st.klds[:], 0.99))
	fmt.printfln("Median  KLD      : %.6f", q(st.klds[:], 0.5))
	fmt.printfln("Same top p       : %.3f %%", 100 * f64(st.n_same_top) / N)
	moe_stats_print(&m)
	if path := os.get_env("GOJO_MOE_PROFILE_OUT", context.temp_allocator); path != "" {
		_ = os.write_entire_file(path, slice.to_bytes(m.counts))
		fmt.eprintln("routing profile written to", path)
	}
}

// GPU time per dispatch kind for the last decode step (combine includes the wait for the CPU's experts)
moe_prof_report :: proc(m: ^MoeModel) {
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
	fmt.eprintfln("GPU time, last step: %.1f us over %d dispatches", total, n - 1)
	keys := make([dynamic]string, context.temp_allocator)
	for k in totals do append(&keys, k)
	slice.sort(keys[:])
	for k in keys do fmt.eprintfln("  %-14s %8.1f us  (%d)", k, totals[k], counts[k])
}

lfm2moe_verify_eval :: proc(ctx: ^core.VkCtx, a: core.Args, prompt, ref_toks: []i32, ref_logits: []f32, V: int) -> (r: core.VerifyResult) {
	m: MoeModel
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : max(len(prompt) + len(ref_toks) + 16, 512))
	if !moe_load(&m, ctx, a.model, n_ctx, a.cache_mib, a.threads, moe_ubatch(a)) do return
	logits := moe_prefill(&m, prompt, false)
	sum_kl, max_kl: f64 = 0, 0
	same := 0
	kl0, st0 := core.kl_divergence_logits(ref_logits[:V], logits[:V])
	sum_kl += kl0; max_kl = max(max_kl, kl0)
	if st0 do same += 1
	t0 := time.tick_now()
	for i in 1 ..< len(ref_toks) {
		logits = moe_decode(&m, ref_toks[i - 1])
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

cmd_moe_serve :: proc(ctx: ^core.VkCtx, a: core.Args) {
	tok: core.Tokenizer
	if !core.tokenizer_load(&tok, a.model) do return
	m: MoeModel
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : 4096)
	if !moe_load(&m, ctx, a.model, n_ctx, a.cache_mib, a.threads, moe_ubatch(a)) do return
	be := core.ServeBackend{
		userdata = &m,
		reset    = proc(ud: rawptr) {moe_reset((^MoeModel)(ud))},
		prefill  = proc(ud: rawptr, toks: []i32) -> i32 {return i32(slice.max_index(moe_prefill((^MoeModel)(ud), toks, false)))},
		decode   = proc(ud: rawptr, id: i32) -> i32 {return i32(slice.max_index(moe_decode((^MoeModel)(ud), id)))},
		prefill_logits = proc(ud: rawptr, toks: []i32) -> []f32 {return moe_prefill((^MoeModel)(ud), toks, false)},
		decode_logits  = proc(ud: rawptr, id: i32) -> []f32 {return moe_decode((^MoeModel)(ud), id)},
		snap_save      = proc(ud: rawptr) -> bool {return moe_snap_save((^MoeModel)(ud))},
		snap_restore   = proc(ud: rawptr) -> bool {return moe_snap_restore((^MoeModel)(ud))},
	}
	core.serve_run(&tok, be, a.model, a.host, a.port, int(n_ctx), a.alias)
}
