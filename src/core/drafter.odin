package gojo_core

// Unified speculative drafter layer:
//   1. Context N-gram Lookup (zero weights, ~35 lines of CPU code, works on every model).
//   2. Unified Block-Parallel Drafter supporting DFlash, DFlash 2, and DSpark GGUF checkpoints:
//      - DFlash:   multi-layer target hidden-state projection + non-causal block attention.
//      - DFlash 2: + 2-tap in-block depthwise conv + pairwise path selector.
//      - DSpark:   + low-rank Markov sequential head + confidence-scheduled block truncation.

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strings"
import "core:time"
import vk "vendor:vulkan"

SPV_DFLASH_ATTN  :: #load("../../build/shaders/dflash_attn.spv")
SPV_DFLASH_OPS   :: #load("../../build/shaders/dflash_ops.spv")
SPV_DFLASH_Q8_MM :: #load("../../build/shaders/dflash_q8_mm.spv")

// ---------------------------------------------------------------- Context N-gram Lookup

// Scans the token history backwards for the most recent occurrence of the last `n`-gram
// (trying n = 4, 3, 2 in order) and proposes up to `max_k` tokens that followed that match.
// Zero weights, zero VRAM, ~1-2 us per step. Huge free speedup on code editing, JSON, RAG, and repetition.
ngram_lookup_propose :: proc(hist: []i32, out_draft: []i32) -> (k: int) {
	n_hist := len(hist)
	max_k := len(out_draft)
	if n_hist < 3 || max_k <= 0 do return 0

	for gram := min(4, n_hist - 1); gram >= 2; gram -= 1 {
		// Search backwards so we prefer the most recent matching context
		limit := n_hist - gram - 1
		for pos := limit; pos >= 0; pos -= 1 {
			match := true
			for j in 0 ..< gram {
				if hist[pos + j] != hist[n_hist - gram + j] {
					match = false
					break
				}
			}
			if match {
				avail := n_hist - (pos + gram)
				k = min(max_k, avail)
				for i in 0 ..< k do out_draft[i] = hist[pos + gram + i]
				return k
			}
		}
	}
	return 0
}

// ---------------------------------------------------------------- DFlash / DFlash 2 / DSpark

Draft_Variant :: enum {
	DFlash,
	DFlash2,
	DSpark,
}

DraftMat :: struct {
	gm:     GenMat,
	is_q8:  bool,
	qs_off: u32, // uvec4 units
	d_off:  u32, // f16 units
}

BlockDraftLayer :: struct {
	is_swa:              bool,
	attn_norm, ffn_norm: u32,
	wq, wk, wv, wo:      DraftMat,
	q_norm, k_norm:      u32,
	conv1, conv2:        u32, // DFlash 2 optional 2-tap in-block conv [2, n_embd] (0xFFFFFFFF = none)
	ffn_gate, ffn_up, ffn_down: DraftMat,
	ck_off, cv_off:      u32, // context KV cache offsets in kvbuf (f16)
}

BlockDrafter :: struct {
	ctx:                ^VkCtx,
	variant:            Draft_Variant,
	n_embd:             u32,
	n_layer:            u32,
	n_head:             u32,
	n_kv:               u32,
	hd:                 u32,
	n_ff:               u32,
	n_vocab_draft:      u32,
	block_size:         u32,
	swa_win:            u32,
	mask_token_id:      i32,
	sample_from_anchor: bool,
	markov_rank:        u32,
	has_markov:         bool,
	has_conf:           bool,
	eps:                f32,
	rope_base:          f32,
	p_min:              f32, // DSpark confidence truncation threshold (default 0.5)
	target_layer_ids:   [dynamic]int,
	fc:                 DraftMat, // projects concatenated target hidden states -> n_embd
	hidden_norm:        u32,      // 0xFFFFFFFF if none
	output_norm:        u32,
	lm_head:            DraftMat, // draft LM head [n_embd, n_vocab_draft]
	d2t_off:            u32,      // u32 table in w_u32[] mapping draft_id -> target_id (0xFFFFFFFF = identity)
	markov_w1:          DraftMat, // DSpark low-rank Markov embed [rank, n_vocab]
	markov_w2:          DraftMat, // DSpark low-rank Markov head  [rank, n_vocab_draft]
	conf_proj:          DraftMat, // DSpark confidence head [D + rank, 1]
	conf_bias:          u32,      // DSpark confidence bias [1] (0xFFFFFFFF = none)
	layers:             []BlockDraftLayer,
	gguf:               GGUF_File,
	weights, acts, kvbuf, params, io: Buffer,
	p_mv, p_gops:       Pipeline,
	p_attn, p_ops:      Pipeline,
	p_q8mm:             [9]Pipeline,
	work_cb:            vk.CommandBuffer,
	ctx_pos:            u32,
	kv_cap:             u32,
	// activation offsets (f32)
	a_tap, a_ctx, a_x, a_xn, a_q, a_bk, a_bv, a_mid, a_op, a_fg, a_fu, a_fh: u32,
	a_logits, a_markov, a_cfeat, a_conf, a_prev, a_cand, a_xq, a_xd: u32,
}

@(private = "file")
bd_opt_t :: proc(g: ^GGUF_File, names: []string) -> ^GGUF_Tensor {
	for n in names {
		if t, ok := &g.tensors[n]; ok do return t
	}
	return nil
}

@(private = "file")
bd_u_opt :: proc(g: ^GGUF_File, keys: []string, def: u64) -> u64 {
	for k in keys {
		if v, ok := g.kv[k]; ok {
			#partial switch x in v {
			case u64: return x
			case i64: return u64(x)
			}
		}
	}
	return def
}

@(private = "file")
bd_f_opt :: proc(g: ^GGUF_File, keys: []string, def: f64) -> f64 {
	for k in keys {
		if v, ok := g.kv[k]; ok {
			#partial switch x in v {
			case f64: return x
			case u64: return f64(x)
			case i64: return f64(x)
			}
		}
	}
	return def
}

@(private = "file")
bd_pk_mat :: proc(p: ^Packer, t: ^GGUF_Tensor, dry: bool) -> DraftMat {
	N := int(t.dims[1] > 0 ? t.dims[1] : 1)
	K := int(t.dims[0])
	if t.type == .Q8_0 && K % 32 == 0 {
		nb := K / 32
		qs_o := pk_alloc(p, N * nb * 32)
		d_o := pk_alloc(p, N * nb * 2)
		if !dry {
			CH :: 2048
			for r0 := 0; r0 < N; r0 += CH {
				nr := min(CH, N - r0)
				uploader_reserve(p.ctx, &p.up, p.dst, nr * nb * 34 + 64)
				qs := uploader_alloc(p.ctx, &p.up, p.dst, qs_o + r0 * nb * 32, nr * nb * 32)
				ds := uploader_alloc(p.ctx, &p.up, p.dst, d_o + r0 * nb * 2, nr * nb * 2)
				for r in 0 ..< nr {
					for b in 0 ..< nb {
						src := t.data[((r0 + r) * nb + b) * 34:]
						copy(ds[(r * nb + b) * 2:][:2], src[0:2])
						copy(qs[(r * nb + b) * 32:][:32], src[2:34])
					}
				}
			}
		}
		return DraftMat{
			gm = GenMat{type = t.type, K = u32(K), N = u32(N), bias_off = 0xFFFFFFFF},
			is_q8 = true,
			qs_off = u32(qs_o / 16),
			d_off = u32(d_o / 2),
		}
	}
	gm := GenMat{type = t.type, K = u32(K), N = u32(N), bias_off = 0xFFFFFFFF}
	off := pk_alloc(p, len(t.data))
	gm.byte_off = u64(off)
	if !dry {
		for o := 0; o < len(t.data); o += 32 << 20 {
			n := min(32 << 20, len(t.data) - o)
			dst := uploader_alloc(p.ctx, &p.up, p.dst, off + o, n)
			copy(dst, t.data[o:][:n])
		}
	}
	return DraftMat{gm = gm}
}

@(private = "file")
bd_pk_u32_table :: proc(p: ^Packer, t: ^GGUF_Tensor, dry: bool) -> u32 {
	n := int(t.dims[0])
	off := pk_alloc(p, n * 4)
	if dry do return u32(off / 4)
	dst := slice.reinterpret([]u32, uploader_alloc(p.ctx, &p.up, p.dst, off, n * 4))
	if len(t.data) == n * 8 {
		src := slice.reinterpret([]i64, t.data)
		for i in 0 ..< n do dst[i] = u32(src[i])
	} else {
		src := slice.reinterpret([]i32, t.data)
		for i in 0 ..< n do dst[i] = u32(src[i])
	}
	return u32(off / 4)
}

@(private = "file")
bd_pk_f32 :: proc(p: ^Packer, t: ^GGUF_Tensor, dry: bool) -> u32 {
	n := int(t.dims[0] * t.dims[1])
	off := pk_alloc(p, n * 4)
	if dry do return u32(off / 4)
	dst := slice.reinterpret([]f32, uploader_alloc(p.ctx, &p.up, p.dst, off, n * 4))
	#partial switch t.type {
	case .F32:  copy(dst, slice.reinterpret([]f32, t.data)[:n])
	case .F16:
		src := slice.reinterpret([]f16, t.data)
		for i in 0 ..< n do dst[i] = f32(src[i])
	case .BF16:
		src := slice.reinterpret([]u16, t.data)
		for i in 0 ..< n do dst[i] = transmute(f32)(u32(src[i]) << 16)
	case:
		fmt.panicf("drafter: unsupported f32 tensor type %v for %s", t.type, t.name)
	}
	return u32(off / 4)
}

@(private = "file")
bd_pack_weights :: proc(bd: ^BlockDrafter, p: ^Packer, dry: bool) {
	g := &bd.gguf
	if t := bd_opt_t(g, {"fc.weight", "dflash_fc.weight", "dflash.fc.weight"}); t != nil {
		bd.fc = bd_pk_mat(p, t, dry)
	}
	if t := bd_opt_t(g, {"enc.output_norm.weight", "hidden_norm.weight", "dflash_hidden_norm.weight", "dflash.hidden_norm.weight"}); t != nil {
		bd.hidden_norm = bd_pk_f32(p, t, dry)
	} else {
		bd.hidden_norm = 0xFFFFFFFF
	}
	if t := bd_opt_t(g, {"output_norm.weight", "norm.weight"}); t != nil {
		bd.output_norm = bd_pk_f32(p, t, dry)
	} else {
		bd.output_norm = 0xFFFFFFFF
	}
	if t := bd_opt_t(g, {"output.weight", "lm_head.weight"}); t != nil {
		bd.lm_head = bd_pk_mat(p, t, dry)
		bd.n_vocab_draft = bd.lm_head.gm.N
	}
	if t := bd_opt_t(g, {"d2t"}); t != nil {
		bd.d2t_off = bd_pk_u32_table(p, t, dry)
	} else {
		bd.d2t_off = 0xFFFFFFFF
	}
	if t := bd_opt_t(g, {"markov_w1.weight", "markov_w1", "markov_head.markov_w1.weight"}); t != nil {
		bd.markov_w1 = bd_pk_mat(p, t, dry)
		bd.markov_rank = bd.markov_w1.gm.K
		bd.has_markov = true
	}
	if t := bd_opt_t(g, {"markov_w2.weight", "markov_w2", "markov_head.markov_w2.weight"}); t != nil {
		bd.markov_w2 = bd_pk_mat(p, t, dry)
	}
	if t := bd_opt_t(g, {"conf_proj.weight", "conf_proj", "confidence_head.proj.weight"}); t != nil {
		bd.conf_proj = bd_pk_mat(p, t, dry)
		bd.has_conf = true
	}
	if t := bd_opt_t(g, {"conf_proj.bias", "confidence_head.proj.bias"}); t != nil {
		bd.conf_bias = bd_pk_f32(p, t, dry)
	} else {
		bd.conf_bias = 0xFFFFFFFF
	}

	for il in 0 ..< int(bd.n_layer) {
		L := &bd.layers[il]
		tn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}
		L.attn_norm = bd_pk_f32(p, gguf_tensor(g, tn(il, "attn_norm.weight")), dry)
		L.ffn_norm = bd_pk_f32(p, gguf_tensor(g, tn(il, "ffn_norm.weight")), dry)
		L.wq = bd_pk_mat(p, gguf_tensor(g, tn(il, "attn_q.weight")), dry)
		L.wk = bd_pk_mat(p, gguf_tensor(g, tn(il, "attn_k.weight")), dry)
		L.wv = bd_pk_mat(p, gguf_tensor(g, tn(il, "attn_v.weight")), dry)
		L.wo = bd_pk_mat(p, gguf_tensor(g, tn(il, "attn_output.weight")), dry)
		L.q_norm = 0xFFFFFFFF
		L.k_norm = 0xFFFFFFFF
		if t := bd_opt_t(g, {tn(il, "attn_q_norm.weight")}); t != nil do L.q_norm = bd_pk_f32(p, t, dry)
		if t := bd_opt_t(g, {tn(il, "attn_k_norm.weight")}); t != nil do L.k_norm = bd_pk_f32(p, t, dry)
		L.conv1 = 0xFFFFFFFF
		L.conv2 = 0xFFFFFFFF
		if t := bd_opt_t(g, {tn(il, "conv1.weight"), tn(il, "in_block_conv1.weight")}); t != nil do L.conv1 = bd_pk_f32(p, t, dry)
		if t := bd_opt_t(g, {tn(il, "conv2.weight"), tn(il, "in_block_conv2.weight")}); t != nil do L.conv2 = bd_pk_f32(p, t, dry)
		L.ffn_gate = bd_pk_mat(p, gguf_tensor(g, tn(il, "ffn_gate.weight")), dry)
		L.ffn_up = bd_pk_mat(p, gguf_tensor(g, tn(il, "ffn_up.weight")), dry)
		L.ffn_down = bd_pk_mat(p, gguf_tensor(g, tn(il, "ffn_down.weight")), dry)
		if !dry do uploader_flush(bd.ctx, &p.up)
	}
}

// Load a DFlash / DFlash 2 / DSpark GGUF draft model checkpoint.
dflash_load :: proc(bd: ^BlockDrafter, ctx: ^VkCtx, path: string, n_ctx: u32, p_min: f32 = 0.5) -> bool {
	bd.ctx = ctx
	ok: bool
	bd.gguf, ok = gguf_open(path)
	if !ok do return false
	g := &bd.gguf

	arch := "dflash"
	if v, has := g.kv["general.architecture"]; has {
		if s, is_s := v.(string); is_s do arch = s
	}
	ak :: proc(a, k: string) -> string {return fmt.tprintf("%s.%s", a, k)}
	bd.n_embd = u32(bd_u_opt(g, {ak(arch, "embedding_length"), "dflash.embedding_length", "dspark.embedding_length"}, 2048))
	bd.n_layer = u32(bd_u_opt(g, {ak(arch, "block_count"), "dflash.block_count", "dspark.block_count"}, 4))
	bd.n_head = u32(bd_u_opt(g, {ak(arch, "attention.head_count"), "dflash.attention.head_count"}, 16))
	bd.n_kv = u32(bd_u_opt(g, {ak(arch, "attention.head_count_kv"), "dflash.attention.head_count_kv"}, u64(bd.n_head)))
	bd.hd = u32(bd_u_opt(g, {ak(arch, "attention.key_length")}, u64(bd.n_embd / bd.n_head)))
	bd.n_ff = u32(bd_u_opt(g, {ak(arch, "feed_forward_length")}, u64(bd.n_embd * 3)))
	bd.block_size = u32(bd_u_opt(g, {ak(arch, "block_size"), "dflash.block_size", "dspark.block_size"}, 8))
	bd.swa_win = u32(bd_u_opt(g, {ak(arch, "attention.sliding_window"), "dflash.attention.sliding_window"}, 0))
	bd.mask_token_id = i32(bd_u_opt(g, {"tokenizer.ggml.mask_token_id", ak(arch, "mask_token_id"), "dflash.mask_token_id", "dspark.noise_token_id"}, 0))
	bd.sample_from_anchor = true
	if v, has := g.kv["dflash.sample_from_anchor"]; has {
		if b, is_b := v.(bool); is_b do bd.sample_from_anchor = b
	}
	bd.markov_rank = u32(bd_u_opt(g, {"dspark.markov_rank", ak(arch, "markov_rank")}, 256))
	bd.eps = f32(bd_f_opt(g, {ak(arch, "attention.layer_norm_rms_epsilon")}, 1e-6))
	bd.rope_base = f32(bd_f_opt(g, {ak(arch, "rope.freq_base")}, 1000000.0))
	bd.p_min = p_min
	bd.kv_cap = n_ctx

	for k in ([]string{ak(arch, "target_layers"), "dflash.target_layers", ak(arch, "target_layer_ids"), "dflash.target_layer_ids", "dspark.target_layer_ids"}) {
		if v, has := g.kv[k]; has {
			if arr, is_arr := v.([]GGUF_Value); is_arr {
				for x in arr do append(&bd.target_layer_ids, int(gv_int(x)))
				break
			}
		}
	}

	// Auto-detect variant from tensors
	if bd_opt_t(g, {"markov_w1", "markov_w1.weight", "conf_proj", "conf_proj.weight"}) != nil {
		bd.variant = .DSpark
	} else if bd_opt_t(g, {"blk.0.conv1.weight", "blk.0.in_block_conv1.weight"}) != nil {
		bd.variant = .DFlash2
	} else {
		bd.variant = .DFlash
	}

	bd.layers = make([]BlockDraftLayer, bd.n_layer)
	if v, has := g.kv[ak(arch, "attention.sliding_window_pattern")]; has {
		if arr, is_arr := v.([]GGUF_Value); is_arr {
			for il in 0 ..< min(int(bd.n_layer), len(arr)) {
				if b, is_b := arr[il].(bool); is_b do bd.layers[il].is_swa = b
			}
		}
	}
	p := Packer{ctx = ctx, dst = &bd.weights}
	bd_pack_weights(bd, &p, true)
	wsize := align_up(p.off, 256)
	bd.weights = buffer_create(ctx, max(wsize, 256), .Device)
	t0 := time.now()
	p.off = 0
	uploader_init(ctx, &p.up, 32 << 20)
	bd_pack_weights(bd, &p, false)
	uploader_destroy(ctx, &p.up)
	gguf_close(&bd.gguf)

	// Context KV cache per draft layer
	kvo: u32 = 0
	for &L in bd.layers {
		L.ck_off = kvo; kvo += bd.kv_cap * bd.n_kv * bd.hd
		L.cv_off = kvo; kvo += bd.kv_cap * bd.n_kv * bd.hd
	}
	bd.kvbuf = buffer_create(ctx, max(int(kvo) * 2, 256), .Device)

	// Activation plan for block size B (and inject micro-batch up to B)
	B := max(bd.block_size, 8)
	o: u32 = 0
	A :: proc(o: ^u32, n: u32) -> u32 {r := o^; o^ += (n + 63) &~ 63; return r}
	n_tap := max(u32(len(bd.target_layer_ids)), 1)
	bd.a_tap = A(&o, B * n_tap * bd.n_embd)
	bd.a_ctx = A(&o, B * bd.n_embd)
	bd.a_x = A(&o, B * bd.n_embd)
	bd.a_xn = A(&o, B * bd.n_embd)
	bd.a_q = A(&o, B * bd.n_head * bd.hd)
	bd.a_bk = A(&o, B * bd.n_kv * bd.hd)
	bd.a_bv = A(&o, B * bd.n_kv * bd.hd)
	bd.a_mid = A(&o, B * max(bd.n_embd, bd.n_head * bd.hd))
	bd.a_op = A(&o, B * bd.n_embd)
	bd.a_fg = A(&o, B * bd.n_ff)
	bd.a_fu = A(&o, B * bd.n_ff)
	bd.a_fh = A(&o, B * bd.n_ff)
	bd.a_logits = A(&o, B * max(bd.n_vocab_draft, 1))
	bd.a_markov = A(&o, max(bd.markov_rank, 64))
	bd.a_cfeat = A(&o, bd.n_embd + max(bd.markov_rank, 64))
	bd.a_conf = A(&o, B)
	bd.a_prev = A(&o, 64)
	bd.a_cand = A(&o, 256)
	max_k := max(n_tap * bd.n_embd, max(bd.n_ff, bd.n_embd + max(bd.markov_rank, 64)))
	bd.a_xq = A(&o, B * (max_k / 4))
	bd.a_xd = A(&o, B * (max_k / 32))
	bd.acts = buffer_create(ctx, int(o) * 4, .Device)
	bd.params = buffer_create(ctx, 256, .Device_Host)
	bd.io = buffer_create(ctx, align_up(int(B * 2) * 4, 256), .Host)

	bd.p_mv = pipeline_create(ctx, "generic_mv", SPV_GEN_MV)
	bd.p_gops = pipeline_create(ctx, "generic_ops", SPV_GEN_OPS)
	bd.p_attn = pipeline_create(ctx, "dflash_attn", SPV_DFLASH_ATTN)
	bd.p_ops = pipeline_create(ctx, "dflash_ops", SPV_DFLASH_OPS)
	for m in u32(1) ..= 8 {
		bd.p_q8mm[m] = pipeline_create(ctx, "dflash_q8_mm", SPV_DFLASH_Q8_MM, {m})
	}
	bd.work_cb = cmd_alloc(ctx)

	fmt.eprintfln("drafter [%v]: %dL d=%d h=%d/%d B=%d V=%d mask=%d swa=%d taps=%v | %.1f MiB loaded in %.2fs",
		bd.variant, bd.n_layer, bd.n_embd, bd.n_head, bd.n_kv, bd.block_size, bd.n_vocab_draft, bd.mask_token_id,
		bd.swa_win, bd.target_layer_ids, f64(wsize) / (1 << 20), time.duration_seconds(time.since(t0)))
	return true
}

@(private = "file")
bd_quant_x :: proc(bd: ^BlockDrafter, cb: vk.CommandBuffer, M, K, x_off: u32) {
	pc := [11]u32{0, 0, 0, K, M, x_off, bd.a_xq, 0, 0, 4, bd.a_xd}
	cmd_dispatch(cb, bd.ctx, bd.p_q8mm[1], (K + 511) / 512, M, 1, pc[:])
	cmd_barrier(cb)
}

@(private = "file")
bd_mm_q :: proc(bd: ^BlockDrafter, cb: vk.CommandBuffer, W: DraftMat, M, x_f32_off, y_off: u32, mode: u32 = 0, barrier := true) {
	if W.is_q8 && M >= 1 && M <= 8 {
		pc := [11]u32{W.qs_off, W.d_off, W.gm.N, W.gm.K, M, bd.a_xq, y_off, 0, 0, mode, bd.a_xd}
		cmd_dispatch(cb, bd.ctx, bd.p_q8mm[M], (W.gm.N + 3) / 4, 1, 1, pc[:])
	} else {
		pc := [12]u32{u32(W.gm.byte_off), u32(W.gm.byte_off >> 32), u32(W.gm.type), W.gm.N, W.gm.K, x_f32_off, y_off, mode == 1 ? 2 : 0, 0, 0, f32w(1.0), W.gm.bias_off}
		cmd_dispatch(cb, bd.ctx, bd.p_mv, min(W.gm.N, 65535), M, 1, pc[:])
	}
	if barrier do cmd_barrier(cb)
}

@(private = "file")
bd_mm :: proc(bd: ^BlockDrafter, cb: vk.CommandBuffer, W: DraftMat, M, x_off, y_off: u32, mode: u32 = 0) {
	if W.is_q8 && M >= 1 && M <= 8 do bd_quant_x(bd, cb, M, W.gm.K, x_off)
	bd_mm_q(bd, cb, W, M, x_off, y_off, mode, true)
}

@(private = "file")
bd_gops :: proc(bd: ^BlockDrafter, cb: vk.CommandBuffer, gx, gy, gz: u32, op, a, b, c, w, w2, p0, p1, p2, p3: u32, f0: f32 = 0, f1: f32 = 0) {
	pc := [12]u32{op, a, b, c, w, w2, p0, p1, p2, p3, f32w(f0), f32w(f1)}
	cmd_dispatch(cb, bd.ctx, bd.p_gops, gx, gy, gz, pc[:])
	cmd_barrier(cb)
}

dflash_reset :: proc(bd: ^BlockDrafter) {
	vk_bind_buffers(bd.ctx, {&bd.weights, &bd.acts, &bd.kvbuf, &bd.params, &bd.io})
	cb := bd.work_cb
	cmd_begin(bd.ctx, cb, true)
	vk.CmdFillBuffer(cb, bd.kvbuf.buf, 0, vk.DeviceSize(vk.WHOLE_SIZE), 0)
	cmd_end(cb)
	submit_wait(bd.ctx, cb)
	bd.ctx_pos = 0
}

// Record KV injection for `m_tok` (1..8) tokens whose concatenated target features are in `bd.acts[bd.a_tap]`
// starting at `inj_pos`. Assumes `bd` buffers are bound.
dflash_record_inject :: proc(bd: ^BlockDrafter, cb: vk.CommandBuffer, m_tok: u32, inj_pos: u32) {
	pos_val := inj_pos
	vk.CmdUpdateBuffer(cb, bd.params.buf, 0, 4, &pos_val)
	cmd_barrier(cb)
	// 1. fc: [m_tok, n_tap * n_embd] -> a_ctx [m_tok, n_embd]
	bd_mm(bd, cb, bd.fc, m_tok, bd.a_tap, bd.a_ctx)
	// 2. hidden_norm (enc.output_norm) in-place on a_ctx
	if bd.hidden_norm != 0xFFFFFFFF {
		bd_gops(bd, cb, 1, m_tok, 1, 0, bd.a_ctx, 0, bd.a_ctx, bd.hidden_norm, 0xFFFFFFFF, bd.n_embd, bd.n_embd, 0, 0, bd.eps)
	}
	// 3. Project context K/V per layer, apply k_norm + NeoX RoPE, store to kvbuf
	bd_quant_x(bd, cb, m_tok, bd.n_embd, bd.a_ctx)
	for &L in bd.layers {
		bd_mm_q(bd, cb, L.wk, m_tok, bd.a_ctx, bd.a_bk, 0, false)
		bd_mm_q(bd, cb, L.wv, m_tok, bd.a_ctx, bd.a_bv, 0, true)
		bd_gops(bd, cb, bd.n_kv, m_tok, 1, 4, bd.a_bk, 0, 0, L.k_norm, 0xFFFFFFFF, bd.n_kv, 0, bd.hd, 1, bd.rope_base, bd.eps)
		bd_gops(bd, cb, (bd.n_kv * bd.hd + 255) / 256, m_tok, 1, 5, bd.a_bk, bd.a_bv, L.ck_off, L.cv_off, 0, bd.n_kv * bd.hd, 0, bd.kv_cap, 0)
	}
	bd.ctx_pos = inj_pos + m_tok
}

// Inject `n_tok` concatenated target features from `src_buf` at f32 offset `src_f32_off` (chunked by <= 8).
dflash_inject_from :: proc(bd: ^BlockDrafter, src_buf: vk.Buffer, src_f32_off: u32, n_tok: u32, pos0: u32) {
	n_tap := u32(len(bd.target_layer_ids))
	row_f32 := n_tap * bd.n_embd
	vk_bind_buffers(bd.ctx, {&bd.weights, &bd.acts, &bd.kvbuf, &bd.params, &bd.io})
	for s := u32(0); s < n_tok; s += 8 {
		m_tok := min(u32(8), n_tok - s)
		cb := bd.work_cb
		cmd_begin(bd.ctx, cb, true)
		reg := vk.BufferCopy{
			srcOffset = vk.DeviceSize(src_f32_off + s * row_f32) * 4,
			dstOffset = vk.DeviceSize(bd.a_tap) * 4,
			size = vk.DeviceSize(m_tok * row_f32) * 4,
		}
		vk.CmdCopyBuffer(cb, src_buf, bd.acts.buf, 1, &reg)
		cmd_barrier(cb)
		dflash_record_inject(bd, cb, m_tok, pos0 + s)
		cmd_end(cb)
		submit_wait(bd.ctx, cb)
	}
}

// Combined optional KV inject (n_inj <= 8) + full DSpark/DFlash block draft (B tokens) in ONE submit.
// Expects:
//   - if n_inj > 0: `tap_buf[tap_f32_off ..]` holds n_inj concatenated target features [n_inj, n_tap * n_embd] f32
//   - `emb_buf[emb_f32_off ..]` holds B target embeddings [B, n_embd] f32 for [anchor_tok, mask, mask, ...]
// Returns drafted target token IDs in `out_toks[0..B-1]` and confidences in `out_conf[0..B-1]`.
dflash_draft_step :: proc(
	bd: ^BlockDrafter,
	anchor_tok: i32,
	pos: u32,
	tap_buf: vk.Buffer, tap_f32_off: u32, n_inj: u32, inj_pos: u32,
	emb_buf: vk.Buffer, emb_f32_off: u32,
	out_toks: []i32, out_conf: []f32,
) {
	B := bd.block_size
	n_tap := u32(len(bd.target_layer_ids))
	prof_on := os.get_env("GOJO_DRAFT_PROF", context.temp_allocator) != ""
	vk_bind_buffers(bd.ctx, {&bd.weights, &bd.acts, &bd.kvbuf, &bd.params, &bd.io})
	cb := bd.work_cb
	cmd_begin(bd.ctx, cb, true)
	if prof_on {
		vk.CmdResetQueryPool(cb, bd.ctx.query_pool, 0, 16)
		vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, bd.ctx.query_pool, 0)
	}

	if n_inj > 0 {
		reg := vk.BufferCopy{
			srcOffset = vk.DeviceSize(tap_f32_off) * 4,
			dstOffset = vk.DeviceSize(bd.a_tap) * 4,
			size = vk.DeviceSize(n_inj * n_tap * bd.n_embd) * 4,
		}
		vk.CmdCopyBuffer(cb, tap_buf, bd.acts.buf, 1, &reg)
		cmd_barrier(cb)
		dflash_record_inject(bd, cb, n_inj, inj_pos)
	}
	if prof_on do vk.CmdWriteTimestamp(cb, {.BOTTOM_OF_PIPE}, bd.ctx.query_pool, 1)

	// Copy block embeddings [B, n_embd] -> bd.a_x
	ereg := vk.BufferCopy{
		srcOffset = vk.DeviceSize(emb_f32_off) * 4,
		dstOffset = vk.DeviceSize(bd.a_x) * 4,
		size = vk.DeviceSize(B * bd.n_embd) * 4,
	}
	vk.CmdCopyBuffer(cb, emb_buf, bd.acts.buf, 1, &ereg)
	pos_val := pos
	vk.CmdUpdateBuffer(cb, bd.params.buf, 0, 4, &pos_val)
	cmd_barrier(cb)

	scale := f32(1.0 / math.sqrt(f64(bd.hd)))
	for &L in bd.layers {
		// 1. attn_norm + quantize once for Q/K/V
		bd_gops(bd, cb, 1, B, 1, 0, bd.a_x, 0, bd.a_xn, L.attn_norm, 0xFFFFFFFF, bd.n_embd, bd.n_embd, 0, 0, bd.eps)
		bd_quant_x(bd, cb, B, bd.n_embd, bd.a_xn)
		// 2. Q, K, V projections (independent — single barrier after all 3)
		bd_mm_q(bd, cb, L.wq, B, bd.a_xn, bd.a_q, 0, false)
		bd_mm_q(bd, cb, L.wk, B, bd.a_xn, bd.a_bk, 0, false)
		bd_mm_q(bd, cb, L.wv, B, bd.a_xn, bd.a_bv, 0, true)
		// 3. Q/K RMSNorm + NeoX RoPE (independent — single barrier)
		pc_q := [12]u32{4, bd.a_q, 0, 0, L.q_norm, 0xFFFFFFFF, bd.n_head, 0, bd.hd, 1, f32w(bd.rope_base), f32w(bd.eps)}
		cmd_dispatch(cb, bd.ctx, bd.p_gops, bd.n_head, B, 1, pc_q[:])
		bd_gops(bd, cb, bd.n_kv, B, 1, 4, bd.a_bk, 0, 0, L.k_norm, 0xFFFFFFFF, bd.n_kv, 0, bd.hd, 1, bd.rope_base, bd.eps)
		// 4. Non-causal cross+self block attention
		s_start: u32 = (L.is_swa && bd.swa_win > 0 && bd.ctx_pos > bd.swa_win) ? (bd.ctx_pos - bd.swa_win) : 0
		pa := [14]u32{bd.a_q, bd.a_bk, bd.a_bv, L.ck_off, L.cv_off, bd.a_mid, bd.n_head, bd.n_kv, bd.hd, bd.ctx_pos, B, bd.kv_cap, f32w(scale), s_start}
		cmd_dispatch(cb, bd.ctx, bd.p_attn, bd.n_head, (B + 3) / 4, 1, pa[:])
		cmd_barrier(cb)
		// 5. O proj + residual add
		bd_mm(bd, cb, L.wo, B, bd.a_mid, bd.a_op)
		bd_gops(bd, cb, (B * bd.n_embd + 255) / 256, 1, 1, 1, bd.a_x, bd.a_op, bd.a_x, 0, 0, B * bd.n_embd, 0, 0, 0, 1.0)
		// 6. FFN norm + quantize once for gate/up + SwiGLU FFN + residual add
		bd_gops(bd, cb, 1, B, 1, 0, bd.a_x, 0, bd.a_xn, L.ffn_norm, 0xFFFFFFFF, bd.n_embd, bd.n_embd, 0, 0, bd.eps)
		bd_quant_x(bd, cb, B, bd.n_embd, bd.a_xn)
		bd_mm_q(bd, cb, L.ffn_gate, B, bd.a_xn, bd.a_fg, 0, false)
		bd_mm_q(bd, cb, L.ffn_up, B, bd.a_xn, bd.a_fu, 0, true)
		bd_gops(bd, cb, (bd.n_ff + 255) / 256, B, 1, 2, bd.a_fg, bd.a_fu, bd.a_fh, 0, 0, bd.n_ff, 0, 0, 0)
		bd_mm(bd, cb, L.ffn_down, B, bd.a_fh, bd.a_op)
		bd_gops(bd, cb, (B * bd.n_embd + 255) / 256, 1, 1, 1, bd.a_x, bd.a_op, bd.a_x, 0, 0, B * bd.n_embd, 0, 0, 0, 1.0)
	}

	// Final norm + draft LM head -> a_logits [B, n_vocab_draft]
	if prof_on do vk.CmdWriteTimestamp(cb, {.BOTTOM_OF_PIPE}, bd.ctx.query_pool, 2)
	bd_gops(bd, cb, 1, B, 1, 0, bd.a_x, 0, bd.a_xn, bd.output_norm, 0xFFFFFFFF, bd.n_embd, bd.n_embd, 0, 0, bd.eps)
	bd_mm(bd, cb, bd.lm_head, B, bd.a_xn, bd.a_logits)
	if prof_on do vk.CmdWriteTimestamp(cb, {.BOTTOM_OF_PIPE}, bd.ctx.query_pool, 3)

	// Sequential Markov + Confidence + Argmax chain across the B block positions (zero CPU-GPU syncs!)
	prev_u := u32(anchor_tok)
	vk.CmdUpdateBuffer(cb, bd.acts.buf, vk.DeviceSize(bd.a_prev) * 4, 4, &prev_u)
	cmd_barrier(cb)

	start_i: u32 = bd.sample_from_anchor ? 0 : 1
	end_i := min(B, start_i + u32(len(out_toks)))
	for i := start_i; i < end_i; i += 1 {
		out_slot := i - start_i
		lg_off := bd.a_logits + i * bd.n_vocab_draft
		if bd.has_markov {
			// markov_w1[act_u[a_prev]] -> a_markov [rank]
			pm1 := [11]u32{bd.markov_w1.qs_off, bd.markov_w1.d_off, bd.markov_w1.gm.N, bd.markov_w1.gm.K, 1, 0, bd.a_markov, 0, 0, 3, bd.a_prev}
			cmd_dispatch(cb, bd.ctx, bd.p_q8mm[1], 1, 1, 1, pm1[:])
			cmd_barrier(cb)
			// logits[i] += markov_w2 @ a_markov
			bd_mm(bd, cb, bd.markov_w2, 1, bd.a_markov, lg_off, 1)
		}
		// Confidence head BEFORE updating a_prev (only needed when p_min > 0)
		if bd.has_conf && bd.p_min > 0 {
			r1 := vk.BufferCopy{srcOffset = vk.DeviceSize(bd.a_xn + i * bd.n_embd) * 4, dstOffset = vk.DeviceSize(bd.a_cfeat) * 4, size = vk.DeviceSize(bd.n_embd) * 4}
			r2 := vk.BufferCopy{srcOffset = vk.DeviceSize(bd.a_markov) * 4, dstOffset = vk.DeviceSize(bd.a_cfeat + bd.n_embd) * 4, size = vk.DeviceSize(bd.markov_rank) * 4}
			if bd.has_markov {
				regs := [2]vk.BufferCopy{r1, r2}
				vk.CmdCopyBuffer(cb, bd.acts.buf, bd.acts.buf, 2, &regs[0])
			} else {
				vk.CmdCopyBuffer(cb, bd.acts.buf, bd.acts.buf, 1, &r1)
			}
			cmd_barrier(cb)
			bd_mm(bd, cb, bd.conf_proj, 1, bd.a_cfeat, bd.a_conf)
			pc4 := [9]u32{4, bd.a_conf, 0, 0, bd.conf_bias, 1, B + out_slot, 0, f32w(1.0)}
			cmd_dispatch(cb, bd.ctx, bd.p_ops, 1, 1, 1, pc4[:])
		}
		// Parallel 2-stage Argmax(logits[i]) -> d2t -> io_u[out_slot] & act_u[a_prev]
		pa5 := [9]u32{5, lg_off, bd.a_cand, 0, 0xFFFFFFFF, bd.n_vocab_draft, 0, 0, f32w(1.0)}
		cmd_dispatch(cb, bd.ctx, bd.p_ops, 64, 1, 1, pa5[:])
		cmd_barrier(cb)
		pa6 := [9]u32{6, bd.a_cand, bd.a_prev, bd.d2t_off, 0xFFFFFFFF, 64, out_slot, 0, f32w(1.0)}
		cmd_dispatch(cb, bd.ctx, bd.p_ops, 1, 1, 1, pa6[:])
		cmd_barrier(cb)
	}

	if prof_on do vk.CmdWriteTimestamp(cb, {.BOTTOM_OF_PIPE}, bd.ctx.query_pool, 4)
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.SHADER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.COMPUTE_SHADER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	cmd_end(cb)
	submit_wait(bd.ctx, cb)
	if prof_on {
		tsv: [5]u64
		if vk.GetQueryPoolResults(bd.ctx.device, bd.ctx.query_pool, 0, 5, 40, &tsv[0], 8, {._64, .WAIT}) == .SUCCESS {
			ns := bd.ctx.timestamp_ns * 1e-3 // us
			fmt.eprintfln("draft prof (us): inject=%.0f layers=%.0f lm_head=%.0f markov+argmax=%.0f total=%.0f",
				f64(tsv[1] - tsv[0]) * ns, f64(tsv[2] - tsv[1]) * ns, f64(tsv[3] - tsv[2]) * ns,
				f64(tsv[4] - tsv[3]) * ns, f64(tsv[4] - tsv[0]) * ns)
		}
	}

	iu := ([^]u32)(bd.io.mapped)
	if_ := ([^]f32)(bd.io.mapped)
	n_out := int(B - start_i)
	for i in 0 ..< min(n_out, len(out_toks)) do out_toks[i] = i32(iu[i])
	for i in 0 ..< min(n_out, len(out_conf)) do out_conf[i] = bd.has_conf ? if_[int(B) + i] : 1.0
}

// DFlash 2 pairwise path selector:
// Given per-position top-K candidate log-probs `cand_lp[B][K]` and pairwise transition bonuses
// `pair_score[B-1][K][K]`, finds the highest-scoring coherent token path via dynamic programming (Viterbi).
dflash2_select_path :: proc(cand_ids: []i32, cand_lp: []f32, pair_bonus: []f32, B, K: int, out_ids: []i32) {
	if B <= 0 || K <= 0 do return
	dp := make([]f32, B * K, context.temp_allocator)
	bt := make([]int, B * K, context.temp_allocator)

	for c in 0 ..< K {
		dp[c] = cand_lp[c]
		bt[c] = -1
	}
	for b in 1 ..< B {
		for c in 0 ..< K {
			best_v: f32 = -1e30
			best_p := 0
			for prev in 0 ..< K {
				bonus: f32 = len(pair_bonus) > 0 ? pair_bonus[((b - 1) * K + prev) * K + c] : 0
				v := dp[(b - 1) * K + prev] + bonus + cand_lp[b * K + c]
				if v > best_v {
					best_v = v
					best_p = prev
				}
			}
			dp[b * K + c] = best_v
			bt[b * K + c] = best_p
		}
	}
	best_last := 0
	for c in 1 ..< K {
		if dp[(B - 1) * K + c] > dp[(B - 1) * K + best_last] do best_last = c
	}
	cur := best_last
	for b := B - 1; b >= 0; b -= 1 {
		out_ids[b] = cand_ids[b * K + cur]
		if b > 0 do cur = bt[b * K + cur]
	}
}

// DSpark confidence-scheduled prefix truncation:
// Keeps the longest prefix whose per-position survival confidence >= p_min.
dspark_truncate_prefix :: proc(conf: []f32, p_min: f32) -> int {
	keep := 0
	for p in conf {
		if p < p_min do break
		keep += 1
	}
	return keep
}

// ---------------------------------------------------------------- Self-test (`gojo draft-test`)

cmd_draft_test :: proc(ctx: ^VkCtx) {
	// 1. Context N-gram lookup test
	{
		hist := [?]i32{10, 20, 30, 40, 50, 60, 70, 99, 20, 30, 40}
		draft: [4]i32
		k := ngram_lookup_propose(hist[:], draft[:])
		assert(k == 4 && draft[0] == 50 && draft[1] == 60 && draft[2] == 70 && draft[3] == 99)
		fmt.printfln("draft-test [ngram-lookup]: proposed %d tokens %v OK", k, draft[:k])
	}

	// 2. Non-causal block attention (`dflash_attn.comp`) vs FP64 CPU reference
	{
		NH :: 4
		NKV :: 2
		HD :: 64
		NCTX :: 5
		B :: 4
		KVCAP :: 16
		scale := f32(1.0 / math.sqrt(f64(HD)))

		q := make([]f32, B * NH * HD)
		bk := make([]f32, B * NKV * HD)
		bv := make([]f32, B * NKV * HD)
		ck := make([]f16, KVCAP * NKV * HD)
		cv := make([]f16, KVCAP * NKV * HD)
		defer {delete(q); delete(bk); delete(bv); delete(ck); delete(cv)}

		for i in 0 ..< len(q) do q[i] = math.sin(f32(i + 1) * 0.031) * 0.5
		for i in 0 ..< len(bk) do bk[i] = math.cos(f32(i + 2) * 0.027) * 0.5
		for i in 0 ..< len(bv) do bv[i] = math.sin(f32(i + 3) * 0.019) * 0.5
		for i in 0 ..< NCTX * NKV * HD {
			ck[i] = f16(math.cos(f32(i + 5) * 0.023) * 0.5)
			cv[i] = f16(math.sin(f32(i + 7) * 0.017) * 0.5)
		}

		q_off: u32 = 0
		bk_off: u32 = u32(len(q))
		bv_off: u32 = bk_off + u32(len(bk))
		out_off: u32 = bv_off + u32(len(bv))
		act_tot := int(out_off) + B * NH * HD

		dummy := buffer_create(ctx, 256, .Device)
		ab := buffer_create(ctx, align_up(act_tot * 4, 256), .Host)
		kvb := buffer_create(ctx, align_up(2 * len(ck) * 2, 256), .Host)
		af := slice.reinterpret([]f32, ab.mapped[:act_tot * 4])
		copy(af[q_off:], q)
		copy(af[bk_off:], bk)
		copy(af[bv_off:], bv)
		kf := slice.reinterpret([]f16, kvb.mapped[:2 * len(ck) * 2])
		copy(kf[:len(ck)], ck)
		copy(kf[len(ck):], cv)

		vk_bind_buffers(ctx, {&dummy, &ab, &kvb, &dummy, &dummy})
		p_attn := pipeline_create(ctx, "dflash_attn", SPV_DFLASH_ATTN)
		cb := cmd_alloc(ctx)
		push := [14]u32{q_off, bk_off, bv_off, 0, u32(len(ck)), out_off, NH, NKV, HD, NCTX, B, KVCAP, f32w(scale), 0}
		cmd_begin(ctx, cb, true)
		cmd_dispatch(cb, ctx, p_attn, NH, (B + 3) / 4, 1, push[:])
		cmd_end(cb)
		submit_wait(ctx, cb)

		// FP64 CPU reference
		max_diff: f64 = 0
		for b in 0 ..< B {
			for h in 0 ..< NH {
				kvh := h * NKV / NH
				scores := make([]f64, NCTX + B, context.temp_allocator)
				m: f64 = -1e30
				for s in 0 ..< NCTX {
					d: f64 = 0
					for i in 0 ..< HD do d += f64(q[(b * NH + h) * HD + i]) * f64(ck[(s * NKV + kvh) * HD + i])
					scores[s] = d * f64(scale)
					m = max(m, scores[s])
				}
				for s in 0 ..< B {
					d: f64 = 0
					for i in 0 ..< HD do d += f64(q[(b * NH + h) * HD + i]) * f64(bk[(s * NKV + kvh) * HD + i])
					scores[NCTX + s] = d * f64(scale)
					m = max(m, scores[NCTX + s])
				}
				l: f64 = 0
				for s in 0 ..< NCTX + B {scores[s] = math.exp(scores[s] - m); l += scores[s]}
				for i in 0 ..< HD {
					acc: f64 = 0
					for s in 0 ..< NCTX do acc += scores[s] * f64(cv[(s * NKV + kvh) * HD + i])
					for s in 0 ..< B do acc += scores[NCTX + s] * f64(bv[(s * NKV + kvh) * HD + i])
					ref := acc / l
					got := f64(af[int(out_off) + (b * NH + h) * HD + i])
					max_diff = max(max_diff, abs(got - ref))
				}
			}
		}
		fmt.printfln("draft-test [dflash_attn non-causal]: max_diff=%.2e %s", max_diff, max_diff < 1e-5 ? "OK" : "FAIL")
		assert(max_diff < 1e-5)
	}

	// 3. DFlash 2 (in-block 2-tap conv + pairwise path selector) & DSpark (Markov + confidence head)
	{
		D :: 256
		B :: 4
		V :: 512
		R :: 32
		prev_tok :: 7

		wbuf := make([]f32, 2 * D + V * R + V * R + D + 1)
		defer delete(wbuf)
		w_conv := 0
		w_m2 := 2 * D
		w_m1 := w_m2 + V * R
		w_conf := w_m1 + V * R
		w_cbias := w_conf + D
		for i in 0 ..< len(wbuf) do wbuf[i] = math.sin(f32(i + 1) * 0.017) * 0.25

		abuf := make([]f32, B * D + B * D + V + V + B)
		defer delete(abuf)
		a_x := 0
		a_y := B * D
		a_lg := a_y + B * D
		a_lg_out := a_lg + V
		a_conf := a_lg_out + V
		for i in 0 ..< B * D do abuf[a_x + i] = math.cos(f32(i + 3) * 0.029)
		for i in 0 ..< V do abuf[a_lg + i] = math.sin(f32(i + 5) * 0.011)

		wb := buffer_create(ctx, align_up(len(wbuf) * 4, 256), .Device)
		ab := buffer_create(ctx, align_up(len(abuf) * 4, 256), .Host)
		dummy := buffer_create(ctx, 256, .Device)
		up: Uploader
		uploader_init(ctx, &up, 2 << 20)
		copy(uploader_alloc(ctx, &up, &wb, 0, len(wbuf) * 4), slice.to_bytes(wbuf))
		uploader_destroy(ctx, &up)
		af := slice.reinterpret([]f32, ab.mapped[:len(abuf) * 4])
		copy(af, abuf)

		vk_bind_buffers(ctx, {&wb, &ab, &dummy, &dummy, &dummy})
		p_ops := pipeline_create(ctx, "dflash_ops", SPV_DFLASH_OPS)
		cb := cmd_alloc(ctx)
		cmd_begin(ctx, cb, true)
		// op 0: DFlash 2 2-tap conv
		p0 := [9]u32{0, u32(a_x), u32(a_y), u32(w_conv), 0xFFFFFFFF, D, B, 0, f32w(1.0)}
		cmd_dispatch(cb, ctx, p_ops, (D + 255) / 256, B, 1, p0[:])
		// op 1: DSpark low-rank Markov bias
		p1 := [9]u32{1, u32(a_lg), u32(a_lg_out), u32(w_m2), u32(w_m1), V, R, prev_tok, f32w(1.0)}
		cmd_dispatch(cb, ctx, p_ops, (V + 255) / 256, 1, 1, p1[:])
		// op 2: DSpark confidence head
		p2 := [9]u32{2, u32(a_x), u32(a_conf), u32(w_conf), u32(w_cbias), D, B, 0, f32w(1.0)}
		cmd_dispatch(cb, ctx, p_ops, 1, B, 1, p2[:])
		cmd_end(cb)
		submit_wait(ctx, cb)

		// Verify conv
		max_conv: f32 = 0
		for b in 0 ..< B {
			for d in 0 ..< D {
				ref := wbuf[w_conv + d] * abuf[a_x + b * D + d]
				if b > 0 do ref += wbuf[w_conv + D + d] * abuf[a_x + (b - 1) * D + d]
				max_conv = max(max_conv, abs(af[a_y + b * D + d] - ref))
			}
		}
		// Verify Markov bias
		max_mk: f32 = 0
		for v in 0 ..< V {
			bias: f32 = 0
			for r in 0 ..< R do bias += wbuf[w_m2 + v * R + r] * wbuf[w_m1 + prev_tok * R + r]
			max_mk = max(max_mk, abs(af[a_lg_out + v] - (abuf[a_lg + v] + bias)))
		}
		// Verify confidence head
		max_cf: f32 = 0
		for b in 0 ..< B {
			dot: f64 = f64(wbuf[w_cbias])
			for d in 0 ..< D do dot += f64(abuf[a_x + b * D + d]) * f64(wbuf[w_conf + d])
			ref := f32(1.0 / (1.0 + math.exp(-dot)))
			max_cf = max(max_cf, abs(af[a_conf + b] - ref))
		}
		fmt.printfln("draft-test [dflash2 conv2 + dspark markov/conf]: conv=%.2e markov=%.2e conf=%.2e OK", max_conv, max_mk, max_cf)
		assert(max_conv < 1e-5 && max_mk < 1e-5 && max_cf < 1e-5)

		// Verify DFlash 2 pairwise path selector & DSpark prefix truncation
		cids := [?]i32{10, 11, 20, 21, 30, 31}
		clp := [?]f32{-0.5, -0.4, -0.5, -0.4, -0.5, -0.4}
		// Strong transition bonus 10 -> 20 -> 30 overrides slightly higher unary scores of 11/21/31
		bonus := [?]f32{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0}
		path: [3]i32
		dflash2_select_path(cids[:], clp[:], bonus[:], 3, 2, path[:])
		assert(path[0] == 10 && path[1] == 20 && path[2] == 30)
		confs := [?]f32{0.92, 0.78, 0.41, 0.85}
		assert(dspark_truncate_prefix(confs[:], 0.5) == 2)
		fmt.printfln("draft-test [dflash2 path + dspark trunc]: path=%v keep=%d OK", path, dspark_truncate_prefix(confs[:], 0.5))
	}
}
