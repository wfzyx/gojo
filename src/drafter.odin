package gojo

// Unified speculative drafter layer:
//   1. Context N-gram Lookup (zero weights, ~35 lines of CPU code, works on every model).
//   2. Unified Block-Parallel Drafter supporting DFlash, DFlash 2, and DSpark GGUF checkpoints:
//      - DFlash:   multi-layer target hidden-state projection + non-causal block attention.
//      - DFlash 2: + 2-tap in-block depthwise conv + pairwise path selector.
//      - DSpark:   + low-rank Markov sequential head + confidence-scheduled block truncation.

import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"
import "core:time"
import vk "vendor:vulkan"

SPV_DFLASH_ATTN :: #load("../build/shaders/dflash_attn.spv")
SPV_DFLASH_OPS  :: #load("../build/shaders/dflash_ops.spv")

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

BlockDraftLayer :: struct {
	attn_norm, ffn_norm: u32,
	wq, wk, wv, wo:      GenMat,
	q_norm, k_norm:      u32,
	conv1, conv2:        u32, // DFlash 2 optional 2-tap in-block conv [2, n_embd] (0xFFFFFFFF = none)
	ffn_gate, ffn_up, ffn_down: GenMat,
	ck_off, cv_off:      u32, // context KV cache offsets in kvbuf (f16)
}

BlockDrafter :: struct {
	ctx:              ^VkCtx,
	variant:          Draft_Variant,
	n_embd:           u32,
	n_layer:          u32,
	n_head:           u32,
	n_kv:             u32,
	hd:               u32,
	n_ff:             u32,
	block_size:       u32,
	mask_token_id:    i32,
	markov_rank:      u32,
	eps:              f32,
	rope_base:        f32,
	p_min:            f32, // DSpark confidence truncation threshold (default 0.5)
	target_layer_ids: [dynamic]int,
	fc:               GenMat, // projects concatenated target hidden states -> n_embd
	hidden_norm:      u32,    // 0xFFFFFFFF if none
	output_norm:      u32,
	markov_w1:        u32,    // DSpark low-rank Markov embed [V, rank] (0xFFFFFFFF = none)
	markov_w2:        u32,    // DSpark low-rank Markov head  [V, rank] (0xFFFFFFFF = none)
	conf_proj:        u32,    // DSpark confidence head [D] (0xFFFFFFFF = none)
	conf_bias:        u32,    // DSpark confidence bias [1] (0xFFFFFFFF = none)
	layers:           []BlockDraftLayer,
	gguf:             GGUF_File,
	weights, acts, kvbuf, params, io: Buffer,
	p_mv, p_gops:     Pipeline,
	p_attn, p_ops:    Pipeline,
	work_cb:          vk.CommandBuffer,
	ctx_pos:          u32,
	kv_cap:           u32,
	// activation offsets (f32)
	a_tap, a_ctx, a_x, a_xn, a_q, a_bk, a_bv, a_mid, a_op, a_fg, a_fu, a_fh, a_conf: u32,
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
bd_pk_raw :: proc(p: ^Packer, t: ^GGUF_Tensor, dry: bool) -> GenMat {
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
	return gm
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
		bd.fc = bd_pk_raw(p, t, dry)
	}
	if t := bd_opt_t(g, {"hidden_norm.weight", "dflash_hidden_norm.weight", "dflash.hidden_norm.weight"}); t != nil {
		bd.hidden_norm = bd_pk_f32(p, t, dry)
	} else {
		bd.hidden_norm = 0xFFFFFFFF
	}
	if t := bd_opt_t(g, {"output_norm.weight", "norm.weight"}); t != nil {
		bd.output_norm = bd_pk_f32(p, t, dry)
	} else {
		bd.output_norm = 0xFFFFFFFF
	}
	if t := bd_opt_t(g, {"markov_w1", "markov_w1.weight", "markov_head.markov_w1.weight"}); t != nil {
		bd.markov_w1 = bd_pk_f32(p, t, dry)
	} else {
		bd.markov_w1 = 0xFFFFFFFF
	}
	if t := bd_opt_t(g, {"markov_w2", "markov_w2.weight", "markov_head.markov_w2.weight"}); t != nil {
		bd.markov_w2 = bd_pk_f32(p, t, dry)
	} else {
		bd.markov_w2 = 0xFFFFFFFF
	}
	if t := bd_opt_t(g, {"conf_proj", "conf_proj.weight", "confidence_head.proj.weight"}); t != nil {
		bd.conf_proj = bd_pk_f32(p, t, dry)
	} else {
		bd.conf_proj = 0xFFFFFFFF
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
		L.wq = bd_pk_raw(p, gguf_tensor(g, tn(il, "attn_q.weight")), dry)
		L.wk = bd_pk_raw(p, gguf_tensor(g, tn(il, "attn_k.weight")), dry)
		L.wv = bd_pk_raw(p, gguf_tensor(g, tn(il, "attn_v.weight")), dry)
		L.wo = bd_pk_raw(p, gguf_tensor(g, tn(il, "attn_output.weight")), dry)
		L.q_norm = 0xFFFFFFFF
		L.k_norm = 0xFFFFFFFF
		if t := bd_opt_t(g, {tn(il, "attn_q_norm.weight")}); t != nil do L.q_norm = bd_pk_f32(p, t, dry)
		if t := bd_opt_t(g, {tn(il, "attn_k_norm.weight")}); t != nil do L.k_norm = bd_pk_f32(p, t, dry)
		L.conv1 = 0xFFFFFFFF
		L.conv2 = 0xFFFFFFFF
		if t := bd_opt_t(g, {tn(il, "conv1.weight"), tn(il, "in_block_conv1.weight")}); t != nil do L.conv1 = bd_pk_f32(p, t, dry)
		if t := bd_opt_t(g, {tn(il, "conv2.weight"), tn(il, "in_block_conv2.weight")}); t != nil do L.conv2 = bd_pk_f32(p, t, dry)
		L.ffn_gate = bd_pk_raw(p, gguf_tensor(g, tn(il, "ffn_gate.weight")), dry)
		L.ffn_up = bd_pk_raw(p, gguf_tensor(g, tn(il, "ffn_up.weight")), dry)
		L.ffn_down = bd_pk_raw(p, gguf_tensor(g, tn(il, "ffn_down.weight")), dry)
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
	bd.mask_token_id = i32(bd_u_opt(g, {ak(arch, "mask_token_id"), "dflash.mask_token_id", "dspark.noise_token_id"}, 0))
	bd.markov_rank = u32(bd_u_opt(g, {"dspark.markov_rank", ak(arch, "markov_rank")}, 256))
	bd.eps = f32(bd_f_opt(g, {ak(arch, "attention.layer_norm_rms_epsilon")}, 1e-6))
	bd.rope_base = f32(bd_f_opt(g, {ak(arch, "rope.freq_base")}, 1000000.0))
	bd.p_min = p_min
	bd.kv_cap = n_ctx

	for k in ([]string{ak(arch, "target_layer_ids"), "dflash.target_layer_ids", "dspark.target_layer_ids"}) {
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

	// Activation plan for block size B
	B := bd.block_size
	o: u32 = 0
	A :: proc(o: ^u32, n: u32) -> u32 {r := o^; o^ += (n + 63) &~ 63; return r}
	n_tap := max(u32(len(bd.target_layer_ids)), 1)
	bd.a_tap = A(&o, n_tap * bd.n_embd)
	bd.a_ctx = A(&o, bd.n_embd)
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
	bd.a_conf = A(&o, B)
	bd.acts = buffer_create(ctx, int(o) * 4, .Device)
	bd.params = buffer_create(ctx, 256, .Device_Host)
	bd.io = buffer_create(ctx, int(B * bd.n_embd) * 4, .Host)

	bd.p_mv = pipeline_create(ctx, "generic_mv", SPV_GEN_MV)
	bd.p_gops = pipeline_create(ctx, "generic_ops", SPV_GEN_OPS)
	bd.p_attn = pipeline_create(ctx, "dflash_attn", SPV_DFLASH_ATTN)
	bd.p_ops = pipeline_create(ctx, "dflash_ops", SPV_DFLASH_OPS)
	bd.work_cb = cmd_alloc(ctx)

	fmt.eprintfln("drafter [%v]: %dL d=%d h=%d/%d B=%d taps=%v | %.1f MiB loaded in %.2fs",
		bd.variant, bd.n_layer, bd.n_embd, bd.n_head, bd.n_kv, bd.block_size, bd.target_layer_ids,
		f64(wsize) / (1 << 20), time.duration_seconds(time.since(t0)))
	return true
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
		push := [13]u32{q_off, bk_off, bv_off, 0, u32(len(ck)), out_off, NH, NKV, HD, NCTX, B, KVCAP, f32w(scale)}
		cmd_begin(ctx, cb, true)
		cmd_dispatch(cb, ctx, p_attn, NH, B, 1, push[:])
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
