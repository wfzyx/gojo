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
SPV_DFLASH_ATTN_SPLIT :: #load("../../build/shaders/dflash_attn_split.spv")
SPV_DFLASH2_QK :: #load("../../build/shaders/dflash2_qk.spv")
SPV_DFLASH2_NORM :: #load("../../build/shaders/dflash2_norm.spv")
SPV_MMV_TCF_D :: #load("../../build/shaders/mmv_tcf.spv")
SPV_MMV_TCW_D :: #load("../../build/shaders/mmv_tcw.spv")
SPV_DFLASH_OPS   :: #load("../../build/shaders/dflash_ops.spv")
SPV_DFLASH_Q8_MM :: #load("../../build/shaders/dflash_q8_mm.spv")
SPV_DFLASH_Q4_MM :: #load("../../build/shaders/dflash_q4_mm.spv")
SPV_DFLASH2_OPS  :: #load("../../build/shaders/dflash2_ops.spv")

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

Draft_Kind :: enum {
	None,
	Q8, // repacked Q8_0: int8 qs (uvec4 = 16 values) + f16 scale per 32-block
	Q4, // repacked Q4_0: one uvec4 of nibbles + f16 scale per 32-block
}

DraftMat :: struct {
	gm:     GenMat,
	kind:   Draft_Kind,
	qs_off: u32, // uvec4 units
	d_off:  u32, // f16 units
	// tensor-core fragment-order copy (mmv_tcf, QB = 4 for .Q4 / 8 for .Q8). Frag-only matrices have no dp4a copy.
	// `frag` is explicit: fq_off is 0 for the first packed tensor (fc), so it cannot serve as the sentinel.
	fq_off, fd_off: u32, // uvec4 units
	frag:           bool,
}

DRAFT_MAX_M :: 16 // largest token-row count of one drafter matmul (block size)

BlockDraftLayer :: struct {
	is_swa:              bool,
	attn_norm, ffn_norm: u32,
	wq, wk, wv, wo:      DraftMat,
	q_norm, k_norm:      u32,
	// DFlash 2 dynamic 2-tap in-block conv around the attention / FFN sublayers:
	//   *_conv_base [side][tap][channel] f32 (w_f32 offset), *_conv_proj [4 * n_embd / group, n_embd] (kc = proj(normed x))
	attn_conv_base, ffn_conv_base: u32,
	attn_conv_proj, ffn_conv_proj: DraftMat,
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
	// DFlash 2 restricted vocabulary (--draft-vocab): logits only over these rows of the tied head; lm_head is then
	// used for embedding lookups only. vmap_off: u32 table draft index -> target token id (0xFFFFFFFF = none)
	head_r:             DraftMat,
	vmap_off:           u32,
	vocab_ids:          []i32,
	d2t_off:            u32,      // u32 table in w_u32[] mapping draft_id -> target_id (0xFFFFFFFF = identity)
	markov_w1:          DraftMat, // DSpark low-rank Markov embed [rank, n_vocab]
	markov_w2:          DraftMat, // DSpark low-rank Markov head  [rank, n_vocab_draft]
	conf_proj:          DraftMat, // DSpark confidence head [D + rank, 1]
	conf_bias:          u32,      // DSpark confidence bias [1] (0xFFFFFFFF = none)
	// DFlash 2 pairwise path selector
	conv_group:         u32,
	sel_rank:           u32,
	sel_top_k:          u32,
	sel_hidden:         DraftMat, // [n_embd -> sel_rank]
	sel_pred, sel_succ: DraftMat, // [sel_rank, V] Q8_0 rows (predecessor / successor codebooks)
	layers:             []BlockDraftLayer,
	gguf:               GGUF_File,
	weights, acts, kvbuf, params, io: Buffer,
	p_gops:             Pipeline,
	p_attn, p_ops:      Pipeline,
	p_attn_split:       Pipeline, // split-KV block attention (hd == 128)
	p_norm:             Pipeline, // dflash2_norm: row RMSNorm (+ f16 copy), D % 4 == 0, D <= 4096
	p_qk:               Pipeline, // dflash2_qk: fused Q/K norm + RoPE (block) and per-layer KV injection (hd == 128)
	p_tcf_conv, p_tcf_sw: [2]Pipeline, // WMMA16 fused epilogues (mmv_tcw EPI 3: output conv into the residual; EPI 1 + SEP: gate / up swiglu)
	p_tcf_mm:           [2]Pipeline, // WMMA16 multi-matrix tcw (EPI 0, MM = 1): G same-shape matrices in one dispatch
	kv_pair, kv_all:    bool, // wk / wv packed at uniform strides: block (wk, wv) pair / injection (every layer's wk then wv) fuse into one dispatch
	kv_qs, kv_ds:       u32, // uvec4 stride of one wk / wv matrix (quants / scales)
	p_tcf:              [2][2]Pipeline, // fragment matvec [bits 4 / 8][<= 8 / <= 16 rows]
	a_xh:               u32,            // f16 copy of the current matmul input rows [16][K] (f32 units)
	a_part:             u32,      // split-KV attention partials [n_head][ATT_MAX_SPLIT][16][130]
	p_q8mm:             [DRAFT_MAX_M + 1][3]Pipeline, // [token rows][log2(output rows per warp)], created on first use
	p_q4mm:             [DRAFT_MAX_M + 1][3]Pipeline,
	p_df2:              Pipeline,
	n_chunk:            u32, // selector: top-16 chunks per logits row
	work_cb:            vk.CommandBuffer,
	w_bda:              u64, // GPU device address of `weights` (generic_mv reads raw GGUF tensors through 64-bit BDA)
	ctx_pos:            u32,
	q_ts:               u32, // queued cycles: timestamp query base (0 = off): [0] start, [1] end of the draft step
	q_dyn:              bool, // recording queued GPU-driven cycles: pos / anchor come from buffers, not host values
	kv_cap:             u32,
	// activation offsets (f32)
	kv_slot: u32,
	a_tap, a_ctx, a_x, a_xn, a_q, a_bk, a_bv, a_mid, a_op, a_fg, a_fu, a_fh: u32,
	a_logits, a_markov, a_cfeat, a_conf, a_prev, a_cand, a_xq, a_xd: u32,
	// DFlash 2 scratch: conv coefficients, conv'd input, selector hidden, chunk top-16, candidates / logits / mass
	a_kc, a_xc, a_hp, a_chunk, a_cu, a_cand2, a_cm, a_lpo: u32,
	tied_embd:          bool, // lm_head is the target's token embedding (borrowed): block embeddings are looked up from it in-drafter
	a_blk0:             u32,  // [B, n_embd] f32 template: rows 1..B-1 = mask-token embedding
	io_cand, io_lpo:    u32,
	io_tree:            u32, // GPU-built draft tree blob (shaders/dflash2_ops.comp op 6)
	set2_bound:         bool, // offsets (u32 / f32 units) in the host-visible io buffer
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

// Loading errors are reported once and make dflash_load fail (no silent fallbacks to other kernels).
@(private = "file")
bd_err: string

// Dequantize one row (K values) of a supported source type into f32.
@(private = "file")
bd_dequant_row :: proc(type: GGML_Type, row: []u8, K: int, out: []f32) -> bool {
	#partial switch type {
	case .F32:
		src := slice.reinterpret([]f32, row)
		copy(out, src[:K])
	case .F16:
		src := slice.reinterpret([]f16, row)
		for i in 0 ..< K do out[i] = f32(src[i])
	case .BF16:
		src := slice.reinterpret([]u16, row)
		for i in 0 ..< K do out[i] = transmute(f32)(u32(src[i]) << 16)
	case .Q8_0:
		for b in 0 ..< K / 32 {
			blk := row[b * 34:]
			d := f32(transmute(f16)(u16(blk[0]) | u16(blk[1]) << 8))
			for j in 0 ..< 32 do out[b * 32 + j] = d * f32(i8(blk[2 + j]))
		}
	case .Q4_0:
		for b in 0 ..< K / 32 {
			blk := row[b * 18:]
			d := f32(transmute(f16)(u16(blk[0]) | u16(blk[1]) << 8))
			for j in 0 ..< 16 {
				out[b * 32 + j] = d * f32(int(blk[2 + j] & 15) - 8)
				out[b * 32 + 16 + j] = d * f32(int(blk[2 + j] >> 4) - 8)
			}
		}
	case .Q6_K:
		// ggml dequantize_row_q6_K: 210-byte blocks of 256: ql[128] qh[64] scales[16] (i8) d (f16)
		for b in 0 ..< K / 256 {
			blk := row[b * 210:]
			ql := blk[0:128]
			qh := blk[128:192]
			sc := blk[192:208]
			d := f32(transmute(f16)(u16(blk[208]) | u16(blk[209]) << 8))
			y := out[b * 256:]
			for n in 0 ..< 2 {
				qlo := ql[n * 64:]
				qho := qh[n * 32:]
				sco := sc[n * 8:]
				yo := y[n * 128:]
				for l in 0 ..< 32 {
					is_ := l / 16
					q1 := int((qlo[l] & 15) | (((qho[l] >> 0) & 3) << 4)) - 32
					q2 := int((qlo[l + 32] & 15) | (((qho[l] >> 2) & 3) << 4)) - 32
					q3 := int((qlo[l] >> 4) | (((qho[l] >> 4) & 3) << 4)) - 32
					q4 := int((qlo[l + 32] >> 4) | (((qho[l] >> 6) & 3) << 4)) - 32
					yo[l + 0] = d * f32(i8(sco[is_ + 0])) * f32(q1)
					yo[l + 32] = d * f32(i8(sco[is_ + 2])) * f32(q2)
					yo[l + 64] = d * f32(i8(sco[is_ + 4])) * f32(q3)
					yo[l + 96] = d * f32(i8(sco[is_ + 6])) * f32(q4)
				}
			}
		}
	case:
		return false
	}
	return true
}

@(private = "file")
bd_row_bytes :: proc(type: GGML_Type, K: int) -> int {
	bs, ts := ggml_block_size(type)
	return K / bs * ts
}

// Pack a [N rows, K] weight matrix for the drafter's dp4a matmuls: Q8_0 stays Q8, Q4_0 stays Q4 (repacked into
// aligned nibble / scale arrays); any other supported type (F32 / F16 / BF16 / Q6_K, e.g. the target's tied
// token embedding used as lm_head) is re-quantized to Q8_0 (error < 0.4%) at load time. Unsupported types are an error.
@(private = "file")
bd_pk_mat :: proc(p: ^Packer, t: ^GGUF_Tensor, dry: bool, force_q8 := false) -> DraftMat {
	N := int(t.dims[1] > 0 ? t.dims[1] : 1)
	K := int(t.dims[0])
	gm := GenMat{type = t.type, K = u32(K), N = u32(N), bias_off = 0xFFFFFFFF}
	if K % 32 != 0 {
		bd_err = fmt.tprintf("drafter tensor %s: K=%d is not a multiple of 32", t.name, K)
		return DraftMat{gm = gm}
	}
	nb := K / 32
	if t.type == .Q4_0 && !force_q8 {
		qs_o := pk_alloc(p, N * nb * 16)
		d_o := pk_alloc(p, N * nb * 2)
		if !dry {
			CH :: 2048
			for r0 := 0; r0 < N; r0 += CH {
				nr := min(CH, N - r0)
				uploader_reserve(p.ctx, &p.up, p.dst, nr * nb * 18 + 64)
				qs := uploader_alloc(p.ctx, &p.up, p.dst, qs_o + r0 * nb * 16, nr * nb * 16)
				ds := uploader_alloc(p.ctx, &p.up, p.dst, d_o + r0 * nb * 2, nr * nb * 2)
				for r in 0 ..< nr {
					for b in 0 ..< nb {
						src := t.data[((r0 + r) * nb + b) * 18:]
						copy(ds[(r * nb + b) * 2:][:2], src[0:2])
						copy(qs[(r * nb + b) * 16:][:16], src[2:18])
					}
				}
			}
		}
		return DraftMat{gm = gm, kind = .Q4, qs_off = u32(qs_o / 16), d_off = u32(d_o / 2)}
	}
	#partial switch t.type {
	case .F32, .F16, .BF16, .Q4_0, .Q8_0:
	case .Q6_K:
		if K % 256 != 0 {
			bd_err = fmt.tprintf("drafter tensor %s: Q6_K needs K %% 256 == 0 (K=%d)", t.name, K)
			return DraftMat{gm = gm}
		}
	case:
		bd_err = fmt.tprintf("drafter tensor %s: unsupported weight type %v (supported: Q8_0, Q4_0, Q6_K, F16, BF16, F32)", t.name, t.type)
		return DraftMat{gm = gm}
	}
	qs_o := pk_alloc(p, N * nb * 32)
	d_o := pk_alloc(p, N * nb * 2)
	if !dry {
		CH :: 2048
		rb := bd_row_bytes(t.type, K)
		row := make([]f32, K, context.temp_allocator)
		for r0 := 0; r0 < N; r0 += CH {
			nr := min(CH, N - r0)
			uploader_reserve(p.ctx, &p.up, p.dst, nr * nb * 34 + 64)
			qs := uploader_alloc(p.ctx, &p.up, p.dst, qs_o + r0 * nb * 32, nr * nb * 32)
			ds := uploader_alloc(p.ctx, &p.up, p.dst, d_o + r0 * nb * 2, nr * nb * 2)
			if t.type == .Q8_0 {
				for r in 0 ..< nr {
					for b in 0 ..< nb {
						src := t.data[((r0 + r) * nb + b) * 34:]
						copy(ds[(r * nb + b) * 2:][:2], src[0:2])
						copy(qs[(r * nb + b) * 32:][:32], src[2:34])
					}
				}
			} else {
				for r in 0 ..< nr {
					if !bd_dequant_row(t.type, t.data[(r0 + r) * rb:][:rb], K, row) {
						bd_err = fmt.tprintf("drafter tensor %s: cannot dequantize %v", t.name, t.type)
						return DraftMat{gm = gm}
					}
					for b in 0 ..< nb {
						amax: f32 = 0
						for j in 0 ..< 32 do amax = max(amax, abs(row[b * 32 + j]))
						d := amax / 127
						inv: f32 = d > 0 ? 1 / d : 0
						dh := f16(d)
						(^f16)(&ds[(r * nb + b) * 2])^ = dh
						for j in 0 ..< 32 {
							q := int(math.round(row[b * 32 + j] * inv))
							qs[(r * nb + b) * 32 + j] = u8(i8(clamp(q, -127, 127)))
						}
					}
				}
			}
		}
	}
	return DraftMat{gm = gm, kind = .Q8, qs_off = u32(qs_o / 16), d_off = u32(d_o / 2)}
}

// Gather `rows` of a [N, K] tensor into a Q8_0 (or Q4_0) drafter matrix of len(rows) rows.
@(private = "file")
bd_pk_rows :: proc(p: ^Packer, t: ^GGUF_Tensor, rows: []i32, dry: bool, as_q4: bool) -> DraftMat {
	K := int(t.dims[0])
	N := len(rows)
	nb := K / 32
	gm := GenMat{type = t.type, K = u32(K), N = u32(N), bias_off = 0xFFFFFFFF}
	qb := as_q4 ? 16 : 32
	qs_o := pk_alloc(p, N * nb * qb)
	d_o := pk_alloc(p, N * nb * 2)
	if !dry {
		CH :: 2048
		rb := bd_row_bytes(t.type, K)
		row := make([]f32, K, context.temp_allocator)
		for r0 := 0; r0 < N; r0 += CH {
			nr := min(CH, N - r0)
			uploader_reserve(p.ctx, &p.up, p.dst, nr * nb * (qb + 2) + 64)
			qs := uploader_alloc(p.ctx, &p.up, p.dst, qs_o + r0 * nb * qb, nr * nb * qb)
			ds := uploader_alloc(p.ctx, &p.up, p.dst, d_o + r0 * nb * 2, nr * nb * 2)
			for r in 0 ..< nr {
				src := int(rows[r0 + r])
				if !bd_dequant_row(t.type, t.data[src * rb:][:rb], K, row) {
					bd_err = fmt.tprintf("drafter tensor %s: cannot dequantize %v", t.name, t.type)
					return DraftMat{gm = gm}
				}
				for b in 0 ..< nb {
					blk := row[b * 32:][:32]
					if as_q4 {
						big: f32 = 0
						for v in blk do if abs(v) > abs(big) do big = v
						d := big / -8
						dh := f16(d)
						df := f32(dh)
						inv: f32 = df != 0 ? 1 / df : 0
						(^f16)(&ds[(r * nb + b) * 2])^ = dh
						q := qs[(r * nb + b) * 16:][:16]
						for j in 0 ..< 16 {
							lo := u8(clamp(int(math.round(blk[j] * inv)) + 8, 0, 15))
							hi := u8(clamp(int(math.round(blk[j + 16] * inv)) + 8, 0, 15))
							q[j] = lo | (hi << 4)
						}
					} else {
						amax: f32 = 0
						for v in blk do amax = max(amax, abs(v))
						d := amax / 127
						inv: f32 = d > 0 ? 1 / d : 0
						(^f16)(&ds[(r * nb + b) * 2])^ = f16(d)
						for j in 0 ..< 32 do qs[(r * nb + b) * 32 + j] = u8(i8(clamp(int(math.round(blk[j] * inv)), -127, 127)))
					}
				}
			}
		}
	}
	return DraftMat{gm = gm, kind = as_q4 ? .Q4 : .Q8, qs_off = u32(qs_o / (as_q4 ? 16 : 16)), d_off = u32(d_o / 2)}
}

DRAFT_VOCAB_PATH := "" // --draft-vocab: sorted i32 token ids (DFlash 2 restricted drafting vocabulary)

// Quantized row r of t (rows[r] if rows != nil) as ints (Q8: -127..127, Q4: 0..15) + f16 scales per 32.
@(private = "file")
bd_quant_row :: proc(t: ^GGUF_Tensor, r: int, K: int, bits: u32, q: []i8, sc: []f16, tmp: []f32) -> bool {
	nb := K / 32
	if t.type == .Q8_0 && bits == 8 {
		for b in 0 ..< nb {
			src := t.data[(r * nb + b) * 34:]
			sc[b] = (^f16)(&src[0])^
			for j in 0 ..< 32 do q[b * 32 + j] = i8(src[2 + j])
		}
		return true
	}
	if t.type == .Q4_0 && bits == 4 {
		for b in 0 ..< nb {
			src := t.data[(r * nb + b) * 18:]
			sc[b] = (^f16)(&src[0])^
			for j in 0 ..< 16 {
				q[b * 32 + j] = i8(src[2 + j] & 15)
				q[b * 32 + j + 16] = i8(src[2 + j] >> 4)
			}
		}
		return true
	}
	rb := bd_row_bytes(t.type, K)
	if !bd_dequant_row(t.type, t.data[r * rb:][:rb], K, tmp) do return false
	for b in 0 ..< nb {
		blk := tmp[b * 32:][:32]
		if bits == 4 {
			big: f32 = 0
			for v in blk do if abs(v) > abs(big) do big = v
			dh := f16(big / -8)
			df := f32(dh)
			inv: f32 = df != 0 ? 1 / df : 0
			sc[b] = dh
			for j in 0 ..< 32 do q[b * 32 + j] = i8(clamp(int(math.round(blk[j] * inv)) + 8, 0, 15))
		} else {
			amax: f32 = 0
			for v in blk do amax = max(amax, abs(v))
			d := amax / 127
			inv: f32 = d > 0 ? 1 / d : 0
			sc[b] = f16(d)
			for j in 0 ..< 32 do q[b * 32 + j] = i8(clamp(int(math.round(blk[j] * inv)), -127, 127))
		}
	}
	return true
}

// fragment element e of lane (g, c) -> (row offset, column offset from 2c) of a 16 x 16 k-slice (see mmv_tc.comp)
@(private = "file")
FRAG_ROW := [8]int{0, 0, 0, 0, 8, 8, 8, 8}
@(private = "file")
FRAG_COL := [8]int{0, 1, 8, 9, 0, 1, 8, 9}

// Pack rows of t (all, or `rows`) into mmv_tcf's fragment order with `bits` = 4 or 8 bit weights.
@(private = "file")
bd_pk_frag :: proc(p: ^Packer, t: ^GGUF_Tensor, rows: []i32, dry: bool, bits: u32) -> DraftMat {
	K := int(t.dims[0])
	N := rows != nil ? len(rows) : int(t.dims[1] > 0 ? t.dims[1] : 1)
	gm := GenMat{type = t.type, K = u32(K), N = u32(N), bias_off = 0xFFFFFFFF}
	if K % 128 != 0 || N % 16 != 0 {
		bd_err = fmt.tprintf("drafter tensor %s: [%d, %d] does not tile into 16 x 128 fragments", t.name, N, K)
		return DraftMat{gm = gm}
	}
	NG := K / 128
	nrt := N / 16
	lw := int(bits) * 2 // u32 words per lane per group
	q_o := pk_alloc(p, nrt * NG * 32 * lw * 4)
	s_o := pk_alloc(p, nrt * NG * 128) // [tile][group][g][g, g + 8][4 blocks] f16
	if !dry {
		qv := make([]i8, 16 * K, context.temp_allocator)
		sv := make([]f16, 16 * K / 32, context.temp_allocator)
		tmp := make([]f32, K, context.temp_allocator)
		CH :: 32
		for t0 := 0; t0 < nrt; t0 += CH {
			ntl := min(CH, nrt - t0)
			uploader_reserve(p.ctx, &p.up, p.dst, ntl * NG * (32 * lw * 4 + 128) + 64)
			qd := slice.reinterpret([]u32, uploader_alloc(p.ctx, &p.up, p.dst, q_o + t0 * NG * 32 * lw * 4, ntl * NG * 32 * lw * 4))
			sd := slice.reinterpret([]f16, uploader_alloc(p.ctx, &p.up, p.dst, s_o + t0 * NG * 128, ntl * NG * 128))
			for tl in 0 ..< ntl {
				rt := t0 + tl
				for row in 0 ..< 16 {
					src := rt * 16 + row
					if rows != nil do src = int(rows[src])
					if !bd_quant_row(t, src, K, bits, qv[row * K:][:K], sv[row * (K / 32):][:K / 32], tmp) {
						bd_err = fmt.tprintf("drafter tensor %s: cannot quantize %v", t.name, t.type)
						return DraftMat{gm = gm}
					}
				}
				for grp in 0 ..< NG {
					tb := tl * NG + grp
					if WMMA16 {
						// RDNA3 (mmv_tcw.comp): per row Q4 8 slices x 2 words (element 2p at bit 4p, 2p + 1 at bit 16 + 4p) or
						// Q8 8 slices x 4 words (element 4w + 2p at byte p, 4w + 2p + 1 at byte p + 2); 4 scales per row
						for row in 0 ..< 16 {
							for b in 0 ..< 4 do sd[(tb * 16 + row) * 4 + b] = sv[row * (K / 32) + grp * 4 + b]
							// uvec4 [j][row]: Q4 slice s -> j = s / 2, comp (s & 1) * 2 + wi; Q8 slice s -> j = s, comp wi
							w := qd[tb * (lw * 32):][:lw * 32]
							if row == 0 do for &x in w do x = 0
							for sl in 0 ..< 8 {
								for e in 0 ..< 16 {
									v := qv[row * K + grp * 128 + sl * 16 + e]
									if bits == 4 {
										w[((sl >> 1) * 16 + row) * 4 + (sl & 1) * 2 + (e >> 3)] |= u32(u8(v)) << u32(((e & 7) & 1) * 16 + 4 * ((e & 7) >> 1))
									} else {
										wi := e >> 2; el := e & 3
										w[(sl * 16 + row) * 4 + wi] |= u32(u8(v) ~ 0x80) << u32(((el & 1) * 2 + (el >> 1)) * 8)
									}
								}
							}
						}
						continue
					}
					for gg in 0 ..< 8 do for h in 0 ..< 2 do for b in 0 ..< 4 {
						sd[(tb * 8 + gg) * 8 + h * 4 + b] = sv[(gg + h * 8) * (K / 32) + grp * 4 + b]
					}
					for lane in 0 ..< 32 {
						gg := lane >> 2; c := lane & 3
						w := qd[(tb * 32 + lane) * lw:][:lw]
						for &x in w do x = 0
						for sl in 0 ..< 8 {
							for e in 0 ..< 8 {
								v := qv[(gg + FRAG_ROW[e]) * K + grp * 128 + sl * 16 + 2 * c + FRAG_COL[e]]
								if bits == 4 do w[sl] |= u32(u8(v)) << (4 * u32(e))
								else do w[2 * sl + (e >> 2)] |= u32(u8(v) ~ 0x80) << (8 * u32(e & 3))
							}
						}
					}
				}
			}
		}
	}
	return DraftMat{gm = gm, kind = bits == 4 ? .Q4 : .Q8, fq_off = u32(q_o / 16), fd_off = u32(s_o / 16), frag = true}
}

@(private = "file")
bd_frag :: proc(bd: ^BlockDrafter) -> bool {return BD_FRAG && bd.variant == .DFlash2}

@(private = "file")
bd_pkm :: proc(bd: ^BlockDrafter, p: ^Packer, t: ^GGUF_Tensor, dry: bool, bit: u32) -> DraftMat {
	return bd_frag(bd) && FRAG_MASK & bit != 0 ? bd_pk_frag(p, t, nil, dry, bd_frag_bits(t)) : bd_pk_mat(p, t, dry)
}

// diagnostics: blk.0.attn_q through the drafter's matmul path vs a CPU reference on 4 random rows
@(private = "file")
bd_frag_check :: proc(bd: ^BlockDrafter, path: string) {
	g, ok := gguf_open(path)
	if !ok do return
	defer gguf_close(&g)
	cases: [dynamic]struct{name: string, W: DraftMat, M: int}
	for li in 0 ..< len(bd.layers) {
		L := bd.layers[li]
		mats := [?]struct{n: string, W: DraftMat}{{"attn_q", L.wq}, {"attn_k", L.wk}, {"attn_v", L.wv}, {"attn_output", L.wo}, {"attn_conv_proj", L.attn_conv_proj}, {"ffn_conv_proj", L.ffn_conv_proj}, {"ffn_gate", L.ffn_gate}, {"ffn_up", L.ffn_up}, {"ffn_down", L.ffn_down}}
		for mt in mats do if mt.W.frag do for M in ([?]int{1, 8, 15, 16}) do append(&cases, [?]struct{name: string, W: DraftMat, M: int}{{fmt.tprintf("blk.%d.%s.weight", li, mt.n), mt.W, M}}[0])
	}
	if bd.fc.frag do for M in ([?]int{1, 3, 8}) do append(&cases, [?]struct{name: string, W: DraftMat, M: int}{{"fc.weight", bd.fc, M}}[0])
	if bd.sel_hidden.frag do append(&cases, [?]struct{name: string, W: DraftMat, M: int}{{"selector_hidden.weight", bd.sel_hidden, 15}}[0])
	ctx := bd.ctx
	for cs in cases {
		t := gguf_tensor(&g, cs.name)
		W := cs.W
		K := int(W.gm.K); N := int(W.gm.N); M := cs.M
		x := make([]f32, M * K, context.temp_allocator)
		for &v, i in x do v = f32((i * 7919) % 2001) / 1000.0 - 1.0
		hb := buffer_create(ctx, N * M * 4, .Host)
		defer buffer_destroy(ctx, &hb)
		vk_bind_buffers(ctx, {&bd.weights, &bd.acts, &bd.kvbuf, &bd.params, &bd.io})
		cb := bd.work_cb
		cmd_begin(ctx, cb, true)
		for o := 0; o < M * K; o += 8192 {
			nn := min(8192, M * K - o)
			vk.CmdUpdateBuffer(cb, bd.acts.buf, vk.DeviceSize(int(bd.a_tap) + o) * 4, vk.DeviceSize(nn * 4), raw_data(x[o:]))
		}
		cmd_barrier(cb)
		bd_quant_x(bd, cb, u32(M), u32(K), bd.a_tap + 0)
		bd_mm_q(bd, cb, W, u32(M), bd.a_tap, bd.a_logits)
		reg := vk.BufferCopy{srcOffset = vk.DeviceSize(bd.a_logits) * 4, dstOffset = 0, size = vk.DeviceSize(N * M * 4)}
		vk.CmdCopyBuffer(cb, bd.acts.buf, hb.buf, 1, &reg)
		cmd_end(cb)
		submit_wait(ctx, cb)
		y := ([^]f32)(hb.mapped)[:N * M]
		row := make([]f32, K, context.temp_allocator)
		rb := bd_row_bytes(t.type, K)
		max_err: f32 = 0; max_ref: f32 = 0; nbad := 0
		for n in 0 ..< N {
			bd_dequant_row(t.type, t.data[n * rb:][:rb], K, row)
			for m in 0 ..< M {
				ref: f32 = 0
				for k in 0 ..< K do ref += row[k] * x[m * K + k]
				e := abs(ref - y[m * N + n])
				if e > 0.02 * max(1, abs(ref)) {
					if nbad < 3 do fmt.eprintfln("  bad n=%d m=%d ref %.4f got %.4f", n, m, ref, y[m * N + n])
					nbad += 1
				}
				max_err = max(max_err, e); max_ref = max(max_ref, abs(ref))
			}
		}
		if nbad > 0 || os.get_env("GOJO_FRAG_CHECK", context.temp_allocator) == "2" do fmt.eprintfln("frag check %s M=%d (%v) N=%d K=%d: max |err| %.4f, max |ref| %.4f, bad %d", cs.name, M, W.kind, N, K, max_err, max_ref, nbad)
	}
}

@(private = "file")
bd_frag_bits :: proc(t: ^GGUF_Tensor) -> u32 {return t.type == .Q4_0 ? 4 : 8}

FRAG_MASK: u32 = 0xFF // diagnostics (GOJO_FRAG_MASK): 1 fc, 2 attention, 4 conv proj, 8 FFN, 16 head, 32 selector
BD_FRAG := true // DFlash 2: drafter matmuls on tensor cores (mmv_tcf); GOJO_DRAFT_NOFRAG=1 keeps the dp4a kernels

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
	n := int(max(t.dims[0], 1) * max(t.dims[1], 1) * max(t.dims[2], 1) * max(t.dims[3], 1))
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
bd_pack_weights :: proc(bd: ^BlockDrafter, p: ^Packer, dry: bool, fallback_lm_head_g: ^GGUF_File = nil) {
	g := &bd.gguf
	if t := bd_opt_t(g, {"fc.weight", "dflash_fc.weight", "dflash.fc.weight"}); t != nil {
		bd.fc = bd_frag(bd) && FRAG_MASK & 1 != 0 ? bd_pk_frag(p, t, nil, dry, bd_frag_bits(t)) : bd_pk_mat(p, t, dry)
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
	} else if fallback_lm_head_g != nil {
		if t2 := bd_opt_t(fallback_lm_head_g, {"output.weight", "lm_head.weight", "token_embd.weight"}); t2 != nil {
			bd.lm_head = bd_pk_mat(p, t2, dry, force_q8 = true) // the target's tied embedding (Q6_K / Q8_0 ...) as a Q8_0 head
			bd.tied_embd = true
			bd.n_vocab_draft = bd.lm_head.gm.N
			if len(bd.vocab_ids) > 0 {
				// restricted head in the drafter's own weight format (Q4_0 drafter -> Q4_0 head)
				as_q4 := false
				if t3 := bd_opt_t(g, {"blk.0.ffn_down.weight"}); t3 != nil do as_q4 = t3.type == .Q4_0
				if os.get_env("GOJO_HEAD_Q8", context.temp_allocator) != "" do as_q4 = false
				bd.head_r = bd_frag(bd) && FRAG_MASK & 16 != 0 ? bd_pk_frag(p, t2, bd.vocab_ids, dry, as_q4 ? 4 : 8) : bd_pk_rows(p, t2, bd.vocab_ids, dry, as_q4)
				bd.n_vocab_draft = u32(len(bd.vocab_ids))
				bd.vmap_off = u32(pk_alloc(p, len(bd.vocab_ids) * 4) / 4)
				if !dry {
					dst := slice.reinterpret([]u32, uploader_alloc(p.ctx, &p.up, p.dst, int(bd.vmap_off) * 4, len(bd.vocab_ids) * 4))
					for id, i in bd.vocab_ids do dst[i] = u32(id)
				}
			}
		}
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

	if bd.variant == .DFlash2 {
		bd.sel_hidden = bd_pkm(bd, p, gguf_tensor(g, "selector_hidden.weight"), dry, 32)
		bd.sel_pred = bd_pk_mat(p, gguf_tensor(g, "selector_predecessor.weight"), dry, force_q8 = true)
		bd.sel_succ = bd_pk_mat(p, gguf_tensor(g, "selector_successor.weight"), dry, force_q8 = true)
	}

	tn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}
	// every layer's wk, then every layer's wv, back to back: same-shape matrices at uniform strides fuse into one dispatch (bd_kv_fuse)
	for il in 0 ..< int(bd.n_layer) do bd.layers[il].wk = bd_pkm(bd, p, gguf_tensor(g, tn(il, "attn_k.weight")), dry, 2)
	for il in 0 ..< int(bd.n_layer) do bd.layers[il].wv = bd_pkm(bd, p, gguf_tensor(g, tn(il, "attn_v.weight")), dry, 2)
	if !dry do uploader_flush(bd.ctx, &p.up)
	for il in 0 ..< int(bd.n_layer) {
		L := &bd.layers[il]
		L.attn_norm = bd_pk_f32(p, gguf_tensor(g, tn(il, "attn_norm.weight")), dry)
		L.ffn_norm = bd_pk_f32(p, gguf_tensor(g, tn(il, "ffn_norm.weight")), dry)
		L.wq = bd_pkm(bd, p, gguf_tensor(g, tn(il, "attn_q.weight")), dry, 2)
		L.wo = bd_pkm(bd, p, gguf_tensor(g, tn(il, "attn_output.weight")), dry, 2)
		L.q_norm = 0xFFFFFFFF
		L.k_norm = 0xFFFFFFFF
		if t := bd_opt_t(g, {tn(il, "attn_q_norm.weight")}); t != nil do L.q_norm = bd_pk_f32(p, t, dry)
		if t := bd_opt_t(g, {tn(il, "attn_k_norm.weight")}); t != nil do L.k_norm = bd_pk_f32(p, t, dry)
		L.attn_conv_base = 0xFFFFFFFF
		L.ffn_conv_base = 0xFFFFFFFF
		if bd.variant == .DFlash2 {
			L.attn_conv_base = bd_pk_f32(p, gguf_tensor(g, tn(il, "attn_conv_base")), dry)
			L.ffn_conv_base = bd_pk_f32(p, gguf_tensor(g, tn(il, "ffn_conv_base")), dry)
			L.attn_conv_proj = bd_pkm(bd, p, gguf_tensor(g, tn(il, "attn_conv_proj.weight")), dry, 4)
			L.ffn_conv_proj = bd_pkm(bd, p, gguf_tensor(g, tn(il, "ffn_conv_proj.weight")), dry, 4)
		}
		L.ffn_gate = bd_pkm(bd, p, gguf_tensor(g, tn(il, "ffn_gate.weight")), dry, 8)
		L.ffn_up = bd_pkm(bd, p, gguf_tensor(g, tn(il, "ffn_up.weight")), dry, 8)
		L.ffn_down = bd_pkm(bd, p, gguf_tensor(g, tn(il, "ffn_down.weight")), dry, 8)
		if !dry do uploader_flush(bd.ctx, &p.up)
	}
}

// Load a DFlash / DFlash 2 / DSpark GGUF draft model checkpoint.
dflash_load :: proc(bd: ^BlockDrafter, ctx: ^VkCtx, path: string, n_ctx: u32, p_min: f32 = 0.5, fallback_lm_head_path: string = "") -> bool {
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

	// Auto-detect variant: DFlash 2 = dynamic conv projections + pairwise selector tensors (metadata: selector_rank)
	has_sel_kv := false
	if _, has := g.kv[ak(arch, "selector_rank")]; has do has_sel_kv = true
	has_sel_t := bd_opt_t(g, {"selector_hidden.weight"}) != nil && bd_opt_t(g, {"selector_predecessor.weight"}) != nil &&
		bd_opt_t(g, {"selector_successor.weight"}) != nil && bd_opt_t(g, {"blk.0.attn_conv_proj.weight"}) != nil
	if has_sel_kv != has_sel_t {
		fmt.eprintfln("drafter: inconsistent DFlash 2 checkpoint (selector metadata %v, selector/conv tensors %v)", has_sel_kv, has_sel_t)
		return false
	}
	if has_sel_t {
		bd.variant = .DFlash2
		bd.conv_group = u32(bd_u_opt(g, {ak(arch, "conv_group_size")}, 16))
		bd.sel_rank = u32(bd_u_opt(g, {ak(arch, "selector_rank")}, 256))
		bd.sel_top_k = u32(bd_u_opt(g, {ak(arch, "selector_top_k")}, 16))
		kern := bd_u_opt(g, {ak(arch, "conv_kernel_size")}, 2)
		if kern != 2 || bd.sel_top_k != 16 || bd.sel_rank % 32 != 0 || bd.sel_rank > 256 || bd.n_embd % bd.conv_group != 0 || bd.block_size > DRAFT_MAX_M || bd.block_size < 2 {
			fmt.eprintfln("drafter: unsupported DFlash 2 shape (conv taps %d, selector top-k %d, rank %d, group %d, block %d); supported: 2 taps, top-16, rank<=256 (x32), block<=%d",
				kern, bd.sel_top_k, bd.sel_rank, bd.conv_group, bd.block_size, DRAFT_MAX_M)
			return false
		}
		bd.sample_from_anchor = false // block row 0 is the verified anchor; rows 1..B-1 are the drafts
	} else if bd_opt_t(g, {"markov_w1", "markov_w1.weight", "conf_proj", "conf_proj.weight"}) != nil {
		bd.variant = .DSpark
	} else {
		bd.variant = .DFlash
	}
	if bd.block_size > DRAFT_MAX_M {
		fmt.eprintfln("drafter: block size %d exceeds the supported maximum %d", bd.block_size, DRAFT_MAX_M)
		return false
	}

	bd.layers = make([]BlockDraftLayer, bd.n_layer)
	if v, has := g.kv[ak(arch, "attention.sliding_window_pattern")]; has {
		if arr, is_arr := v.([]GGUF_Value); is_arr {
			for il in 0 ..< min(int(bd.n_layer), len(arr)) {
				if b, is_b := arr[il].(bool); is_b do bd.layers[il].is_swa = b
			}
		}
	}
	bd.vmap_off = 0xFFFFFFFF
	if os.get_env("GOJO_DRAFT_NOFRAG", context.temp_allocator) != "" do BD_FRAG = false
	if g := os.get_env("GOJO_FRAG_MASK", context.temp_allocator); g != "" do FRAG_MASK = u32(atoi(g))
	vpath := DRAFT_VOCAB_PATH != "" ? DRAFT_VOCAB_PATH : os.get_env("GOJO_DRAFT_VOCAB", context.temp_allocator)
	if vpath != "" && bd.variant == .DFlash2 {
		data, err := os.read_entire_file_from_path(vpath, context.allocator)
		if err != nil || len(data) % 4 != 0 || len(data) == 0 {
			fmt.eprintfln("drafter: cannot read draft vocabulary %s", vpath)
			return false
		}
		bd.vocab_ids = slice.reinterpret([]i32, data)
	}
	fb_g: GGUF_File
	fb_open := false
	if bd_opt_t(g, {"output.weight", "lm_head.weight"}) == nil && fallback_lm_head_path != "" {
		fb_g, fb_open = gguf_open(fallback_lm_head_path)
	}
	defer if fb_open do gguf_close(&fb_g)
	p := Packer{ctx = ctx, dst = &bd.weights}
	bd_err = ""
	bd_pack_weights(bd, &p, true, fb_open ? &fb_g : nil)
	if bd_err != "" {
		fmt.eprintfln("drafter: %s", bd_err)
		return false
	}
	if bd.lm_head.kind == .None {
		fmt.eprintfln("drafter: no lm_head: the checkpoint has no output.weight and the target has no tied token_embd.weight")
		return false
	}
	wsize := align_up(p.off, 256)
	bd.weights = buffer_create(ctx, max(wsize, 256), .Device, bda = true)
	bd.w_bda = buffer_address(ctx, bd.weights)
	t0 := time.now()
	p.off = 0
	uploader_init(ctx, &p.up, 32 << 20)
	bd_pack_weights(bd, &p, false, fb_open ? &fb_g : nil)
	uploader_destroy(ctx, &p.up)
	if bd_err != "" {
		fmt.eprintfln("drafter: %s", bd_err)
		return false
	}
	gguf_close(&bd.gguf)

	bd_kv_fuse(bd)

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
	// one slot per layer so the KV injection can project every layer's K / V in a single barrier stage
	bd.kv_slot = (B * bd.n_kv * bd.hd + 63) &~ 63
	bd.a_bk = A(&o, bd.kv_slot * bd.n_layer)
	bd.a_bv = A(&o, bd.kv_slot * bd.n_layer)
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
	bd.a_xh = A(&o, 16 * max_k / 2 + 64)
	io_words := B * 2
	if bd.variant == .DFlash2 {
		R := B - 1 // block rows 1 .. B-1 are drafted / selected
		NG := bd.n_embd / bd.conv_group
		bd.n_chunk = (bd.n_vocab_draft + 4095) / 4096 // dflash2_ops.comp CHUNK
		if bd.n_chunk * 16 > 4 * 256 {
			fmt.eprintfln("drafter: vocabulary %d too large for the selector's top-16 merge", bd.n_vocab_draft)
			return false
		}
		bd.a_blk0 = A(&o, B * bd.n_embd)
		bd.a_kc = A(&o, B * 4 * NG)
		bd.a_xc = A(&o, B * bd.n_embd)
		bd.a_hp = A(&o, R * bd.sel_rank)
		bd.a_chunk = A(&o, R * bd.n_chunk * 36)
		bd.a_cu = A(&o, R * 16)
		bd.a_cand2 = A(&o, R * 16)
		bd.a_cm = A(&o, R)
		bd.a_lpo = A(&o, R * 256) // device copy of the lattice log-probs (the tree op reads this instead of the host-visible io buffer)
		bd.io_cand = 64
		bd.io_lpo = bd.io_cand + R * 16
		bd.io_tree = bd.io_lpo + R * 16 * 16
		io_words = bd.io_tree + 608
	}
	if bd.hd == 128 do bd.a_part = A(&o, bd.n_head * ATT_MAX_SPLIT * 16 * 130)
	bd.acts = buffer_create(ctx, int(o) * 4, .Device)
	bd.params = buffer_create(ctx, 256, .Device_Host)
	bd.io = buffer_create(ctx, align_up(int(io_words) * 4, 256), .Host)

	bd.p_gops = pipeline_create(ctx, "generic_ops", SPV_GEN_OPS, nil, 32)
	bd.p_attn = pipeline_create(ctx, "dflash_attn", SPV_DFLASH_ATTN, nil, 32)
	if bd.hd == 128 do bd.p_attn_split = pipeline_create(ctx, "dflash_attn_split", SPV_DFLASH_ATTN_SPLIT, nil, 32)
	if bd.variant == .DFlash2 && os.get_env("GOJO_NONORMFAST", context.temp_allocator) == "" do bd.p_norm = pipeline_create(ctx, "dflash2_norm", SPV_DFLASH2_NORM, nil, 32)
	if bd.hd == 128 && bd.variant == .DFlash2 && os.get_env("GOJO_NOQKFUSE", context.temp_allocator) == "" do bd.p_qk = pipeline_create(ctx, "dflash2_qk", SPV_DFLASH2_QK, nil, 32)
	if bd_frag(bd) {
		for bi in 0 ..< 2 do for nt in 0 ..< 2 {
			if WMMA16 {
				qb: u32 = bi == 0 ? 4 : 8
				bd.p_tcf[bi][nt] = pipeline_create(ctx, "draft_tcw", SPV_MMV_TCW_D, {0, 0, 0, 8, 256, 1, qb}, 32)
				if nt == 0 {
					bd.p_tcf_conv[bi] = pipeline_create(ctx, "draft_tcw_conv", SPV_MMV_TCW_D, {3, 0, 0, 8, 256, 1, qb, 1, 1, 0}, 32)
					bd.p_tcf_sw[bi] = pipeline_create(ctx, "draft_tcw_sw", SPV_MMV_TCW_D, {1, 0, 0, 8, 256, 1, qb, 1, 1, 1}, 32)
				}
				if nt == 0 {
					bd.p_tcf_mm[bi] = pipeline_create(ctx, "draft_tcw_mm", SPV_MMV_TCW_D, {0, 0, 0, 8, 256, 1, qb, 1, 1, 0, 1}, 32)
				}
			}
			else do bd.p_tcf[bi][nt] = pipeline_create(ctx, "draft_tcf", SPV_MMV_TCF_D, {0, 4, u32(nt + 1), 8, 256, 1, bi == 0 ? 4 : 8, 1}, 32)
		}
	}
	bd.p_ops = pipeline_create(ctx, "dflash_ops", SPV_DFLASH_OPS, nil, 32)
	if bd.variant == .DFlash2 do bd.p_df2 = pipeline_create(ctx, "dflash2_ops", SPV_DFLASH2_OPS, nil, 32)
	bd.work_cb = cmd_alloc(ctx)
	// build every matmul specialization up front (lazy creation stalls the first cycles that hit a new row count)
	for M in u32(1) ..= DRAFT_MAX_M {
		for R in ([]u32{1, 2}) {
			bd_q8_pipe(bd, M, R)
			if bd_has_q4(bd) do bd_q4_pipe(bd, M, R)
		}
	}
	if bd.variant == .DFlash2 && bd.tied_embd {
		// block template: every row holds the (Q8) embedding of the mask token; row 0 is overwritten with the anchor each step
		vk_bind_buffers(ctx, {&bd.weights, &bd.acts, &bd.kvbuf, &bd.params, &bd.io})
		cb := bd.work_cb
		cmd_begin(ctx, cb, true)
		mid := u32(bd.mask_token_id)
		vk.CmdUpdateBuffer(cb, bd.acts.buf, vk.DeviceSize(bd.a_prev) * 4, 4, &mid)
		cmd_barrier(cb)
		for r in u32(0) ..< bd.block_size {
			pc := [11]u32{bd.lm_head.qs_off, bd.lm_head.d_off, bd.lm_head.gm.N, bd.n_embd, 1, 0, bd.a_blk0 + r * bd.n_embd, 0, 0, 3, bd.a_prev}
			cmd_dispatch(cb, ctx, bd_q8_pipe(bd, 1, 1), 1, 1, 1, pc[:])
		}
		cmd_barrier(cb)
		cmd_end(cb)
		submit_wait(ctx, cb)
	}

	if os.get_env("GOJO_FRAG_CHECK", context.temp_allocator) != "" && bd_frag(bd) do bd_frag_check(bd, path)
	fmt.eprintfln("drafter [%v]: %dL d=%d h=%d/%d B=%d V=%d mask=%d swa=%d taps=%v | %.1f MiB loaded in %.2fs",
		bd.variant, bd.n_layer, bd.n_embd, bd.n_head, bd.n_kv, bd.block_size, bd.n_vocab_draft, bd.mask_token_id,
		bd.swa_win, bd.target_layer_ids, f64(wsize) / (1 << 20), time.duration_seconds(time.since(t0)))
	return true
}

// Decide whether wk / wv sit at uniform strides (see bd_pack_weights) so the multi-matrix tcw dispatch can address them.
@(private = "file")
bd_kv_fuse :: proc(bd: ^BlockDrafter) {
	bd.kv_pair, bd.kv_all = false, false
	if !WMMA16 || !bd_frag(bd) || FRAG_MASK & 2 == 0 || os.get_env("GOJO_NO_KVFUSE", context.temp_allocator) != "" do return
	n := len(bd.layers)
	if n < 1 do return
	L0 := &bd.layers[0]
	if !L0.wk.frag || !L0.wv.frag || L0.wk.kind != L0.wv.kind || L0.wk.gm.N != L0.wv.gm.N || L0.wk.gm.K != L0.wv.gm.K do return
	pair_q, pair_d := L0.wv.fq_off - L0.wk.fq_off, L0.wv.fd_off - L0.wk.fd_off
	for &L in bd.layers {
		if !L.wk.frag || !L.wv.frag || L.wk.kind != L0.wk.kind || L.wv.kind != L0.wk.kind || L.wk.gm.N != L0.wk.gm.N || L.wv.gm.N != L0.wk.gm.N do return
		if L.wv.fq_off - L.wk.fq_off != pair_q || L.wv.fd_off - L.wk.fd_off != pair_d do return
	}
	bd.kv_pair = true
	if n < 2 do return
	sq, sd := bd.layers[1].wk.fq_off - L0.wk.fq_off, bd.layers[1].wk.fd_off - L0.wk.fd_off
	for il in 0 ..< n {
		L := &bd.layers[il]
		if L.wk.fq_off != L0.wk.fq_off + u32(il) * sq || L.wk.fd_off != L0.wk.fd_off + u32(il) * sd do return
		if L.wv.fq_off != L0.wk.fq_off + u32(n + il) * sq || L.wv.fd_off != L0.wk.fd_off + u32(n + il) * sd do return
	}
	bd.kv_qs, bd.kv_ds = sq, sd
	bd.kv_all = true
}

// G same-shape fragment matrices W (fq / fd offsets + m * qstride / dstride) x one f16 operand -> y_off + m * cstride (f32, ld = N).
@(private = "file")
bd_mm_multi :: proc(bd: ^BlockDrafter, cb: vk.CommandBuffer, W: DraftMat, G, M, y_off, qstride, dstride, cstride: u32) {
	pc := [16]u32{M, W.gm.N, W.gm.K, bd.a_xh * 2, W.gm.K, y_off, W.gm.N, W.fq_off, W.fd_off, cstride, qstride, dstride, 0, 0, 0, 0}
	pipe := bd.p_tcf_mm[W.kind == .Q4 ? 0 : 1]
	if prof.enabled do pipe.name = fmt.tprintf("tcf x%d %v N=%d K=%d", G, W.kind, W.gm.N, W.gm.K)
	cmd_dispatch(cb, bd.ctx, pipe, G * (W.gm.N / 16), 1, 1, pc[:])
	cmd_barrier_cs(cb)
}

@(private = "file")
bd_quant_x :: proc(bd: ^BlockDrafter, cb: vk.CommandBuffer, M, K, x_off: u32) {
	if bd_frag(bd) {
		// f16 copy of the rows for the tensor-core matvecs
		pc := [12]u32{5, x_off, bd.a_xh * 2, K, 0, 0, 0, 0, 0, 0, 0, 0}
		pp := bd.p_df2
		if prof.enabled do pp.name = "to_f16"
		cmd_dispatch(cb, bd.ctx, pp, (K + 255) / 256, M, 1, pc[:])
		if FRAG_MASK == 0xFF {
			cmd_barrier_cs(cb)
			return
		}
	}
	pc := [11]u32{0, 0, 0, K, M, x_off, bd.a_xq, 0, 0, 4, bd.a_xd}
	qp := bd_q8_pipe(bd, 1, 1)
	if prof.enabled do qp.name = "quant_x"
	cmd_dispatch(cb, bd.ctx, qp, (K + 511) / 512, M, 1, pc[:])
	cmd_barrier_cs(cb)
}

// dp4a matmul pipelines specialized on (token rows M, output rows per warp R); built on first use.
@(private = "file")
bd_q8_pipe :: proc(bd: ^BlockDrafter, M, R: u32) -> Pipeline {
	li := R == 4 ? 2 : (R == 2 ? 1 : 0)
	if bd.p_q8mm[M][li].pipe == 0 do bd.p_q8mm[M][li] = pipeline_create(bd.ctx, "dflash_q8_mm", SPV_DFLASH_Q8_MM, {M, R}, 32)
	return bd.p_q8mm[M][li]
}

@(private = "file")
bd_has_q4 :: proc(bd: ^BlockDrafter) -> bool {
	if bd.fc.kind == .Q4 || bd.lm_head.kind == .Q4 do return true
	for &L in bd.layers do if L.wq.kind == .Q4 || L.ffn_down.kind == .Q4 || L.wk.kind == .Q4 || L.attn_conv_proj.kind == .Q4 do return true
	return false
}

@(private = "file")
bd_q4_pipe :: proc(bd: ^BlockDrafter, M, R: u32) -> Pipeline {
	li := R == 4 ? 2 : (R == 2 ? 1 : 0)
	if bd.p_q4mm[M][li].pipe == 0 do bd.p_q4mm[M][li] = pipeline_create(bd.ctx, "dflash_q4_mm", SPV_DFLASH_Q4_MM, {M, R}, 32)
	return bd.p_q4mm[M][li]
}

// Y[M, N] (+)= W X for activations already quantized into a_xq / a_xd by bd_quant_x (mode 0 = write, 1 = add).
@(private = "file")
bd_mm_q :: proc(bd: ^BlockDrafter, cb: vk.CommandBuffer, W: DraftMat, M, x_f32_off, y_off: u32, mode: u32 = 0, barrier := true) {
	assert(M >= 1 && M <= DRAFT_MAX_M && W.kind != .None)
	if W.frag {
		assert(mode == 0)
		pc := [16]u32{M, W.gm.N, W.gm.K, bd.a_xh * 2, W.gm.K, y_off, W.gm.N, W.fq_off, W.fd_off, 0, 0, 0, 0, 0, 0, 0}
		pipe := bd.p_tcf[W.kind == .Q4 ? 0 : 1][M > 8 ? 1 : 0]
		if prof.enabled do pipe.name = fmt.tprintf("tcf %v N=%d K=%d", W.kind, W.gm.N, W.gm.K)
		cmd_dispatch(cb, bd.ctx, pipe, W.gm.N / 16, 1, 1, pc[:])
		if barrier do cmd_barrier_cs(cb)
		return
	}
	pc := [11]u32{W.qs_off, W.d_off, W.gm.N, W.gm.K, M, bd.a_xq, y_off, 0, 0, mode, bd.a_xd}
	// output rows per warp (activation staging is per workgroup): 2 for wide matrices, 1 for narrow ones (4 spills registers at M = 16)
	R: u32 = W.gm.N >= 1024 ? 2 : 1
	pipe := W.kind == .Q8 ? bd_q8_pipe(bd, M, R) : bd_q4_pipe(bd, M, R)
	if prof.enabled do pipe.name = fmt.tprintf("%v N=%d K=%d R=%d", W.kind, W.gm.N, W.gm.K, R)
	cmd_dispatch(cb, bd.ctx, pipe, (W.gm.N + 4 * R - 1) / (4 * R), 1, 1, pc[:])
	if barrier do cmd_barrier_cs(cb)
}

@(private = "file")
bd_mm :: proc(bd: ^BlockDrafter, cb: vk.CommandBuffer, W: DraftMat, M, x_off, y_off: u32, mode: u32 = 0) {
	bd_quant_x(bd, cb, M, W.gm.K, x_off)
	bd_mm_q(bd, cb, W, M, x_off, y_off, mode, true)
}

@(private = "file")
bd_gops :: proc(bd: ^BlockDrafter, cb: vk.CommandBuffer, gx, gy, gz: u32, op, a, b, c, w, w2, p0, p1, p2, p3: u32, f0: f32 = 0, f1: f32 = 0) {
	pc := [12]u32{op, a, b, c, w, w2, p0, p1, p2, p3, f32w(f0), f32w(f1)}
	cmd_dispatch(cb, bd.ctx, bd.p_gops, gx, gy, gz, pc[:])
	cmd_barrier_cs(cb)
}

// Row RMSNorm of M rows a -> c (weight w_off, 0xFFFFFFFF = unit); xh_off != 0 also writes the clamped f16 copy at that half offset.
@(private = "file")
bd_norm :: proc(bd: ^BlockDrafter, cb: vk.CommandBuffer, M, a, c, w_off, D, xh_off: u32) {
	if bd.p_norm.pipe != 0 && D % 4 == 0 && D <= 4096 && a % 4 == 0 && c % 4 == 0 && xh_off % 4 == 0 {
		pc := [6]u32{a, c, w_off, D, xh_off, f32w(bd.eps)}
		cmd_dispatch(cb, bd.ctx, bd.p_norm, 1, M, 1, pc[:])
		cmd_barrier_cs(cb)
		return
	}
	bd_gops(bd, cb, 1, M, 1, 0, a, 0, c, w_off, 0xFFFFFFFF, D, D, xh_off, xh_off != 0 ? 4 : 0, bd.eps)
}

// WMMA16 fused drafter epilogues (see shaders/mmv_tcw.comp EPI 3 / EPI 1 + SEP). x_off = f16 offset of the [16][K] operand.
@(private = "file")
bd_mm_conv1 :: proc(bd: ^BlockDrafter, cb: vk.CommandBuffer, W: DraftMat, M, x_off, conv_base, kc_off, x_out_off, NG, CG: u32) {
	D := W.gm.N
	pc := [16]u32{M, D, W.gm.K, x_off, W.gm.K, x_out_off, D, W.fq_off, W.fd_off, 0, 0, 0, conv_base + 2 * D, kc_off + 2 * NG, NG, CG}
	pipe := bd.p_tcf_conv[W.kind == .Q4 ? 0 : 1]
	if prof.enabled do pipe.name = fmt.tprintf("tcf+conv %v N=%d K=%d", W.kind, D, W.gm.K)
	cmd_dispatch(cb, bd.ctx, pipe, D / 16, 1, 1, pc[:])
	cmd_barrier_cs(cb)
}

@(private = "file")
bd_mm_swiglu :: proc(bd: ^BlockDrafter, cb: vk.CommandBuffer, G, U: DraftMat, M, x_off, y_off: u32) {
	pc := [16]u32{M, G.gm.N, G.gm.K, x_off, G.gm.K, y_off, G.gm.N, G.fq_off, G.fd_off, 0, U.fq_off, U.fd_off, 0, 0, 0, 0}
	pipe := bd.p_tcf_sw[G.kind == .Q4 ? 0 : 1]
	if prof.enabled do pipe.name = fmt.tprintf("tcf+swiglu %v N=%d K=%d", G.kind, G.gm.N, G.gm.K)
	cmd_dispatch(cb, bd.ctx, pipe, G.gm.N / 16, 1, 1, pc[:])
	cmd_barrier_cs(cb)
}

ATT_MAX_SPLIT :: 16

// Non-causal block attention of the B block queries over the layer's context KV ++ the block's own K/V -> a_mid.
@(private = "file")
bd_attn :: proc(bd: ^BlockDrafter, cb: vk.CommandBuffer, L: ^BlockDraftLayer, B: u32, scale: f32, xh_off: u32 = 0) {
	s_start: u32 = (L.is_swa && bd.swa_win > 0 && bd.ctx_pos > bd.swa_win) ? (bd.ctx_pos - bd.swa_win) : 0
	if bd.q_dyn {
		// queued cycles: the shader reads the context end from params.p_pos (see dflash_attn_split.comp)
		assert(bd.p_attn_split.pipe != 0 && B <= 16)
		pa := [17]u32{bd.a_q, bd.a_bk, bd.a_bv, L.ck_off, L.cv_off, bd.a_mid, bd.n_head, bd.n_kv, bd.a_part, 0xFFFFFFFF, B, bd.kv_cap, f32w(scale), L.is_swa ? bd.swa_win : 0, ATT_MAX_SPLIT, 0, 0}
		ap := bd.p_attn_split
		cmd_dispatch(cb, bd.ctx, ap, bd.n_head, ATT_MAX_SPLIT, (B + 3) / 4, pa[:])
		cmd_barrier_cs(cb)
		pa[15] = 1
		pa[16] = xh_off
		cmd_dispatch(cb, bd.ctx, ap, bd.n_head, B, 1, pa[:])
		cmd_barrier_cs(cb)
		return
	}
	if bd.p_attn_split.pipe != 0 && B <= 16 {
		nkeys := bd.ctx_pos - s_start + B
		ns := min((nkeys + 63) / 64, ATT_MAX_SPLIT)
		pa := [17]u32{bd.a_q, bd.a_bk, bd.a_bv, L.ck_off, L.cv_off, bd.a_mid, bd.n_head, bd.n_kv, bd.a_part, bd.ctx_pos, B, bd.kv_cap, f32w(scale), s_start, ns, 0, 0}
		ap := bd.p_attn_split
		if prof.enabled do ap.name = "attn_part"
		cmd_dispatch(cb, bd.ctx, ap, bd.n_head, ns, (B + 3) / 4, pa[:]) // z = query groups of QG=4 (dflash_attn_split.comp)
		cmd_barrier_cs(cb)
		pa[15] = 1
		pa[16] = xh_off
		if prof.enabled do ap.name = "attn_comb"
		cmd_dispatch(cb, bd.ctx, ap, bd.n_head, B, 1, pa[:])
		cmd_barrier_cs(cb)
		return
	}
	pa := [14]u32{bd.a_q, bd.a_bk, bd.a_bv, L.ck_off, L.cv_off, bd.a_mid, bd.n_head, bd.n_kv, bd.hd, bd.ctx_pos, B, bd.kv_cap, f32w(scale), s_start}
	cmd_dispatch(cb, bd.ctx, bd.p_attn, bd.n_head, (B + 3) / 4, 1, pa[:])
	cmd_barrier_cs(cb)
}

DRAFT_ENV_READ, DRAFT_PROF_ON, DRAFT_KPROF_ON, DRAFT_CYCLE_TS: bool // env flags of dflash_draft_step, read once (os.get_env allocates)

// GOJO_DRAFT_DEBUG=1: announce each drafter submit before waiting on it (pinpoints which one faults).
DRAFT_DEBUG := false


dd_wait :: proc(bd: ^BlockDrafter, cb: vk.CommandBuffer, what: string) {
	DRAFT_DEBUG = os.get_env("GOJO_DRAFT_DEBUG", context.temp_allocator) != ""
	if DRAFT_DEBUG do fmt.eprintfln("drafter: submit %s", what)
	submit_wait(bd.ctx, cb)
}

dflash_reset :: proc(bd: ^BlockDrafter) {
	vk_bind_buffers(bd.ctx, {&bd.weights, &bd.acts, &bd.kvbuf, &bd.params, &bd.io})
	cb := bd.work_cb
	cmd_begin(bd.ctx, cb, true)
	vk.CmdFillBuffer(cb, bd.kvbuf.buf, 0, vk.DeviceSize(vk.WHOLE_SIZE), 0)
	cmd_end(cb)
	dd_wait(bd, cb, "reset")
	bd.ctx_pos = 0
}

// Record KV injection for `m_tok` (1..8) tokens whose concatenated target features are in `bd.acts[bd.a_tap]`
// starting at `inj_pos`. Assumes `bd` buffers are bound.
dflash_record_inject :: proc(bd: ^BlockDrafter, cb: vk.CommandBuffer, m_tok: u32, inj_pos: u32, dyn := false) {
	if !dyn { // dyn: params word 0 already holds the inject position (queued cycles)
		pos_val := inj_pos
		vk.CmdUpdateBuffer(cb, bd.params.buf, 0, 4, &pos_val)
		cmd_barrier(cb)
	}
	// 1. fc: [m_tok, n_tap * n_embd] -> a_ctx [m_tok, n_embd]
	bd_mm(bd, cb, bd.fc, m_tok, bd.a_tap, bd.a_ctx)
	// 2. hidden_norm (enc.output_norm) in-place on a_ctx
	if bd.hidden_norm != 0xFFFFFFFF {
		bd_norm(bd, cb, m_tok, bd.a_ctx, bd.a_ctx, bd.hidden_norm, bd.n_embd, 0)
	}
	// 3. Project context K/V per layer, apply k_norm + NeoX RoPE, store to kvbuf
	bd_quant_x(bd, cb, m_tok, bd.n_embd, bd.a_ctx)
	// every layer's K / V projection in one barrier stage (separate per-layer slots), then every layer's
	// k_norm + RoPE in one stage, then every layer's store to the KV cache in one stage
	if bd.kv_all do bd_mm_multi(bd, cb, bd.layers[0].wk, 2 * u32(len(bd.layers)), m_tok, bd.a_bk, bd.kv_qs, bd.kv_ds, bd.kv_slot)
	else {
		for &L, il in bd.layers do bd_mm_q(bd, cb, L.wk, m_tok, bd.a_ctx, bd.a_bk + u32(il) * bd.kv_slot, 0, false)
		for &L, il in bd.layers do bd_mm_q(bd, cb, L.wv, m_tok, bd.a_ctx, bd.a_bv + u32(il) * bd.kv_slot, 0, il == len(bd.layers) - 1)
	}
	if bd.p_qk.pipe != 0 && len(bd.layers) <= 6 {
		pc: [30]u32
		pc[0] = 1
		pc[2] = bd.a_bk
		pc[3] = bd.a_bv
		pc[5] = bd.n_kv
		pc[6] = bd.kv_slot
		pc[7] = bd.kv_cap
		pc[8] = f32w(bd.rope_base)
		pc[9] = f32w(bd.eps)
		for &L, il in bd.layers {
			pc[12 + 3 * il] = L.k_norm
			pc[13 + 3 * il] = L.ck_off
			pc[14 + 3 * il] = L.cv_off
		}
		cmd_dispatch(cb, bd.ctx, bd.p_qk, bd.n_kv, m_tok, u32(len(bd.layers)), pc[:])
		cmd_barrier_cs(cb)
		bd.ctx_pos = inj_pos + m_tok
		return
	}
	for &L, il in bd.layers {
		pc := [12]u32{4, bd.a_bk + u32(il) * bd.kv_slot, 0, 0, L.k_norm, 0xFFFFFFFF, bd.n_kv, 0, bd.hd, 1, f32w(bd.rope_base), f32w(bd.eps)}
		cmd_dispatch(cb, bd.ctx, bd.p_gops, bd.n_kv, m_tok, 1, pc[:])
	}
	cmd_barrier_cs(cb)
	for &L, il in bd.layers {
		pc := [12]u32{5, bd.a_bk + u32(il) * bd.kv_slot, bd.a_bv + u32(il) * bd.kv_slot, L.ck_off, L.cv_off, 0, bd.n_kv * bd.hd, 0, bd.kv_cap, 0, 0, 0}
		cmd_dispatch(cb, bd.ctx, bd.p_gops, (bd.n_kv * bd.hd + 255) / 256, m_tok, 1, pc[:])
	}
	cmd_barrier_cs(cb)
	bd.ctx_pos = inj_pos + m_tok
}

// Inject `n_tok` concatenated target features from `src_buf` at f32 offset `src_f32_off` (chunked by <= 8).
dflash_inject_from :: proc(bd: ^BlockDrafter, src_buf: vk.Buffer, src_f32_off: u32, n_tok: u32, pos0: u32, inj_rows: []u32 = nil) {
	n_tap := u32(len(bd.target_layer_ids))
	row_f32 := n_tap * bd.n_embd
	vk_bind_buffers(bd.ctx, {&bd.weights, &bd.acts, &bd.kvbuf, &bd.params, &bd.io})
	for s := u32(0); s < n_tok; s += 8 {
		m_tok := min(u32(8), n_tok - s)
		cb := bd.work_cb
		cmd_begin(bd.ctx, cb, true)
		if inj_rows != nil {
			regs := make([]vk.BufferCopy, m_tok, context.temp_allocator)
			for d in 0 ..< m_tok do regs[d] = vk.BufferCopy{
				srcOffset = vk.DeviceSize(src_f32_off + inj_rows[s + d] * row_f32) * 4,
				dstOffset = vk.DeviceSize(bd.a_tap + d * row_f32) * 4,
				size = vk.DeviceSize(row_f32) * 4,
			}
			vk.CmdCopyBuffer(cb, src_buf, bd.acts.buf, m_tok, raw_data(regs))
		} else {
			reg := vk.BufferCopy{
				srcOffset = vk.DeviceSize(src_f32_off + s * row_f32) * 4,
				dstOffset = vk.DeviceSize(bd.a_tap) * 4,
				size = vk.DeviceSize(m_tok * row_f32) * 4,
			}
			vk.CmdCopyBuffer(cb, src_buf, bd.acts.buf, 1, &reg)
		}
		cmd_barrier(cb)
		dflash_record_inject(bd, cb, m_tok, pos0 + s)
		cmd_end(cb)
		dd_wait(bd, cb, fmt.tprintf("inject m=%d pos=%d", m_tok, pos0 + s))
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
	inj_rows: []u32 = nil, // tree: inj_rows[d] = tap row of the accepted path's depth d (else rows 0 .. n_inj-1)
	fuse: ^FusedTree = nil, // GPU tree build + install into the target's params; records only (no submit): the caller submits bd.work_cb + verify
) {
	B := bd.block_size
	n_tap := u32(len(bd.target_layer_ids))
	if !DRAFT_ENV_READ {
		DRAFT_ENV_READ = true
		DRAFT_PROF_ON = os.get_env("GOJO_DRAFT_PROF", context.temp_allocator) != ""
		DRAFT_KPROF_ON = os.get_env("GOJO_DRAFT_KPROF", context.temp_allocator) != "" // per-dispatch GPU timestamps of the draft step
		DRAFT_CYCLE_TS = os.get_env("GOJO_CYCLE_TS", context.temp_allocator) != ""
	}
	prof_on, kprof := DRAFT_PROF_ON, DRAFT_KPROF_ON
	if fuse != nil {
		if !bd.set2_bound {
			vk_bind_buffers_set(bd.ctx, bd.ctx.desc_set2, {&bd.weights, &bd.acts, &bd.kvbuf, &bd.params, &bd.io})
			bd.set2_bound = true
		}
	} else do vk_bind_buffers(bd.ctx, {&bd.weights, &bd.acts, &bd.kvbuf, &bd.params, &bd.io})
	cb := bd.work_cb
	cmd_begin(bd.ctx, cb, true)
	if fuse != nil do vk.CmdBindDescriptorSets(cb, .COMPUTE, bd.ctx.pipe_layout, 0, 1, &bd.ctx.desc_set2, 0, nil)
	if fuse != nil && DRAFT_CYCLE_TS {
		vk.CmdResetQueryPool(cb, bd.ctx.query_pool, 1018, 2)
		vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, bd.ctx.query_pool, 1018)
	}
	if kprof {
		prof.enabled = true
		vk.CmdResetQueryPool(cb, bd.ctx.query_pool, 0, 1024)
		vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, bd.ctx.query_pool, 0)
		prof.names[0] = "start"
		prof.n = 1
	} else if prof_on {
		vk.CmdResetQueryPool(cb, bd.ctx.query_pool, 0, 16)
		vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, bd.ctx.query_pool, 0)
	}

	if n_inj > 0 {
		if inj_rows != nil {
			regs := make([]vk.BufferCopy, n_inj, context.temp_allocator)
			rw := n_tap * bd.n_embd
			for d in 0 ..< n_inj do regs[d] = vk.BufferCopy{
				srcOffset = vk.DeviceSize(tap_f32_off + inj_rows[d] * rw) * 4,
				dstOffset = vk.DeviceSize(bd.a_tap + d * rw) * 4,
				size = vk.DeviceSize(rw) * 4,
			}
			vk.CmdCopyBuffer(cb, tap_buf, bd.acts.buf, n_inj, raw_data(regs))
		} else {
			reg := vk.BufferCopy{
				srcOffset = vk.DeviceSize(tap_f32_off) * 4,
				dstOffset = vk.DeviceSize(bd.a_tap) * 4,
				size = vk.DeviceSize(n_inj * n_tap * bd.n_embd) * 4,
			}
			vk.CmdCopyBuffer(cb, tap_buf, bd.acts.buf, 1, &reg)
		}
		cmd_barrier(cb)
		dflash_record_inject(bd, cb, n_inj, inj_pos)
	}
	if prof_on do vk.CmdWriteTimestamp(cb, {.BOTTOM_OF_PIPE}, bd.ctx.query_pool, 1)

	// Block embeddings [B, n_embd] -> bd.a_x
	if bd.variant == .DFlash2 && bd.tied_embd {
		// template (mask rows) + the anchor row looked up from the drafter's Q8 copy of the target embedding
		treg := vk.BufferCopy{srcOffset = vk.DeviceSize(bd.a_blk0) * 4, dstOffset = vk.DeviceSize(bd.a_x) * 4, size = vk.DeviceSize(B * bd.n_embd) * 4}
		vk.CmdCopyBuffer(cb, bd.acts.buf, bd.acts.buf, 1, &treg)
		aid := u32(anchor_tok)
		vk.CmdUpdateBuffer(cb, bd.acts.buf, vk.DeviceSize(bd.a_prev) * 4, 4, &aid)
		pos_val := pos
		vk.CmdUpdateBuffer(cb, bd.params.buf, 0, 4, &pos_val)
		cmd_barrier(cb)
		pc := [11]u32{bd.lm_head.qs_off, bd.lm_head.d_off, bd.lm_head.gm.N, bd.n_embd, 1, 0, bd.a_x, 0, 0, 3, bd.a_prev}
		cmd_dispatch(cb, bd.ctx, bd_q8_pipe(bd, 1, 1), 1, 1, 1, pc[:])
		cmd_barrier_cs(cb)
	} else {
		ereg := vk.BufferCopy{
			srcOffset = vk.DeviceSize(emb_f32_off) * 4,
			dstOffset = vk.DeviceSize(bd.a_x) * 4,
			size = vk.DeviceSize(B * bd.n_embd) * 4,
		}
		vk.CmdCopyBuffer(cb, emb_buf, bd.acts.buf, 1, &ereg)
		pos_val := pos
		vk.CmdUpdateBuffer(cb, bd.params.buf, 0, 4, &pos_val)
		cmd_barrier(cb)
	}

	start_i: u32 = bd.sample_from_anchor ? 0 : 1
	if bd.variant == .DFlash2 {
		dflash2_record_block(bd, cb, anchor_tok, prof_on)
	} else {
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
			bd_attn(bd, cb, &L, B, scale)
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

		end_i := min(B, start_i + u32(len(out_toks)))
		for i := start_i; i < end_i; i += 1 {
			out_slot := i - start_i
			lg_off := bd.a_logits + i * bd.n_vocab_draft
			if bd.has_markov {
				// markov_w1[act_u[a_prev]] -> a_markov [rank]
				pm1 := [11]u32{bd.markov_w1.qs_off, bd.markov_w1.d_off, bd.markov_w1.gm.N, bd.markov_w1.gm.K, 1, 0, bd.a_markov, 0, 0, 3, bd.a_prev}
				cmd_dispatch(cb, bd.ctx, bd_q8_pipe(bd, 1, 1), 1, 1, 1, pm1[:])
				cmd_barrier_cs(cb)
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
			cmd_barrier_cs(cb)
			pa6 := [9]u32{6, bd.a_cand, bd.a_prev, bd.d2t_off, 0xFFFFFFFF, 64, out_slot, 0, f32w(1.0)}
			cmd_dispatch(cb, bd.ctx, bd.p_ops, 1, 1, 1, pa6[:])
			cmd_barrier_cs(cb)
		}

	}

	if fuse != nil {
		// GPU tree builder + copy of the verify tables into the target's params buffer (see FusedTree)
		R := bd.block_size - 1
		pc6 := [12]u32{6, bd.io_cand, bd.io_lpo, bd.io_tree, R, fuse.nodes, bd.a_cand2, bd.a_lpo, 0, 0, 0, 0}
		cmd_dispatch(cb, bd.ctx, bd.p_df2, 1, 1, 1, pc6[:])
		cmd_barrier_cs(cb)
		regs := [2]vk.BufferCopy{
			{srcOffset = vk.DeviceSize(bd.io_tree + 1) * 4, dstOffset = vk.DeviceSize(4 + 1) * 4, size = vk.DeviceSize(fuse.nodes) * 4},
			{srcOffset = vk.DeviceSize(bd.io_tree + 32) * 4, dstOffset = vk.DeviceSize(4 + fuse.tb + 1) * 4, size = 544 * 4},
		}
		vk.CmdCopyBuffer(cb, bd.io.buf, fuse.dst, 2, &regs[0])
		cmd_barrier(cb)
	}
	if prof_on do vk.CmdWriteTimestamp(cb, {.BOTTOM_OF_PIPE}, bd.ctx.query_pool, 4)
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.SHADER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.COMPUTE_SHADER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	cmd_end(cb)
	if fuse != nil && !kprof do return
	// GOJO_DRAFT_KPROF on the fused (single-submit) path: run the draft CB alone once, report, and let the caller submit it again (diagnostic only)
	if fuse != nil do submit_wait(bd.ctx, cb)
	else do dd_wait(bd, cb, fmt.tprintf("draft_step n_inj=%d pos=%d", n_inj, pos))
	if kprof {
		prof.enabled = false
		n := prof.n
		ts := make([]u64, n, context.temp_allocator)
		vk.GetQueryPoolResults(bd.ctx.device, bd.ctx.query_pool, 0, n, int(n) * 8, raw_data(ts), 8, {._64, .WAIT})
		totals: map[string]f64
		counts: map[string]int
		for i in 1 ..< n {
			totals[prof.names[i]] += f64(ts[i] - ts[i - 1]) * bd.ctx.timestamp_ns / 1000.0
			counts[prof.names[i]] += 1
		}
		fmt.eprintfln("draft kprof: %.0f us over %d dispatches", f64(ts[n - 1] - ts[0]) * bd.ctx.timestamp_ns / 1000.0, n - 1)
		for k, v in totals do fmt.eprintfln("  %-16s %8.1f us (%d)", k, v, counts[k])
		if fuse != nil do return
	} else if prof_on {
		tsv: [5]u64
		if vk.GetQueryPoolResults(bd.ctx.device, bd.ctx.query_pool, 0, 5, 40, &tsv[0], 8, {._64, .WAIT}) == .SUCCESS {
			ns := bd.ctx.timestamp_ns * 1e-3 // us
			fmt.eprintfln("draft prof (us): inject=%.0f layers=%.0f lm_head=%.0f markov+argmax=%.0f total=%.0f",
				f64(tsv[1] - tsv[0]) * ns, f64(tsv[2] - tsv[1]) * ns, f64(tsv[3] - tsv[2]) * ns,
				f64(tsv[4] - tsv[3]) * ns, f64(tsv[4] - tsv[0]) * ns)
		}
	}

	if bd.variant == .DFlash2 {
		dflash2_pick_chain(bd, out_toks, out_conf)
		return
	}
	iu := ([^]u32)(bd.io.mapped)
	if_ := ([^]f32)(bd.io.mapped)
	n_out := int(B - start_i)
	for i in 0 ..< min(n_out, len(out_toks)) do out_toks[i] = i32(iu[i])
	for i in 0 ..< min(n_out, len(out_conf)) do out_conf[i] = bd.has_conf ? if_[int(B) + i] : 1.0
}

// ---------------------------------------------------------------- DFlash 2 block forward + selector

@(private = "file")
bd_df2 :: proc(bd: ^BlockDrafter, cb: vk.CommandBuffer, gx, gy: u32, op: u32, a, b, c, d, e, f, g, h, i, j, k: u32, l: u32 = 0) {
	pc := [13]u32{op, a, b, c, d, e, f, g, h, i, j, k, l}
	pp := bd.p_df2
	if prof.enabled do pp.name = fmt.tprintf("df2 op%d", op)
	cmd_dispatch(cb, bd.ctx, pp, gx, gy, 1, pc[:])
	cmd_barrier_cs(cb)
}

// Record the DFlash 2 drafter's block pass (block input rows already in a_x): for each layer
//   x = norm(h); kc = proj(x); xc = conv0(x, kc); attention on xc; h += conv1(o_proj(att), kc)
//   x = norm(h); kc = proj(x); xc = conv0(x, kc); h += conv1(w2(swiglu(w13 xc)), kc)
// then the final norm, the (target-tied) lm_head on rows 1..B-1, the selector's hidden projection, top-16
// candidates per row and the pairwise lattice. Results (candidate ids + lattice log-probs) land in the io buffer.
@(private = "file")
dflash2_record_block :: proc(bd: ^BlockDrafter, cb: vk.CommandBuffer, anchor_tok: i32, prof_on: bool) {
	B := bd.block_size
	D := bd.n_embd
	NG := D / bd.conv_group
	R := B - 1
	V := bd.n_vocab_draft
	scale := f32(1.0 / math.sqrt(f64(bd.hd)))
	conv_grid := (D + 255) / 256
	// fuse the f32 -> f16 operand copy (to_f16) into the producing norm / conv / swiglu kernel when only tensor-core matvecs consume it
	fuse := bd_frag(bd) && FRAG_MASK == 0xFF
	xh_off: u32 = fuse ? bd.a_xh * 2 : 0
	nflag: u32 = fuse ? 4 : 0
	for &L in bd.layers {
		// ---- attention sublayer
		bd_norm(bd, cb, B, bd.a_x, bd.a_xn, L.attn_norm, D, xh_off)
		if !fuse do bd_quant_x(bd, cb, B, D, bd.a_xn)
		bd_mm_q(bd, cb, L.attn_conv_proj, B, bd.a_xn, bd.a_kc)
		bd_df2(bd, cb, conv_grid, B, 0, bd.a_xn, bd.a_kc, bd.a_xc, L.attn_conv_base, D, NG, bd.conv_group, xh_off, 0, 0, 0)
		if !fuse do bd_quant_x(bd, cb, B, D, bd.a_xc)
		if bd.kv_pair {
			bd_mm_q(bd, cb, L.wq, B, bd.a_xc, bd.a_q, 0, false)
			bd_mm_multi(bd, cb, L.wk, 2, B, bd.a_bk, L.wv.fq_off - L.wk.fq_off, L.wv.fd_off - L.wk.fd_off, bd.a_bv - bd.a_bk)
		} else {
			bd_mm_q(bd, cb, L.wq, B, bd.a_xc, bd.a_q, 0, false)
			bd_mm_q(bd, cb, L.wk, B, bd.a_xc, bd.a_bk, 0, false)
			bd_mm_q(bd, cb, L.wv, B, bd.a_xc, bd.a_bv, 0, true)
		}
		if bd.p_qk.pipe != 0 {
			pc_qk := [12]u32{0, bd.a_q, bd.a_bk, 0, bd.n_head, bd.n_kv, 0, 0, f32w(bd.rope_base), f32w(bd.eps), L.q_norm, L.k_norm}
			cmd_dispatch(cb, bd.ctx, bd.p_qk, bd.n_head + bd.n_kv, B, 1, pc_qk[:])
			cmd_barrier_cs(cb)
		} else {
			pc_q := [12]u32{4, bd.a_q, 0, 0, L.q_norm, 0xFFFFFFFF, bd.n_head, 0, bd.hd, 1, f32w(bd.rope_base), f32w(bd.eps)}
			cmd_dispatch(cb, bd.ctx, bd.p_gops, bd.n_head, B, 1, pc_q[:])
			bd_gops(bd, cb, bd.n_kv, B, 1, 4, bd.a_bk, 0, 0, L.k_norm, 0xFFFFFFFF, bd.n_kv, 0, bd.hd, 1, bd.rope_base, bd.eps)
		}
		fz := WMMA16 && fuse && bd.p_attn_split.pipe != 0 && L.wo.frag && L.wo.gm.N == D
		bd_attn(bd, cb, &L, B, scale, fz ? bd.a_xh * 2 : 0) // fz: the combine pass also writes the f16 operand of wo
		if fz do bd_mm_conv1(bd, cb, L.wo, B, bd.a_xh * 2, L.attn_conv_base, bd.a_kc, bd.a_x, NG, bd.conv_group)
		else {
			bd_mm(bd, cb, L.wo, B, bd.a_mid, bd.a_op)
			bd_df2(bd, cb, conv_grid, B, 1, bd.a_op, bd.a_kc, bd.a_x, L.attn_conv_base, D, NG, bd.conv_group, 0, 0, 0, 0)
		}
		// ---- FFN sublayer
		bd_norm(bd, cb, B, bd.a_x, bd.a_xn, L.ffn_norm, D, xh_off)
		if !fuse do bd_quant_x(bd, cb, B, D, bd.a_xn)
		bd_mm_q(bd, cb, L.ffn_conv_proj, B, bd.a_xn, bd.a_kc)
		bd_df2(bd, cb, conv_grid, B, 0, bd.a_xn, bd.a_kc, bd.a_xc, L.ffn_conv_base, D, NG, bd.conv_group, xh_off, 0, 0, 0)
		if !fuse do bd_quant_x(bd, cb, B, D, bd.a_xc)
		fs := WMMA16 && fuse && L.ffn_gate.frag && L.ffn_up.frag && L.ffn_gate.kind == L.ffn_up.kind && L.ffn_down.frag && L.ffn_down.gm.N == D
		if fs {
			// gate / up with the swiglu epilogue (f16 result in the a_fh region), then down with the output-conv epilogue
			bd_mm_swiglu(bd, cb, L.ffn_gate, L.ffn_up, B, bd.a_xh * 2, bd.a_fh * 2)
			bd_mm_conv1(bd, cb, L.ffn_down, B, bd.a_fh * 2, L.ffn_conv_base, bd.a_kc, bd.a_x, NG, bd.conv_group)
		} else {
			bd_mm_q(bd, cb, L.ffn_gate, B, bd.a_xc, bd.a_fg, 0, false)
			bd_mm_q(bd, cb, L.ffn_up, B, bd.a_xc, bd.a_fu, 0, true)
			bd_gops(bd, cb, (bd.n_ff + 255) / 256, B, 1, 2, bd.a_fg, bd.a_fu, bd.a_fh, 0, 0, bd.n_ff, 0, xh_off, nflag)
			if fuse do bd_mm_q(bd, cb, L.ffn_down, B, bd.a_fh, bd.a_op)
			else do bd_mm(bd, cb, L.ffn_down, B, bd.a_fh, bd.a_op)
			bd_df2(bd, cb, conv_grid, B, 1, bd.a_op, bd.a_kc, bd.a_x, L.ffn_conv_base, D, NG, bd.conv_group, 0, 0, 0, 0)
		}
	}
	if prof_on do vk.CmdWriteTimestamp(cb, {.BOTTOM_OF_PIPE}, bd.ctx.query_pool, 2)

	// final norm; draft logits + selector hidden for rows 1 .. B-1 only (row 0 is the verified anchor)
	bd_norm(bd, cb, B, bd.a_x, bd.a_xn, bd.output_norm, D, 0)
	bd_quant_x(bd, cb, R, D, bd.a_xn + D)
	bd_mm_q(bd, cb, bd.head_r.kind != .None ? bd.head_r : bd.lm_head, R, 0, bd.a_logits, 0, false)
	bd_mm_q(bd, cb, bd.sel_hidden, R, 0, bd.a_hp, 0, true)
	if prof_on do vk.CmdWriteTimestamp(cb, {.BOTTOM_OF_PIPE}, bd.ctx.query_pool, 3)

	// selector: top-16 per row, then the pairwise lattice
	bd_df2(bd, cb, bd.n_chunk, R, 2, bd.a_logits, bd.a_chunk, V, bd.n_chunk, 0, 0, 0, 0, 0, 0, 0)
	bd_df2(bd, cb, R, 1, 3, bd.a_chunk, bd.n_chunk, bd.a_cu, bd.a_cand2, bd.a_cm, bd.io_cand, bd.vmap_off, 0, 0, 0, 0)
	bd_df2(bd, cb, R, 16, 4, bd.a_cand2, bd.a_cu, bd.a_cm, bd.a_hp,
		bd.sel_pred.qs_off, bd.sel_pred.d_off, bd.sel_succ.qs_off, bd.sel_succ.d_off, bd.sel_rank, bd.io_lpo, bd.q_dyn ? (0x80000000 | bd.a_prev) : u32(anchor_tok), bd.a_lpo)
}

// LiquidAI-style best-first draft tree over the selector's lattice (lfm3-metal df2_tree). Node 0 = the anchor (root);
// nodes 1..n-1 are the likeliest paths, taken best-first by cumulative log-probability, so parent < child.
// A frontier entry (parent node p, candidate c) scores score(p) + lpo[row depth(p)][cand of p][c].
DraftTree :: struct {
	n:      int, // rows including the root
	tok:    [32]i32,
	parent: [32]i32,
	depth:  [32]i32,
}

// Queued GPU-driven cycle (lfm3_accept.comp feeds it): the whole draft step as ONE pre-recorded command buffer. Nothing
// host-written: the previous cycle's accepted rows (already compacted to tap rows 0 .. n), inject position, next
// position and anchor token come from `ctl` (the target's params buffer; words in `ctl_words`). The inject always
// runs the full block of rows (the rows past the accepted ones land in context slots >= pos, rewritten before use).
//   ctl_words = [inject pos, anchor token, next pos] as word indices into the `ctl` buffer.
dflash2_record_queued :: proc(bd: ^BlockDrafter, cb: vk.CommandBuffer, fuse: FusedTree, ctl_acts: vk.Buffer, tap_f32_off: u32, ctl_words: [3]u32) {
	B := bd.block_size
	n_tap := u32(len(bd.target_layer_ids))
	assert(bd.variant == .DFlash2 && bd.tied_embd && B == 16)
	if !bd.set2_bound {
		vk_bind_buffers_set(bd.ctx, bd.ctx.desc_set2, {&bd.weights, &bd.acts, &bd.kvbuf, &bd.params, &bd.io})
		bd.set2_bound = true
	}
	cmd_begin(bd.ctx, cb, false)
	vk.CmdBindDescriptorSets(cb, .COMPUTE, bd.ctx.pipe_layout, 0, 1, &bd.ctx.desc_set2, 0, nil)
	// the previous queued submit (accept + compaction) must be complete and visible
	mb := vk.MemoryBarrier2 {
		sType = .MEMORY_BARRIER_2,
		srcStageMask = {.ALL_COMMANDS}, srcAccessMask = {.MEMORY_WRITE},
		dstStageMask = {.ALL_COMMANDS}, dstAccessMask = {.MEMORY_READ, .MEMORY_WRITE},
	}
	dep := vk.DependencyInfo{sType = .DEPENDENCY_INFO, memoryBarrierCount = 1, pMemoryBarriers = &mb}
	vk.CmdPipelineBarrier2(cb, &dep)
	if bd.q_ts != 0 {
		vk.CmdResetQueryPool(cb, bd.ctx.query_pool, bd.q_ts, 3)
		vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, bd.ctx.query_pool, bd.q_ts)
	}

	rw := n_tap * bd.n_embd
	tap_reg := vk.BufferCopy{srcOffset = vk.DeviceSize(tap_f32_off) * 4, dstOffset = vk.DeviceSize(bd.a_tap) * 4, size = vk.DeviceSize(B * rw) * 4}
	vk.CmdCopyBuffer(cb, fuse.src_acts, bd.acts.buf, 1, &tap_reg)
	w0 := vk.BufferCopy{srcOffset = vk.DeviceSize(ctl_words[0]) * 4, dstOffset = 0, size = 4}
	vk.CmdCopyBuffer(cb, ctl_acts, bd.params.buf, 1, &w0)
	wa := vk.BufferCopy{srcOffset = vk.DeviceSize(ctl_words[1]) * 4, dstOffset = vk.DeviceSize(bd.a_prev) * 4, size = 4}
	vk.CmdCopyBuffer(cb, ctl_acts, bd.acts.buf, 1, &wa)
	cmd_barrier(cb)
	bd.q_dyn = true
	dflash_record_inject(bd, cb, u32(atoi(os.get_env("GOJO_Q_INJ", context.temp_allocator)) if os.get_env("GOJO_Q_INJ", context.temp_allocator) != "" else int(B)), 0, true)

	// block embeddings: template (mask rows) + the anchor row looked up from the drafter's Q8 copy of the target embedding
	treg := vk.BufferCopy{srcOffset = vk.DeviceSize(bd.a_blk0) * 4, dstOffset = vk.DeviceSize(bd.a_x) * 4, size = vk.DeviceSize(B * bd.n_embd) * 4}
	vk.CmdCopyBuffer(cb, bd.acts.buf, bd.acts.buf, 1, &treg)
	wp := vk.BufferCopy{srcOffset = vk.DeviceSize(ctl_words[2]) * 4, dstOffset = 0, size = 4}
	vk.CmdCopyBuffer(cb, ctl_acts, bd.params.buf, 1, &wp)
	cmd_barrier(cb)
	pc := [11]u32{bd.lm_head.qs_off, bd.lm_head.d_off, bd.lm_head.gm.N, bd.n_embd, 1, 0, bd.a_x, 0, 0, 3, bd.a_prev}
	cmd_dispatch(cb, bd.ctx, bd_q8_pipe(bd, 1, 1), 1, 1, 1, pc[:])
	cmd_barrier_cs(cb)

	dflash2_record_block(bd, cb, 0, false)
	bd.q_dyn = false

	R := bd.block_size - 1
	pc6 := [12]u32{6, bd.io_cand, bd.io_lpo, bd.io_tree, R, fuse.nodes, bd.a_cand2, bd.a_lpo, 0, 0, 0, 0}
	cmd_dispatch(cb, bd.ctx, bd.p_df2, 1, 1, 1, pc6[:])
	cmd_barrier_cs(cb)
	regs := [2]vk.BufferCopy{
		{srcOffset = vk.DeviceSize(bd.io_tree + 1) * 4, dstOffset = vk.DeviceSize(4 + 1) * 4, size = vk.DeviceSize(fuse.nodes) * 4},
		{srcOffset = vk.DeviceSize(bd.io_tree + 32) * 4, dstOffset = vk.DeviceSize(4 + fuse.tb + 1) * 4, size = 544 * 4},
	}
	vk.CmdCopyBuffer(cb, bd.io.buf, fuse.dst, 2, &regs[0])
	cmd_barrier(cb)
	if bd.q_ts != 0 do vk.CmdWriteTimestamp(cb, {.BOTTOM_OF_PIPE}, bd.ctx.query_pool, bd.q_ts + 1)
	cmd_end(cb)
}

// Fused draft + verify: the draft CB builds the tree on the GPU (op 6) and copies it into the target's params buffer.
FusedTree :: struct {
	nodes: u32,       // tree nodes without the root
	dst:   vk.Buffer, // the target's params buffer
	src_acts: vk.Buffer, // the target's activations (tap rows; queued cycles)
	tb:    u32,       // word offset of the verify tree tables inside it (TREE_TB; tokens start at word 4)
}

// Read the GPU-built tree back (after the fused submit completed).
dflash2_read_tree :: proc(bd: ^BlockDrafter, nodes: int, t: ^DraftTree) {
	blob := ([^]i32)(bd.io.mapped)[bd.io_tree:][:608]
	t.n = nodes + 1
	for i in 0 ..< t.n {
		t.tok[i] = blob[i]
		t.depth[i] = blob[32 + i]
		t.parent[i] = i == 0 ? -1 : blob[576 + i]
	}
	t.tok[0] = 0
}

dflash2_build_tree :: proc(bd: ^BlockDrafter, max_nodes: int, t: ^DraftTree) {
	R := int(bd.block_size) - 1
	cand := ([^]u32)(bd.io.mapped)[bd.io_cand:][:R * 16]
	lpo := ([^]f32)(bd.io.mapped)[bd.io_lpo:][:R * 256]
	NEG :: f32(-1e30)
	score: [512]f32
	for i in 0 ..< 512 do score[i] = NEG
	pcand: [32]int
	for c in 0 ..< 16 do score[c] = lpo[c] // row 0: parent = the anchor
	t.n = 1
	t.tok[0] = 0
	t.parent[0] = -1
	t.depth[0] = 0
	for t.n < min(max_nodes + 1, 32) {
		best := -1
		bv := NEG
		for i in 0 ..< 16 * t.n do if score[i] > bv {bv = score[i]; best = i}
		if best < 0 do break
		pa, pc := best / 16, best % 16
		score[best] = NEG
		k := int(t.depth[pa]) + 1
		node := t.n
		t.tok[node] = i32(cand[(k - 1) * 16 + pc])
		t.parent[node] = i32(pa)
		t.depth[node] = i32(k)
		pcand[node] = pc
		if k < R do for c in 0 ..< 16 do score[node * 16 + c] = bv + lpo[(k * 16 + pc) * 16 + c]
		t.n += 1
	}
}

DF2_NOSEL := false // diagnostics: ignore the pairwise term, take the top-1 logit

// Greedy chain through the selector's lattice (host side): draft token for block row k (1..B-1) is the best
// child of the previously chosen candidate, argmax_c lpo[k][parent][c]. out_toks[i] = token for position anchor+1+i.
@(private = "file")
dflash2_pick_chain :: proc(bd: ^BlockDrafter, out_toks: []i32, out_conf: []f32) {
	R := int(bd.block_size) - 1
	DF2_NOSEL = os.get_env("GOJO_DF2_NOSEL", context.temp_allocator) != ""
	cand := ([^]u32)(bd.io.mapped)[bd.io_cand:][:R * 16]
	lpo := ([^]f32)(bd.io.mapped)[bd.io_lpo:][:R * 256]
	parent := 0
	logp: f32 = 0
	for r in 0 ..< min(R, len(out_toks)) {
		row := lpo[(r * 16 + parent) * 16:][:16]
		best := 0
		if !DF2_NOSEL do for c in 1 ..< 16 do if row[c] > row[best] do best = c
		out_toks[r] = i32(cand[r * 16 + best])
		logp += row[best]
		if r < len(out_conf) do out_conf[r] = f32(math.exp(f64(logp)))
		parent = best
	}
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
		p_attn := pipeline_create(ctx, "dflash_attn", SPV_DFLASH_ATTN, nil, 32)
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
		p_ops := pipeline_create(ctx, "dflash_ops", SPV_DFLASH_OPS, nil, 32)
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
