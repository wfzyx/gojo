package gojo_models

// Qwen4-35B-A3B (GGUF arch qwen4exp) with routed experts offloaded to host RAM.
//
// Model (per llama.cpp src/models/qwen4exp.cpp):
//   * hyper-connections: the residual is 4 parallel streams of 2048; before each block a mixer normalises the
//     streams, derives per-stream gates through a low-rank (8192 -> 256 -> 8192) bottleneck and averages the gated
//     streams into the block input; after the block every stream adds the output scaled by 2 sigmoid(inject_s).
//   * 30 Gated DeltaNet layers and 10 gated full-attention layers (every 4th), head dim 256, rope on 64 dims.
//     Attention is dense here: the QSA indexer selects 2048 keys + the tail, which is every key below ~2048 tokens.
//   * MoE in every layer: 256 experts, softmax top-8 renormalised, plus a sigmoid-gated shared expert.
//   * PLE at layer 1: a 160M-row IQ4_NL n-gram hash table (shard 2), gathered on the host (16 rows per token).
// Experts keep their GGUF quantisation (IQ4_XS / Q4_K / Q5_K gate-up, Q5_K / Q6_K down) in field-split layout
// (cpu/qx_kern.h), in pinned host memory; a VRAM cache with one slot pool per record size holds the hot ones.

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:sys/posix"
import "core:time"
import vk "vendor:vulkan"
import core "../core"

foreign import qxcpu "../../build/libqwen4exp_cpu.a"

Qx_Fields :: struct {
	qs, qh, meta, d2: u32,
}

Qx_Layer_C :: struct {
	gu_t, up_t, dn_t: u32, // types of gate, up (a GSQ-RCO model may give it another bit width) and down
	gate, up, down:  Qx_Fields,
}

Qx_Cpu_Cfg :: struct {
	nlayers, ne, K, F, topk:                        i32,
	io:                                             [^]u32,
	resp_io:                                        [^]u32,
	req_base, req_stride, resp_base, resp_stride:   u32,
	exp_ptr:                                        [^][^]u8,
	tbl:                                            [^]u64,
	layers:                                         [^]Qx_Layer_C,
	nthreads:                                       i32,
	cpus:                                           [^]i32,
	tmax:                                           i32,
}

@(default_calling_convention = "c")
foreign qxcpu {
	qx_cpu_start :: proc(cfg: ^Qx_Cpu_Cfg) -> i32 ---
	qx_cpu_go :: proc(seq, l0, l1, ntok: u32) ---
	qx_cpu_wait :: proc(seq: u32) ---
	qx_cpu_stop :: proc() ---
	qx_cpu_stats :: proc(experts, layers, ns: ^u64) ---
	qx_cpu_phases :: proc(ph: ^[5]u64) ---
	qx_layout_c :: proc(t: u32, nb: u32, off: u32, m: ^Qx_Fields) -> u32 ---
	qx_repack_c :: proc(t: u32, src: [^]u8, nb: u32, base: [^]u8, m: ^Qx_Fields) ---
	qx_dequant_row :: proc(t: u32, src: [^]u8, y: [^]f32, n: i32) ---
	qx_native_bytes_c :: proc(t: u32) -> u32 ---
	qx_is_raw_c :: proc(t: u32) -> u32 ---
}

QX_E :: 2048
QX_HC :: 4
QX_NE :: 256
QX_TOPK :: 8
QX_FE :: 512
QX_SEL :: 320 // router record (f32 units), see shaders/qx_common.glsl
QX_MB :: 2112 // mailbox record stride (u32 units): header 32 + 2048
QX_ATT_SPLITS :: 16
// params buffer layout (bytes)
QX_P_EMB :: 1024 // u32 index of the embedding row (2048 f32)
QX_P_PLE :: 3072 // u32 index of the PLE row (2048 f32)
QX_TBL_BYTE :: 1 << 17
QX_NL_MAX :: 41 // trunk layers + the MTP block
QX_RESP_BYTE :: QX_TBL_BYTE + QX_NL_MAX * QX_NE * 8
QX_TMAX :: 4 // tokens per decode step (spec decode: the sampled token + up to 3 drafts)
QX_PEND_GDN :: 8256 // GDN commit inputs per token (k per value head 4096, v 4096, ba 64)

// A weight matrix as qx_mv sees it.
QMat :: struct {
	addr:       u64,
	type:       u32,
	K, N:       u32,
	a, b, c, d: u32,
}

QxLayer :: struct {
	is_attn, is_ple:                  bool,
	hc_attn_norm, hc_ffn_norm:        u32,
	hc_attn_di, hc_attn_up:           QMat,
	hc_ffn_di, hc_ffn_up:             QMat,
	// GDN
	qkvz, ba, ssm_out:                QMat,
	conv_w, dt, ssm_a, ssm_norm:      u32,
	conv_state, gdn_state:            u32,
	// attention
	qkv, wo:                          QMat,
	q_norm, k_norm:                   u32,
	k_off, v_off:                     u32,
	// PLE
	ple_key, ple_value:               QMat,
	ple_nk, ple_nq, ple_nc, ple_conv: u32,
	ple_hist:                         u32,
	// MoE
	router, shexp_g:                  u32,
	router16:                         QMat, // f16 [257][2048]: the 256 expert logits + the shared expert's gate (prefill)
	sh_gu, sh_down:                   QMat,
	ex:                               Qx_Layer_C,
	rec:                              int, // expert record bytes
	cls:                              int, // cache size class
	sel_off:                          u32, // in token frame 0
	// spec decode: this layer's recurrent inputs of the previous step, committed at the start of the next
	pend_gdn, pend_conv, pend_ple:    u32,
}

QxAct :: struct {
	r, xn, lo, gate, mixed, qkvz, ba, cv, gdn_out, part, attn_out, blk_out: u32,
	ple_in, ple_key, ple_val, moe_h, sh_h, ypart, ysh, logits:             u32,
	mtp_in:                                                                 u32, // [4][4096] eh_proj inputs
	hbuf, mtph, hc_scr:                                                     u32, // trunk h rows [QX_TMAX][8192]; MTP h; hc_di scratch + counters
	total:                                                                  u32,
}

QxClass :: struct {
	bytes:  int,
	addr:   [dynamic]u64,
	owner:  [dynamic]i32,
	spare:  [dynamic]int,
	bufs:   [dynamic]core.Buffer,
	chunk:  int, // slots per buffer
}

QxModel :: struct {
	ctx:          ^core.VkCtx,
	g1, g2:       core.GGUF_File,
	n_layer:      int,
	n_moe:        int, // layers with experts: the trunk, then the MTP block if loaded
	layers:       []QxLayer,
	nx:           struct {eh_proj, head_down, head_up: QMat, enorm, hnorm, head_norm: u32},
	fs:           u32, // token frame stride (f32 units): token t's decode activations at offset + t * fs
	pend:         u32, // tokens of the last step not yet committed to the recurrent state
	prof_t:       u32, // GOJO_PROF_T: the step size profiled (0: 1)
	draft_vocab:  u32, // MTP draft head rows (GOJO_DRAFT_VOCAB; default the whole vocabulary)
	step_cb:      [QX_TMAX + 1]vk.CommandBuffer, // trunk step of T tokens (0: commit only)
	mtp_cb:       [QX_TMAX + 1]vk.CommandBuffer, // MTP block over T trunk rows (catch-up + first draft)
	chain_cb:     vk.CommandBuffer,              // MTP block on its own last output (further drafts)
	tok_embd:     ^core.GGUF_Tensor,
	ple_tbl:      ^core.GGUF_Tensor,
	hc_head_norm: u32,
	hc_head_down, hc_head_up, output: QMat,
	n_vocab:      int,
	eps:          f32,
	rope_base:    f32,
	n_ctx:        u32,
	// PLE hash
	ple_mult:     [3]u64,
	ple_off:      [16]u64,
	ple_voc:      [16]u64,
	ple_eos:      i32,
	hist:         [dynamic]i32,
	weights, acts, kvbuf, params, io: core.Buffer,
	act:          QxAct,
	pipes:        map[u64]core.Pipeline,
	sh:           struct {hc_pre, hc_mix, hc_post, embed, gdn_conv, gdn, attn, attn_comb, router, moe_comb, ple, mtp_in: core.Pipeline, hc_di, hc_up_mix: [QX_TMAX + 1]core.Pipeline},
	fw:           core.FreeWeights,
	// experts
	store:        []core.Buffer,
	exp_host:     [][^]u8,
	tbl:          []u64,
	tbl_gpu:      [^]u64,
	classes:      [dynamic]QxClass,
	slot_of:      []i32,
	score:        []f32,
	counts:       []u64,
	pending:      [dynamic]Swap,
	xfer_cb:      vk.CommandBuffer,
	xfer_fence:   vk.Fence,
	xfer_sem:     vk.Semaphore,
	xfer_value:   u64,
	xfer_busy:    bool,
	wait_value:   u64,
	swaps:        u64,
	adapt:        bool,
	decay, margin: f32,
	lookups, hits: u64,
	cpu_threads:  int,
	layers_c:     []Qx_Layer_C,
	step:         u32,
	pos:          u32,
	decode_cb, work_cb: vk.CommandBuffer,
	step_s:       f64,
	xfer_bw:      f64, // measured host -> VRAM expert copy rate (bytes/s)
	pf:           QxBatch,
	dbg:          core.Buffer,      // GOJO_QX_DUMP: residual streams after every layer (host)
	dbg_on:       bool,
	dbg_sum:      []f64,
}

@(private = "file")
qfail :: proc(msg: string, args: ..any) -> bool {
	fmt.eprintfln(msg, ..args)
	return false
}

@(private = "file")
qt :: proc(m: ^QxModel, name: string) -> ^core.GGUF_Tensor {
	if t, ok := &m.g1.tensors[name]; ok do return t
	if t, ok := &m.g2.tensors[name]; ok do return t
	fmt.panicf("missing tensor %s", name)
}

@(private = "file")
qn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}

// ---------------------------------------------------------------- dense packing

@(private = "file")
p_raw :: proc(p: ^core.Packer, data: []u8, dry: bool) -> int {
	o := core.pk_alloc(p, len(data))
	if !dry do copy(core.uploader_alloc(p.ctx, &p.up, p.dst, o, len(data)), data)
	return o
}

@(private = "file")
p_f32 :: proc(p: ^core.Packer, t: ^core.GGUF_Tensor, dry: bool) -> u32 {
	assert(t.type == .F32, t.name)
	return u32(p_raw(p, t.data, dry) / 4)
}

// Q8_0 (rows of several tensors concatenated) -> qs array (32 B per block) + f16 scale array; BF16 copied.
// GSQ-RCO: the quantisations that stay as native GGUF blocks (rows concatenated, decoded by qwen4exp_gsq.glsl on the GPU
// and qx_deq256 on the CPU). The four fast types are field-split instead; Q8_0 / BF16 have their own layouts.
@(private = "file")
qx_is_raw_type :: proc(t: core.GGML_Type) -> bool {
	#partial switch t {
	case .Q4_0, .Q2_K, .Q3_K, .IQ4_NL, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S: return true
	}
	return false
}

// types qx_dequant_row (cpu/qwen4exp_cpu.c) can turn into f32: token embedding / PLE rows, requantisation
@(private = "file")
qx_deq_type_ok :: proc(t: core.GGML_Type) -> bool {
	#partial switch t {
	case .F32, .F16, .BF16, .Q4_0, .Q4_1, .Q5_0, .Q5_1, .Q8_0, .Q2_K, .Q3_K, .Q4_K, .Q5_K, .Q6_K, .IQ4_NL, .IQ4_XS, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S: return true
	}
	return false
}

// types a dense matrix can keep as stored (anything else is requantised to Q8_0 by p_mat)
@(private = "file")
qx_dense_native :: proc(t: core.GGML_Type) -> bool {
	#partial switch t {
	case .BF16, .Q8_0, .Q4_K, .Q5_K, .Q6_K, .IQ4_XS: return true
	}
	return qx_is_raw_type(t)
}

@(private = "file")
qx_requant_n: int // dense matrices p_mat had to requantise to Q8_0 (reported once after loading)

// bytes of one row of K elements of type t
@(private = "file")
qx_row_bytes :: proc(t: core.GGML_Type, K: int) -> int {
	be, bb := core.ggml_block_size(t)
	return K / be * bb
}

// Rows of several tensors whose types differ (a GSQ-RCO model may give q / k / v, or gate / up of the shared expert,
// different bit widths) or that no kernel reads natively (F32 / F16): dequantised and requantised to one Q8_0 matrix.
@(private = "file")
p_mat_q8 :: proc(p: ^core.Packer, base: u64, ts: []^core.GGUF_Tensor, dry: bool) -> QMat {
	K := int(ts[0].dims[0])
	N := 0
	for t in ts {
		if !qx_deq_type_ok(t.type) do fmt.panicf("p_mat: %s has unsupported type %v", t.name, t.type)
		assert(int(t.dims[0]) == K && K % 32 == 0, t.name)
		N += int(t.dims[1])
	}
	if !dry do qx_requant_n += 1
	q8 := core.GGUF_Tensor{name = ts[0].name, type = .Q8_0, dims = {u64(K), u64(N), 1, 1}}
	if !dry {
		out := make([]u8, N * K / 32 * 34)
		row := make([]f32, K)
		defer delete(row)
		o := 0
		for t in ts {
			rb := qx_row_bytes(t.type, K)
			for r in 0 ..< int(t.dims[1]) {
				qx_dequant_row(u32(t.type), raw_data(t.data[r * rb:]), raw_data(row), i32(K))
				for b in 0 ..< K / 32 {
					amax: f32
					for i in 0 ..< 32 do amax = max(amax, abs(row[b * 32 + i]))
					d := amax / 127
					id: f32 = d > 0 ? 1 / d : 0
					dh := f16(d)
					mem.copy(&out[o], &dh, 2)
					for i in 0 ..< 32 do out[o + 2 + i] = u8(i8(math.round(row[b * 32 + i] * id)))
					o += 34
				}
			}
		}
		q8.data = out
	}
	defer if !dry do delete(q8.data)
	one := [1]^core.GGUF_Tensor{&q8}
	return p_mat(p, base, one[:], dry)
}

@(private = "file")
p_mat :: proc(p: ^core.Packer, base: u64, ts: []^core.GGUF_Tensor, dry: bool) -> QMat {
	K := int(ts[0].dims[0])
	N := 0
	mixed := false
	for t in ts {
		assert(int(t.dims[0]) == K, t.name)
		N += int(t.dims[1])
		if t.type != ts[0].type || !qx_dense_native(t.type) do mixed = true
	}
	if mixed do return p_mat_q8(p, base, ts, dry)
	m := QMat{type = u32(ts[0].type), K = u32(K), N = u32(N)}
	#partial switch ts[0].type {
	case .BF16:
		o := core.pk_alloc(p, N * K * 2)
		m.addr = base + u64(o)
		if !dry {
			off := o
			for t in ts {
				// stage in pieces (the uploader's staging buffer is 64 MiB)
				for s := 0; s < len(t.data); s += 32 << 20 {
					n := min(32 << 20, len(t.data) - s)
					copy(core.uploader_alloc(p.ctx, &p.up, p.dst, off + s, n), t.data[s:][:n])
				}
				off += len(t.data)
			}
		}
	case .Q8_0:
		nb := N * K / 32
		o := core.pk_alloc(p, nb * 32 + nb * 2 + 256)
		m.addr = base + u64(o)
		m.a = 0
		m.c = u32(core.align_up(nb * 32, 256))
		if !dry {
			b0 := 0
			for t in ts {
				tnb := len(t.data) / 34
				// in pieces of up to 1M blocks
				for s := 0; s < tnb; s += 1 << 20 {
					n := min(1 << 20, tnb - s)
					qs := core.uploader_alloc(p.ctx, &p.up, p.dst, o + (b0 + s) * 32, n * 32)
					for i in 0 ..< n do copy(qs[i * 32:][:32], t.data[(s + i) * 34 + 2:][:32])
					ds := core.uploader_alloc(p.ctx, &p.up, p.dst, o + int(m.c) + (b0 + s) * 2, n * 2)
					for i in 0 ..< n do copy(ds[i * 2:][:2], t.data[(s + i) * 34:][:2])
				}
				b0 += tnb
			}
		}
	case .Q4_K, .Q5_K, .Q6_K, .IQ4_XS:
		// field-split super-blocks, as the experts (see cpu/qx_kern.h)
		nb := u32(N * K / 256)
		lay: Qx_Fields
		size := int(qx_layout_c(m.type, nb, 0, &lay))
		o := core.pk_alloc(p, size)
		m.addr = base + u64(o)
		m.a, m.b, m.c, m.d = lay.qs, lay.qh, lay.meta, lay.d2
		if !dry {
			src := make([dynamic]u8, context.temp_allocator)
			for t in ts do append(&src, ..t.data)
			tmp := make([]u8, size)
			defer delete(tmp)
			qx_repack_c(m.type, raw_data(src), nb, raw_data(tmp), &lay)
			for s := 0; s < size; s += 32 << 20 {
				n := min(32 << 20, size - s)
				copy(core.uploader_alloc(p.ctx, &p.up, p.dst, o + s, n), tmp[s:][:n])
			}
		}
	case .Q4_0, .Q2_K, .Q3_K, .IQ4_NL, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S:
		// GSQ-RCO: native GGUF blocks, rows of the tensors concatenated (offset a from the base address)
		size := 0
		for t in ts do size += len(t.data)
		o := core.pk_alloc(p, size)
		m.addr = base + u64(o)
		m.a = 0
		if !dry {
			off := o
			for t in ts {
				for s := 0; s < len(t.data); s += 32 << 20 {
					n := min(32 << 20, len(t.data) - s)
					copy(core.uploader_alloc(p.ctx, &p.up, p.dst, off + s, n), t.data[s:][:n])
				}
				off += len(t.data)
			}
		}
	case:
		fmt.panicf("p_mat: unsupported type %v for %s", ts[0].type, ts[0].name)
	}
	return m
}

@(private = "file")
qx_load_dense :: proc(m: ^QxModel, p: ^core.Packer, base: u64, dry: bool) {
	for il in 0 ..< m.n_moe {
		L := &m.layers[il]
		T :: proc(m: ^QxModel, il: int, s: string) -> ^core.GGUF_Tensor {return qt(m, qn(il, s))}
		L.hc_attn_norm = p_f32(p, T(m, il, "hc_attn_norm.weight"), dry)
		L.hc_ffn_norm = p_f32(p, T(m, il, "hc_ffn_norm.weight"), dry)
		L.hc_attn_di = p_mat(p, base, {T(m, il, "hc_attn_down_inject.weight")}, dry)
		L.hc_attn_up = p_mat(p, base, {T(m, il, "hc_attn_up.weight")}, dry)
		L.hc_ffn_di = p_mat(p, base, {T(m, il, "hc_ffn_down_inject.weight")}, dry)
		L.hc_ffn_up = p_mat(p, base, {T(m, il, "hc_ffn_up.weight")}, dry)
		if L.is_attn {
			L.qkv = p_mat(p, base, {T(m, il, "attn_q.weight"), T(m, il, "attn_k.weight"), T(m, il, "attn_v.weight")}, dry)
			L.wo = p_mat(p, base, {T(m, il, "attn_output.weight")}, dry)
			L.q_norm = p_f32(p, T(m, il, "attn_q_norm.weight"), dry)
			L.k_norm = p_f32(p, T(m, il, "attn_k_norm.weight"), dry)
		} else {
			L.qkvz = p_mat(p, base, {T(m, il, "attn_qkv_gate.weight")}, dry)
			L.ba = p_mat(p, base, {T(m, il, "ssm_beta_alpha.weight")}, dry)
			L.ssm_out = p_mat(p, base, {T(m, il, "ssm_out.weight")}, dry)
			L.conv_w = p_f32(p, T(m, il, "ssm_conv1d.weight"), dry)
			L.dt = p_f32(p, T(m, il, "ssm_dt.bias"), dry)
			L.ssm_a = p_f32(p, T(m, il, "ssm_a"), dry)
			L.ssm_norm = p_f32(p, T(m, il, "ssm_norm.weight"), dry)
		}
		if L.is_ple {
			L.ple_key = p_mat(p, base, {T(m, il, "ple_key.weight")}, dry)
			L.ple_value = p_mat(p, base, {T(m, il, "ple_value.weight")}, dry)
			L.ple_nk = p_f32(p, T(m, il, "ple_norm_key.weight"), dry)
			L.ple_nq = p_f32(p, T(m, il, "ple_norm_query.weight"), dry)
			L.ple_nc = p_f32(p, T(m, il, "ple_norm_conv.weight"), dry)
			ct := T(m, il, "ple_conv1d.weight")
			assert(ct.type == .F16)
			L.ple_conv = u32(p_raw(p, ct.data, dry) / 2)
		}
		L.router = p_f32(p, T(m, il, "ffn_gate_inp.weight"), dry)
		L.shexp_g = p_f32(p, T(m, il, "ffn_gate_inp_shexp.weight"), dry)
		{
			rt, st := T(m, il, "ffn_gate_inp.weight"), T(m, il, "ffn_gate_inp_shexp.weight")
			o := core.pk_alloc(p, 257 * QX_E * 2)
			L.router16 = QMat{addr = base + u64(o), type = 1, K = QX_E, N = 257}
			if !dry {
				dst := ([^]f16)(raw_data(core.uploader_alloc(p.ctx, &p.up, p.dst, o, 257 * QX_E * 2)))
				src := ([^]f32)(raw_data(rt.data))
				for i in 0 ..< 256 * QX_E do dst[i] = f16(src[i])
				src2 := ([^]f32)(raw_data(st.data))
				for i in 0 ..< QX_E do dst[256 * QX_E + i] = f16(src2[i])
			}
		}
		L.sh_gu = p_mat(p, base, {T(m, il, "ffn_gate_shexp.weight"), T(m, il, "ffn_up_shexp.weight")}, dry)
		L.sh_down = p_mat(p, base, {T(m, il, "ffn_down_shexp.weight")}, dry)
		if !dry do core.uploader_flush(m.ctx, &p.up)
	}
	m.hc_head_norm = p_f32(p, qt(m, "output_hc_norm.weight"), dry)
	m.hc_head_down = p_mat(p, base, {qt(m, "output_hc_down.weight")}, dry)
	m.hc_head_up = p_mat(p, base, {qt(m, "output_hc_up.weight")}, dry)
	m.output = p_mat(p, base, {qt(m, "output.weight")}, dry)
	if m.n_moe > m.n_layer {
		N :: proc(m: ^QxModel, s: string) -> ^core.GGUF_Tensor {return qt(m, qn(m.n_layer, s))}
		m.nx.eh_proj = p_mat(p, base, {N(m, "nextn.eh_proj.weight")}, dry)
		m.nx.enorm = p_f32(p, N(m, "nextn.enorm.weight"), dry)
		m.nx.hnorm = p_f32(p, N(m, "nextn.hnorm.weight"), dry)
		m.nx.head_norm = p_f32(p, N(m, "nextn.hc_head_norm.weight"), dry)
		m.nx.head_down = p_mat(p, base, {N(m, "nextn.hc_head_down.weight")}, dry)
		m.nx.head_up = p_mat(p, base, {N(m, "nextn.hc_head_up.weight")}, dry)
	}
	core.freeweights_pack(&m.fw, p, dry)
	if !dry do core.uploader_flush(m.ctx, &p.up)
}

// ---------------------------------------------------------------- loading

// mtp: also load the MTP block (speculative decoding drafts; its experts share the cache, prefill fills its KV)
qx_load :: proc(m: ^QxModel, ctx: ^core.VkCtx, path: string, n_ctx: u32, cache_mib: int, cpu_threads: int, ub: u32 = 512, mtp := false) -> bool {
	m.ctx = ctx
	ok: bool
	m.g1, ok = core.gguf_open(path)
	if !ok do return false
	g := &m.g1
	if g.kv["general.architecture"].(string) != "qwen4exp" do return qfail("not a qwen4exp model")
	// shard 2 (the PLE table) next to shard 1
	if strings.contains(path, "-00001-of-00002") {
		p2, _ := strings.replace(path, "-00001-of-00002", "-00002-of-00002", 1, context.temp_allocator)
		m.g2, ok = core.gguf_open(p2)
		if !ok do return false
	}
	A :: "qwen4exp."
	if core.gguf_u(g, A + "embedding_length") != QX_E || core.gguf_u(g, A + "expert_count") != QX_NE || core.gguf_u(g, A + "expert_used_count") != QX_TOPK do return qfail("unexpected model shape")
	if core.gguf_u(g, A + "hyper_connection.count") != QX_HC || core.gguf_u(g, A + "hyper_connection.low_rank") != 256 do return qfail("unexpected hyper-connection shape")
	if core.gguf_u(g, A + "expert_feed_forward_length") != QX_FE || core.gguf_u(g, A + "ssm.state_size") != 128 || core.gguf_u(g, A + "ssm.time_step_rank") != 32 do return qfail("unexpected expert/ssm shape")
	n_all := int(core.gguf_u(g, A + "block_count"))
	n_nextn := int(core.gguf_u(g, A + "nextn_predict_layers"))
	m.n_layer = n_all - n_nextn
	m.n_moe = m.n_layer + (mtp && n_nextn > 0 ? 1 : 0)
	assert(m.n_moe <= QX_NL_MAX)
	m.eps = f32(core.gguf_f(g, A + "attention.layer_norm_rms_epsilon"))
	m.rope_base = f32(core.gguf_f(g, A + "rope.freq_base"))
	recr := core.gguf_arr(g, A + "attention.recurrent_layers")
	ple_layers := core.gguf_arr(g, A + "ple.layers")
	m.layers = make([]QxLayer, m.n_moe)
	for il in 0 ..< m.n_layer {
		m.layers[il].is_attn = !recr[il].(bool)
		for v in ple_layers do if int(core.gv_int(v)) == il do m.layers[il].is_ple = true
	}
	if m.n_moe > m.n_layer do m.layers[m.n_layer].is_attn = true // the MTP block: one full-attention layer
	mult := core.gguf_arr(g, A + "ple.layer_multipliers")
	offs := core.gguf_arr(g, A + "ple.head_offsets")
	vocs := core.gguf_arr(g, A + "ple.head_vocab_sizes")
	if len(mult) != 3 || len(offs) != 16 || core.gguf_u(g, A + "ple.heads_per_ngram") != 8 do return qfail("unexpected PLE shape")
	for i in 0 ..< 3 do m.ple_mult[i] = u64(core.gv_int(mult[i]))
	for i in 0 ..< 16 {m.ple_off[i] = u64(core.gv_int(offs[i])); m.ple_voc[i] = u64(core.gv_int(vocs[i]))}
	m.ple_eos = i32(core.gguf_u(g, A + "ple.eos_token_id"))
	m.tok_embd = qt(m, "token_embd.weight")
	m.ple_tbl = qt(m, "per_layer_token_embd.weight")
	// PLE rows are 128 wide, so only 32-element block types (IQ4_NL, Q4_0, Q5_0, Q8_0, ...) or plain floats can hold them
	if m.ple_tbl.dims[0] != 128 || !qx_deq_type_ok(m.ple_tbl.type) do return qfail("unsupported PLE table (type %v, row %d)", m.ple_tbl.type, m.ple_tbl.dims[0])
	if be, _ := core.ggml_block_size(m.ple_tbl.type); 128 % be != 0 do return qfail("PLE table type %v cannot hold 128-wide rows", m.ple_tbl.type)
	if !qx_deq_type_ok(m.tok_embd.type) do return qfail("unsupported token embedding type %v", m.tok_embd.type)
	if be, _ := core.ggml_block_size(m.tok_embd.type); QX_E % be != 0 do return qfail("token embedding type %v does not divide %d", m.tok_embd.type, QX_E)
	m.n_vocab = int(m.tok_embd.dims[1])
	m.n_ctx = n_ctx
	core.freeweights_init(&m.fw, path, g, "qwen4exp", QX_E, u32(m.n_layer))

	// dense weights -> VRAM
	t0 := time.now()
	p := core.Packer{ctx = ctx, dst = &m.weights}
	qx_load_dense(m, &p, 0, true)
	wsize := core.align_up(p.off, 256)
	m.weights = core.buffer_create(ctx, wsize, .Device, true)
	wbase := core.buffer_address(ctx, m.weights)
	p.off = 0
	core.uploader_init(ctx, &p.up, 64 << 20)
	qx_load_dense(m, &p, wbase, false)
	core.uploader_destroy(ctx, &p.up)
	fmt.eprintfln("dense weights: %.1f MiB in VRAM (%.1fs)", f64(wsize) / (1 << 20), time.duration_seconds(time.since(t0)))
	if qx_requant_n > 0 do fmt.eprintfln("note: %d dense matrices mix quantisations (or are F16/F32) and were requantised to Q8_0", qx_requant_n)

	// experts -> pinned host memory, one allocation per layer
	t1 := time.now()
	m.store = make([]core.Buffer, m.n_moe)
	m.exp_host = make([][^]u8, m.n_moe * QX_NE)
	m.tbl = make([]u64, m.n_moe * QX_NE)
	m.layers_c = make([]Qx_Layer_C, m.n_moe)
	total_exp := 0
	for il in 0 ..< m.n_moe {
		L := &m.layers[il]
		gt := qt(m, qn(il, "ffn_gate_exps.weight"))
		ut := qt(m, qn(il, "ffn_up_exps.weight"))
		dt := qt(m, qn(il, "ffn_down_exps.weight"))
		if gt.dims[0] != QX_E || gt.dims[1] != QX_FE || ut.dims[0] != QX_E || ut.dims[1] != QX_FE || dt.dims[0] != QX_FE || dt.dims[1] != QX_E {
			return qfail("layer %d: unexpected expert tensor shape", il)
		}
		// GSQ-RCO allocates bit widths per tensor: gate, up and down may all differ (also from layer to layer)
		for t in ([]^core.GGUF_Tensor{gt, ut, dt}) {
			if !qx_deq_type_ok(t.type) || t.type == .F32 || t.type == .F16 || t.type == .BF16 || t.type == .Q8_0 || t.type == .Q4_1 || t.type == .Q5_0 || t.type == .Q5_1 {
				return qfail("layer %d: expert tensor %s has unsupported type %v", il, t.name, t.type)
			}
		}
		ex := &L.ex
		ex.gu_t = u32(gt.type)
		ex.up_t = u32(ut.type)
		ex.dn_t = u32(dt.type)
		nb_gu := u32(QX_FE * QX_E / 256)
		nb_dn := u32(QX_E * QX_FE / 256)
		off := qx_layout_c(ex.gu_t, nb_gu, 0, &ex.gate)
		off = qx_layout_c(ex.up_t, nb_gu, off, &ex.up)
		off = qx_layout_c(ex.dn_t, nb_dn, off, &ex.down)
		L.rec = int(off)
		m.layers_c[il] = ex^
		m.store[il] = core.buffer_create(ctx, QX_NE * L.rec, .Host, true, true)
		base := m.store[il].mapped
		// bytes of one expert's slice of each tensor (32-element block types hold 8 blocks per 256 elements)
		gbytes := QX_FE * qx_row_bytes(gt.type, QX_E)
		ubytes := QX_FE * qx_row_bytes(ut.type, QX_E)
		dbytes := QX_E * qx_row_bytes(dt.type, QX_FE)
		for e in 0 ..< QX_NE {
			rec := base[e * L.rec:]
			qx_repack_c(ex.gu_t, raw_data(gt.data[e * gbytes:]), nb_gu, rec, &ex.gate)
			qx_repack_c(ex.up_t, raw_data(ut.data[e * ubytes:]), nb_gu, rec, &ex.up)
			qx_repack_c(ex.dn_t, raw_data(dt.data[e * dbytes:]), nb_dn, rec, &ex.down)
			m.exp_host[il * QX_NE + e] = rec
		}
		total_exp += QX_NE * L.rec
	}
	fmt.eprintfln("experts: %.1f MiB in pinned RAM (%.1fs)", f64(total_exp) / (1 << 20), time.duration_seconds(time.since(t1)))

	// KV cache (f16): attention layers
	kvo: u32 = 0
	for &L in m.layers {
		if !L.is_attn do continue
		L.k_off = kvo; kvo += n_ctx * 2 * 256
		L.v_off = kvo; kvo += n_ctx * 2 * 256
	}
	m.kvbuf = core.buffer_create(ctx, int(max(kvo, 64)) * 2, .Device)

	// activations (f32 units): QX_TMAX token frames (per-token decode activations and router records), then state
	a := &m.act
	o: u32 = 0
	AL :: proc(o: ^u32, n: u32) -> u32 {r := o^; o^ += (n + 63) &~ 63; return r}
	a.r = AL(&o, QX_HC * QX_E)
	a.xn = AL(&o, QX_HC * QX_E)
	a.lo = AL(&o, 260)
	a.gate = AL(&o, QX_HC * QX_E)
	a.mixed = AL(&o, QX_E)
	a.qkvz = AL(&o, 12288)
	a.ba = AL(&o, 64)
	a.cv = AL(&o, 8192)
	a.gdn_out = AL(&o, 4096)
	a.part = AL(&o, 16 * QX_ATT_SPLITS * 260)
	a.attn_out = AL(&o, 4096)
	a.blk_out = AL(&o, QX_E)
	a.ple_in = AL(&o, QX_E)
	a.ple_key = AL(&o, QX_HC * QX_E)
	a.ple_val = AL(&o, QX_E)
	a.moe_h = AL(&o, QX_TOPK * QX_FE)
	a.sh_h = AL(&o, QX_FE)
	a.ypart = AL(&o, QX_TOPK * QX_E)
	a.ysh = AL(&o, QX_E)
	a.logits = AL(&o, u32(m.n_vocab))
	a.mtp_in = AL(&o, QX_HC * 4096)
	for &L in m.layers do L.sel_off = AL(&o, QX_SEL)
	m.fs = o
	o = QX_TMAX * m.fs
	a.hbuf = AL(&o, QX_TMAX * QX_HC * QX_E)
	a.mtph = AL(&o, QX_HC * QX_E)
	a.hc_scr = AL(&o, 4 * 4 * 260 + 68)
	for &L in m.layers {
		if !L.is_attn {
			L.conv_state = AL(&o, 8192 * 3)
			L.gdn_state = AL(&o, 32 * 128 * 128)
			L.pend_conv = AL(&o, QX_TMAX * 8192)
			L.pend_gdn = AL(&o, QX_TMAX * QX_PEND_GDN)
		}
		if L.is_ple {
			L.ple_hist = AL(&o, QX_HC * QX_E * 9)
			L.pend_ple = AL(&o, QX_TMAX * QX_HC * QX_E)
		}
	}
	qx_batch_layout(m, &o, ub)
	a.total = o
	m.acts = core.buffer_create(ctx, int(o) * 4, .Device)
	fmt.eprintfln("activations: %.1f MiB (prefill ubatch %d)", f64(o) * 4 / (1 << 20), ub)
	ptbl_byte := core.align_up(QX_RESP_BYTE + m.n_moe * QX_TMAX * QX_MB * 4, 8)
	m.pf.ptbl = u32(ptbl_byte / 8)
	m.pf.src_tbl = m.pf.ptbl + u32(m.n_moe * QX_NE)
	m.pf.ring_tbl = m.pf.src_tbl + u32(m.n_moe * QX_NE)
	// 4 tables after the mailboxes: prefill addresses, prefill sources, ring, and the experts' host addresses (zero-copy)
	m.params = core.buffer_create(ctx, ptbl_byte + 4 * m.n_moe * QX_NE * 8, .Device_Host_Mb)
	m.tbl_gpu = ([^]u64)(&m.params.mapped[QX_TBL_BYTE])
	m.pf.io_cnt = u32(QX_TMAX * m.n_vocab + m.n_moe * QX_TMAX * QX_MB)
	m.io = core.buffer_create(ctx, (int(m.pf.io_cnt) + m.n_moe * 512) * 4, .Host_Mb)
	core.vk_bind_buffers(ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
	m.work_cb = core.cmd_alloc(ctx)

	// expert cache
	m.adapt = os.get_env("GOJO_NOADAPT", context.temp_allocator) == ""
	m.decay, m.margin = 0.95, 1.0
	if v := os.get_env("GOJO_SPARE", context.temp_allocator); v != "" do QX_SPARE = core.atoi(v)
	if v := os.get_env("GOJO_ROUTE_DUMP", context.temp_allocator); v != "" do route_dump, _ = os.open(v, {.Write, .Create, .Trunc}, {.Read_User, .Write_User})
	if v := os.get_env("GOJO_DECAY", context.temp_allocator); v != "" do m.decay = f32(strconv.parse_f64(v) or_else 0.95)
	if v := os.get_env("GOJO_MARGIN", context.temp_allocator); v != "" do m.margin = f32(strconv.parse_f64(v) or_else 1.0)
	{
		cbai := vk.CommandBufferAllocateInfo{sType = .COMMAND_BUFFER_ALLOCATE_INFO, commandPool = ctx.xfer_pool, level = .PRIMARY, commandBufferCount = 1}
		_ = vk.AllocateCommandBuffers(ctx.device, &cbai, &m.xfer_cb)
		fci := vk.FenceCreateInfo{sType = .FENCE_CREATE_INFO}
		_ = vk.CreateFence(ctx.device, &fci, nil, &m.xfer_fence)
		sti := vk.SemaphoreTypeCreateInfo{sType = .SEMAPHORE_TYPE_CREATE_INFO, semaphoreType = .TIMELINE, initialValue = 0}
		sci := vk.SemaphoreCreateInfo{sType = .SEMAPHORE_CREATE_INFO, pNext = &sti}
		_ = vk.CreateSemaphore(ctx.device, &sci, nil, &m.xfer_sem)
	}
	qx_batch_stage(m)
	if !qx_cache_init(m, cache_mib) do return false
	qx_ring_setup(m)

	if v := os.get_env("GOJO_MV_XS", context.temp_allocator); v != "" do QX_MV_XS_MAX = u32(core.atoi(v))
	// drafts only need a likely argmax: the head over the first (most frequent) 65536 ids costs a quarter as much and
	// loses ~1 point of acceptance on Qwen4
	m.draft_vocab = u32(min(65536, m.n_vocab))
	if v := os.get_env("GOJO_DRAFT_VOCAB", context.temp_allocator); v != "" do m.draft_vocab = u32(clamp(core.atoi(v), 256, m.n_vocab)) &~ 63
	if v := os.get_env("GOJO_MV_GRID", context.temp_allocator); v != "" do QX_MV_GRID = u32(core.atoi(v))
	qx_pipelines(m)
	core.freeweights_pipeline(&m.fw, ctx)
	qx_batch_init(m)
	{
		// zero-copy share: the experts' host addresses, at a fixed distance from the expert address table
		ht := int(m.pf.ring_tbl) + m.n_moe * QX_NE
		hp := ([^]u64)(&m.params.mapped[ht * 8])
		for il in 0 ..< m.n_moe do for e in 0 ..< QX_NE do hp[il * QX_NE + e] = m.pf.store_addr[il] + u64(e * m.layers[il].rec)
		pw := ([^]u32)(m.params.mapped)
		pw[6] = u32(ht - QX_TBL_BYTE / 8)
		pw[7] = 0
		if v := os.get_env("GOJO_ZC", context.temp_allocator); v != "" do pw[7] = u32(clamp(core.atoi(v), 0, 8))
		if os.get_env("GOJO_DROP_MISS", context.temp_allocator) != "" do pw[7] = 255 // debug: time the GPU alone
	}
	m.dbg_on = os.get_env("GOJO_QX_DUMP", context.temp_allocator) != ""
	if m.dbg_on {
		m.dbg = core.buffer_create(ctx, m.n_layer * QX_HC * QX_E * 4, .Host)
		m.dbg_sum = make([]f64, m.n_layer)
	}
	{
		// the T = 1 step last: GOJO_PROF names its dispatches
		pe := core.prof.enabled
		core.prof.enabled = false
		for &cb in m.step_cb do cb = core.cmd_alloc(ctx)
		for t in ([]u32{0, 2, 3, 4}) do qx_record_step(m, m.step_cb[t], t)
		if m.n_moe > m.n_layer {
			for t in 1 ..= QX_TMAX {m.mtp_cb[t] = core.cmd_alloc(ctx); qx_record_mtp(m, m.mtp_cb[t], u32(t), false)}
			m.chain_cb = core.cmd_alloc(ctx)
			qx_record_mtp(m, m.chain_cb, 1, true)
		}
		core.prof.enabled = pe
		m.decode_cb = m.step_cb[1]
		qx_record_step(m, m.decode_cb, 1)
		// GOJO_PROF_T=T: profile the T-token step instead
		if v := os.get_env("GOJO_PROF_T", context.temp_allocator); v != "" && pe {
			m.prof_t = u32(core.atoi(v))
			core.prof.enabled = false
			qx_record_step(m, m.decode_cb, 1)
			core.prof.enabled = true
			qx_record_step(m, m.step_cb[m.prof_t], m.prof_t)
		}
	}
	qx_reset(m)

	// CPU workers: one per physical core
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
	cfg := Qx_Cpu_Cfg {
		nlayers = i32(m.n_moe), ne = QX_NE, K = QX_E, F = QX_FE, topk = QX_TOPK,
		io = ([^]u32)(m.io.mapped),
		req_base = u32(QX_TMAX * m.n_vocab), req_stride = QX_MB, tmax = QX_TMAX,
		resp_io = ([^]u32)(m.params.mapped), resp_base = QX_RESP_BYTE / 4, resp_stride = QX_MB,
		exp_ptr = raw_data(m.exp_host), tbl = raw_data(m.tbl), layers = raw_data(m.layers_c),
		nthreads = i32(len(cpus)), cpus = raw_data(cpus),
	}
	if r := qx_cpu_start(&cfg); r != 0 do return qfail("qx_cpu_start failed: %d", r)
	return true
}

qx_destroy :: proc(m: ^QxModel) {
	qx_cpu_stop()
}

// ---------------------------------------------------------------- expert cache (one slot pool per record size)

QX_SPARE := 20

qx_cache_init :: proc(m: ^QxModel, cache_mib: int) -> bool {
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
	// size classes
	for &L in m.layers {
		L.cls = -1
		for c, i in m.classes do if c.bytes == L.rec do L.cls = i
		if L.cls < 0 {
			append(&m.classes, QxClass{bytes = L.rec})
			L.cls = len(m.classes) - 1
		}
	}
	nexp := m.n_moe * QX_NE
	score := make([]f64, nexp, context.temp_allocator)
	prof_path := os.get_env("GOJO_MOE_PROFILE", context.temp_allocator)
	prof_data, perr := os.read_entire_file_from_path(prof_path, context.temp_allocator)
	if prof_path != "" && perr == nil && (len(prof_data) == nexp * 8 || len(prof_data) == m.n_layer * QX_NE * 8) {
		counts := ([^]u64)(raw_data(prof_data))[:len(prof_data) / 8]
		for c, i in counts do score[i] = f64(c)
		// a trunk-only profile: the MTP block's experts get the trunk's mean
		if len(counts) < nexp {
			mean := 0.0
			for c in counts do mean += f64(c)
			mean /= f64(len(counts))
			for w in len(counts) ..< nexp do score[w] = mean
		}
		fmt.eprintln("expert cache: initial set from profile", prof_path)
	} else {
		// no prior: an equal share per layer
		for w in 0 ..< nexp do score[w] = f64(QX_NE - w % QX_NE)
	}
	idx := make([]int, nexp, context.temp_allocator)
	for i in 0 ..< nexp do idx[i] = i
	context.user_ptr = &score
	slice.sort_by(idx, proc(a, b: int) -> bool {
		s := (^[]f64)(context.user_ptr)^
		return s[a] > s[b] || (s[a] == s[b] && a < b)
	})
	want := make([dynamic]i32, context.temp_allocator)
	used := 0
	for w in idx {
		b := m.layers[w / QX_NE].rec
		if used + b > budget do continue
		used += b
		append(&want, i32(w))
	}
	// slots per class = wanted experts of that class; with adaptation, the last few become spare slots
	nwant := make([]int, len(m.classes), context.temp_allocator)
	for w in want do nwant[m.layers[w / QX_NE].cls] += 1
	for &c, ci in m.classes {
		n := nwant[ci]
		c.chunk = max((2 << 30) / c.bytes, 1)
		resize(&c.addr, n)
		resize(&c.owner, n)
		for s := 0; s < n; s += c.chunk {
			ns := min(c.chunk, n - s)
			b := core.buffer_create(ctx, ns * c.bytes, .Device, true, true)
			append(&c.bufs, b)
			base := core.buffer_address(ctx, b)
			for j in 0 ..< ns do c.addr[s + j] = base + u64(j * c.bytes)
		}
		for &x in c.owner do x = -1
	}
	m.slot_of = make([]i32, nexp)
	for &x in m.slot_of do x = -1
	m.score = make([]f32, nexp)
	m.counts = make([]u64, nexp)
	// place: per class, the first (n - spare) wanted experts; the rest of the class's slots start spare
	nfill := make([]int, len(m.classes), context.temp_allocator)
	for &c, ci in m.classes {
		n_spare := m.adapt ? min(QX_SPARE, nwant[ci] / 8) : 0
		for s in nwant[ci] - n_spare ..< nwant[ci] do append(&c.spare, s)
	}
	cb := m.work_cb
	core.cmd_begin(ctx, cb, true)
	placed := 0
	for w in want {
		il := int(w) / QX_NE
		e := int(w) % QX_NE
		ci := m.layers[il].cls
		c := &m.classes[ci]
		s := nfill[ci]
		if s >= len(c.addr) - len(c.spare) do continue
		nfill[ci] += 1
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(e * c.bytes), dstOffset = vk.DeviceSize((s % c.chunk) * c.bytes), size = vk.DeviceSize(c.bytes)}
		vk.CmdCopyBuffer(cb, m.store[il].buf, c.bufs[s / c.chunk].buf, 1, &region)
		c.owner[s] = w
		m.slot_of[w] = i32(s)
		m.tbl[w] = c.addr[s]
		m.score[w] = 0.5
		placed += c.bytes
	}
	core.cmd_end(cb)
	t0 := time.tick_now()
	core.submit_wait(ctx, cb)
	dt := time.duration_seconds(time.tick_since(t0))
	if placed >= 64 << 20 do m.xfer_bw = f64(placed) / dt
	mem.copy(m.tbl_gpu, raw_data(m.tbl), len(m.tbl) * 8)
	nres := 0
	for x in m.slot_of do if x >= 0 do nres += 1
	fmt.eprintfln("expert cache: %.1f MiB, %d experts resident (%.1f%%), %d size classes; uploaded in %.2fs (%.1f GB/s)",
		f64(used) / (1 << 20), nres, 100 * f64(nres) / f64(nexp), len(m.classes), dt, f64(placed) / dt / 1e9)
	return true
}

// After a decode step: publish a finished background copy batch, then plan and start the next one (per class:
// hottest non-resident vs coldest resident, one pair per spare slot).
qx_cache_update :: proc(m: ^QxModel, plan := true) {
	if !m.adapt do return
	ctx := m.ctx
	if m.xfer_busy {
		if vk.GetFenceStatus(ctx.device, m.xfer_fence) != .SUCCESS do return
		_ = vk.ResetFences(ctx.device, 1, &m.xfer_fence)
		for sw in m.pending {
			c := &m.classes[m.layers[int(sw.w) / QX_NE].cls]
			if sw.victim >= 0 {
				vs := int(m.slot_of[sw.victim])
				m.tbl[sw.victim] = 0
				m.tbl_gpu[sw.victim] = 0
				m.slot_of[sw.victim] = -1
				c.owner[vs] = -1
				append(&c.spare, vs)
			}
			m.tbl[sw.w] = c.addr[sw.slot]
			m.tbl_gpu[sw.w] = c.addr[sw.slot]
			m.slot_of[sw.w] = i32(sw.slot)
			c.owner[sw.slot] = sw.w
			m.swaps += 1
		}
		clear(&m.pending)
		m.xfer_busy = false
		m.wait_value = m.xfer_value
	}
	if !plan do return
	// per class, one pass: the n hottest non-resident and the n coldest resident experts (n = spare slots), then pair
	// them hottest with coldest while the gain beats the margin
	for &c, ci in m.classes {
		n := min(len(c.spare), 64)
		if n == 0 do continue
		hot := make([]i32, n, context.temp_allocator)
		cold := make([]i32, n, context.temp_allocator)
		nh, nc := 0, 0
		for L, il in m.layers[:m.n_moe] {
			if L.cls != ci do continue
			for e in 0 ..< QX_NE {
				w := il * QX_NE + e
				sw := m.score[w]
				if m.slot_of[w] < 0 {
					if nh < n || sw > m.score[hot[nh - 1]] {
						j := nh < n ? nh : n - 1
						if nh < n do nh += 1
						for j > 0 && m.score[hot[j - 1]] < sw {hot[j] = hot[j - 1]; j -= 1}
						hot[j] = i32(w)
					}
				} else {
					if nc < n || sw < m.score[cold[nc - 1]] {
						j := nc < n ? nc : n - 1
						if nc < n do nc += 1
						for j > 0 && m.score[cold[j - 1]] > sw {cold[j] = cold[j - 1]; j -= 1}
						cold[j] = i32(w)
					}
				}
			}
		}
		for i in 0 ..< min(nh, nc) {
			if m.score[hot[i]] <= m.score[cold[i]] + m.margin do break
			append(&m.pending, Swap{w = hot[i], slot = pop(&c.spare), victim = cold[i]})
		}
	}
	if len(m.pending) == 0 do return
	cb := m.xfer_cb
	core.cmd_begin(ctx, cb, true)
	for sw in m.pending {
		il := int(sw.w) / QX_NE
		e := int(sw.w) % QX_NE
		c := &m.classes[m.layers[il].cls]
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(e * c.bytes), dstOffset = vk.DeviceSize((sw.slot % c.chunk) * c.bytes), size = vk.DeviceSize(c.bytes)}
		vk.CmdCopyBuffer(cb, m.store[il].buf, c.bufs[sw.slot / c.chunk].buf, 1, &region)
	}
	core.cmd_end(cb)
	cbv := cb
	m.xfer_value += 1
	tsi := vk.TimelineSemaphoreSubmitInfo{sType = .TIMELINE_SEMAPHORE_SUBMIT_INFO, signalSemaphoreValueCount = 1, pSignalSemaphoreValues = &m.xfer_value}
	si := vk.SubmitInfo{sType = .SUBMIT_INFO, pNext = &tsi, commandBufferCount = 1, pCommandBuffers = &cbv, signalSemaphoreCount = 1, pSignalSemaphores = &m.xfer_sem}
	_ = vk.QueueSubmit(ctx.xfer_queue, 1, &si, m.xfer_fence)
	m.xfer_busy = true
}

// ---------------------------------------------------------------- graph

SPV_QX_MV :: #load("../../build/shaders/qwen4exp_mv.spv")
SPV_QX_HC_PRE :: #load("../../build/shaders/qwen4exp_hc_pre.spv")
SPV_QX_HC_MIX :: #load("../../build/shaders/qwen4exp_hc_mix.spv")
SPV_QX_HC_DI :: #load("../../build/shaders/qwen4exp_hc_di.spv")
SPV_QX_HC_UP_MIX :: #load("../../build/shaders/qwen4exp_hc_up_mix.spv")
SPV_QX_HC_POST :: #load("../../build/shaders/qwen4exp_hc_post.spv")
SPV_QX_EMBED :: #load("../../build/shaders/qwen4exp_embed.spv")
SPV_QX_GDN_CONV :: #load("../../build/shaders/qwen4exp_gdn_conv.spv")
SPV_QX_GDN :: #load("../../build/shaders/qwen4exp_gdn.spv")
SPV_QX_ATTN :: #load("../../build/shaders/qwen4exp_attn.spv")
SPV_QX_ATTN_COMB :: #load("../../build/shaders/qwen4exp_attn_comb.spv")
SPV_QX_ROUTER :: #load("../../build/shaders/qwen4exp_router.spv")
SPV_QX_MOE_COMB :: #load("../../build/shaders/qwen4exp_moe_comb.spv")
SPV_QX_PLE :: #load("../../build/shaders/qwen4exp_ple.spv")
SPV_QX_MTP_IN :: #load("../../build/shaders/qwen4exp_mtp_in.spv")

QX_MV_MODE_DENSE :: 0
QX_MV_MODE_SWIGLU :: 1
QX_MV_MODE_EXP_GU :: 2
QX_MV_MODE_EXP_DN :: 3

// x of nt columns of K in shared memory up to 8192 values, else read from the activations (xg)
// type1: MODE 2's up matrix type when it differs from the gate's (0: same)
qx_mv_pipe :: proc(m: ^QxModel, type, mode, K: u32, nt: u32 = 1, wg_x: u32 = 256, type1: u32 = 0) -> core.Pipeline {
	t1 := type1 == 0 ? type : type1
	need := nt * K
	xg: u32 = need > QX_MV_XS_MAX ? 1 : 0
	xcap: u32 = need <= 256 ? 256 : (need <= 512 ? 512 : (need <= 2048 ? 2048 : (need <= 4096 ? 4096 : 8192)))
	key := u64(type) << 32 | u64(mode) << 24 | u64(nt) << 20 | u64(xg) << 16 | u64(xcap) | u64(wg_x == 128 ? 1 : 0) << 40 | u64(t1) << 48
	if p, ok := m.pipes[key]; ok do return p
	p := core.pipeline_create(m.ctx, fmt.aprintf("mv_t%d%s_m%d_n%d%s%s", type, t1 != type ? fmt.tprintf("u%d", t1) : "", mode, nt, xg == 1 ? "g" : "", wg_x == 128 ? "_w4" : ""), SPV_QX_MV, {type, mode, xcap, 0, nt, xg, wg_x, t1}, 32)
	m.pipes[key] = p
	return p
}

@(private = "file")
qx_pipelines :: proc(m: ^QxModel) {
	c := m.ctx
	s := &m.sh
	s.hc_pre = core.pipeline_create(c, "hc_pre", SPV_QX_HC_PRE, nil, 32)
	s.hc_mix = core.pipeline_create(c, "hc_mix", SPV_QX_HC_MIX, nil, 32)
	for t in 1 ..= QX_TMAX {
		s.hc_di[t] = core.pipeline_create(c, fmt.aprintf("hc_di_n%d", t), SPV_QX_HC_DI, {u32(t)}, 32)
		s.hc_up_mix[t] = core.pipeline_create(c, fmt.aprintf("hc_up_mix_n%d", t), SPV_QX_HC_UP_MIX, {u32(t)}, 32)
	}
	s.hc_post = core.pipeline_create(c, "hc_post", SPV_QX_HC_POST, nil, 32)
	s.embed = core.pipeline_create(c, "embed", SPV_QX_EMBED, nil, 32)
	s.gdn_conv = core.pipeline_create(c, "gdn_conv", SPV_QX_GDN_CONV, nil, 32)
	s.gdn = core.pipeline_create(c, "gdn", SPV_QX_GDN, nil, 32)
	s.attn = core.pipeline_create(c, "attn", SPV_QX_ATTN, nil, 32)
	s.attn_comb = core.pipeline_create(c, "attn_comb", SPV_QX_ATTN_COMB, nil, 32)
	s.router = core.pipeline_create(c, "router", SPV_QX_ROUTER, nil, 32)
	s.moe_comb = core.pipeline_create(c, "moe_comb", SPV_QX_MOE_COMB, nil, 32)
	s.ple = core.pipeline_create(c, "ple", SPV_QX_PLE, nil, 32)
	s.mtp_in = core.pipeline_create(c, "mtp_in", SPV_QX_MTP_IN, nil, 32)
}

QX_MV_GRID: u32 = 1024
QX_MV_XS_MAX: u32 = 8192 // GOJO_MV_XS: most x values (all columns) kept in shared memory

// Dense matvec over nt token columns (column n: input in_off + n * in_cs, output out_off + n * out_cs, gate
// mul_off + n * mul_cs): out[r] = epi(scale * W[r] x) (MODE 0) or silu(W[r] x) * W[r + N] x (MODE 1, N = rows / 2).
qx_mv :: proc(m: ^QxModel, cb: vk.CommandBuffer, W: QMat, mode, in_off, out_off: u32, scale: f32 = 1, n_silu: u32 = 0, mul_off: u32 = 0xFFFFFFFF, nt: u32 = 1, in_cs: u32 = 0, out_cs: u32 = 0, mul_cs: u32 = 0, bar := true) {
	N := mode == QX_MV_MODE_SWIGLU ? W.N / 2 : W.N
	// G subgroups share a row (split K) until there are enough workgroups
	nc := W.K / 64
	lpr := min(32, nc)
	rps := 32 / lpr
	wg_x: u32 = 256
	n_sg: u32 = 8
	if mode == QX_MV_MODE_SWIGLU && N <= 512 && lpr * 2 > nc {
		wg_x = 128
		n_sg = 4
	}
	G: u32 = 1
	for G < n_sg && lpr * G * 2 <= nc && (N + rps * (n_sg / G) - 1) / (rps * (n_sg / G)) < 256 do G *= 2
	rows_wg := rps * (n_sg / G)
	tiles := (N + rows_wg - 1) / rows_wg
	push := [24]u32{u32(W.addr), u32(W.addr >> 32), W.K, N, in_off, in_cs, out_off, out_cs, W.a, W.b, W.c, W.d, 0, 0, 0, 0, 0, 0, n_silu, mul_off, core.f32w(scale), mul_cs, m.fs, G}
	pipe := qx_mv_pipe(m, W.type, mode, W.K, nt, wg_x)
	if core.prof.enabled do pipe.name = fmt.aprintf("%s_K%d_N%d", pipe.name, W.K, N)
	core.cmd_dispatch(cb, m.ctx, pipe, min(tiles, QX_MV_GRID), 1, 1, push[:])
	if bar do core.cmd_barrier(cb) // bar = false: the next dispatch is independent and may overlap this one
}

// Routed experts of nt tokens (token z in frame z).
qx_emv :: proc(m: ^QxModel, cb: vk.CommandBuffer, L: ^QxLayer, gu: bool, in_off, in_ks, out_off, out_ks: u32, nt: u32 = 1, bar := true) {
	ex := &L.ex
	K: u32 = gu ? QX_E : QX_FE
	N: u32 = gu ? QX_FE : QX_E
	f0 := gu ? ex.gate : ex.down
	f1 := ex.up
	t := gu ? ex.gu_t : ex.dn_t
	li := u32(slice_index(m, L))
	push := [24]u32{0, 0, K, N, in_off, in_ks, out_off, out_ks, f0.qs, f0.qh, f0.meta, f0.d2, f1.qs, f1.qh, f1.meta, f1.d2, L.sel_off, QX_TBL_BYTE / 8 + li * QX_NE, 0, 0xFFFFFFFF, core.f32w(1), 0, m.fs, 1}
	lpr := min(32, K / 64)
	rows_wg := (32 / lpr) * 8
	tiles := (N + rows_wg - 1) / rows_wg
	// Dedupe MODE 3 (down, K=512, small smem) across verify tokens; keep MODE 2 (gate/up, K=2048) at NT=1 for occupancy.
	core.cmd_dispatch(cb, m.ctx, qx_mv_pipe(m, t, gu ? QX_MV_MODE_EXP_GU : QX_MV_MODE_EXP_DN, K, gu ? 1 : nt, 256, gu ? ex.up_t : 0), tiles, QX_TOPK, nt, push[:])
	if bar do core.cmd_barrier(cb)
}

@(private = "file")
slice_index :: proc(m: ^QxModel, L: ^QxLayer) -> int {
	return int((uintptr(L) - uintptr(raw_data(m.layers))) / size_of(QxLayer))
}

// mailbox record of token 0 of layer li (token t: + t * QX_MB)
qx_mb_req :: proc(m: ^QxModel, li: int) -> u32 {return u32(QX_TMAX * m.n_vocab + li * QX_TMAX * QX_MB)}
qx_mb_resp :: proc(m: ^QxModel, li: int) -> u32 {return u32(QX_RESP_BYTE / 4 + li * QX_TMAX * QX_MB)}

// hyper-connection mixer of nt tokens: R -> mixed (block input), lo[256..260) = inject (4 values, already scaled).
// down/up = nil-free: inj selects silu on the first 256 rows only (the head's mixer has no inject: n_silu 256 too).
@(private = "file")
qx_hc_mix :: proc(m: ^QxModel, cb: vk.CommandBuffer, norm: u32, di, up: QMat, nt: u32, f0: u32 = 0) {
	c := m.ctx
	a := &m.act
	fs := m.fs
	pp := [5]u32{a.r + f0, norm, a.xn + f0, fs, core.f32w(m.eps)}
	core.cmd_dispatch(cb, c, m.sh.hc_pre, QX_HC, 1, nt, pp[:])
	core.cmd_barrier(cb)
	if di.type == 8 && di.K == QX_HC * QX_E && di.N <= 260 && nt >= 1 && nt <= QX_TMAX {
		pd := [8]u32{u32(di.addr), u32(di.addr >> 32), di.c, di.N, a.xn + f0, a.lo + f0, a.hc_scr, fs}
		core.cmd_dispatch(cb, c, m.sh.hc_di[nt], (di.N + 3) / 4, QX_HC, 1, pd[:])
		core.cmd_barrier(cb)
	} else {
		qx_mv(m, cb, di, QX_MV_MODE_DENSE, a.xn + f0, a.lo + f0, 1.0 / QX_HC, 256, nt = nt, in_cs = fs, out_cs = fs)
	}
	if up.type == 8 && up.K == 256 && up.N == QX_HC * QX_E && nt >= 1 && nt <= QX_TMAX {
		pu := [8]u32{u32(up.addr), u32(up.addr >> 32), up.c, a.lo + f0, a.xn + f0, a.mixed + f0, fs, 0}
		core.cmd_dispatch(cb, c, m.sh.hc_up_mix[nt], QX_E / 16, 1, 1, pu[:])
		core.cmd_barrier(cb)
	} else {
		qx_mv(m, cb, up, QX_MV_MODE_DENSE, a.lo + f0, a.gate + f0, nt = nt, in_cs = fs, out_cs = fs)
		pm := [4]u32{a.xn + f0, a.gate + f0, a.mixed + f0, fs}
		core.cmd_dispatch(cb, c, m.sh.hc_mix, QX_E / 256, 1, nt, pm[:])
		core.cmd_barrier(cb)
	}
}

// One layer (trunk or the MTP block) over nt tokens in frames 0 .. nt - 1. nt = 0: only commit the previous step's
// accepted tokens into the recurrent state.
@(private = "file")
qx_record_layer :: proc(m: ^QxModel, cb: vk.CommandBuffer, il: int, nt: u32) {
	c := m.ctx
	a := &m.act
	fs := m.fs
	L := &m.layers[il]
	if nt == 0 {
		if L.is_ple {
			pp := [12]u32{a.ple_key, a.ple_val, a.r, L.ple_nk, L.ple_nq, L.ple_nc, L.ple_conv, L.ple_hist, core.f32w(m.eps), fs, 0, L.pend_ple}
			core.cmd_dispatch(cb, c, m.sh.ple, QX_HC, 1, 1, pp[:])
			core.cmd_barrier(cb)
		}
		if !L.is_attn {
			pv := [8]u32{a.qkvz, L.conv_w, L.conv_state, a.cv, fs, 0, L.pend_conv, 0}
			core.cmd_dispatch(cb, c, m.sh.gdn_conv, 8192 / 256, 1, 1, pv[:])
			core.cmd_barrier(cb)
			pg := [12]u32{a.qkvz, a.ba, a.cv, fs, L.dt, L.ssm_a, L.ssm_norm, L.gdn_state, a.gdn_out, 0, L.pend_gdn, core.f32w(m.eps)}
			core.cmd_dispatch(cb, c, m.sh.gdn, 32, 1, 1, pg[:])
			core.cmd_barrier(cb)
		}
		return
	}
	if L.is_ple {
		qx_mv(m, cb, L.ple_key, QX_MV_MODE_DENSE, a.ple_in, a.ple_key, nt = nt, in_cs = fs, out_cs = fs, bar = false)
		qx_mv(m, cb, L.ple_value, QX_MV_MODE_DENSE, a.ple_in, a.ple_val, nt = nt, in_cs = fs, out_cs = fs)
		pp := [12]u32{a.ple_key, a.ple_val, a.r, L.ple_nk, L.ple_nq, L.ple_nc, L.ple_conv, L.ple_hist, core.f32w(m.eps), fs, nt, L.pend_ple}
		core.cmd_dispatch(cb, c, m.sh.ple, QX_HC, 1, 1, pp[:])
		core.cmd_barrier(cb)
	}
	// token mixer
	qx_hc_mix(m, cb, L.hc_attn_norm, L.hc_attn_di, L.hc_attn_up, nt)
	if L.is_attn {
		qx_mv(m, cb, L.qkv, QX_MV_MODE_DENSE, a.mixed, a.qkvz, nt = nt, in_cs = fs, out_cs = fs)
		if nt == 1 {
			pa := [16]u32{a.qkvz, L.q_norm, L.k_norm, L.k_off, L.v_off, m.n_ctx, a.part, QX_ATT_SPLITS, core.f32w(m.rope_base), core.f32w(m.eps), core.f32w(1.0 / 16.0), 2, fs, 0, 0, 0}
			core.cmd_dispatch(cb, c, m.sh.attn, 2, QX_ATT_SPLITS, 1, pa[:])
			core.cmd_barrier(cb)
		} else {
			// every token's k, v into the cache first: later tokens attend to earlier ones of this step
			pa := [16]u32{a.qkvz, L.q_norm, L.k_norm, L.k_off, L.v_off, m.n_ctx, a.part, QX_ATT_SPLITS, core.f32w(m.rope_base), core.f32w(m.eps), core.f32w(1.0 / 16.0), 0, fs, 0, 0, 0}
			core.cmd_dispatch(cb, c, m.sh.attn, 2, 1, nt, pa[:])
			core.cmd_barrier(cb)
			pa[11] = 1
			core.cmd_dispatch(cb, c, m.sh.attn, 2, QX_ATT_SPLITS, nt, pa[:])
			core.cmd_barrier(cb)
		}
		pc := [8]u32{a.part, QX_ATT_SPLITS, a.qkvz, a.attn_out, fs, 0, 0, 0}
		core.cmd_dispatch(cb, c, m.sh.attn_comb, 16, 1, nt, pc[:])
		core.cmd_barrier(cb)
		qx_mv(m, cb, L.wo, QX_MV_MODE_DENSE, a.attn_out, a.blk_out, nt = nt, in_cs = fs, out_cs = fs)
	} else {
		qx_mv(m, cb, L.qkvz, QX_MV_MODE_DENSE, a.mixed, a.qkvz, nt = nt, in_cs = fs, out_cs = fs, bar = false)
		qx_mv(m, cb, L.ba, QX_MV_MODE_DENSE, a.mixed, a.ba, nt = nt, in_cs = fs, out_cs = fs)
		pv := [8]u32{a.qkvz, L.conv_w, L.conv_state, a.cv, fs, nt, L.pend_conv, 0}
		core.cmd_dispatch(cb, c, m.sh.gdn_conv, 8192 / 256, 1, 1, pv[:])
		core.cmd_barrier(cb)
		pg := [12]u32{a.qkvz, a.ba, a.cv, fs, L.dt, L.ssm_a, L.ssm_norm, L.gdn_state, a.gdn_out, nt, L.pend_gdn, core.f32w(m.eps)}
		core.cmd_dispatch(cb, c, m.sh.gdn, 32, 1, 1, pg[:])
		core.cmd_barrier(cb)
		qx_mv(m, cb, L.ssm_out, QX_MV_MODE_DENSE, a.gdn_out, a.blk_out, nt = nt, in_cs = fs, out_cs = fs)
	}
	ph := [4]u32{a.r, a.blk_out, a.lo + 256, fs}
	core.cmd_dispatch(cb, c, m.sh.hc_post, QX_E / 256, 1, nt, ph[:])
	core.cmd_barrier(cb)
	// MoE
	qx_hc_mix(m, cb, L.hc_ffn_norm, L.hc_ffn_di, L.hc_ffn_up, nt)
	tb := u32(QX_TBL_BYTE / 8 + il * QX_NE)
	pr := [8]u32{a.mixed, L.router, L.shexp_g, L.sel_off, tb, qx_mb_req(m, il), fs, 0}
	// independent pairs share a barrier: router | shared gate/up, routed down | shared down
	qx_mv(m, cb, L.sh_gu, QX_MV_MODE_SWIGLU, a.mixed, a.sh_h, nt = nt, in_cs = fs, out_cs = fs, bar = false)
	core.cmd_dispatch(cb, c, m.sh.router, (257 + 1) / 2, 1, nt, pr[:]) // 2 rows a workgroup (4 subgroups each)
	core.cmd_barrier(cb)
	qx_emv(m, cb, L, true, a.mixed, 0, a.moe_h, QX_FE, nt)
	qx_emv(m, cb, L, false, a.moe_h, QX_FE, a.ypart, QX_E, nt, bar = false)
	qx_mv(m, cb, L.sh_down, QX_MV_MODE_DENSE, a.sh_h, a.ysh, mul_off = L.sel_off + 17, nt = nt, in_cs = fs, out_cs = fs, mul_cs = fs)
	pm := [8]u32{a.ypart, a.ysh, L.sel_off, tb, qx_mb_resp(m, il), a.r, a.lo + 256, fs}
	core.cmd_dispatch(cb, c, m.sh.moe_comb, QX_E / 256, 1, nt, pm[:])
	core.cmd_barrier(cb)
	if m.fw.loaded && il < m.n_layer {
		for t in 0 ..< nt {
			core.freeweights_apply(&m.fw, cb, c, il, a.r + t * fs, QX_E, QX_HC)
		}
	}
}

// Trunk step over nt tokens (frames 0 .. nt - 1): logits of every token -> io rows, the trunk h rows -> hbuf.
// nt = 0: commit only.
qx_record_step :: proc(m: ^QxModel, cb: vk.CommandBuffer, nt: u32) {
	c := m.ctx
	a := &m.act
	core.cmd_begin(c, cb, false)
	if core.prof.enabled {
		vk.CmdResetQueryPool(cb, c.query_pool, 0, 1024)
		vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, c.query_pool, 0)
		core.prof.names[0] = "start"
		core.prof.n = 1
	}
	if nt > 0 {
		pe := [8]u32{QX_P_EMB, a.r, QX_P_PLE, a.ple_in, m.fs, 0, 0, 0}
		core.cmd_dispatch(cb, c, m.sh.embed, QX_E / 256, 1, nt, pe[:])
		core.cmd_barrier(cb)
	}
	for il in 0 ..< m.n_layer {
		qx_record_layer(m, cb, il, nt)
		if m.dbg_on && nt == 1 {
			region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.r * 4), dstOffset = vk.DeviceSize(il * QX_HC * QX_E * 4), size = QX_HC * QX_E * 4}
			vk.CmdCopyBuffer(cb, m.acts.buf, m.dbg.buf, 1, &region)
			core.cmd_barrier(cb)
		}
	}
	if nt > 0 {
		if m.n_moe > m.n_layer {
			regions: [QX_TMAX]vk.BufferCopy
			for t in 0 ..< nt do regions[t] = {srcOffset = vk.DeviceSize(a.r + t * m.fs) * 4, dstOffset = vk.DeviceSize(a.hbuf + t * QX_HC * QX_E) * 4, size = QX_HC * QX_E * 4}
			vk.CmdCopyBuffer(cb, m.acts.buf, m.acts.buf, nt, &regions[0])
		}
		qx_record_head(m, cb, nt)
	}
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE, .SHADER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER, .COMPUTE_SHADER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	core.cmd_end(cb)
}

qx_record_decode :: proc(m: ^QxModel, cb: vk.CommandBuffer) {qx_record_step(m, cb, 1)}

// Head: final hyper-connection mixer (no inject) on the streams of frames f .. f + nt - 1, output projection, logits
// -> io rows 0 .. nt - 1.
qx_record_head :: proc(m: ^QxModel, cb: vk.CommandBuffer, nt: u32 = 1, f: u32 = 0, mtp := false) {
	c := m.ctx
	a := &m.act
	fs := m.fs
	f0 := f * fs
	norm, down, up := m.hc_head_norm, m.hc_head_down, m.hc_head_up
	if mtp do norm, down, up = m.nx.head_norm, m.nx.head_down, m.nx.head_up
	qx_hc_mix(m, cb, norm, down, up, nt, f0)
	W := m.output
	if mtp do W.N = m.draft_vocab // drafts only need a likely argmax: the first (most frequent) token ids
	qx_mv(m, cb, W, QX_MV_MODE_DENSE, a.mixed + f0, a.logits + f0, nt = nt, in_cs = fs, out_cs = fs)
	regions: [QX_TMAX]vk.BufferCopy
	for t in 0 ..< nt do regions[t] = {srcOffset = vk.DeviceSize(a.logits + f0 + t * fs) * 4, dstOffset = vk.DeviceSize(int(t) * m.n_vocab * 4), size = vk.DeviceSize(W.N * 4)}
	vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, nt, &regions[0])
	core.cmd_barrier(cb)
}

// MTP block over nt rows: row t pairs h (trunk hbuf row t, or chain: the block's own last output) with the embedding
// of input row t, at positions p_pos + t; writes the block's KV; the last row's output -> mtph and its logits -> io
// row 0.
qx_record_mtp :: proc(m: ^QxModel, cb: vk.CommandBuffer, nt: u32, chain: bool) {
	c := m.ctx
	a := &m.act
	fs := m.fs
	core.cmd_begin(c, cb, false)
	pi := [8]u32{chain ? a.mtph : a.hbuf, QX_HC * QX_E, QX_P_EMB, a.mtp_in, m.nx.hnorm, m.nx.enorm, fs, core.f32w(m.eps)}
	core.cmd_dispatch(cb, c, m.sh.mtp_in, 1, 1, nt, pi[:])
	core.cmd_barrier(cb)
	// eh_proj per stream: 4 columns of 4096 -> the 4 streams of 2048
	for t in 0 ..< nt do qx_mv(m, cb, m.nx.eh_proj, QX_MV_MODE_DENSE, a.mtp_in + t * fs, a.r + t * fs, nt = QX_HC, in_cs = 4096, out_cs = QX_E)
	qx_record_layer(m, cb, m.n_layer, nt)
	region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.r + (nt - 1) * fs) * 4, dstOffset = vk.DeviceSize(a.mtph) * 4, size = QX_HC * QX_E * 4}
	vk.CmdCopyBuffer(cb, m.acts.buf, m.acts.buf, 1, &region)
	core.cmd_barrier(cb)
	qx_record_head(m, cb, 1, nt - 1, true)
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE, .SHADER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER, .COMPUTE_SHADER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	core.cmd_end(cb)
}

qx_reset :: proc(m: ^QxModel) {
	cb := m.work_cb
	core.cmd_begin(m.ctx, cb, true)
	vk.CmdFillBuffer(cb, m.acts.buf, 0, vk.DeviceSize(vk.WHOLE_SIZE), 0)
	vk.CmdFillBuffer(cb, m.kvbuf.buf, 0, vk.DeviceSize(vk.WHOLE_SIZE), 0)
	core.cmd_end(cb)
	core.submit_wait(m.ctx, cb)
	m.pos = 0
	m.pend = 0
	clear(&m.hist)
}

// Host-side token inputs: the embedding row and the 16 PLE n-gram rows (hash over the token and its 2 predecessors).
// The 16 PLE table rows of token tok after the tokens in m.hist (n-gram hash over the token and its 2 predecessors).
qx_ple_rows :: proc(m: ^QxModel, tok: i32) -> (rows: [16]u64) {
	ctxv: [3]u64
	ctxv[0] = u64(tok)
	cut := false
	n := len(m.hist)
	for s in 1 ..< 3 {
		t: i32 = -1
		if !cut && n - s >= 0 do t = m.hist[n - s]
		cut = cut || t < 0 || t == m.ple_eos
		ctxv[s] = cut ? u64(m.ple_eos) : u64(t)
	}
	for ng in 2 ..= 3 {
		mixed := ctxv[0] * m.ple_mult[0]
		for j in 1 ..< ng do mixed ~= ctxv[j] * m.ple_mult[j]
		for gi in 0 ..< 8 {
			h := (ng - 2) * 8 + gi
			rows[h] = mixed % m.ple_voc[h] + m.ple_off[h]
		}
	}
	return
}

// Ask the kernel to start reading these mapped bytes (the table is mmapped: a cold row would otherwise be one
// blocking page fault after another).
qx_willneed :: proc(p: rawptr, n: int) {
	a := uintptr(p) &~ 4095
	e := (uintptr(p) + uintptr(n) + 4095) &~ 4095
	_ = posix.posix_madvise(rawptr(a), uint(e - a), .WILLNEED)
}

// bytes of one token-embedding row / one 128-wide PLE row in their GGUF types (any block size: GSQ-RCO picks them)
qx_emb_row_bytes :: proc(m: ^QxModel) -> int {return qx_row_bytes(m.tok_embd.type, QX_E)}
qx_ple_row_bytes :: proc(m: ^QxModel) -> int {return qx_row_bytes(m.ple_tbl.type, 128)}

qx_prefetch_inputs :: proc(m: ^QxModel, tok: i32) {
	row_bytes := qx_emb_row_bytes(m)
	prb := qx_ple_row_bytes(m)
	qx_willneed(&m.tok_embd.data[int(tok) * row_bytes], row_bytes)
	for row in qx_ple_rows(m, tok) do qx_willneed(&m.ple_tbl.data[int(row) * prb], prb)
}

// Host-side token inputs: the embedding row and the 16 PLE n-gram rows.
qx_inputs :: proc(m: ^QxModel, tok: i32, emb: [^]f32, ple: [^]f32) {
	row_bytes := qx_emb_row_bytes(m)
	prb := qx_ple_row_bytes(m)
	rows := qx_ple_rows(m, tok)
	qx_willneed(&m.tok_embd.data[int(tok) * row_bytes], row_bytes)
	for row in rows do qx_willneed(&m.ple_tbl.data[int(row) * prb], prb)
	qx_dequant_row(u32(m.tok_embd.type), raw_data(m.tok_embd.data[int(tok) * row_bytes:]), emb, QX_E)
	for row, h in rows do qx_dequant_row(u32(m.ple_tbl.type), raw_data(m.ple_tbl.data[int(row) * prb:]), ple[h * 128:], 128)
}

// One trunk step over toks (1 .. QX_TMAX tokens at m.pos .. m.pos + T - 1), committing the m.pend accepted tokens
// of the previous step first. Returns T rows of logits (io). The caller then advances m.pos / m.pend / m.hist by the
// tokens it accepts (qx_accept); m.hist has toks appended on return.
qx_step :: proc(m: ^QxModel, toks: []i32) -> []f32 {
	T := len(toks)
	assert(T >= 1 && T <= QX_TMAX && int(m.pos) + T <= int(m.n_ctx))
	p := m.params.mapped
	m.step += 1
	pw := ([^]u32)(p)
	pw[0] = m.pos
	pw[1] = u32(T)
	pw[2] = m.pos + u32(T)
	pw[3] = m.step
	pw[4] = u32(toks[0])
	pw[5] = m.pend
	// stage the rows in RAM, then one sequential copy through the BAR
	buf: [QX_TMAX * 2 * QX_E]f32
	for t in 0 ..< T {
		qx_inputs(m, toks[t], &buf[t * 2 * QX_E], &buf[t * 2 * QX_E + QX_E])
		append(&m.hist, toks[t])
	}
	mem.copy(&p[QX_P_EMB * 4], &buf[0], T * 2 * QX_E * 4)
	t0 := time.tick_now()
	qx_cpu_go(m.step, 0, u32(m.n_layer), u32(T))
	qx_submit_wait(m, m.step_cb[T])
	qx_cpu_wait(m.step)
	m.pend = 0
	dt := time.duration_seconds(time.tick_since(t0))
	if T == 1 do m.step_s = m.step_s == 0 ? dt : 0.9 * m.step_s + 0.1 * dt
	io := ([^]u32)(m.io.mapped)
	if m.adapt do for &x in m.score do x *= m.decay
	if route_dump != nil do for t in 0 ..< T {
		// debug (GOJO_ROUTE_DUMP=file): u16 expert ids [layer][8] per token, for cache policy studies
		row: [QX_NL_MAX * QX_TOPK]u16
		for li in 0 ..< m.n_layer do for k in 0 ..< QX_TOPK do row[li * QX_TOPK + k] = u16(io[int(qx_mb_req(m, li)) + t * QX_MB + 2 + k])
		os.write(route_dump, slice.to_bytes(row[:m.n_layer * QX_TOPK]))
	}
	for li in 0 ..< m.n_layer do for t in 0 ..< T {
		r := io[int(qx_mb_req(m, li)) + t * QX_MB:]
		for k in 0 ..< QX_TOPK {
			w := li * QX_NE + int(r[2 + k])
			m.counts[w] += 1
			m.lookups += 1
			if m.tbl[w] != 0 do m.hits += 1
			if m.adapt do m.score[w] += 1
		}
	}
	if m.dbg_on && T == 1 {
		d := ([^]f32)(m.dbg.mapped)
		for il in 0 ..< m.n_layer do for i in 0 ..< QX_HC * QX_E do m.dbg_sum[il] += f64(d[il * QX_HC * QX_E + i])
	}
	qx_cache_update(m)
	return ([^]f32)(m.io.mapped)[:T * m.n_vocab]
}

route_dump: ^os.File

// Speculative decoding costs, measured as we go (s): a verify step of T tokens; a chained draft step.
SpecCost :: struct {
	step:  [QX_TMAX + 1]f64,
	seen:  [QX_TMAX + 1]int,
	ratio: [QX_TMAX + 1]f64, // cost of T tokens over the cost of 1
	idle:  int,              // steps since the last draft: every 32nd drafts anyway, to measure again
	dbg:   int, // samples of each size (the first ones warm up: caches, page faults, first dispatches)
	chain: f64,
	pmin:  f32, // drafts below this top probability are never verified (GOJO_DRAFT_PMIN)
	// calibration per draft position: the head's probabilities against what verification accepts (running sums;
	// a position counts only when every draft before it was accepted)
	sum_p, sum_acc: [QX_TMAX]f64,
	dp:    [QX_TMAX]f64, // the last drafts' probabilities
}

// The head's top probability, calibrated by the recent ratio of accepted drafts to predicted probability.
spec_p :: proc(sc: ^SpecCost, p: f32, j: int) -> f64 {
	r := sc.sum_p[j] > 4 ? sc.sum_acc[j] / sc.sum_p[j] : 1
	return min(f64(p) * r, 0.995)
}

// Verify cost for T tokens: measured, else extrapolated from the largest measured size below (+25% per token, the
// tower's rate: optimistic, so sizes not tried yet get tried).
spec_cost :: proc(sc: ^SpecCost, T: int) -> f64 {
	if T > QX_TMAX do return 1e9
	c1 := sc.step[1] > 0 ? sc.step[1] : 0.01
	if T == 1 do return c1
	if sc.ratio[T] > 0 do return c1 * sc.ratio[T]
	for k := T - 1; k >= 2; k -= 1 do if sc.ratio[k] > 0 do return c1 * sc.ratio[k] * (1 + 0.25 * f64(T - k))
	return c1 * (1 + 0.25 * f64(T - 1))
}

// One measured verify step of T tokens. Sizes above 1 are kept as their cost over the T = 1 cost (which moves as the
// expert cache warms up; the ratio is what drafting needs and goes stale far more slowly). The first two of a size
// are warm-up; later samples are clipped at twice the estimate, so one stall cannot stop drafting for good.
spec_cost_add :: proc(sc: ^SpecCost, T: int, dt: f64) {
	sc.seen[T] += 1
	if T == 1 {
		if sc.seen[1] <= 2 && sc.step[1] > 0 do return
		sc.step[1] = sc.step[1] == 0 ? dt : 0.9 * sc.step[1] + 0.1 * min(dt, 2 * sc.step[1])
		return
	}
	if sc.seen[T] <= 2 || sc.step[1] == 0 do return
	r := dt / sc.step[1]
	sc.ratio[T] = sc.ratio[T] == 0 ? min(r, 2 * spec_cost(sc, T) / sc.step[1]) : 0.9 * sc.ratio[T] + 0.1 * min(r, 2 * sc.ratio[T])
}

// After qx_step(toks): keep the first n tokens (their KV and, at the next step, their recurrent updates).
qx_accept :: proc(m: ^QxModel, T, n: int) {
	m.pos += u32(n)
	m.pend = u32(n)
	resize(&m.hist, len(m.hist) - T + n)
}

// Commit pending tokens to the recurrent state (before a batched prefill, which reads the state directly).
qx_flush :: proc(m: ^QxModel) {
	if m.pend == 0 do return
	pw := ([^]u32)(m.params.mapped)
	pw[5] = m.pend
	qx_submit_wait(m, m.step_cb[0])
	m.pend = 0
}

// Decode one token; logits land in m.io (host).
qx_decode :: proc(m: ^QxModel, tok: i32) -> []f32 {
	l := qx_step(m, {tok})
	qx_accept(m, 1, 1)
	return l
}

// Embedding row of tok (f32) -> dst.
qx_emb_row :: proc(m: ^QxModel, tok: i32, dst: [^]f32) {
	row_bytes := qx_emb_row_bytes(m)
	qx_dequant_row(u32(m.tok_embd.type), raw_data(m.tok_embd.data[int(tok) * row_bytes:]), dst, QX_E)
}

// MTP block over the rows of the last trunk step (chain = false: rows 0 .. len(toks) - 1 of hbuf, paired with toks
// at positions pos .. pos + n - 1) or on its own last output (chain: one token). Returns the last row's draft logits.
qx_mtp :: proc(m: ^QxModel, toks: []i32, pos: u32, chain: bool) -> []f32 {
	T := len(toks)
	assert(T >= 1 && T <= QX_TMAX && (!chain || T == 1) && int(pos) + T <= int(m.n_ctx))
	p := m.params.mapped
	m.step += 1
	pw := ([^]u32)(p)
	pw[0] = pos
	pw[1] = u32(T)
	pw[2] = pos + u32(T)
	pw[3] = m.step
	pw[5] = 0
	buf: [QX_TMAX * 2 * QX_E]f32
	for t in 0 ..< T do qx_emb_row(m, toks[t], &buf[t * 2 * QX_E])
	mem.copy(&p[QX_P_EMB * 4], &buf[0], T * 2 * QX_E * 4)
	qx_cpu_go(m.step, u32(m.n_layer), u32(m.n_layer + 1), u32(T))
	qx_submit_wait(m, chain ? m.chain_cb : m.mtp_cb[T])
	qx_cpu_wait(m.step)
	io := ([^]u32)(m.io.mapped)
	li := m.n_layer
	for t in 0 ..< T {
		r := io[int(qx_mb_req(m, li)) + t * QX_MB:]
		for k in 0 ..< QX_TOPK {
			w := li * QX_NE + int(r[2 + k])
			m.counts[w] += 1
			if m.adapt do m.score[w] += 1
		}
	}
	return ([^]f32)(m.io.mapped)[:m.draft_vocab]
}

qx_submit_wait :: proc(m: ^QxModel, cb: vk.CommandBuffer) {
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
	_ = vk.QueueSubmit(ctx.queue, 1, &si, ctx.fence)
	r := vk.Result.NOT_READY
	for i := 0; i < 200000 && r == .NOT_READY; i += 1 do r = vk.GetFenceStatus(ctx.device, ctx.fence)
	if r == .NOT_READY do r = vk.WaitForFences(ctx.device, 1, &ctx.fence, true, 5_000_000_000)
	if r != .SUCCESS {
		io := ([^]u32)(m.io.mapped)
		pr := ([^]u32)(m.params.mapped)
		fmt.eprintfln("decode step %d stalled (%v); mailbox [layer: req seq/ncpu | resp seq]:", m.step, r)
		for li in 0 ..< m.n_layer {
			q := io[qx_mb_req(m, li):]
			fmt.eprintfln("  %2d: %d/%d | %d", li, q[0], q[1], pr[qx_mb_resp(m, li)])
		}
		os.exit(1)
	}
	_ = vk.ResetFences(ctx.device, 1, &ctx.fence)
}

qx_stats_print :: proc(m: ^QxModel) {
	ex, ly, ns: u64
	qx_cpu_stats(&ex, &ly, &ns)
	fmt.eprintfln("expert hit rate %.2f%% (%d/%d); CPU: %d experts in %d layer calls, %.1f us/call; %d cache swaps",
		100 * f64(m.hits) / f64(max(m.lookups, 1)), m.hits, m.lookups, ex, ly, f64(ns) / 1000 / f64(max(ly, 1)), m.swaps)
	ph: [5]u64
	qx_cpu_phases(&ph)
	d := 1000 * f64(max(ly, 1))
	fmt.eprintfln("  CPU call phases (thread 0, us): quantize %.1f, gate/up %.1f, barrier %.1f, down %.1f, barrier+publish %.1f; %.2f experts/call",
		f64(ph[0]) / d, f64(ph[1]) / d, f64(ph[2]) / d, f64(ph[3]) / d, f64(ph[4]) / d, f64(ex) / f64(max(ly, 1)))
}

// ---------------------------------------------------------------- commands

// Prefill ubatch: 1024 unless -ub is given (non-resident experts cross PCIe once per ubatch).
qx_ubatch :: proc(a: core.Args) -> u32 {return a.ubatch_set ? u32(a.ubatch) : 1024}

@(private = "file")
qx_read_tokens :: proc(a: core.Args) -> []i32 {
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

cmd_qx_gen :: proc(ctx: ^core.VkCtx, a: core.Args) {
	m: QxModel
	if os.get_env("GOJO_PROF", context.temp_allocator) != "" do core.prof.enabled = true
	n_ctx := a.n_ctx > 0 ? a.n_ctx : 4096
	if !qx_load(&m, ctx, a.model, u32(n_ctx), a.cache_mib, a.threads, qx_ubatch(a), a.draft > 0 || os.get_env("GOJO_MTP_LOAD", context.temp_allocator) != "") do return
	defer qx_destroy(&m)
	prompt := qx_read_tokens(a)
	use_pf := os.get_env("GOJO_PF_OFF", context.temp_allocator) == "" 
	if len(prompt) == 0 do prompt = []i32{9707}
	reps := max(a.reps, 1)
	draft := min(a.draft, QX_TMAX - 1)
	if draft > 0 && m.n_moe == m.n_layer {fmt.eprintln("the model has no MTP block: plain decode"); draft = 0}
	if os.get_env("GOJO_SPEC_CHECK", context.temp_allocator) != "" {
		// teacher-forced: the same tokens as single steps vs QX_TMAX-token steps keeping 1..T of each (rollback)
		nv := m.n_vocab
		seq := make([dynamic]i32, context.temp_allocator)
		qx_reset(&m)
		l := qx_prefill(&m, prompt)
		ref := make([dynamic]f32, context.temp_allocator)
		for len(seq) < 48 {
			x := i32(slice.max_index(l))
			append(&seq, x)
			l = qx_decode(&m, x)
			append(&ref, ..l)
		}
		qx_reset(&m)
		_ = qx_prefill(&m, prompt)
		got := make([]f32, len(seq) * nv, context.temp_allocator)
		// GOJO_SPEC_CHECK=T,keep,keep,...
		spec := strings.split(os.get_env("GOJO_SPEC_CHECK", context.temp_allocator), ",", context.temp_allocator)
		TS := core.atoi(spec[0])
		keep := make([dynamic]int, context.temp_allocator)
		for x in spec[1:] do append(&keep, core.atoi(x))
		if len(keep) == 0 do append(&keep, TS)
		i, k := 0, 0
		for i < len(seq) {
			T := min(TS, len(seq) - i)
			L := qx_step(&m, seq[i:][:T])
			n := min(keep[k % len(keep)], T)
			k += 1
			copy(got[i * nv:], L[:n * nv])
			qx_accept(&m, T, n)
			i += n
		}
		worst_kl, sum_kl := 0.0, 0.0
		same := 0
		for r in 0 ..< len(seq) {
			a, b := ref[r * nv:][:nv], got[r * nv:][:nv]
			if slice.max_index(a) == slice.max_index(b) do same += 1
			ma, mb := slice.max(a), slice.max(b)
			za, zb := 0.0, 0.0
			for j in 0 ..< nv {za += math.exp(f64(a[j] - ma)); zb += math.exp(f64(b[j] - mb))}
			kl := 0.0
			for j in 0 ..< nv {
				pa := math.exp(f64(a[j] - ma)) / za
				if pa > 1e-12 do kl += pa * (f64(a[j] - ma) - math.ln(za) - (f64(b[j] - mb) - math.ln(zb)))
			}
			worst_kl = max(worst_kl, kl)
			sum_kl += kl
		}
		fmt.eprintfln("spec check: %d rows, same argmax %d, mean KL %.6f, worst %.6f", len(seq), same, sum_kl / f64(len(seq)), worst_kl)
		return
	}
	for rep in 0 ..< reps {
		qx_reset(&m)
		m.hits, m.lookups = 0, 0
		t0 := time.tick_now()
		logits: []f32
		if use_pf do logits = qx_prefill(&m, prompt)
		else do for t in prompt do logits = qx_decode(&m, t)
		tp := time.duration_seconds(time.tick_since(t0))
		if m.dbg_on && rep == 0 {
			d := ([^]f32)(m.dbg.mapped)
			for il in 0 ..< m.n_layer {
				r := d[il * QX_HC * QX_E:]
				fmt.eprintfln("l_last-%d sum %.4f | s0 %.4f %.4f %.4f .. %.4f %.4f %.4f | s3 %.4f %.4f %.4f", il, m.dbg_sum[il],
					r[0], r[1], r[2], r[2045], r[2046], r[2047], r[3 * QX_E], r[3 * QX_E + 1], r[3 * QX_E + 2])
			}
		}
		out: [dynamic]i32
		defer delete(out)
		t1 := time.tick_now()
		if draft == 0 {
			for _ in 0 ..< a.n_gen {
				best := i32(slice.max_index(logits))
				append(&out, best)
				logits = qx_decode(&m, best)
			}
		} else {
			// greedy speculative decoding: the MTP block drafts `draft` tokens, one trunk step verifies them all
			nv := m.n_vocab
			am :: proc(l: []f32) -> i32 {return i32(slice.max_index(l))}
			x := am(logits)
			d := make([dynamic]i32, context.temp_allocator)
			// cost-aware drafting: draft j (cumulative acceptance P, the MTP head's top probabilities multiplied) is worth
			// verifying if it raises tokens per time: P > E dC / C (E: expected tokens so far, C: the verify cost at the
			// current size, dC: one token more, + a chain step to compute it); verify costs are measured as we go
			sc := new(SpecCost, context.temp_allocator)
			sc.pmin = 0
			if v := os.get_env("GOJO_DRAFT_PMIN", context.temp_allocator); v != "" do sc.pmin = f32(strconv.parse_f64(v) or_else 0)
			context.user_ptr = sc
			if os.get_env("GOJO_SPEC_DBG", context.temp_allocator) != "" do sc.dbg = 12
			mtp_draft :: proc(m: ^QxModel, d: ^[dynamic]i32, first: []f32, pos: u32, draft: int) {
				sc := (^SpecCost)(context.user_ptr)
				top :: proc(l: []f32) -> (i32, f32) {
					i := slice.max_index(l)
					// logits 16 below the top add < 1.2e-7 each: skip their exp
					mx := l[i]
					z: f32 = 0
					for x in l do if x > mx - 16 do z += math.exp(x - mx)
					return i32(i), 1 / z
				}
				clear(d)
				defer sc.idle = len(d) > 0 ? 0 : sc.idle + 1
				l := first
				E, P, p_last: f64 = 1, 1, 1
				for j in 0 ..< draft {
					C := spec_cost(sc, j + 1)
					dC := spec_cost(sc, j + 2) - C
					if j > 0 {
						// the chain step costs before its token is known: expect the last probability again
						if int(pos) + j + 1 > int(m.n_ctx) || P * p_last <= E * (dC + sc.chain) / C do break
						tc := time.tick_now()
						l = qx_mtp(m, {d[j - 1]}, pos + u32(j), true)
						dt := time.duration_seconds(time.tick_since(tc))
						sc.chain = sc.chain == 0 ? dt : 0.9 * sc.chain + 0.1 * dt
					}
					t, p := top(l)
					pc := spec_p(sc, p, j)
					Pn := P * pc
					if sc.dbg > 0 {sc.dbg -= 1; fmt.eprintfln("draft j=%d p=%.3f pc=%.3f C=%.2fms dC=%.2fms ratios %v", j, p, pc, C * 1e3, dC * 1e3, sc.ratio)}
					if p < sc.pmin || (Pn <= E * dC / C && !(j == 0 && sc.idle >= 32)) do break
					append(d, t)
					sc.dp[j] = f64(p)
					E += Pn
					P = Pn
					p_last = pc
				}
			}
			// the last prompt row (hbuf row 0) paired with x at its position
			mtp_draft(&m, &d, qx_mtp(&m, {x}, m.pos, false), m.pos, draft)
			drafted, accepted, steps := 0, 0, 0
			t_step, t_mtp := 0.0, 0.0
			acc_pos: [QX_TMAX]int
			append(&out, x)
			for len(out) < a.n_gen {
				toks := make([dynamic]i32, context.temp_allocator)
				append(&toks, x)
				for t in d do if int(m.pos) + len(toks) < int(m.n_ctx) do append(&toks, t)
				T := len(toks)
				ts := time.tick_now()
				L := qx_step(&m, toks[:])
				dts := time.duration_seconds(time.tick_since(ts))
				t_step += dts
				spec_cost_add(sc, T, dts)
				acc := 0
				for acc < T - 1 && am(L[acc * nv:][:nv]) == toks[acc + 1] do acc += 1
				bonus := am(L[acc * nv:][:nv])
				for i in 0 ..< acc do append(&out, toks[i + 1])
				append(&out, bonus)
				drafted += T - 1
				accepted += acc
				for i in 0 ..< acc do acc_pos[i] += 1
				// calibration: a draft after a rejection was never tested
				for i in 0 ..< min(acc + 1, T - 1) {
					sc.sum_p[i] = 0.98 * sc.sum_p[i] + sc.dp[i]
					sc.sum_acc[i] = 0.98 * sc.sum_acc[i] + (i < acc ? 1 : 0)
				}
				steps += 1
				p0 := m.pos
				qx_accept(&m, T, acc + 1)
				x = bonus
				if len(out) >= a.n_gen || int(m.pos) + 1 >= int(m.n_ctx) do break
				// MTP catch-up over the accepted rows (h at p0 .. p0 + acc with the next tokens); its last row drafts
				ct := make([dynamic]i32, context.temp_allocator)
				for i in 0 ..< acc do append(&ct, toks[i + 1])
				append(&ct, bonus)
				tm := time.tick_now()
				mtp_draft(&m, &d, qx_mtp(&m, ct[:], p0 + 1, false), m.pos, draft)
				t_mtp += time.duration_seconds(time.tick_since(tm))
			}
			resize(&out, min(len(out), a.n_gen))
			fmt.eprintfln("spec: %d steps, %d/%d drafts accepted (%.1f%%), %.2f tokens/step", steps, accepted, drafted,
				100 * f64(accepted) / f64(max(drafted, 1)), f64(accepted + steps) / f64(max(steps, 1)))
			fmt.eprintfln("spec: accepted by draft position %v", acc_pos[:draft])
			fmt.eprintfln("spec: verify %.2f ms/step, drafting %.2f ms/step", 1e3 * t_step / f64(max(steps, 1)), 1e3 * t_mtp / f64(max(steps, 1)))
		}
		tg := time.duration_seconds(time.tick_since(t1))
		if core.prof.enabled do qx_prof_report(&m)
		fmt.eprintfln("rep %d: prompt %d tok %.1f t/s | gen %d tok %.2f t/s", rep, len(prompt), f64(len(prompt)) / tp, a.n_gen, f64(a.n_gen) / tg)
		qx_stats_print(&m)
		if rep == reps - 1 do fmt.println(out[:])
	}
	if path := os.get_env("GOJO_MOE_PROFILE_OUT", context.temp_allocator); path != "" {
		_ = os.write_entire_file(path, slice.to_bytes(m.counts))
		fmt.eprintln("routing profile written to", path)
	}
}

// KL divergence against a llama-perplexity --kl-divergence-base file (second half of each chunk scored).
cmd_qx_kld :: proc(ctx: ^core.VkCtx, a: core.Args) {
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
	m: QxModel
	if !qx_load(&m, ctx, a.model, u32(n_ctx), a.cache_mib, a.threads, u32(n_ctx)) do return
	defer qx_destroy(&m)
	use_pf := os.get_env("GOJO_KLD_DECODE", context.temp_allocator) == ""
	if m.n_vocab != n_vocab {fmt.eprintfln("vocab mismatch: model %d, file %d", m.n_vocab, n_vocab); return}
	st: core.KLD_Stats
	t0 := time.tick_now()
	for c in 0 ..< n_chunk {
		qx_reset(&m)
		toks := tokens[c * n_ctx:][:n_ctx]
		if use_pf {
			all := qx_prefill(&m, toks[:n_ctx - 1], true)
			for i in first ..< n_ctx - 1 do core.kld_token(all[i * n_vocab:][:n_vocab], lp[c * per_chunk + (i - first) * nv:][:nv], int(toks[i + 1]), &st)
			delete(all)
		} else {
			for i in 0 ..< n_ctx - 1 {
				logits := qx_decode(&m, toks[i])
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
	fmt.printfln("====== gojo-qx KL divergence vs %s ======", a.file)
	fmt.printfln("chunks: %d  tokens scored: %d  time: %.1fs", n_chunk, st.count, dt)
	fmt.printfln("PPL(gojo)        : %.4f", math.exp(st.sum_nll / N))
	fmt.printfln("PPL(base)        : %.4f", math.exp(st.sum_nll_base / N))
	fmt.printfln("Mean    KLD      : %.6f ± %.6f", mean_kld, sd_kld)
	fmt.printfln("99.0%%   KLD      : %.6f", q(st.klds[:], 0.99))
	fmt.printfln("Median  KLD      : %.6f", q(st.klds[:], 0.5))
	fmt.printfln("Same top p       : %.3f %%", 100 * f64(st.n_same_top) / N)
	qx_stats_print(&m)
}

qx_prof_report :: proc(m: ^QxModel) {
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

// ============================================================================
// Merged from qwen4exp_prefill.odin
// ============================================================================

// Batched prefill for Qwen4 (qwen4exp): ubatches of tokens through tensor-core GEMMs (shaders/qx_mm.comp).
//
// Dense projections run as GEMMs over the ubatch (f16 activations, weights dequantised from their GGUF formats
// while staging). The recurrent parts (GDN conv and delta rule, PLE conv) walk the ubatch's tokens in order inside
// one dispatch, leaving the decode state in place; full attention writes the ubatch's keys into the cache first,
// then every token attends causally. Each MoE layer routes every token, groups the selections per expert (gather),
// runs both expert GEMMs once per (expert, row tile), and the combine scatters the weighted outputs back.
// Expert weights are read through the prefill address table: the VRAM cache slot when resident; otherwise a slot of
// a VRAM staging ring that the transfer queue fills ahead of the layer (copies of later layers overlap the compute
// of earlier ones; a layer's ring slots are refilled once its expert GEMMs are done); experts beyond the ring are
// read from their pinned host record (zero-copy over PCIe, at roughly half the copy engine's rate).
// Two ways to fill the ring: GPU-driven (default) — once a layer's routing is known, a kernel gives each USED
// non-resident expert a ring slot and another streams those records from pinned RAM at the link's full rate
// (a ubatch typically uses ~60% of the non-resident experts: the cache already holds the hot ones); or the copy
// engine (GOJO_PF_COPY=engine), which stages every non-resident expert ahead of its layer, overlapped with compute.
// The ring overlays the coldest slots of the largest expert-cache size class: during a prefill their experts count
// as non-resident, and they are copied back afterwards (decode keeps the whole cache).


SPV_QX_MM :: #load("../../build/shaders/qwen4exp_mm.spv")
SPV_QX_B_INIT :: #load("../../build/shaders/qwen4exp_b_init.spv")
SPV_QX_B_HC_PRE :: #load("../../build/shaders/qwen4exp_b_hc_pre.spv")
SPV_QX_B_CVT :: #load("../../build/shaders/qwen4exp_b_cvt.spv")
SPV_QX_B_HC_MIX :: #load("../../build/shaders/qwen4exp_b_hc_mix.spv")
SPV_QX_B_HC_POST :: #load("../../build/shaders/qwen4exp_b_hc_post.spv")
SPV_QX_B_GDN_CONV :: #load("../../build/shaders/qwen4exp_b_gdn_conv.spv")
SPV_QX_B_GDN :: #load("../../build/shaders/qwen4exp_b_gdn.spv")
SPV_QX_B_ATTN_PREP :: #load("../../build/shaders/qwen4exp_b_attn_prep.spv")
SPV_QX_B_ATTN :: #load("../../build/shaders/qwen4exp_b_attn.spv")
SPV_QX_B_ROUTER :: #load("../../build/shaders/qwen4exp_b_router.spv")
SPV_QX_B_GATHER :: #load("../../build/shaders/qwen4exp_b_gather.spv")
SPV_QX_B_COMBINE :: #load("../../build/shaders/qwen4exp_b_combine.spv")
SPV_QX_B_PLE_A :: #load("../../build/shaders/qwen4exp_b_ple_a.spv")
SPV_QX_B_PLE_B :: #load("../../build/shaders/qwen4exp_b_ple_b.spv")
SPV_QX_B_PULL_ASSIGN :: #load("../../build/shaders/qwen4exp_b_pull_assign.spv")
SPV_QX_B_PULL_COPY :: #load("../../build/shaders/qwen4exp_b_pull_copy.spv")
SPV_QX_B_MTP_IN :: #load("../../build/shaders/qwen4exp_b_mtp_in.spv")

QX_LM_ROWS :: 64 // LM-head rows per GEMM when every row's logits are requested
QX_LO_LD :: 272  // row stride of the hyper-connection low-rank output (260 used: 256 bottleneck + 4 inject)
QX_SEL_LD :: 28  // per-token routing record: ids 8, weights 8, rows 8, shared gate

QxBatch :: struct {
	ub, rows, g_rows: u32,
	// f32 units in acts (f16 regions: their half index is twice this)
	inp, r, xn, xnh, lo, loh, gate, cv, xg, hg, mixh, big, yg, pkey, pval, xc, ba, gdnh, blk, rlog, sel, cnt, shh, ysh, pleh, lm: u32,
	ptbl:       u32, // u64 index of the prefill address table inside params
	src_tbl:    u32, // u64 index: per (layer, expert) pinned host address if non-resident for this prefill, else 0
	ring_tbl:   u32, // u64 index: ring slot addresses
	jobs:       u32, // u32 index in acts: staged experts of the current layer (256) + their count
	pull:       bool,
	pull_assign, pull_copy: core.Pipeline,
	io_cnt:     u32, // u32 index of the routing counts copied to io
	inbuf:      core.Buffer,
	all_out:    core.Buffer,
	store_addr: []u64,
	mm:         map[u64]core.Pipeline,
	init, hc_pre, cvt, hc_mix, hc_post, gdn_conv, gdn, attn_prep, attn, router, gather, combine, ple_a, ple_b, mtp_in: core.Pipeline,
	nl:         int, // layers this prefill runs: the trunk, + the MTP block (fills its KV) unless all logits are wanted
	cb:         vk.CommandBuffer,
	acc16:      u32,
	// staging ring
	stage:      core.Buffer, // dedicated ring buffer (only when the cache is too small to lend its slots)
	n_stage:    int,
	slot_bytes: int,
	ring_addr:  []u64,
	ring_buf:   []vk.Buffer,
	ring_off:   []int,
	ring_cls:   int, // cache class the ring overlays (-1: dedicated buffer)
	ring_s0:    int, // its first slot in that class
	ring_start: []int, // per layer: ring position of its first staged expert (within the ubatch)
	ring_n:     []int, // per layer: experts staged
	ring_wait:  []int, // per layer: layer whose expert GEMMs must finish before the copy (-1: none)
	ccb:        []vk.CommandBuffer, // compute segments
	tcb:        []vk.CommandBuffer, // transfer segments, one per layer
	csem, tsem: vk.Semaphore,       // timelines: expert GEMMs done / layer copies done
	cval, tval: u64,
}

QX_STAGE_MIB := 512

// The staging ring and its command buffers (allocated before the expert cache, which takes what is left).
qx_batch_stage :: proc(m: ^QxModel) {
	b := &m.pf
	ctx := m.ctx
	if v := os.get_env("GOJO_STAGE_MIB", context.temp_allocator); v != "" do QX_STAGE_MIB = core.atoi(v)
	for L in m.layers do b.slot_bytes = max(b.slot_bytes, L.rec)
	b.n_stage = (QX_STAGE_MIB << 20) / b.slot_bytes
	nl := m.n_moe
	b.ring_start = make([]int, nl)
	b.ring_n = make([]int, nl)
	b.ring_wait = make([]int, nl)
	b.ccb = make([]vk.CommandBuffer, 2 * nl + 2)
	b.tcb = make([]vk.CommandBuffer, nl)
	for &cb in b.ccb do cb = core.cmd_alloc(ctx)
	cbai := vk.CommandBufferAllocateInfo{sType = .COMMAND_BUFFER_ALLOCATE_INFO, commandPool = ctx.xfer_pool, level = .PRIMARY, commandBufferCount = u32(nl)}
	_ = vk.AllocateCommandBuffers(ctx.device, &cbai, raw_data(b.tcb))
	for sem in ([]^vk.Semaphore{&b.csem, &b.tsem}) {
		sti := vk.SemaphoreTypeCreateInfo{sType = .SEMAPHORE_TYPE_CREATE_INFO, semaphoreType = .TIMELINE, initialValue = 0}
		sci := vk.SemaphoreCreateInfo{sType = .SEMAPHORE_CREATE_INFO, pNext = &sti}
		_ = vk.CreateSemaphore(ctx.device, &sci, nil, sem)
	}
	b.ring_cls = -1
	b.ring_addr = make([]u64, b.n_stage)
	b.ring_buf = make([]vk.Buffer, b.n_stage)
	b.ring_off = make([]int, b.n_stage)
}

// After the cache is placed: the ring takes the last non-spare slots (the coldest experts) of the largest class,
// or a buffer of its own if that class is too small.
qx_ring_setup :: proc(m: ^QxModel) {
	b := &m.pf
	if b.n_stage == 0 do return
	for &c, ci in m.classes {
		if c.bytes != b.slot_bytes do continue
		usable := len(c.addr) - len(c.spare)
		if usable - 64 < 32 do break
		if usable - 64 < b.n_stage {
			fmt.eprintfln("prefill staging ring: capped at %d slots (what the cache can lend)", usable - 64)
			b.n_stage = usable - 64
		}
		b.ring_cls = ci
		b.ring_s0 = usable - b.n_stage
		for i in 0 ..< b.n_stage {
			sl := b.ring_s0 + i
			b.ring_addr[i] = c.addr[sl]
			b.ring_buf[i] = c.bufs[sl / c.chunk].buf
			b.ring_off[i] = (sl % c.chunk) * c.bytes
		}
		fmt.eprintfln("prefill staging ring: %d slots (%.1f MiB) lent by the expert cache", b.n_stage, f64(b.n_stage * b.slot_bytes) / (1 << 20))
		return
	}
	b.stage = core.buffer_create(m.ctx, b.n_stage * b.slot_bytes, .Device, true, true)
	base := core.buffer_address(m.ctx, b.stage)
	for i in 0 ..< b.n_stage {
		b.ring_addr[i] = base + u64(i * b.slot_bytes)
		b.ring_buf[i] = b.stage.buf
		b.ring_off[i] = i * b.slot_bytes
	}
	fmt.eprintfln("prefill staging ring: %d slots, %.1f MiB of its own", b.n_stage, f64(b.n_stage * b.slot_bytes) / (1 << 20))
}

// resident for this prefill: cached, and not in a slot lent to the ring
@(private = "file")
pf_resident :: proc(m: ^QxModel, w: int) -> bool {
	if m.tbl[w] == 0 do return false
	b := &m.pf
	if b.ring_cls < 0 || m.layers[w / QX_NE].cls != b.ring_cls do return true
	s := int(m.slot_of[w])
	return s < b.ring_s0 || s >= b.ring_s0 + b.n_stage
}

// Copy the experts that own the lent slots back into them.
@(private = "file")
qx_ring_restore :: proc(m: ^QxModel) {
	b := &m.pf
	if b.ring_cls < 0 do return
	c := &m.classes[b.ring_cls]
	cb := m.work_cb
	core.cmd_begin(m.ctx, cb, true)
	nc := 0
	for i in 0 ..< b.n_stage {
		w := int(c.owner[b.ring_s0 + i])
		if w < 0 do continue
		il, e := w / QX_NE, w % QX_NE
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(e * c.bytes), dstOffset = vk.DeviceSize(b.ring_off[i]), size = vk.DeviceSize(c.bytes)}
		vk.CmdCopyBuffer(cb, m.store[il].buf, b.ring_buf[i], 1, &region)
		nc += 1
	}
	core.cmd_end(cb)
	if nc > 0 do core.submit_wait(m.ctx, cb)
}

// Plan the ring for the current residency and fill the prefill address table: each layer stages up to n_stage of
// its non-resident experts at consecutive ring positions (any further ones are read zero-copy); a layer's copies
// may start once the expert GEMMs of the latest earlier layer holding any of those positions are done.
@(private = "file")
qx_pf_plan :: proc(m: ^QxModel) {
	b := &m.pf
	R := b.n_stage
	pt := ([^]u64)(&m.params.mapped[int(b.ptbl) * 8])
	if b.pull {
		src := ([^]u64)(&m.params.mapped[int(b.src_tbl) * 8])
		ring := ([^]u64)(&m.params.mapped[int(b.ring_tbl) * 8])
		for i in 0 ..< R do ring[i] = b.ring_addr[i]
		for il in 0 ..< b.nl {
			b.ring_n[il] = 0
			for e in 0 ..< QX_NE {
				w := il * QX_NE + e
				host := b.store_addr[il] + u64(e * m.layers[il].rec)
				res := pf_resident(m, w)
				pt[w] = res ? m.tbl[w] : host
				src[w] = res ? 0 : host
			}
		}
		return
	}
	pos := 0
	for &x in b.ring_n do x = 0
	for il in 0 ..< b.nl {
		b.ring_start[il] = pos
		k := 0
		rec := m.layers[il].rec
		for e in 0 ..< QX_NE {
			w := il * QX_NE + e
			addr := pf_resident(m, w) ? m.tbl[w] : 0
			if addr == 0 && k < R {addr = b.ring_addr[(pos + k) % R]; k += 1}
			if addr == 0 do addr = b.store_addr[il] + u64(e * rec)
			pt[w] = addr
		}
		b.ring_n[il] = k
		b.ring_wait[il] = -1
		for j := il - 1; j >= 0; j -= 1 do if b.ring_n[j] > 0 && b.ring_start[j] < pos + k - R {b.ring_wait[il] = j; break}
		pos += k
	}
}

QxSeg :: struct {
	cb:     vk.CommandBuffer,
	wait_t: u64, // transfer timeline value to wait for (0: none)
	sig_c:  u64, // compute timeline value to signal (0: none)
}

qx_batch_layout :: proc(m: ^QxModel, o: ^u32, ub: u32) {
	b := &m.pf
	A :: proc(o: ^u32, n: u32) -> u32 {r := o^; o^ += (n + 63) &~ 63; return r}
	b.ub = ub
	b.rows = (ub + 127) / 128 * 128
	R := b.rows
	b.g_rows = 8 * R + QX_NE * 16 + 128
	b.r = A(o, R * 8192)
	b.xn = A(o, R * 8192)
	b.xnh = A(o, R * 4096)
	b.lo = A(o, R * QX_LO_LD)
	b.loh = A(o, R * 128)
	// gate (hyper-connection gates) / cv (GDN conv output) / xg + hg (gathered expert inputs / hidden): never live together
	u2 := max(R * 8192, b.g_rows * 1024 + b.g_rows * 256)
	b.gate = A(o, u2)
	b.cv = b.gate
	b.xg = b.gate
	b.hg = b.xg + b.g_rows * 1024
	b.mixh = A(o, R * 1024)
	// big (token-mixer projections) / yg (expert outputs) / PLE key, value, conv input / inputs / LM-head rows
	u1 := max(R * 12288, b.g_rows * QX_E, R * (8192 + 2048 + 8192), R * 4096, QX_LM_ROWS * u32(m.n_vocab))
	b.big = A(o, u1)
	b.yg = b.big
	b.inp = A(o, (R + 1) * 4096) // the inputs, + the next token's row (the MTP block pairs row q with token q + 1)
	b.lm = b.big
	b.pkey = b.big
	b.pval = b.pkey + R * 8192
	b.xc = b.pval + R * 2048
	b.ba = A(o, R * 64)
	b.gdnh = A(o, R * 2048)
	b.blk = A(o, R * QX_E)
	b.rlog = A(o, R * QX_LO_LD)
	b.sel = A(o, R * QX_SEL_LD)
	b.cnt = A(o, u32(m.n_moe) * 512)
	b.jobs = A(o, 320)
	b.shh = A(o, R * 256)
	b.ysh = A(o, R * QX_E)
	b.pleh = A(o, R * 1024)
}

qx_batch_init :: proc(m: ^QxModel) {
	c := m.ctx
	b := &m.pf
	b.acc16 = os.get_env("GOJO_PF_ACC32", context.temp_allocator) != "" ? 0 : 1
	b.init = core.pipeline_create(c, "pf_init", SPV_QX_B_INIT, nil, 32)
	b.hc_pre = core.pipeline_create(c, "pf_hc_pre", SPV_QX_B_HC_PRE, nil, 32)
	b.cvt = core.pipeline_create(c, "pf_cvt", SPV_QX_B_CVT, nil, 32)
	b.hc_mix = core.pipeline_create(c, "pf_hc_mix", SPV_QX_B_HC_MIX, nil, 32)
	b.hc_post = core.pipeline_create(c, "pf_hc_post", SPV_QX_B_HC_POST, nil, 32)
	b.gdn_conv = core.pipeline_create(c, "pf_gdn_conv", SPV_QX_B_GDN_CONV, nil, 32)
	b.gdn = core.pipeline_create(c, "pf_gdn", SPV_QX_B_GDN, nil, 32)
	b.attn_prep = core.pipeline_create(c, "pf_attn_prep", SPV_QX_B_ATTN_PREP, nil, 32)
	b.attn = core.pipeline_create(c, "pf_attn", SPV_QX_B_ATTN, nil, 32)
	b.router = core.pipeline_create(c, "pf_router", SPV_QX_B_ROUTER, nil, 32)
	b.gather = core.pipeline_create(c, "pf_gather", SPV_QX_B_GATHER, nil, 32)
	b.combine = core.pipeline_create(c, "pf_combine", SPV_QX_B_COMBINE, nil, 32)
	b.ple_a = core.pipeline_create(c, "pf_ple_a", SPV_QX_B_PLE_A, nil, 32)
	b.ple_b = core.pipeline_create(c, "pf_ple_b", SPV_QX_B_PLE_B, nil, 32)
	b.pull_assign = core.pipeline_create(c, "pf_pull_assign", SPV_QX_B_PULL_ASSIGN, nil, 32)
	b.pull_copy = core.pipeline_create(c, "pf_pull_copy", SPV_QX_B_PULL_COPY, nil, 32)
	b.mtp_in = core.pipeline_create(c, "pf_mtp_in", SPV_QX_B_MTP_IN, nil, 32)
	b.pull = os.get_env("GOJO_PF_COPY", context.temp_allocator) != "engine"
	// every GEMM pipeline the graph uses, so the first prefill compiles nothing
	for &L in m.layers {
		for W in ([]QMat{L.hc_attn_di, L.hc_attn_up, L.qkv, L.wo, L.qkvz, L.ba, L.ssm_out, L.ple_key, L.ple_value, L.router16, L.sh_down}) do if W.K > 0 do mm_pipe(m, W.type, 0, 0, QX_MM_DENSE_FM)
		mm_pipe(m, L.sh_gu.type, 2, 0, QX_MM_DENSE_FM)
		mm_pipe(m, L.ex.gu_t, 2, 1, QX_MM_EXP_FM, L.ex.up_t)
		mm_pipe(m, L.ex.dn_t, 0, 1, QX_MM_EXP_FM)
	}
	mm_pipe(m, m.hc_head_down.type, 1, 0, QX_MM_DENSE_FM)
	if m.n_moe > m.n_layer do mm_pipe(m, m.nx.eh_proj.type, 0, 0, QX_MM_DENSE_FM)
	b.store_addr = make([]u64, m.n_moe)
	for li in 0 ..< m.n_moe do b.store_addr[li] = core.buffer_address(c, m.store[li])
	b.inbuf = core.buffer_create(c, int(b.ub + 1) * 4096 * 4, .Host)
	b.cb = core.cmd_alloc(c)
}

QX_MM_DENSE_FM :: 4 // 128-row tiles
QX_MM_EXP_FM :: 2   // 64-row tiles (experts get ~8n/256 rows each)

@(private = "file")
mm_pipe :: proc(m: ^QxModel, type, epi, mode, fm: u32, type1: u32 = 0) -> core.Pipeline {
	b := &m.pf
	t1 := type1 == 0 ? type : type1 // EPI 2: the up rows' type when it differs from the gate's
	key := u64(type) << 32 | u64(epi) << 16 | u64(mode) << 8 | u64(fm) | u64(t1) << 48
	if p, ok := b.mm[key]; ok do return p
	p := core.pipeline_create(m.ctx, fmt.aprintf("pf_mm_t%d%s_e%d%s", type, t1 != type ? fmt.tprintf("u%d", t1) : "", epi, mode == 1 ? "_exp" : ""), SPV_QX_MM, {epi, b.acc16, 2, type, fm, 128, 4, mode, t1}, 32)
	b.mm[key] = p
	return p
}

// Dense GEMM C[M, N] = A[M, K] W^T. EPI 2: W holds gate rows then up rows (N = gate rows).
@(private = "file")
pf_gemm :: proc(m: ^QxModel, cb: vk.CommandBuffer, W: QMat, epi, M, a_h, lda, c_off, ldc: u32, scale: f32 = 1, n_silu: u32 = 0) {
	N := W.N
	s1: [4]u32
	if epi == 2 {
		N = W.N / 2
		if W.type == 8 {
			s1 = {W.a + N * W.K, W.b, W.c + N * (W.K / 32) * 2, W.d}
		} else {
			// field-split super-blocks: the up rows' fields follow the gate rows' in each field array
			nb := N * W.K / 256
			qh, meta, d2: u32
			switch W.type {
			case 12: meta = 16
			case 13: qh, meta = 32, 16
			case 14: qh, meta, d2 = 64, 16, 2
			case 23: meta = 8
			case:
				if qx_is_raw_c(W.type) == 0 do fmt.panicf("pf_gemm: SwiGLU pair of type %d", W.type)
			}
			if qx_is_raw_c(W.type) != 0 {
				// GSQ-RCO raw blocks: the up rows follow the gate rows in the one array
				s1 = {W.a + nb * qx_native_bytes_c(W.type), 0, 0, 0}
			} else {
				s1 = {W.a + nb * 128, W.b + nb * qh, W.c + nb * meta, W.d + nb * d2}
			}
		}
	}
	push := [24]u32{u32(W.addr), u32(W.addr >> 32), M, N, W.K, a_h, lda, c_off, ldc, 0, 0, n_silu, W.a, W.b, W.c, W.d, s1[0], s1[1], s1[2], s1[3], core.f32w(scale), 0, 0, 0}
	cols := epi == 2 ? 2 * N : N
	core.cmd_dispatch(cb, m.ctx, mm_pipe(m, W.type, epi, 0, QX_MM_DENSE_FM), (cols + 127) / 128, (M + 127) / 128, 1, push[:])
	core.cmd_barrier(cb)
}

// Expert GEMMs over the gathered rows: gate/up (SwiGLU -> f16 hidden) or down (f32).
@(private = "file")
pf_gemm_exp :: proc(m: ^QxModel, cb: vk.CommandBuffer, il: int, gu: bool, n, a_h, lda, c_off, ldc: u32) {
	b := &m.pf
	ex := &m.layers[il].ex
	K: u32 = gu ? QX_E : QX_FE
	N: u32 = gu ? QX_FE : QX_E
	f0 := gu ? ex.gate : ex.down
	f1 := ex.up
	cnt := b.cnt + u32(il) * 512
	tbl := b.ptbl + u32(il) * QX_NE
	push := [24]u32{0, 0, 0, N, K, a_h, lda, c_off, ldc, cnt, tbl, 0, f0.qs, f0.qh, f0.meta, f0.d2, f1.qs, f1.qh, f1.meta, f1.d2, core.f32w(1), 0, 0, 0}
	t := gu ? ex.gu_t : ex.dn_t
	t1 := gu ? ex.up_t : 0
	epi: u32 = gu ? 2 : 0
	cols := gu ? 2 * N : N
	bm := u32(16 * QX_MM_EXP_FM * 2)
	core.cmd_dispatch(cb, m.ctx, mm_pipe(m, t, epi, 1, QX_MM_EXP_FM, t1), cols / 128, (n + bm - 1) / bm, QX_NE, push[:])
	core.cmd_barrier(cb)
}

@(private = "file")
pf_mix :: proc(m: ^QxModel, cb: vk.CommandBuffer, n: u32, norm: u32, di, up: QMat) {
	c := m.ctx
	b := &m.pf
	pp := [5]u32{b.r, norm, b.xn, b.xnh * 2, core.f32w(m.eps)}
	core.cmd_dispatch(cb, c, b.hc_pre, QX_HC, n, 1, pp[:])
	core.cmd_barrier(cb)
	pf_gemm(m, cb, di, 0, n, b.xnh * 2, 8192, b.lo, QX_LO_LD, 1.0 / QX_HC)
	pv := [8]u32{b.lo, QX_LO_LD, b.loh * 2, 256, 256, 256, 0, 0}
	core.cmd_dispatch(cb, c, b.cvt, 1, n, 1, pv[:])
	core.cmd_barrier(cb)
	pf_gemm(m, cb, up, 0, n, b.loh * 2, 256, b.gate, 8192)
	pm := [4]u32{b.xn, b.gate, b.mixh * 2, 0}
	core.cmd_dispatch(cb, c, b.hc_mix, QX_E / 256, n, 1, pm[:])
	core.cmd_barrier(cb)
}

@(private = "file")
qx_record_batch :: proc(m: ^QxModel, n: u32, all_logits: bool, segs: ^[dynamic]QxSeg) {
	c := m.ctx
	b := &m.pf
	a := &m.act
	nseg := 0
	cb := b.ccb[0]
	core.cmd_begin(c, cb, true)
	append(segs, QxSeg{cb = cb})
	split :: proc(b: ^QxBatch, segs: ^[dynamic]QxSeg, cb: ^vk.CommandBuffer, nseg: ^int, wait_t: u64, ctx: ^core.VkCtx) {
		core.cmd_end(cb^)
		nseg^ += 1
		cb^ = b.ccb[nseg^]
		core.cmd_begin(ctx, cb^, true)
		append(segs, QxSeg{cb = cb^, wait_t = wait_t})
	}
	if core.prof.enabled {
		vk.CmdResetQueryPool(cb, c.query_pool, 0, 1024)
		vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, c.query_pool, 0)
		core.prof.names[0] = "start"
		core.prof.n = 1
	}
	{
		region := vk.BufferCopy{srcOffset = 0, dstOffset = vk.DeviceSize(b.inp) * 4, size = vk.DeviceSize(n + 1) * 4096 * 4}
		vk.CmdCopyBuffer(cb, b.inbuf.buf, m.acts.buf, 1, &region)
		vk.CmdFillBuffer(cb, m.acts.buf, vk.DeviceSize(b.cnt) * 4, vk.DeviceSize(m.n_moe * 512 * 4), 0)
		core.cmd_barrier(cb)
		pi := [4]u32{b.inp, b.r, b.pleh * 2, 0}
		core.cmd_dispatch(cb, c, b.init, QX_E / 256, n, 1, pi[:])
		core.cmd_barrier(cb)
	}
	for il in 0 ..< b.nl {
		L := &m.layers[il]
		if il == m.n_layer {
			// the trunk is done: its head first (it reads the last row), then the MTP block's input over every row
			qx_record_batch_head(m, cb, n, all_logits)
			pi := [8]u32{b.r, b.inp, b.big * 2, m.nx.hnorm, m.nx.enorm, 0, 0, core.f32w(m.eps)}
			core.cmd_dispatch(cb, c, b.mtp_in, 1, n, 1, pi[:])
			core.cmd_barrier(cb)
			pf_gemm(m, cb, m.nx.eh_proj, 0, 4 * n, b.big * 2, 4096, b.r, QX_E)
		}
		pos_add: u32 = il == m.n_layer ? 1 : 0
		if L.is_ple {
			pf_gemm(m, cb, L.ple_key, 0, n, b.pleh * 2, QX_E, b.pkey, 8192)
			pf_gemm(m, cb, L.ple_value, 0, n, b.pleh * 2, QX_E, b.pval, QX_E)
			pa := [8]u32{b.pkey, b.pval, b.r, L.ple_nk, L.ple_nq, L.ple_nc, b.xc, core.f32w(m.eps)}
			core.cmd_dispatch(cb, c, b.ple_a, QX_HC, n, 1, pa[:])
			core.cmd_barrier(cb)
			pb := [8]u32{b.xc, b.r, L.ple_conv, L.ple_hist, n, 0, 0, 0}
			core.cmd_dispatch(cb, c, b.ple_b, 8192 / 256, 1, 1, pb[:])
			core.cmd_barrier(cb)
		}
		// token mixer
		pf_mix(m, cb, n, L.hc_attn_norm, L.hc_attn_di, L.hc_attn_up)
		if L.is_attn {
			pf_gemm(m, cb, L.qkv, 0, n, b.mixh * 2, QX_E, b.big, 9216)
			pp := [12]u32{b.big, L.q_norm, L.k_norm, L.k_off, L.v_off, m.n_ctx, pos_add, 0, core.f32w(m.rope_base), core.f32w(m.eps), core.f32w(1.0 / 16.0), 0}
			core.cmd_dispatch(cb, c, b.attn_prep, 2, n, 1, pp[:])
			core.cmd_barrier(cb)
			pa := [8]u32{b.big, L.k_off, L.v_off, m.n_ctx, b.gdnh * 2, pos_add, 0, 0}
			core.cmd_dispatch(cb, c, b.attn, 2, n, 1, pa[:])
			core.cmd_barrier(cb)
			pf_gemm(m, cb, L.wo, 0, n, b.gdnh * 2, 4096, b.blk, QX_E)
		} else {
			pf_gemm(m, cb, L.qkvz, 0, n, b.mixh * 2, QX_E, b.big, 12288)
			pf_gemm(m, cb, L.ba, 0, n, b.mixh * 2, QX_E, b.ba, 64)
			pv := [8]u32{b.big, L.conv_w, L.conv_state, b.cv, n, 0, 0, 0}
			core.cmd_dispatch(cb, c, b.gdn_conv, 8192 / 256, 1, 1, pv[:])
			core.cmd_barrier(cb)
			pg := [12]u32{b.big, b.ba, b.cv, n, L.dt, L.ssm_a, L.ssm_norm, L.gdn_state, b.gdnh * 2, 0, 0, core.f32w(m.eps)}
			core.cmd_dispatch(cb, c, b.gdn, 32, 1, 1, pg[:])
			core.cmd_barrier(cb)
			pf_gemm(m, cb, L.ssm_out, 0, n, b.gdnh * 2, 4096, b.blk, QX_E)
		}
		ph := [4]u32{b.r, b.blk, b.lo + 256, QX_LO_LD}
		core.cmd_dispatch(cb, c, b.hc_post, QX_E / 256, n, 1, ph[:])
		core.cmd_barrier(cb)
		// MoE
		pf_mix(m, cb, n, L.hc_ffn_norm, L.hc_ffn_di, L.hc_ffn_up)
		cnt := b.cnt + u32(il) * 512
		pf_gemm(m, cb, L.router16, 0, n, b.mixh * 2, QX_E, b.rlog, QX_LO_LD)
		pr := [4]u32{b.rlog, QX_LO_LD, b.sel, cnt}
		core.cmd_dispatch(cb, c, b.router, n, 1, 1, pr[:])
		core.cmd_barrier(cb)
		pgt := [4]u32{b.mixh * 2, b.xg * 2, b.sel, cnt}
		core.cmd_dispatch(cb, c, b.gather, n, 1, 1, pgt[:])
		core.cmd_barrier(cb)
		if b.pull && b.n_stage > 0 {
			ltbl := u32(il) * QX_NE
			pa := [8]u32{cnt, b.src_tbl + ltbl, b.ptbl + ltbl, b.ring_tbl, u32(b.n_stage), b.jobs, 0, 0}
			core.cmd_dispatch(cb, c, b.pull_assign, 1, 1, 1, pa[:])
			core.cmd_barrier(cb)
			pc := [4]u32{b.src_tbl + ltbl, b.ring_tbl, b.jobs, u32(L.rec / 16)}
			core.cmd_dispatch(cb, c, b.pull_copy, 512, 1, 1, pc[:])
			core.cmd_barrier(cb)
		}
		pf_gemm(m, cb, L.sh_gu, 2, n, b.mixh * 2, QX_E, b.shh * 2, QX_FE)
		pf_gemm(m, cb, L.sh_down, 0, n, b.shh * 2, QX_FE, b.ysh, QX_E)
		if b.ring_n[il] > 0 {
			// transfer segment: this layer's staged experts into their ring slots
			tc := b.tcb[il]
			core.cmd_begin(c, tc, true)
			k := 0
			rec := L.rec
			for e in 0 ..< QX_NE {
				if pf_resident(m, il * QX_NE + e) || k >= b.ring_n[il] do continue
				slot := (b.ring_start[il] + k) % b.n_stage
				region := vk.BufferCopy{srcOffset = vk.DeviceSize(e * rec), dstOffset = vk.DeviceSize(b.ring_off[slot]), size = vk.DeviceSize(rec)}
				vk.CmdCopyBuffer(tc, m.store[il].buf, b.ring_buf[slot], 1, &region)
				k += 1
			}
			core.cmd_end(tc)
			split(b, segs, &cb, &nseg, b.tval + u64(il) + 1, c)
		}
		segs[len(segs) - 1].sig_c = b.cval + u64(il) + 1
		pf_gemm_exp(m, cb, il, true, n, b.xg * 2, QX_E, b.hg * 2, QX_FE)
		pf_gemm_exp(m, cb, il, false, n, b.hg * 2, QX_FE, b.yg, QX_E)
		// the ring slots are free once the expert GEMMs are done: end the segment here (it signals)
		split(b, segs, &cb, &nseg, 0, c)
		pc := [8]u32{b.yg, b.ysh, b.sel, cnt, b.r, b.lo + 256, QX_LO_LD, 0}
		core.cmd_dispatch(cb, c, b.combine, QX_E / 256, n, 1, pc[:])
		core.cmd_barrier(cb)
		if m.fw.loaded && il < m.n_layer {
			core.freeweights_apply(&m.fw, cb, c, il, b.r, QX_E, n * QX_HC)
		}
	}
	if b.nl == m.n_layer do qx_record_batch_head(m, cb, n, all_logits)
	region := vk.BufferCopy{srcOffset = vk.DeviceSize(b.cnt) * 4, dstOffset = vk.DeviceSize(b.io_cnt) * 4, size = vk.DeviceSize(m.n_moe * 512 * 4)}
	vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE, .SHADER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER, .COMPUTE_SHADER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	core.cmd_end(cb)
}

// The trunk's head: the last row's logits (decode head), or every row's.
@(private = "file")
qx_record_batch_head :: proc(m: ^QxModel, cb: vk.CommandBuffer, n: u32, all_logits: bool) {
	c := m.ctx
	b := &m.pf
	a := &m.act
	if !all_logits {
		// the last token's streams through the decode head
		// (and into hbuf row 0: the MTP block's first draft pairs it with the next token)
		regions := [2]vk.BufferCopy{{srcOffset = vk.DeviceSize(b.r + (n - 1) * 8192) * 4, dstOffset = vk.DeviceSize(a.r) * 4, size = 8192 * 4}, {srcOffset = vk.DeviceSize(b.r + (n - 1) * 8192) * 4, dstOffset = vk.DeviceSize(a.hbuf) * 4, size = 8192 * 4}}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.acts.buf, 2, &regions[0])
		core.cmd_barrier(cb)
		qx_record_head(m, cb)
	} else {
		pp := [5]u32{b.r, m.hc_head_norm, b.xn, b.xnh * 2, core.f32w(m.eps)}
		core.cmd_dispatch(cb, c, b.hc_pre, QX_HC, n, 1, pp[:])
		core.cmd_barrier(cb)
		pf_gemm(m, cb, m.hc_head_down, 1, n, b.xnh * 2, 8192, b.loh * 2, 256, 1.0 / QX_HC, 256)
		pf_gemm(m, cb, m.hc_head_up, 0, n, b.loh * 2, 256, b.gate, 8192)
		pm := [4]u32{b.xn, b.gate, b.mixh * 2, 0}
		core.cmd_dispatch(cb, c, b.hc_mix, QX_E / 256, n, 1, pm[:])
		core.cmd_barrier(cb)
		nv := u32(m.n_vocab)
		for r0: u32 = 0; r0 < n; r0 += QX_LM_ROWS {
			rows := min(QX_LM_ROWS, n - r0)
			pf_gemm(m, cb, m.output, 0, rows, b.mixh * 2 + r0 * QX_E, QX_E, b.lm, nv)
			region := vk.BufferCopy{srcOffset = vk.DeviceSize(b.lm) * 4, dstOffset = vk.DeviceSize(r0) * vk.DeviceSize(nv) * 4, size = vk.DeviceSize(rows) * vk.DeviceSize(nv) * 4}
			vk.CmdCopyBuffer(cb, m.acts.buf, b.all_out.buf, 1, &region)
			core.cmd_barrier(cb)
		}
	}
}

// Prefill `toks` at m.pos. Returns the last token's logits, or (all_logits) every token's logits, row-major.
qx_prefill :: proc(m: ^QxModel, toks: []i32, all_logits := false) -> []f32 {
	b := &m.pf
	ctx := m.ctx
	assert(int(m.pos) + len(toks) <= int(m.n_ctx), "prompt exceeds the context")
	nv := m.n_vocab
	if all_logits && b.all_out.buf == 0 do b.all_out = core.buffer_create(ctx, int(b.ub) * nv * 4, .Host)
	qx_flush(m)
	// background cache swaps must not write into lent slots: publish any in flight, start none until the end
	if m.xfer_busy {
		_ = vk.WaitForFences(ctx.device, 1, &m.xfer_fence, true, 10_000_000_000)
		qx_cache_update(m, false)
	}
	b.nl = m.n_moe > m.n_layer && !all_logits ? m.n_moe : m.n_layer
	qx_pf_plan(m)
	if !all_logits && !qx_pf_worth(m, len(toks)) {
		if m.n_moe == m.n_layer {
			logits: []f32
			for t in toks do logits = qx_decode(m, t)
			return logits
		}
		// QX_TMAX-token steps, the MTP block over each step's rows (pairs row q with token q + 1: fills its KV);
		// the last token alone, so hbuf row 0 holds its h for the first draft
		logits: []f32
		i := 0
		for i < len(toks) {
			T := min(QX_TMAX, len(toks) - 1 - i)
			if T == 0 do T = 1
			p0 := m.pos
			L := qx_step(m, toks[i:][:T])
			qx_accept(m, T, T)
			logits = L[(T - 1) * nv:][:nv]
			if n := min(T, len(toks) - 1 - i); n > 0 do _ = qx_mtp(m, toks[i + 1:][:n], p0 + 1, false)
			i += T
		}
		return logits
	}
	out: [dynamic]f32
	if all_logits do reserve(&out, len(toks) * nv)
	io := ([^]u32)(m.io.mapped)
	inp := ([^]f32)(b.inbuf.mapped)
	for start := 0; start < len(toks); start += int(b.ub) {
		n := u32(min(int(b.ub), len(toks) - start))
		{
			// start reading every cold table row of the ubatch at once, then dequantise
			h0 := len(m.hist)
			for i in 0 ..< int(n) {qx_prefetch_inputs(m, toks[start + i]); append(&m.hist, toks[start + i])}
			resize(&m.hist, h0)
		}
		for i in 0 ..< int(n) {
			t := toks[start + i]
			qx_inputs(m, t, inp[i * 4096:], inp[i * 4096 + QX_E:])
			append(&m.hist, t)
		}
		// the next token's embedding (the MTP block's last row; unknown after the prompt: that row's KV is rewritten
		// by the first draft)
		if b.nl > m.n_layer && start + int(n) < len(toks) do qx_emb_row(m, toks[start + int(n)], inp[int(n) * 4096:])
		p := m.params.mapped
		(cast(^u32)&p[0])^ = m.pos
		(cast(^u32)&p[4])^ = n
		(cast(^u32)&p[8])^ = m.pos + n
		segs := make([dynamic]QxSeg, context.temp_allocator)
		qx_record_batch(m, n, all_logits, &segs)
		qx_pf_submit(m, segs[:])
		m.pos += n
		if os.get_env("GOJO_PF_STATS", context.temp_allocator) != "" {
			nonres, used, ub_bytes, used_bytes := 0, 0, 0, 0
			for il in 0 ..< m.n_layer do for e in 0 ..< QX_NE {
				if pf_resident(m, il * QX_NE + e) do continue
				nonres += 1
				ub_bytes += m.layers[il].rec
				if io[int(b.io_cnt) + il * 512 + e] > 0 {used += 1; used_bytes += m.layers[il].rec}
			}
			fmt.eprintfln("ubatch %d tok: %d/%d non-resident experts used (%.1f / %.1f GB)", n, used, nonres, f64(used_bytes) / 1e9, f64(ub_bytes) / 1e9)
		}
		for il in 0 ..< b.nl do for e in 0 ..< QX_NE {
			cn := io[int(b.io_cnt) + il * 512 + e]
			w := il * QX_NE + e
			m.counts[w] += u64(cn)
			m.lookups += u64(cn)
			if m.tbl[w] != 0 do m.hits += u64(cn)
			if m.adapt do m.score[w] += f32(cn)
		}
		if all_logits do append(&out, ..([^]f32)(b.all_out.mapped)[:int(n) * nv])
		if core.prof.enabled && os.get_env("GOJO_PROF_PF", context.temp_allocator) != "" do qx_prof_report(m)
	}
	if core.prof.enabled do qx_record_step(m, m.step_cb[max(m.prof_t, 1)], max(m.prof_t, 1))
	qx_ring_restore(m)
	qx_cache_update(m)
	if all_logits do return out[:]
	return ([^]f32)(m.io.mapped)[:nv]
}

_ :: mem
_ :: time

// Submit one ubatch: the layers' staging copies on the transfer queue, the compute segments on the compute queue,
// ordered by the two timelines; wait for the last segment.
@(private = "file")
qx_pf_submit :: proc(m: ^QxModel, segs: []QxSeg) {
	b := &m.pf
	ctx := m.ctx
	nl := b.nl
	tsis := make([]vk.SubmitInfo, nl, context.temp_allocator)
	ttis := make([]vk.TimelineSemaphoreSubmitInfo, nl, context.temp_allocator)
	twv := make([]u64, nl, context.temp_allocator)
	tsv := make([]u64, nl, context.temp_allocator)
	tstage := make([]vk.PipelineStageFlags, nl, context.temp_allocator)
	nt := 0
	for li in 0 ..< nl {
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
	if r == .SUCCESS do r = vk.WaitForFences(ctx.device, 1, &ctx.fence, true, 120_000_000_000)
	if r != .SUCCESS {fmt.eprintln("prefill submission failed:", r); os.exit(1)}
	_ = vk.ResetFences(ctx.device, 1, &ctx.fence)
	b.cval += u64(nl)
	b.tval += u64(nl)
}

QX_PF_MIN := -1 // >= 0: prompts shorter than this are decoded token by token; -1: decide from measured rates
QX_PF_TOK_S :: 1.0 / 2500 // batched compute per token (s), a rough floor

// Batched prefill moves every layer's non-resident experts once per ubatch (staged by the copy engine, the overflow
// zero-copy at about half the rate); decode costs one step per token. Pick the cheaper (needs qx_pf_plan first).
@(private = "file")
qx_pf_worth :: proc(m: ^QxModel, n: int) -> bool {
	if v := os.get_env("GOJO_PF_MIN", context.temp_allocator); v != "" do QX_PF_MIN = core.atoi(v)
	if QX_PF_MIN >= 0 do return n >= QX_PF_MIN
	b := &m.pf
	bytes := 0.0
	for il in 0 ..< m.n_layer {
		nonres := 0
		for e in 0 ..< QX_NE do if !pf_resident(m, il * QX_NE + e) do nonres += 1
		if b.pull {
			// a ubatch uses ~60% of the non-resident experts, at most 8 per token
			bytes += f64(min(f64(nonres) * 0.6, f64(n * 8)) * f64(m.layers[il].rec))
		} else {
			over := nonres - b.ring_n[il]
			bytes += f64((b.ring_n[il] + 2 * over) * m.layers[il].rec)
		}
	}
	bw := m.xfer_bw > 0 ? m.xfer_bw : 7e9
	n_ub := (n + int(b.ub) - 1) / int(b.ub)
	est_b := f64(n_ub) * bytes / bw + f64(n) * QX_PF_TOK_S
	est_d := f64(n) * (m.step_s > 0 ? m.step_s : 0.017)
	return est_b < est_d
}

qwen4exp_verify_eval :: proc(ctx: ^core.VkCtx, a: core.Args, prompt, ref_toks: []i32, ref_logits: []f32, V: int) -> (r: core.VerifyResult) {
	m: QxModel
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : max(len(prompt) + len(ref_toks) + 16, 512))
	if !qx_load(&m, ctx, a.model, n_ctx, a.cache_mib, a.threads, qx_ubatch(a), false) do return
	logits := qx_prefill(&m, prompt, false)
	sum_kl, max_kl: f64 = 0, 0
	same := 0
	kl0, st0 := core.kl_divergence_logits(ref_logits[:V], logits[:V])
	sum_kl += kl0; max_kl = max(max_kl, kl0)
	if st0 do same += 1
	t0 := time.tick_now()
	for i in 1 ..< len(ref_toks) {
		logits = qx_decode(&m, ref_toks[i - 1])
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

cmd_qx_serve :: proc(ctx: ^core.VkCtx, a: core.Args) {
	tok: core.Tokenizer
	if !core.tokenizer_load(&tok, a.model) do return
	m: QxModel
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : 4096)
	if !qx_load(&m, ctx, a.model, n_ctx, a.cache_mib, a.threads, qx_ubatch(a), false) do return
	be := core.ServeBackend{
		userdata = &m,
		reset    = proc(ud: rawptr) {qx_reset((^QxModel)(ud))},
		prefill  = proc(ud: rawptr, toks: []i32) -> i32 {return i32(slice.max_index(qx_prefill((^QxModel)(ud), toks, false)))},
		decode   = proc(ud: rawptr, id: i32) -> i32 {return i32(slice.max_index(qx_decode((^QxModel)(ud), id)))},
	}
	core.serve_run(&tok, be, a.model, a.host, a.port, int(n_ctx), a.alias)
}
