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

import "base:intrinsics"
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
	qx_cpu_la_init :: proc(tbl_gpu: [^]u64) ---
	qx_cpu_la_reset :: proc() ---
	qx_cpu_la_post :: proc(l, n: u32, ids: [^]u32, addrs: [^]u64) -> i32 ---
	qx_cpu_la_state :: proc(l: u32) -> u32 ---
	qx_layout_c :: proc(t: u32, nb: u32, off: u32, m: ^Qx_Fields) -> u32 ---
	qx_repack_c :: proc(t: u32, src: [^]u8, nb: u32, base: [^]u8, m: ^Qx_Fields) ---
	qx_dequant_row :: proc(t: u32, src: [^]u8, y: [^]f32, n: i32) ---
	qx_native_bytes_c :: proc(t: u32) -> u32 ---
	qx_is_raw_c :: proc(t: u32) -> u32 ---
	qx_iq1m_to_q4_0_c :: proc(src: [^]u8, dst: [^]u8, n_blocks: u32) ---
	qx_copy_iq_grids_c :: proc(dst: [^]u32) ---
	qx_copy_nc_grids_c :: proc(dst: [^]u32) ---
}

// Model dimensions, set from the GGUF by qx_set_dims before anything is sized (defaults: Qwen4-35B-A3B).
// Qwen3.8-Flash-Next: E 2560, NE 512, TOPK 10, FE 640, HCLR 320, NH 24, NV 48, PLED 160, 48 layers.
QX_E: int = 2048 // embedding width
QX_HC :: 4 // hyper-connection streams
QX_NE: int = 256 // routed experts
QX_TOPK: int = 8 // experts per token
QX_FE: int = 512 // expert FFN width
QX_HCLR: int = 256 // hyper-connection low rank
QX_NH: int = 16 // attention query heads (head dim 256)
QX_NKV: int = 2 // attention KV heads
QX_NV: int = 32 // GDN value heads (head dim 128)
QX_NK: int = 16 // GDN key heads (head dim 128)
QX_PLED: int = 128 // PLE head width (E / 16 heads)
QX_SEL: int = 320 // router record (f32 units): 32 + NE + 1 rounded up to 32, see shaders/qwen4exp_common.glsl
QX_MB: int = 2112 // mailbox record stride (u32 units): header 32 + E
QX_P_EMB :: 1024 // u32 index of the embedding row (E f32); token t's rows (emb, PLE) at + t * 2E
QX_P_PLE: int = 3072 // u32 index of the PLE row of token 0
QX_PEND_GDN: int = 8256 // GDN commit inputs per token (k per value head, v, ba)
QX_LO_LD: int = 272 // row stride of the hyper-connection low-rank output (HCLR bottleneck + 4 inject)
QX_SEL_LD: int = 28 // prefill per-token routing record: ids, weights, rows, shared gate
QX_RLOG_LD: int = 272 // row stride of the prefill router logits (NE experts + the shared gate)
QX_ATT_SPLITS :: 16
QX_E_MAX :: 4096
QX_NE_MAX :: 512
QX_GRID_BYTE :: 1 << 17 // params: the IQ lookup grids (17.4 KiB), after the embedding rows
QX_TBL_BYTE :: 1 << 18 // params: the expert address tables
QX_NL_MAX :: 64 // trunk layers + the MTP block
QX_RESP_BYTE :: QX_TBL_BYTE + QX_NL_MAX * QX_NE_MAX * 8
QX_T_Q8_0X :: 43 // expert type code for raw GGML Q8_0 blocks (cpu/qwen4exp_kern.h QX_Q8_0X, shaders/qwen4exp_gsq.glsl)
QX_MV_NMAX :: 5 // widest dense matvec specialisation
QX_HC_NMAX :: 5 // widest hc_di / hc_up_mix specialisation (more tokens: several dispatches; NT 8 breaks RADV's compiler)
QX_TMAX :: 8 // tokens per decode step (spec decode: the sampled token + up to 7 drafts; DFlash 2 block size)

qx_set_dims :: proc(e, ne, topk, fe, hclr, nh, nkv, nv, nk: int) {
	QX_E, QX_NE, QX_TOPK, QX_FE, QX_HCLR = e, ne, topk, fe, hclr
	QX_NH, QX_NKV, QX_NV, QX_NK = nh, nkv, nv, nk
	QX_PLED = e / 16
	QX_SEL = (32 + ne + 1 + 31) / 32 * 32
	QX_MB = 32 + e
	QX_P_PLE = QX_P_EMB + e
	QX_PEND_GDN = 2 * nv * 128 + 2 * nv
	QX_LO_LD = (hclr + QX_HC + 15) / 16 * 16
	QX_SEL_LD = (3 * topk + 4) / 4 * 4
	QX_RLOG_LD = (ne + 1 + 15) / 16 * 16
}

// Spec constants shared by every qwen4exp shader (ids 32.., see shaders/qwen4exp_common.glsl).
qx_pipe :: proc(ctx: ^core.VkCtx, name: string, spv: []u8, spec: []u32 = nil, sg: u32 = 32) -> core.Pipeline {
	s: [43]u32
	assert(len(spec) <= 32)
	copy(s[:], spec)
	s[32], s[33], s[34], s[35], s[36] = u32(QX_E), QX_HC, u32(QX_NE), u32(QX_TOPK), u32(QX_FE)
	s[37], s[38], s[39], s[40], s[41], s[42] = u32(QX_HCLR), u32(QX_NH), u32(QX_NKV), u32(QX_NV), u32(QX_NK), u32(QX_PLED)
	return core.pipeline_create(ctx, name, spv, s[:], sg)
}

// A weight matrix as qx_mv sees it.
QMat :: struct {
	addr:       u64,
	type:       u32,
	K, N:       u32,
	a, b, c, d: u32,
	lora:       i32, // != 0: runtime LoRA slices of this projection (index - 1 into QxModel.lora_mats)
}

// One adapter tensor pair applied to rows [n_off, n_off + pair.N) of a (possibly fused) projection.
QxLoraSlot :: struct {
	pair:  ^core.LoraPair,
	n_off: u32,
}
QxLoraPart :: struct {
	name:  string, // GGUF base tensor name below blk.<il>.
	n_off: u32,
	n:     u32,
}

QxLayer :: struct {
	is_attn, is_ple:                  bool,
	vram:                             bool, // experts live permanently in VRAM (the sidecar MTP block): no pinned copy, no cache slots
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
	rot, rot_b, xnr, mixedr, attn_outr:                                      u32, // Elastic: RHT256-rotated copies of a matrix input (two slots; the fallback for big inputs) and of xn
	ple_in, ple_key, ple_val, moe_h, sh_h, ypart, ysh, logits:             u32,
	mtp_in:                                                                 u32, // [4][4096] eh_proj inputs
	lora_tmp, lora_pre:                                                     u32, // --lora: stage-1 scratch; unfused shared gate | up pre-activations (0 without --lora)
	tap:                                                                    u32, // DFlash 2 hidden-state taps [tap_rows][n_tap * E] (0 when off)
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
	la_addr: [dynamic]u64, // lookahead slots (la_sets x la_k), outside addr/owner: the cache planner and the ring never see them
	la_buf: core.Buffer,
}

// Strata-style cross-layer expert lookahead (decode, one token): while layer L's experts run, the host predicts which
// non-resident experts layer L + 1 will route to (online layer-to-layer co-activation counts), copies them over the
// transfer queue into reserved VRAM slots, and the CPU workers publish their addresses just before answering layer L
// (see cpu/qwen4exp_cpu.c). Reverted after the step. GOJO_LOOKAHEAD=0 turns it off.
QX_LA_NCB :: 8 // copy command buffers in flight
QX_LA_MAXK :: 16
LaBatch :: struct {
	layer, n: int,
	ids:      [QX_LA_MAXK]u32,
	addrs:    [QX_LA_MAXK]u64,
	value:    u64, // la_sem value that signals the copy done
	posted:   bool,
}

QxModel :: struct {
	ctx:          ^core.VkCtx,
	g1:           core.GGUF_File,
	gx:           [dynamic]core.GGUF_File, // shards 2.. (PLE table, and layers when split)
	n_layer:      int,
	n_moe:        int, // layers with experts: the trunk, then the MTP block if loaded
	layers:       []QxLayer,
	nx:           struct {eh_proj, head_down, head_up: QMat, enorm, hnorm, head_norm: u32},
	fs:           u32, // token frame stride (f32 units): token t's decode activations at offset + t * fs
	pend:         u32, // tokens of the last step not yet committed to the recurrent state
	prof_t:       u32, // GOJO_PROF_T: the step size profiled (0: 1)
	tap_after:    [dynamic]int, // DFlash 2: tap k = the 4-stream mean after layer tap_after[k] (empty: no taps recorded)
	tap_rows:     u32,          // capacity of the tap rows (prefill ubatch rows, at least QX_TMAX)
	tap_mode:     u32,          // 0: mean of the streams, 1: stream 0, 2: sum
	df:           ^QxDF2,       // loaded DFlash 2 drafter (nil: none)
	lora:         ^core.LoraSet, // --lora adapters (nil: none; every LoRA branch is skipped)
	lora_mats:    [dynamic][]QxLoraSlot,
	reserve:      int,          // VRAM bytes the auto expert-cache budget leaves free (the DFlash 2 drafter)
	draft_vocab:  u32, // MTP draft head rows (GOJO_DRAFT_VOCAB; default the whole vocabulary)
	step_cb:      [QX_TMAX + 1]vk.CommandBuffer, // trunk step of T tokens (0: commit only)
	mtp_cb:       [QX_TMAX + 1]vk.CommandBuffer, // MTP block over T trunk rows (catch-up + first draft)
	chain_cb:     vk.CommandBuffer,              // MTP block on its own last output (further drafts)
	tok_embd:     ^core.GGUF_Tensor,
	ple_tbl:      ^core.GGUF_Tensor,
	hc_head_norm: u32,
	hc_head_down, hc_head_up, output: QMat,
	n_vocab:      int,
	eq:           bool, // Magnitude Elastic weights (RHT256 basis): token-by-token prefill, rotated matrix inputs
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
	snap:      core.SnapBuf, // serve prefix checkpoint: committed conv / GDN / PLE-history state
	snap_hist: [dynamic]i32, // m.hist at the checkpoint (feeds the PLE n-gram hash)
	act:          QxAct,
	pipes:        map[u64]core.Pipeline,
	sh:           struct {hc_pre, hc_mix, hc_post, embed, gdn_conv, gdn, attn, attn_comb, router, moe_comb, ple, mtp_in, rht: core.Pipeline, hc_di, hc_up_mix: [QX_TMAX + 1]core.Pipeline, tap: core.Pipeline},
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
	la_on, la_active: bool,
	la_k, la_sets: int,
	la_min:       f32, // least predicted probability worth a copy
	la_sem:       vk.Semaphore,
	la_cb:        [QX_LA_NCB]vk.CommandBuffer,
	la_cb_val:    [QX_LA_NCB]u64,
	la_val:       u64, // last submitted copy value
	la_nsub:      int,
	la_next:      int, // next layer whose request the host has not looked at yet
	la_batches:   [dynamic]LaBatch,
	la_trans:     []f32, // [layer][a][b]: decayed count of expert b at layer + 1 given a at layer
	la_cnt:       []f32, // [layer][a]: decayed count of a
	la_p:         []f32,
	la_inc:       f32,
	la_prefetched, la_hits, la_late, la_skipped, la_pred: u64,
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
	emb_cb:       vk.CommandBuffer, // serve /v1/embeddings: lazily recorded T = 1 step that dumps the streams after every layer into `dbg`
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
	for &g in m.gx do if t, ok := &g.tensors[name]; ok do return t
	fmt.panicf("missing tensor %s", name)
}

@(private = "file")
qn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}

// optional tensor lookup (the Elastic companion scales)
qt_find :: proc(m: ^QxModel, name: string) -> (^core.GGUF_Tensor, bool) {
	if t, ok := &m.g1.tensors[name]; ok do return t, true
	for &g in m.gx do if t, ok := &g.tensors[name]; ok do return t, true
	return nil, false
}

// the model qx_load is loading (p_mat reads the Elastic companion scales through it)
qx_loading: rawptr

// A tensor the converter may have merged ([a | b] rows): the merged tensor if the file has it, else the parts in order
// (llama.cpp's create_merged).
@(private = "file")
qt_merged :: proc(m: ^QxModel, il: int, merged: string, parts: ..string) -> []^core.GGUF_Tensor {
	has :: proc(m: ^QxModel, name: string) -> bool {
		if name in m.g1.tensors do return true
		for &g in m.gx do if name in g.tensors do return true
		return false
	}
	out := make([dynamic]^core.GGUF_Tensor, context.temp_allocator)
	if has(m, qn(il, merged)) {
		append(&out, qt(m, qn(il, merged)))
	} else do for part in parts do append(&out, qt(m, qn(il, part)))
	return out[:]
}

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
	case .Q4_0, .Q2_K, .Q3_K, .IQ4_NL, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S, .Q2_0, .MXFP4: return true
	}
	return false
}

// types qx_dequant_row (cpu/qwen4exp_cpu.c) can turn into f32: token embedding / PLE rows, requantisation
@(private = "file")
qx_deq_type_ok :: proc(t: core.GGML_Type) -> bool {
	#partial switch t {
	case .F32, .F16, .BF16, .Q4_0, .Q4_1, .Q5_0, .Q5_1, .Q8_0, .Q2_K, .Q3_K, .Q4_K, .Q5_K, .Q6_K, .IQ4_NL, .IQ4_XS, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S, .Q2_0: return true
	}
	return false
}

// types a dense matrix can keep as stored (anything else is requantised to Q8_0 by p_mat)
@(private = "file")
qx_dense_native :: proc(t: core.GGML_Type) -> bool {
	#partial switch t {
	case .BF16, .Q8_0, .Q4_K, .Q5_K, .Q6_K, .IQ4_XS, .Elastic1, .Elastic2, .Elastic3, .Elastic4, .Elastic6, .Elastic8: return true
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
	case .Elastic1, .Elastic2, .Elastic3, .Elastic4, .Elastic6, .Elastic8:
		// Magnitude Elastic: repacked blocks (qwen4exp_eq.odin) at a, one F32 factor per row (tensor scale * row scale) at b
		code := eq_type_code(ts[0].type)
		m.type = code
		bb := eq_block_bytes(code)
		nb := K / 256
		wbytes := N * nb * bb
		rs_off := core.align_up(wbytes, 16)
		o := core.pk_alloc(p, rs_off + N * 4)
		m.addr = base + u64(o)
		m.a = 0
		m.b = u32(rs_off)
		if !dry {
			row0 := 0
			for t in ts {
				rows := int(t.dims[1])
				_, sbytes := core.ggml_block_size(t.type)
				CH :: 8192
				for r0 := 0; r0 < rows; r0 += CH {
					nr := min(CH, rows - r0)
					dst := core.uploader_alloc(p.ctx, &p.up, p.dst, o + (row0 + r0) * nb * bb, nr * nb * bb)
					eq_repack(t.type, t.data[r0 * nb * sbytes:][:nr * nb * sbytes], dst, nr * nb)
				}
				f := eq_factors((^QxModel)(qx_loading), t, 1, rows)
				defer delete(f)
				for r0 := 0; r0 < rows; r0 += 1 << 20 {
					nr := min(1 << 20, rows - r0)
					dst := core.uploader_alloc(p.ctx, &p.up, p.dst, o + rs_off + (row0 + r0) * 4, nr * 4)
					copy(dst, mem.slice_to_bytes(f[r0:][:nr]))
				}
				row0 += rows
			}
		}
	case .Q4_0, .Q2_K, .Q3_K, .IQ4_NL, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S, .Q2_0, .MXFP4:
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

// expert types with their own layout (Elastic + F32 row factors, raw MXFP4 blocks), always resident in VRAM
qx_ex_custom :: proc(t: core.GGML_Type) -> bool {return core.elastic_planes(t) > 0 || t == .MXFP4}

// one expert's matrix (nrows x K) in the record: blocks at f.qs, Elastic row factors (F32) at f.qh; returns the next offset
qx_ex_layout :: proc(t: core.GGML_Type, code: u32, nrows, K: int, off: u32, f: ^Qx_Fields) -> u32 {
	o := u32(core.align_up(int(off), 256))
	f^ = {}
	f.qs = o
	if core.elastic_planes(t) > 0 {
		wb := core.align_up(eq_rows_bytes(code, nrows, K), 16)
		f.qh = o + u32(wb)
		return f.qh + u32(nrows * 4)
	}
	return o + u32(nrows * K / 32 * 17) // MXFP4: raw GGUF blocks
}

qx_ex_pack :: proc(t: ^core.GGUF_Tensor, e, nrows, K: int, rec: [^]u8, f: ^Qx_Fields, fac: []f32) {
	if core.elastic_planes(t.type) > 0 {
		eq_pack_expert(t, e, nrows, K, rec[f.qs:][:eq_rows_bytes(eq_type_code(t.type), nrows, K)])
		mem.copy(&rec[f.qh], &fac[e * nrows], nrows * 4)
	} else {
		n := nrows * K / 32 * 17
		mem.copy(&rec[f.qs], raw_data(t.data[e * n:]), n)
	}
}

@(private = "file")
qx_load_dense :: proc(m: ^QxModel, p: ^core.Packer, base: u64, dry: bool) {
	// the IQ2/IQ3 lookup grids go first (byte 0 of the weights): cached VRAM, read by shaders/qwen4exp_gsq.glsl via w_u32
	grids: [QX_EQ_LUT_WORD + 1024]u32
	qx_copy_iq_grids_c(raw_data(grids[:]))
	for i in 0 ..< 1024 do grids[QX_EQ_LUT_WORD + i] = core.ELASTIC_OFF8[i] // Elastic SignSwap trellis LUT, after the IQ grids
	g_off := p_raw(p, mem.slice_to_bytes(grids[:]), dry)
	assert(g_off == 0)
	for il in 0 ..< m.n_moe {
		L := &m.layers[il]
		T :: proc(m: ^QxModel, il: int, s: string) -> ^core.GGUF_Tensor {return qt(m, qn(il, s))}
		L.hc_attn_norm = p_f32(p, T(m, il, "hc_attn_norm.weight"), dry)
		L.hc_ffn_norm = p_f32(p, T(m, il, "hc_ffn_norm.weight"), dry)
		L.hc_attn_di = p_mat(p, base, qt_merged(m, il, "hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight"), dry)
		L.hc_attn_up = p_mat(p, base, {T(m, il, "hc_attn_up.weight")}, dry)
		L.hc_ffn_di = p_mat(p, base, qt_merged(m, il, "hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight"), dry)
		L.hc_ffn_up = p_mat(p, base, {T(m, il, "hc_ffn_up.weight")}, dry)
		if L.is_attn {
			L.qkv = p_mat(p, base, {T(m, il, "attn_q.weight"), T(m, il, "attn_k.weight"), T(m, il, "attn_v.weight")}, dry)
			L.wo = p_mat(p, base, {T(m, il, "attn_output.weight")}, dry)
			L.q_norm = p_f32(p, T(m, il, "attn_q_norm.weight"), dry)
			L.k_norm = p_f32(p, T(m, il, "attn_k_norm.weight"), dry)
		} else {
			L.qkvz = p_mat(p, base, qt_merged(m, il, "attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight"), dry)
			L.ba = p_mat(p, base, qt_merged(m, il, "ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight"), dry)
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
			if ct.type == .F16 {
				L.ple_conv = u32(p_raw(p, ct.data, dry) / 2)
			} else {
				n := ct.type == .F32 ? len(ct.data) / 4 : len(ct.data) / 2
				o := core.pk_alloc(p, n * 2)
				if !dry {
					dst := ([^]f16)(raw_data(core.uploader_alloc(p.ctx, &p.up, p.dst, o, n * 2)))
					#partial switch ct.type {
					case .F32:
						src := ([^]f32)(raw_data(ct.data))
						for i in 0 ..< n do dst[i] = f16(src[i])
					case .BF16:
						src := ([^]u16)(raw_data(ct.data))
						for i in 0 ..< n do dst[i] = f16(transmute(f32)(u32(src[i]) << 16))
					case:
						assert(false, fmt.tprintf("unsupported ple_conv1d type %v", ct.type))
					}
				}
				L.ple_conv = u32(o / 2)
			}
		}
		L.router = p_f32(p, T(m, il, "ffn_gate_inp.weight"), dry)
		L.shexp_g = p_f32(p, T(m, il, "ffn_gate_inp_shexp.weight"), dry)
		{
			rt, st := T(m, il, "ffn_gate_inp.weight"), T(m, il, "ffn_gate_inp_shexp.weight")
			o := core.pk_alloc(p, (QX_NE + 1) * QX_E * 2)
			L.router16 = QMat{addr = base + u64(o), type = 1, K = u32(QX_E), N = u32(QX_NE + 1)}
			if !dry {
				dst := ([^]f16)(raw_data(core.uploader_alloc(p.ctx, &p.up, p.dst, o, (QX_NE + 1) * QX_E * 2)))
				src := ([^]f32)(raw_data(rt.data))
				for i in 0 ..< QX_NE * QX_E do dst[i] = f16(src[i])
				src2 := ([^]f32)(raw_data(st.data))
				for i in 0 ..< QX_E do dst[QX_NE * QX_E + i] = f16(src2[i])
			}
		}
		L.sh_gu = p_mat(p, base, {T(m, il, "ffn_gate_shexp.weight"), T(m, il, "ffn_up_shexp.weight")}, dry)
		L.sh_down = p_mat(p, base, {T(m, il, "ffn_down_shexp.weight")}, dry)
		if !dry do core.uploader_flush(m.ctx, &p.up)
	}
	m.hc_head_norm = p_f32(p, qt(m, "output_hc_norm.weight"), dry)
	m.hc_head_down = p_mat(p, base, {qt(m, "output_hc_down.weight")}, dry)
	m.hc_head_up = p_mat(p, base, {qt(m, "output_hc_up.weight")}, dry)
	if m.n_moe > m.n_layer {
		// Pack MTP norms/matrices BEFORE m.output (~675 MiB) so every p_f32 offset stays below RADV's 4 GiB SSBO limit.
		N :: proc(m: ^QxModel, s: string) -> ^core.GGUF_Tensor {return qt(m, qn(m.n_layer, s))}
		m.nx.eh_proj = p_mat(p, base, {N(m, "nextn.eh_proj.weight")}, dry)
		m.nx.enorm = p_f32(p, N(m, "nextn.enorm.weight"), dry)
		m.nx.hnorm = p_f32(p, N(m, "nextn.hnorm.weight"), dry)
		m.nx.head_norm = p_f32(p, N(m, "nextn.hc_head_norm.weight"), dry)
		m.nx.head_down = p_mat(p, base, {N(m, "nextn.hc_head_down.weight")}, dry)
		m.nx.head_up = p_mat(p, base, {N(m, "nextn.hc_head_up.weight")}, dry)
	}
	m.output = p_mat(p, base, {qt(m, "output.weight")}, dry)
	core.freeweights_pack(&m.fw, p, dry)
	if !dry do core.uploader_flush(m.ctx, &p.up)
}

// ---------------------------------------------------------------- loading

// mtp: also load the MTP block (speculative decoding drafts; its experts share the cache, prefill fills its KV)
// mtp_path: a standalone MTP sidecar GGUF (-md) holding blk.<n_layer>.* when the main GGUF has no MTP block
qx_load :: proc(m: ^QxModel, ctx: ^core.VkCtx, path: string, n_ctx: u32, cache_mib: int, cpu_threads: int, ub: u32 = 512, mtp := false, mtp_path := "", taps: []int = nil) -> bool {
	m.ctx = ctx
	qx_loading = rawptr(m)
	ok: bool
	m.g1, ok = core.gguf_open(path)
	if !ok do return false
	g := &m.g1
	if g.kv["general.architecture"].(string) != "qwen4exp" do return qfail("not a qwen4exp model")
	// shards 2.. (the PLE table; the layers too when the file is split in three) next to shard 1
	if i := strings.index(path, "-00001-of-"); i >= 0 && len(path) >= i + 15 {
		n := core.atoi(path[i + 10:i + 15])
		for k in 2 ..= n {
			pk := fmt.tprintf("%s-%05d-of-%05d%s", path[:i], k, n, path[i + 15:])
			gk, okk := core.gguf_open(pk)
			if !okk do return false
			append(&m.gx, gk)
		}
	}
	A :: "qwen4exp."
	{
		// every dimension comes from the GGUF (Qwen4-35B-A3B and Qwen3.8-Flash-Next differ in all of them)
		U :: proc(g: ^core.GGUF_File, k: string) -> int {return int(core.gguf_u(g, fmt.tprintf("qwen4exp.%s", k)))}
		e, ne, topk, fe, hclr := U(g, "embedding_length"), U(g, "expert_count"), U(g, "expert_used_count"), U(g, "expert_feed_forward_length"), U(g, "hyper_connection.low_rank")
		nh, nkv, nv, nk := U(g, "attention.head_count"), U(g, "attention.head_count_kv"), U(g, "ssm.time_step_rank"), U(g, "ssm.group_count")
		if U(g, "hyper_connection.count") != QX_HC do return qfail("unexpected hyper-connection count")
		if U(g, "attention.key_length") != 256 || U(g, "attention.value_length") != 256 || U(g, "rope.dimension_count") != 64 do return qfail("unsupported attention head shape (need 256 / 256 / rope 64)")
		if U(g, "ssm.state_size") != 128 || U(g, "ssm.conv_kernel") != 4 || U(g, "ssm.inner_size") != nv * 128 do return qfail("unsupported GDN shape (need head dim 128, conv kernel 4)")
		if e % 256 != 0 || e > 3840 || ne > QX_NE_MAX || topk > 14 || fe % 64 != 0 || nh % nkv != 0 || nv % nk != 0 || hclr % 32 != 0 do return qfail("model shape out of range (E %d, NE %d, TOPK %d, FE %d)", e, ne, topk, fe)
		if kv, has := g.kv[A + "embedding_length_per_layer_input"]; has && int(core.gv_int(kv)) != e / 16 do return qfail("unexpected PLE head width")
		if U(g, "ple.ngram_size") != 3 || U(g, "ple.conv_kernel") != 4 do return qfail("unsupported PLE shape (need 3-gram, conv kernel 4)")
		qx_set_dims(e, ne, topk, fe, hclr, nh, nkv, nv, nk)
		fmt.eprintfln("qwen4exp: E %d, %d experts (top %d, FFN %d), HC rank %d, attention %d/%d heads, GDN %d/%d heads", e, ne, topk, fe, hclr, nh, nkv, nv, nk)
	}
	if len(core.lora_req) > 0 {
		m.lora = core.lora_open(core.lora_req[:], "qwen4exp")
		if m.lora == nil do return false
	}
	n_all := int(core.gguf_u(g, A + "block_count"))
	n_nextn := (A + "nextn_predict_layers") in g.kv ? int(core.gguf_u(g, A + "nextn_predict_layers")) : 0
	m.n_layer = n_all - n_nextn
	m.n_moe = m.n_layer + (mtp && n_nextn > 0 ? 1 : 0)
	sidecar := mtp_path != "" && n_nextn == 0
	if sidecar {
		// standalone sidecar: its tensors are looked up after the main model's, so only blk.<n_layer>.* come from it
		gm, okm := core.gguf_open(mtp_path)
		if !okm do return qfail("cannot open the MTP sidecar %s", mtp_path)
		if gm.kv["general.architecture"].(string) != "qwen4exp" do return qfail("MTP sidecar is not a qwen4exp GGUF")
		if int(core.gguf_u(&gm, A + "embedding_length")) != QX_E do return qfail("MTP sidecar embedding width differs from the main model")
		if int(core.gguf_u(&gm, A + "expert_count")) != QX_NE || int(core.gguf_u(&gm, A + "expert_feed_forward_length")) != QX_FE do return qfail("MTP sidecar expert shape differs from the main model")
		if !(qn(m.n_layer, "nextn.eh_proj.weight") in gm.tensors) do return qfail("MTP sidecar has no %s", qn(m.n_layer, "nextn.eh_proj.weight"))
		append(&m.gx, gm)
		m.n_moe = m.n_layer + 1
		fmt.eprintfln("MTP sidecar %s: block %d", mtp_path, m.n_layer)
	}
	if m.n_moe > QX_NL_MAX do return qfail("too many layers (%d)", m.n_moe)
	m.eps = f32(core.gguf_f(g, A + "attention.layer_norm_rms_epsilon"))
	m.rope_base = f32(core.gguf_f(g, A + "rope.freq_base"))
	ple_layers := core.gguf_arr(g, A + "ple.layers")
	m.layers = make([]QxLayer, m.n_moe)
	if (A + "attention.recurrent_layers") in g.kv {
		recr := core.gguf_arr(g, A + "attention.recurrent_layers")
		for il in 0 ..< m.n_layer do m.layers[il].is_attn = !recr[il].(bool)
	} else {
		interval := (A + "full_attention_interval") in g.kv ? int(core.gguf_u(g, A + "full_attention_interval")) : 4
		for il in 0 ..< m.n_layer do m.layers[il].is_attn = interval > 0 && ((il + 1) % interval == 0)
	}
	for il in 0 ..< m.n_layer {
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
	// PLE rows are E / 16 wide (128, 160), so only 32-element block types (IQ4_NL, Q4_0, Q5_0, Q8_0, ...) or plain floats can hold them
	if m.ple_tbl.dims[0] != u64(QX_PLED) || !qx_deq_type_ok(m.ple_tbl.type) do return qfail("unsupported PLE table (type %v, row %d)", m.ple_tbl.type, m.ple_tbl.dims[0])
	if be, _ := core.ggml_block_size(m.ple_tbl.type); QX_PLED % int(be) != 0 do return qfail("PLE table type %v cannot hold %d-wide rows", m.ple_tbl.type, QX_PLED)
	if !qx_deq_type_ok(m.tok_embd.type) do return qfail("unsupported token embedding type %v", m.tok_embd.type)
	if be, _ := core.ggml_block_size(m.tok_embd.type); QX_E % int(be) != 0 do return qfail("token embedding type %v does not divide %d", m.tok_embd.type, QX_E)
	m.n_vocab = int(m.tok_embd.dims[1])
	m.n_ctx = n_ctx
	core.freeweights_init(&m.fw, path, g, "qwen4exp", u32(QX_E), u32(m.n_layer))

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
	if m.lora != nil do qx_lora_attach_all(m)
	m.eq = qx_is_eq_code(m.output.type)
	if m.eq && QX_E != 2048 do return qfail("Elastic weights are only supported for E = 2048 (got %d)", QX_E)
	if m.eq do fmt.eprintln("Magnitude Elastic weights (RHT256 basis)")
	if qx_requant_n > 0 do fmt.eprintfln("note: %d dense matrices mix quantisations (or are F16/F32) and were requantised to Q8_0", qx_requant_n)

	// experts -> pinned host memory, one allocation per layer
	t1 := time.now()
	m.store = make([]core.Buffer, m.n_moe)
	m.exp_host = make([][^]u8, m.n_moe * QX_NE)
	m.tbl = make([]u64, m.n_moe * QX_NE)
	m.layers_c = make([]Qx_Layer_C, m.n_moe)
	total_exp, vram_exp := 0, 0
	for il in 0 ..< m.n_moe {
		L := &m.layers[il]
		gt := qt(m, qn(il, "ffn_gate_exps.weight"))
		ut := qt(m, qn(il, "ffn_up_exps.weight"))
		dt := qt(m, qn(il, "ffn_down_exps.weight"))
		if gt.dims[0] != u64(QX_E) || gt.dims[1] != u64(QX_FE) || ut.dims[0] != u64(QX_E) || ut.dims[1] != u64(QX_FE) || dt.dims[0] != u64(QX_FE) || dt.dims[1] != u64(QX_E) {
			return qfail("layer %d: unexpected expert tensor shape", il)
		}
		// GSQ-RCO allocates bit widths per tensor: gate, up and down may all differ (also from layer to layer)
		for t in ([]^core.GGUF_Tensor{gt, ut, dt}) {
			if t.type == .IQ1_M do continue
			if be, _ := core.ggml_block_size(t.type); int(t.dims[0]) % int(be) != 0 do return qfail("layer %d: expert tensor %s row %d is not a multiple of its %v block size %d", il, t.name, t.dims[0], t.type, be)
			if qx_ex_custom(t.type) do continue
			if !qx_deq_type_ok(t.type) || t.type == .F32 || t.type == .F16 || t.type == .BF16 || t.type == .Q4_1 || t.type == .Q5_0 || t.type == .Q5_1 {
				return qfail("layer %d: expert tensor %s has unsupported type %v", il, t.name, t.type)
			}
		}
		ex := &L.ex
		xt :: proc(t: core.GGML_Type) -> u32 {
			if t == .IQ1_M do return u32(core.GGML_Type.Q4_0)
			if t == .Q8_0 do return QX_T_Q8_0X // raw Q8_0 expert blocks (the MTP sidecar's experts); 8 is the dense Q8_0 layout
			if code := eq_type_code(t); code != 0 do return code // Elastic: repacked blocks + F32 row factors (qwen4exp_eq.odin)
			return u32(t)
		}
		ex.gu_t, ex.up_t, ex.dn_t = xt(gt.type), xt(ut.type), xt(dt.type)
		nb_gu := u32(QX_FE * QX_E / 256)
		nb_dn := u32(QX_E * QX_FE / 256)
		custom := qx_ex_custom(gt.type) || qx_ex_custom(ut.type) || qx_ex_custom(dt.type)
		off: u32
		if custom {
			// Elastic / MXFP4 experts (any mix): own layouts, always VRAM resident
			off = qx_ex_layout(gt.type, ex.gu_t, QX_FE, QX_E, 0, &ex.gate)
			off = qx_ex_layout(ut.type, ex.up_t, QX_FE, QX_E, off, &ex.up)
			off = qx_ex_layout(dt.type, ex.dn_t, QX_E, QX_FE, off, &ex.down)
		} else {
			off = qx_layout_c(ex.gu_t, nb_gu, 0, &ex.gate)
			off = qx_layout_c(ex.up_t, nb_gu, off, &ex.up)
			off = qx_layout_c(ex.dn_t, nb_dn, off, &ex.down)
		}
		L.rec = int(off)
		m.layers_c[il] = ex^
		// the sidecar's MTP block (Q8_0, ~2.5 GiB of experts) does not fit in the GTT next to the trunk's pinned experts
		// (the trunk alone fills ~99% of it): its experts sit in VRAM for good and every lookup hits
		L.vram = (sidecar && il == m.n_layer) || custom
		base: [^]u8
		up: core.Uploader
		if L.vram {
			m.store[il] = core.buffer_create(ctx, QX_NE * L.rec, .Device, true, true)
			core.uploader_init(ctx, &up, 64 << 20)
		} else {
			m.store[il] = core.buffer_create(ctx, QX_NE * L.rec, .Host, true, true)
			base = m.store[il].mapped
		}
		// bytes of one expert's slice of each tensor (32-element block types hold 8 blocks per 256 elements)
		gbytes := QX_FE * qx_row_bytes(gt.type, QX_E)
		ubytes := QX_FE * qx_row_bytes(ut.type, QX_E)
		dbytes := QX_E * qx_row_bytes(dt.type, QX_FE)
		qtmp: []u8
		if (gt.type == .IQ1_M || ut.type == .IQ1_M || dt.type == .IQ1_M) {
			qtmp = make([]u8, int(max(nb_gu, nb_dn)) * 144)
			fmt.eprintfln("note: layer %d requantising IQ1_M expert tensor(s) to Q4_0", il)
		}
		defer if len(qtmp) > 0 do delete(qtmp)
		fac: [3][]f32
		if custom {
			if core.elastic_planes(gt.type) > 0 do fac[0] = eq_factors(m, gt, QX_NE, QX_FE)
			if core.elastic_planes(ut.type) > 0 do fac[1] = eq_factors(m, ut, QX_NE, QX_FE)
			if core.elastic_planes(dt.type) > 0 do fac[2] = eq_factors(m, dt, QX_NE, QX_E)
		}
		defer for f in fac do if f != nil do delete(f)
		for e in 0 ..< QX_NE {
			rec := L.vram ? raw_data(core.uploader_alloc(ctx, &up, &m.store[il], e * L.rec, L.rec)) : base[e * L.rec:]
			if custom {
				qx_ex_pack(gt, e, QX_FE, QX_E, rec, &ex.gate, fac[0])
				qx_ex_pack(ut, e, QX_FE, QX_E, rec, &ex.up, fac[1])
				qx_ex_pack(dt, e, QX_E, QX_FE, rec, &ex.down, fac[2])
				continue
			}
			if gt.type == .IQ1_M {
				qx_iq1m_to_q4_0_c(raw_data(gt.data[e * gbytes:]), raw_data(qtmp), nb_gu)
				qx_repack_c(ex.gu_t, raw_data(qtmp), nb_gu, rec, &ex.gate)
			} else do qx_repack_c(ex.gu_t, raw_data(gt.data[e * gbytes:]), nb_gu, rec, &ex.gate)
			if ut.type == .IQ1_M {
				qx_iq1m_to_q4_0_c(raw_data(ut.data[e * ubytes:]), raw_data(qtmp), nb_gu)
				qx_repack_c(ex.up_t, raw_data(qtmp), nb_gu, rec, &ex.up)
			} else do qx_repack_c(ex.up_t, raw_data(ut.data[e * ubytes:]), nb_gu, rec, &ex.up)
			if dt.type == .IQ1_M {
				qx_iq1m_to_q4_0_c(raw_data(dt.data[e * dbytes:]), raw_data(qtmp), nb_dn)
				qx_repack_c(ex.dn_t, raw_data(qtmp), nb_dn, rec, &ex.down)
			} else do qx_repack_c(ex.dn_t, raw_data(dt.data[e * dbytes:]), nb_dn, rec, &ex.down)
			if !L.vram do m.exp_host[il * QX_NE + e] = rec
		}
		if L.vram {
			core.uploader_flush(ctx, &up)
			core.uploader_destroy(ctx, &up)
			sb := core.buffer_address(ctx, m.store[il])
			for e in 0 ..< QX_NE do m.tbl[il * QX_NE + e] = sb + u64(e * L.rec)
			vram_exp += QX_NE * L.rec
		} else do total_exp += QX_NE * L.rec
	}
	fmt.eprintfln("experts: %.1f MiB in pinned RAM (%.1fs)", f64(total_exp) / (1 << 20), time.duration_seconds(time.since(t1)))
	if vram_exp > 0 do fmt.eprintfln("MTP block experts: %.1f MiB resident in VRAM (always hit, no cache slots)", f64(vram_exp) / (1 << 20))

	// KV cache (f16): attention layers
	kvo: u32 = 0
	for &L in m.layers {
		if !L.is_attn do continue
		L.k_off = kvo; kvo += n_ctx * u32(QX_NKV) * 256
		L.v_off = kvo; kvo += n_ctx * u32(QX_NKV) * 256
	}
	m.kvbuf = core.buffer_create(ctx, int(max(kvo, 64)) * 2, .Device)

	// activations (f32 units): QX_TMAX token frames (per-token decode activations and router records), then state
	a := &m.act
	o: u32 = 0
	AL :: proc(o: ^u32, n: u32) -> u32 {r := o^; o^ += (n + 63) &~ 63; return r}
	E, HCE := u32(QX_E), u32(QX_HC * QX_E)
	a.r = AL(&o, HCE)
	a.xn = AL(&o, HCE)
	a.lo = AL(&o, u32(QX_HCLR + QX_HC))
	a.gate = AL(&o, HCE)
	a.mixed = AL(&o, E)
	// attention: q+gate per head, k, v; GDN: q, k, v and z, so the larger of the two
	gdn_v := u32(QX_NV * 128)
	gdn_ch := u32(2 * QX_NK * 128) + gdn_v
	a.qkvz = AL(&o, max(u32(QX_NH * 512 + 2 * QX_NKV * 256), gdn_ch + gdn_v))
	a.ba = AL(&o, u32(2 * QX_NV))
	a.cv = AL(&o, gdn_ch)
	a.gdn_out = AL(&o, gdn_v)
	a.part = AL(&o, u32(QX_NH * QX_ATT_SPLITS * 260))
	a.attn_out = AL(&o, u32(QX_NH * 256))
	a.blk_out = AL(&o, E)
	a.ple_in = AL(&o, E)
	a.ple_key = AL(&o, HCE)
	a.ple_val = AL(&o, E)
	a.moe_h = AL(&o, u32(QX_TOPK * QX_FE))
	a.sh_h = AL(&o, u32(QX_FE))
	a.ypart = AL(&o, u32(QX_TOPK) * E)
	a.ysh = AL(&o, E)
	a.logits = AL(&o, u32(m.n_vocab))
	a.mtp_in = AL(&o, QX_HC * 2 * E)
	a.rot = AL(&o, u32(QX_HC) * E) // Elastic: rotated copies of a matrix input (up to 8192), two slots, and of xn
	a.rot_b = AL(&o, u32(QX_HC) * E)
	a.xnr = AL(&o, u32(QX_HC) * E)
	a.mixedr = AL(&o, E) // the block input / attention output, rotated by hc_mix / attn_comb
	a.attn_outr = AL(&o, u32(QX_NH * 256))
	for &L in m.layers do L.sel_off = AL(&o, u32(QX_SEL))
	m.fs = o
	o = QX_TMAX * m.fs
	a.hbuf = AL(&o, QX_TMAX * HCE)
	a.mtph = AL(&o, HCE)
	a.hc_scr = AL(&o, u32(4 * QX_TMAX * (QX_HCLR + QX_HC) + 4 * 64 + 4))
	for &L in m.layers {
		if !L.is_attn {
			L.conv_state = AL(&o, gdn_ch * 3)
			L.gdn_state = AL(&o, u32(QX_NV) * 128 * 128)
			L.pend_conv = AL(&o, QX_TMAX * gdn_ch)
			L.pend_gdn = AL(&o, QX_TMAX * u32(QX_PEND_GDN))
		}
		if L.is_ple {
			L.ple_hist = AL(&o, HCE * 9)
			L.pend_ple = AL(&o, QX_TMAX * HCE)
		}
	}
	qx_batch_layout(m, &o, ub)
	if len(taps) > 0 {
		off := -1 // the drafter reads the layer INPUT (llama.cpp hc_stream_mean at the top of layer il) = output of layer il - 1
		if v := os.get_env("GOJO_DF2_TAP_OFF", context.temp_allocator); v != "" do off = core.atoi(v)
		if v := os.get_env("GOJO_DF2_TAP_MODE", context.temp_allocator); v != "" do m.tap_mode = u32(core.atoi(v))
		for tl in taps do append(&m.tap_after, tl + off)
		m.tap_rows = max(m.pf.rows, QX_TMAX)
		a.tap = AL(&o, m.tap_rows * u32(len(taps)) * E)
	}
	if m.lora != nil {
		rows := max(m.pf.rows, QX_TMAX)
		a.lora_tmp = AL(&o, rows * m.lora.r_max * core.LORA_MAX_JOBS)
		a.lora_pre = AL(&o, rows * 2 * u32(QX_FE))
		core.lora_upload(m.lora, ctx, 1 << 15, 1 << 14) // step / MTP command buffers are recorded once; prefill rewinds its own region
		core.lora_set_scratch(m.lora, a.lora_tmp, rows * m.lora.r_max * core.LORA_MAX_JOBS)
		core.lora_report_unused(m.lora, " (hc_*_up, the shared-expert gate, the indexer and routed experts are not applied)")
	}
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
	m.io = core.buffer_create(ctx, (int(m.pf.io_cnt) + m.n_moe * 2 * QX_NE) * 4, .Host_Mb)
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

	if v := os.get_env("GOJO_LPR40", context.temp_allocator); v != "" do QX_LPR40 = u32(core.atoi(v))
	if v := os.get_env("GOJO_LPR10", context.temp_allocator); v != "" do QX_LPR10 = u32(core.atoi(v))
	if v := os.get_env("GOJO_LPR_MIN", context.temp_allocator); v != "" do QX_LPR_MIN = u32(core.atoi(v))
	if v := os.get_env("GOJO_MV_XS", context.temp_allocator); v != "" do QX_MV_XS_MAX = u32(core.atoi(v))
	// drafts only need a likely argmax: the head over the first (most frequent) 65536 ids costs a quarter as much and
	// loses ~1 point of acceptance on Qwen4
	m.draft_vocab = u32(min(65536, m.n_vocab))
	if v := os.get_env("GOJO_DRAFT_VOCAB", context.temp_allocator); v != "" do m.draft_vocab = u32(clamp(core.atoi(v), 256, m.n_vocab)) &~ 63
	if v := os.get_env("GOJO_MV_GRID", context.temp_allocator); v != "" do QX_MV_GRID = u32(core.atoi(v))
	if v := os.get_env("GOJO_SM", context.temp_allocator); v != "" do QX_SM = v != "0"
	if v := os.get_env("GOJO_SM_NT", context.temp_allocator); v != "" do QX_SM_NT = u32(clamp(core.atoi(v), 32, 256)) &~ 31
	if v := os.get_env("GOJO_SM_FN", context.temp_allocator); v != "" do QX_SM_FN = u32(clamp(core.atoi(v), 1, 4))
	if v := os.get_env("GOJO_SM_KU", context.temp_allocator); v != "" do QX_SM_KU = u32(clamp(core.atoi(v), 1, 8))
	if v := os.get_env("GOJO_SM_MIN_T", context.temp_allocator); v != "" do QX_SM_MIN_T = u32(clamp(core.atoi(v), 1, 8))
	if v := os.get_env("GOJO_SM_MIN_N", context.temp_allocator); v != "" do QX_SM_MIN_N = u32(core.atoi(v))
	if v := os.get_env("GOJO_GU_NT", context.temp_allocator); v != "" do QX_GU_NT = u32(clamp(core.atoi(v), 1, 8))
	if v := os.get_env("GOJO_DN_NT", context.temp_allocator); v != "" do QX_DN_NT = u32(clamp(core.atoi(v), 1, 8))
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
		pw[7] = 4 // GPU zero-copy PCIe miss sharing: measured best (3 of 0,4,6,8) on Qwen3.8-Flash-Next T=3..4; GOJO_ZC=0 disables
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
		for t in 2 ..= QX_TMAX do qx_record_step(m, m.step_cb[t], u32(t))
		for t in ([]u32{0}) do qx_record_step(m, m.step_cb[t], t)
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
		nlayers = i32(m.n_moe), ne = i32(QX_NE), K = i32(QX_E), F = i32(QX_FE), topk = i32(QX_TOPK),
		io = ([^]u32)(m.io.mapped),
		req_base = u32(QX_TMAX * m.n_vocab), req_stride = u32(QX_MB), tmax = QX_TMAX,
		resp_io = ([^]u32)(m.params.mapped), resp_base = QX_RESP_BYTE / 4, resp_stride = u32(QX_MB),
		exp_ptr = raw_data(m.exp_host), tbl = raw_data(m.tbl), layers = raw_data(m.layers_c),
		nthreads = i32(len(cpus)), cpus = raw_data(cpus),
	}
	if r := qx_cpu_start(&cfg); r != 0 do return qfail("qx_cpu_start failed: %d", r)
	return true
}

qx_destroy :: proc(m: ^QxModel) {
	if m.lora != nil {core.lora_destroy(m.lora); m.lora = nil}
	qx_df2_destroy(m)
	core.snap_destroy(m.ctx, &m.snap)
	delete(m.snap_hist)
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
		budget = int(heap) - ctx.allocated - (900 << 20) - m.reserve
	}
	m.la_k, m.la_sets = 4, 4
	if v := os.get_env("GOJO_LOOKAHEAD_K", context.temp_allocator); v != "" do m.la_k = clamp(core.atoi(v), 1, QX_LA_MAXK)
	if v := os.get_env("GOJO_LOOKAHEAD_SETS", context.temp_allocator); v != "" do m.la_sets = clamp(core.atoi(v), 2, 16)
	m.la_min = 0.25
	if v := os.get_env("GOJO_LOOKAHEAD_MIN", context.temp_allocator); v != "" do m.la_min = f32(strconv.parse_f64(v) or_else 0.25)
	want_la := os.get_env("GOJO_LOOKAHEAD", context.temp_allocator) != "0" && ctx.xfer_queue != nil && m.n_layer <= 128
	// size classes
	nvram := 0
	for &L in m.layers {
		L.cls = -1
		if L.vram {nvram += QX_NE; continue}
		for c, i in m.classes do if c.bytes == L.rec do L.cls = i
		if L.cls < 0 {
			append(&m.classes, QxClass{bytes = L.rec})
			L.cls = len(m.classes) - 1
		}
	}
	nexp := m.n_moe * QX_NE
	if want_la && cache_mib < 0 do for c in m.classes do budget -= m.la_sets * m.la_k * c.bytes // auto budget: reserve the lookahead slots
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
		if m.layers[w / QX_NE].vram do continue
		b := m.layers[w / QX_NE].rec
		if used + b > budget do continue
		used += b
		append(&want, i32(w))
	}
	// the lookahead needs a miss to hide: off when the cache holds every expert
	m.la_on = want_la && len(want) < nexp - nvram
	// slots per class = wanted experts of that class; with adaptation, the last few become spare slots
	nwant := make([]int, len(m.classes), context.temp_allocator)
	for w in want do nwant[m.layers[int(w) / QX_NE].cls] += 1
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
	if m.la_on do for &c in m.classes {
		n := m.la_sets * m.la_k
		c.la_buf = core.buffer_create(ctx, n * c.bytes, .Device, true, true)
		base := core.buffer_address(ctx, c.la_buf)
		for j in 0 ..< n do append(&c.la_addr, base + u64(j * c.bytes))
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
	if m.la_on do qx_la_init(m)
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


// ---------------------------------------------------------------- cross-layer lookahead

qx_la_init :: proc(m: ^QxModel) {
	ctx := m.ctx
	sti := vk.SemaphoreTypeCreateInfo{sType = .SEMAPHORE_TYPE_CREATE_INFO, semaphoreType = .TIMELINE, initialValue = 0}
	sci := vk.SemaphoreCreateInfo{sType = .SEMAPHORE_CREATE_INFO, pNext = &sti}
	_ = vk.CreateSemaphore(ctx.device, &sci, nil, &m.la_sem)
	cbai := vk.CommandBufferAllocateInfo{sType = .COMMAND_BUFFER_ALLOCATE_INFO, commandPool = ctx.xfer_pool, level = .PRIMARY, commandBufferCount = QX_LA_NCB}
	_ = vk.AllocateCommandBuffers(ctx.device, &cbai, raw_data(m.la_cb[:]))
	nl := max(m.n_layer - 1, 1)
	m.la_trans = make([]f32, nl * QX_NE * QX_NE)
	m.la_cnt = make([]f32, nl * QX_NE)
	m.la_p = make([]f32, QX_NE)
	m.la_inc = 1
	qx_cpu_la_init(m.tbl_gpu)
	fmt.eprintfln("expert lookahead: on (up to %d experts per layer into %d x %d reserved slots per size class, min p %.2f)", m.la_k, m.la_sets, m.la_k, m.la_min)
}

// Timeline value reached by the lookahead copies.
qx_la_done :: proc(m: ^QxModel) -> u64 {
	v: u64
	_ = vk.GetSemaphoreCounterValue(m.ctx.device, m.la_sem, &v)
	return v
}

// Predict layer L + 1's non-resident experts from layer L's selection (req = layer L's request record) and start copying them.
qx_la_predict :: proc(m: ^QxModel, L: int, req: [^]u32) {
	M := L + 1
	if m.layers[M].cls < 0 do return // resident for good (the MTP block)
	c := &m.classes[m.layers[M].cls]
	p := m.la_p
	for &x in p do x = 0
	nsel := 0
	for k in 0 ..< QX_TOPK {
		a := int(req[2 + k])
		cnt := m.la_cnt[L * QX_NE + a]
		if cnt <= 0 do continue
		nsel += 1
		row := m.la_trans[(L * QX_NE + a) * QX_NE:][:QX_NE]
		inv := 1 / cnt
		for b in 0 ..< QX_NE do p[b] += row[b] * inv
	}
	if nsel == 0 do return
	// the la_k most probable non-resident experts above the threshold
	cand: [QX_LA_MAXK]int
	n := 0
	thr := m.la_min * f32(nsel)
	for b in 0 ..< QX_NE {
		sb := p[b]
		if sb < thr || m.tbl[M * QX_NE + b] != 0 do continue
		if n < m.la_k || sb > p[cand[n - 1]] {
			j := n < m.la_k ? n : n - 1
			if n < m.la_k do n += 1
			for j > 0 && p[cand[j - 1]] < sb {cand[j] = cand[j - 1]; j -= 1}
			cand[j] = b
		}
	}
	if n == 0 do return
	// a command buffer slot whose previous copy is done
	ci := m.la_nsub % QX_LA_NCB
	if m.la_cb_val[ci] > qx_la_done(m) {m.la_skipped += u64(n); return}
	cb := m.la_cb[ci]
	core.cmd_begin(m.ctx, cb, true)
	batch := LaBatch{layer = M, n = n}
	set := M % m.la_sets
	for j in 0 ..< n {
		e := cand[j]
		slot := set * m.la_k + j
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(e * c.bytes), dstOffset = vk.DeviceSize(slot * c.bytes), size = vk.DeviceSize(c.bytes)}
		vk.CmdCopyBuffer(cb, m.store[M].buf, c.la_buf.buf, 1, &region)
		batch.ids[j] = u32(e)
		batch.addrs[j] = c.la_addr[slot]
	}
	core.cmd_end(cb)
	m.la_val += 1
	m.la_cb_val[ci] = m.la_val
	m.la_nsub += 1
	batch.value = m.la_val
	cbv := cb
	tsi := vk.TimelineSemaphoreSubmitInfo{sType = .TIMELINE_SEMAPHORE_SUBMIT_INFO, signalSemaphoreValueCount = 1, pSignalSemaphoreValues = &m.la_val}
	si := vk.SubmitInfo{sType = .SUBMIT_INFO, pNext = &tsi, commandBufferCount = 1, pCommandBuffers = &cbv, signalSemaphoreCount = 1, pSignalSemaphores = &m.la_sem}
	_ = vk.QueueSubmit(m.ctx.xfer_queue, 1, &si, 0)
	append(&m.la_batches, batch)
	m.la_pred += u64(n)
}

// Called while the host waits for a decode step: hand finished copies to the CPU workers, start copies for layers
// whose predecessor's request the GPU has just posted.
qx_la_poll :: proc(m: ^QxModel) {
	if len(m.la_batches) > 0 {
		done := qx_la_done(m)
		for &b in m.la_batches do if !b.posted && b.value <= done {
			b.posted = qx_cpu_la_post(u32(b.layer), u32(b.n), raw_data(b.ids[:]), raw_data(b.addrs[:])) != 0
		}
	}
	io := ([^]u32)(m.io.mapped)
	for m.la_next < m.n_layer - 1 {
		L := m.la_next
		r := io[qx_mb_req(m, L):]
		if intrinsics.atomic_load_explicit(&r[0], .Acquire) != m.step do break
		m.la_next += 1
		// the GPU is already at layer L + 1: too late for it
		if intrinsics.atomic_load_explicit(&io[qx_mb_req(m, L + 1)], .Acquire) == m.step do continue
		if r[1] == 0 do continue // no CPU pairs at L: the workers do not gate the GPU there, so nothing can be published safely
		qx_la_predict(m, L, r)
	}
}

qx_la_begin :: proc(m: ^QxModel) {
	clear(&m.la_batches)
	m.la_next = 0
	qx_cpu_la_reset()
	m.la_active = true
}

// After the step: wait out the copies, count what the batches did, undo the table entries and learn this step's routes.
qx_la_end :: proc(m: ^QxModel, T: int) {
	m.la_active = false
	ctx := m.ctx
	if m.la_val > 0 {
		wi := vk.SemaphoreWaitInfo{sType = .SEMAPHORE_WAIT_INFO, semaphoreCount = 1, pSemaphores = &m.la_sem, pValues = &m.la_val}
		_ = vk.WaitSemaphores(ctx.device, &wi, 2_000_000_000)
	}
	io := ([^]u32)(m.io.mapped)
	for b in m.la_batches {
		if qx_cpu_la_state(u32(b.layer)) != 2 {m.la_late += u64(b.n); continue}
		r := io[int(qx_mb_req(m, b.layer)):]
		for i in 0 ..< b.n {
			m.la_prefetched += 1
			for k in 0 ..< QX_TOPK do if r[2 + k] == b.ids[i] {m.la_hits += 1; break}
		}
	}
	// the hit counters of qx_step ran with the lookahead entries in place; revert them now
	for b in m.la_batches do if qx_cpu_la_state(u32(b.layer)) == 2 {
		for i in 0 ..< b.n {
			w := b.layer * QX_NE + int(b.ids[i])
			m.tbl[w] = 0
			m.tbl_gpu[w] = 0
		}
	}
	qx_cpu_la_reset()
	clear(&m.la_batches)
	_ = T
}

// Learn layer-to-layer co-activation from the step's routes (every token, every trunk layer).
qx_la_learn :: proc(m: ^QxModel, T: int) {
	io := ([^]u32)(m.io.mapped)
	m.la_inc /= 0.9995
	inc := m.la_inc
	for t in 0 ..< T do for L in 0 ..< m.n_layer - 1 {
		ra := io[int(qx_mb_req(m, L)) + t * QX_MB:]
		rb := io[int(qx_mb_req(m, L + 1)) + t * QX_MB:]
		for i in 0 ..< QX_TOPK {
			a := int(ra[2 + i])
			m.la_cnt[L * QX_NE + a] += inc
			row := m.la_trans[(L * QX_NE + a) * QX_NE:][:QX_NE]
			for j in 0 ..< QX_TOPK do row[int(rb[2 + j])] += inc
		}
	}
	if inc > 1e12 { // renormalise
		for &x in m.la_trans do x *= 1e-12
		for &x in m.la_cnt do x *= 1e-12
		m.la_inc *= 1e-12
	}
}

// ---------------------------------------------------------------- graph

SPV_QX_RHT :: #load("../../build/shaders/qwen4exp_rht.spv")
SPV_QX_MV :: #load("../../build/shaders/qwen4exp_mv.spv")
SPV_QX_MV_GSQ :: #load("../../build/shaders/qwen4exp_mv_gsq.spv")
SPV_QX_MV_IQ  :: #load("../../build/shaders/qwen4exp_mv_iq.spv")
SPV_QX_HC_PRE :: #load("../../build/shaders/qwen4exp_hc_pre.spv")
SPV_QX_HC_MIX :: #load("../../build/shaders/qwen4exp_hc_mix.spv")
SPV_QX_HC_DI :: #load("../../build/shaders/qwen4exp_hc_di.spv")
SPV_QX_HC_UP_MIX :: #load("../../build/shaders/qwen4exp_hc_up_mix.spv")
SPV_QX_HC_POST :: #load("../../build/shaders/qwen4exp_hc_post.spv")
SPV_QX_TAP :: #load("../../build/shaders/qwen4exp_tap.spv")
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
qx_mv_pipe :: proc(m: ^QxModel, type, mode, K: u32, nt: u32 = 1, wg_x: u32 = 256, type1: u32 = 0, rot: u32 = 0) -> core.Pipeline {
	t1 := type1 == 0 ? type : type1
	need := nt * K
	xg: u32 = need > QX_MV_XS_MAX ? 1 : 0
	xcap: u32 = need <= 256 ? 256 : (need <= 512 ? 512 : (need <= 2048 ? 2048 : (need <= 4096 ? 4096 : (need <= 8192 ? 8192 : (need <= 10240 ? 10240 : 12288)))))
	key := u64(type) << 32 | u64(mode) << 24 | u64(nt) << 20 | u64(xg) << 16 | u64(xcap) | u64(wg_x == 128 ? 1 : 0) << 40 | u64(rot) << 41 | u64(t1) << 48
	assert(rot == 0 || xg == 0) // the fused rotation fills x in shared memory
	if p, ok := m.pipes[key]; ok do return p
	is_iq :: proc(t: u32) -> bool {return t == 16 || t == 17 || t == 18 || t == 21 || t == 22}
	is_gsq :: proc(t: u32) -> bool {return t == 2 || t == 10 || t == 11 || t == 20 || t == 39 || t == 42 || t == 43}
	spv := (is_iq(type) || (mode == 2 && is_iq(t1))) ? SPV_QX_MV_IQ : (is_gsq(type) || (mode == 2 && is_gsq(t1))) ? SPV_QX_MV_GSQ : SPV_QX_MV
	p := qx_pipe(m.ctx, fmt.aprintf("mv_t%d%s_m%d_n%d%s%s%s", type, t1 != type ? fmt.tprintf("u%d", t1) : "", mode, nt, xg == 1 ? "g" : "", wg_x == 128 ? "_w4" : "", rot == 1 ? "_rot" : ""), spv, {type, mode, xcap, 0, nt, xg, wg_x, t1, rot}, 32)
	m.pipes[key] = p
	return p
}

@(private = "file")
qx_pipelines :: proc(m: ^QxModel) {
	c := m.ctx
	s := &m.sh
	s.hc_pre = qx_pipe(c, "hc_pre", SPV_QX_HC_PRE, nil, 32)
	s.hc_mix = qx_pipe(c, "hc_mix", SPV_QX_HC_MIX, nil, 32)
	for t in 1 ..= QX_HC_NMAX {
		s.hc_di[t] = qx_pipe(c, fmt.aprintf("hc_di_n%d", t), SPV_QX_HC_DI, {u32(t)}, 32)
		s.hc_up_mix[t] = qx_pipe(c, fmt.aprintf("hc_up_mix_n%d", t), SPV_QX_HC_UP_MIX, {u32(t)}, 32)
	}
	s.hc_post = qx_pipe(c, "hc_post", SPV_QX_HC_POST, nil, 32)
	s.tap = qx_pipe(c, "tap", SPV_QX_TAP, nil, 32)
	s.embed = qx_pipe(c, "embed", SPV_QX_EMBED, nil, 32)
	s.gdn_conv = qx_pipe(c, "gdn_conv", SPV_QX_GDN_CONV, nil, 32)
	s.gdn = qx_pipe(c, "gdn", SPV_QX_GDN, nil, 32)
	s.attn = qx_pipe(c, "attn", SPV_QX_ATTN, nil, 32)
	s.attn_comb = qx_pipe(c, "attn_comb", SPV_QX_ATTN_COMB, nil, 32)
	s.router = qx_pipe(c, "router", SPV_QX_ROUTER, nil, 32)
	s.moe_comb = qx_pipe(c, "moe_comb", SPV_QX_MOE_COMB, nil, 32)
	s.ple = qx_pipe(c, "ple", SPV_QX_PLE, nil, 32)
	s.mtp_in = qx_pipe(c, "mtp_in", SPV_QX_MTP_IN, nil, 32)
	s.rht = qx_pipe(c, "rht", SPV_QX_RHT, nil, 32)
}

// the input offset a matrix reads: the RHT256-rotated copy for Elastic weights
qx_in :: proc(W: QMat, plain, rotated: u32) -> u32 {return qx_is_eq_code(W.type) ? rotated : plain}
qx_in_t :: proc(t: u32, plain, rotated: u32) -> u32 {return qx_is_eq_code(t) ? rotated : plain}

// RHT256 rotation of `blocks` 256-blocks per row, `rows` rows (stride in_ks / out_ks) of `nt` columns (stride in_cs / out_cs)
qx_rht :: proc(m: ^QxModel, cb: vk.CommandBuffer, in_off, in_cs, in_ks, out_off, out_cs, out_ks, blocks, rows, nt: u32) {
	push := [6]u32{in_off, in_cs, in_ks, out_off, out_cs, out_ks}
	core.cmd_dispatch(cb, m.ctx, m.sh.rht, blocks, rows, nt, push[:])
}

// lanes of a 32-lane subgroup that share one row: a power of two <= the row's 64-element chunk count (K = 640: 10 -> 8)
qx_lpr :: proc(nc: u32) -> u32 {
	// the power of two that wastes the fewest lane-iterations (K = 2560: 40 chunks -> 8 lanes x 5, not 32 lanes x 2 at 62%)
	best: u32 = 1
	best_eff: f32 = -1
	l: u32 = min(32, nc)
	for l & (l - 1) != 0 do l &= l - 1 // largest power of two <= min(32, nc)
	l0 := l
	if QX_LPR_MIN > 1 do return l // GOJO_LPR_MIN=1+: the old rule, as many lanes as chunks allow
	for ; l >= 1; l /= 2 {
		eff := f32(nc) / f32(((nc + l - 1) / l) * l)
		if eff > best_eff + 1e-6 {best, best_eff = l, eff}
	}
	if nc == 40 && QX_LPR40 != 0 do return QX_LPR40
	if nc == 10 && QX_LPR10 != 0 do return QX_LPR10
	if best < 8 do return min(32, l0) // short rows: the old rule
	return best
}
QX_LPR_MIN: u32 = 1
QX_LPR40: u32 = 0
QX_LPR10: u32 = 4 // GOJO_LPR10: lanes a row for K = 640 (expert down): 4 lanes x 3 chunks wastes 17%, 8 x 2 wastes 37%; max 4 (red[8][8] rows)

QX_MV_GRID: u32 = 1024
QX_GU_NT: u32 = 1 // GOJO_GU_NT / GOJO_DN_NT: verify tokens one expert-matvec workgroup computes per weight pass (the tokens that select an expert form groups of this size)
QX_DN_NT: u32 = 1
QX_MV_XS_MAX: u32 = 12288 // GOJO_MV_XS: most x values (all columns) kept in shared memory

QX_SM: bool = true // GOJO_SM=0: verify-step dense matrices stay on the scalar matvec
QX_SM_NT: u32 = 64 // GOJO_SM_NT: threads of a small-M tile workgroup (32 per warp, warps split the columns)
QX_SM_KU: u32 = 4 // GOJO_SM_KU: K chunks of 32 per loop iteration (1, 2, 4, 8)
QX_SM_FN: u32 = 1 // GOJO_SM_FN: 16-column fragments per warp
QX_SM_MIN_T: u32 = 4 // GOJO_SM_MIN_T: fewest token frames on the tensor-core path (the matvec is as fast at 2)
QX_SM_MIN_N: u32 = 512 // GOJO_SM_MIN_N: narrower matrices stay on the matvec
QX_SM_TYPES :: [?]u32{1, 8, 12, 13, 14, 30}

// Small-M tensor-core path: a dense matrix over 2 .. QX_TMAX token frames (f32 frames at row stride in_cs)
qx_sm_ok :: proc(m: ^QxModel, W: QMat, mode, in_off, in_cs, nt: u32, rotated: bool) -> bool {
	if !QX_SM || !m.ctx.coopmat || nt < QX_SM_MIN_T || nt > QX_TMAX || mode != QX_MV_MODE_DENSE || rotated do return false
	if W.N < QX_SM_MIN_N || W.K % 256 != 0 || in_off % 4 != 0 || in_cs % 4 != 0 do return false
	for t in QX_SM_TYPES do if t == W.type do return true
	return false
}

@(private = "file")
mm_small_pipe :: proc(m: ^QxModel, type: u32) -> core.Pipeline {
	b := &m.pf
	key := u64(type) << 32 | 1 << 62
	if p, ok := b.mm[key]; ok do return p
	p := qx_pipe(m.ctx, fmt.aprintf("sm_t%d", type), SPV_QX_MM, {0, 0, 1, type, 1, QX_SM_NT, QX_SM_FN, 0, type, 1, QX_SM_KU}, 32)
	b.mm[key] = p
	return p
}

// Dense matvec over nt token columns (column n: input in_off + n * in_cs, output out_off + n * out_cs, gate
// mul_off + n * mul_cs): out[r] = epi(scale * W[r] x) (MODE 0) or silu(W[r] x) * W[r + N] x (MODE 1, N = rows / 2).
qx_mv :: proc(m: ^QxModel, cb: vk.CommandBuffer, W: QMat, mode, in_off, out_off: u32, scale: f32 = 1, n_silu: u32 = 0, mul_off: u32 = 0xFFFFFFFF, nt: u32 = 1, in_cs: u32 = 0, out_cs: u32 = 0, mul_cs: u32 = 0, bar := true, rotated := false) {
	if qx_sm_ok(m, W, mode, in_off, in_cs, nt, rotated) {
		// verify steps (T = 2 .. 8): one tensor-core tile of all token frames, the weights stream once
		fn, nt_w := QX_SM_FN, QX_SM_NT
		push := [24]u32{u32(W.addr), u32(W.addr >> 32), nt, W.N, W.K, in_off, in_cs, out_off, out_cs, 0, 0, n_silu, W.a, W.b, W.c, W.d, 0, 0, 0, 0, core.f32w(scale), mul_off, mul_cs, 0}
		bn := 16 * fn * (nt_w / 32)
		pipe := mm_small_pipe(m, W.type)
		if core.prof.enabled do pipe.name = fmt.aprintf("%s_K%d_N%d", pipe.name, W.K, W.N)
		core.cmd_dispatch(cb, m.ctx, pipe, (W.N + bn - 1) / bn, 1, 1, push[:])
		if bar do core.cmd_barrier(cb)
		return
	}
	if nt > QX_MV_NMAX && mode == QX_MV_MODE_DENSE {
		// RADV's compiler divides by zero on the NT 6 .. 8 specialisations (register demand): two column groups
		h := (nt + 1) / 2
		qx_mv(m, cb, W, mode, in_off, out_off, scale, n_silu, mul_off, h, in_cs, out_cs, mul_cs, bar, rotated)
		qx_mv(m, cb, W, mode, in_off + h * in_cs, out_off + h * out_cs, scale, n_silu, mul_off == 0xFFFFFFFF ? mul_off : mul_off + h * mul_cs, nt - h, in_cs, out_cs, mul_cs, bar, rotated)
		return
	}
	if nt > 1 && nt * W.K > QX_MV_XS_MAX && mode == QX_MV_MODE_DENSE && 2 * W.K <= QX_MV_XS_MAX {
		// x of all columns would not fit in shared memory (reading it from the activation buffer is slow): two column
		// groups, each with x in shared memory (every column keeps its own sums, so the result is unchanged)
		h := (nt + 1) / 2
		qx_mv(m, cb, W, mode, in_off, out_off, scale, n_silu, mul_off, h, in_cs, out_cs, mul_cs, false, rotated)
		qx_mv(m, cb, W, mode, in_off + h * in_cs, out_off + h * out_cs, scale, n_silu, mul_off == 0xFFFFFFFF ? mul_off : mul_off + h * mul_cs, nt - h, in_cs, out_cs, mul_cs, bar, rotated)
		return
	}
	// Elastic weights live in the RHT256 basis: the kernel rotates x as it loads it into shared memory; an input too big
	// for that (nt * K > QX_MV_XS_MAX) is rotated by a dispatch of its own first (the two slots keep an independent pair apart)
	rot: u32 = 0
	if qx_is_eq_code(W.type) && !rotated {
		if nt * W.K > QX_MV_XS_MAX {
			slot := bar ? m.act.rot : m.act.rot_b
			qx_rht(m, cb, in_off, in_cs, 0, slot, m.fs, 0, W.K / 256, 1, nt)
			core.cmd_barrier(cb)
			qx_mv(m, cb, W, mode, slot, out_off, scale, n_silu, mul_off, nt, m.fs, out_cs, mul_cs, bar, true)
			return
		}
		rot = 1
	}
	N := mode == QX_MV_MODE_SWIGLU ? W.N / 2 : W.N
	// G subgroups share a row (split K) until there are enough workgroups
	nc := W.K / 64
	lpr := qx_lpr(nc)
	rps := 32 / lpr
	wg_x: u32 = 256
	n_sg: u32 = 8
	if mode == QX_MV_MODE_SWIGLU && N <= 512 && lpr * 2 > nc && rot == 0 {
		wg_x = 128
		n_sg = 4
	}
	G: u32 = 1
	for G < n_sg && lpr * G * 2 <= nc && (N + rps * (n_sg / G) - 1) / (rps * (n_sg / G)) < 256 do G *= 2
	rows_wg := rps * (n_sg / G)
	tiles := (N + rows_wg - 1) / rows_wg
	push := [24]u32{u32(W.addr), u32(W.addr >> 32), W.K, N, in_off, in_cs, out_off, out_cs, W.a, W.b, W.c, W.d, 0, 0, 0, 0, 0, 0, n_silu, mul_off, core.f32w(scale), mul_cs, m.fs, G | lpr << 8}
	pipe := qx_mv_pipe(m, W.type, mode, W.K, nt, wg_x, 0, rot)
	if core.prof.enabled do pipe.name = fmt.aprintf("%s_K%d_N%d", pipe.name, W.K, N)
	core.cmd_dispatch(cb, m.ctx, pipe, min(tiles, QX_MV_GRID), 1, 1, push[:])
	if bar do core.cmd_barrier(cb) // bar = false: the next dispatch is independent and may overlap this one
}

// ---------------------------------------------------------------- runtime LoRA (--lora; src/core/lora.odin)
// The base projection runs untouched (any quantisation); y[slice] += scale * B (A x) is added after it from the plain
// (unrotated) input.  No --lora: no W.lora is set and no branch below records a command.

qx_lora_attach :: proc(m: ^QxModel, W: ^QMat, il: int, parts: ..QxLoraPart) {
	if m.lora == nil || W.K == 0 do return
	slots := make([dynamic]QxLoraSlot)
	for part in parts {
		for p in core.lora_find(m.lora, qn(il, part.name)) {
			if p.K != W.K || p.N != part.n || part.n_off + part.n > W.N {
				fmt.eprintfln("lora: %s: adapter K=%d N=%d, the model slice is K=%d N=%d at row %d of %d; skipped", p.base, p.K, p.N, W.K, part.n, part.n_off, W.N)
				p.used = false
				continue
			}
			append(&slots, QxLoraSlot{p, part.n_off})
		}
	}
	if len(slots) == 0 {delete(slots); return}
	append(&m.lora_mats, slots[:])
	W.lora = i32(len(m.lora_mats))
}

qx_lora_attach_all :: proc(m: ^QxModel) {
	E, FE := u32(QX_E), u32(QX_FE)
	gdn_v := u32(QX_NV * 128)
	gdn_ch := u32(2 * QX_NK * 128) + gdn_v
	nq, nk := u32(QX_NH * 512), u32(QX_NKV * 256)
	P :: QxLoraPart
	for il in 0 ..< m.n_moe {
		L := &m.layers[il]
		qx_lora_attach(m, &L.hc_attn_di, il, P{"hc_attn_down.weight", 0, u32(QX_HCLR)}, P{"hc_attn_inject.weight", u32(QX_HCLR), u32(QX_HC)})
		qx_lora_attach(m, &L.hc_ffn_di, il, P{"hc_ffn_down.weight", 0, u32(QX_HCLR)}, P{"hc_ffn_inject.weight", u32(QX_HCLR), u32(QX_HC)})
		if L.is_attn {
			qx_lora_attach(m, &L.qkv, il, P{"attn_q.weight", 0, nq}, P{"attn_k.weight", nq, nk}, P{"attn_v.weight", nq + nk, nk})
			qx_lora_attach(m, &L.wo, il, P{"attn_output.weight", 0, E})
		} else {
			qx_lora_attach(m, &L.qkvz, il, P{"attn_qkv.weight", 0, gdn_ch}, P{"attn_gate.weight", gdn_ch, gdn_v})
			qx_lora_attach(m, &L.ba, il, P{"ssm_beta.weight", 0, u32(QX_NV)}, P{"ssm_alpha.weight", u32(QX_NV), u32(QX_NV)})
			qx_lora_attach(m, &L.ssm_out, il, P{"ssm_out.weight", 0, E})
		}
		if L.is_ple {
			qx_lora_attach(m, &L.ple_key, il, P{"ple_key.weight", 0, u32(QX_HC * QX_E)})
			qx_lora_attach(m, &L.ple_value, il, P{"ple_value.weight", 0, E})
		}
		qx_lora_attach(m, &L.sh_gu, il, P{"ffn_gate_shexp.weight", 0, FE}, P{"ffn_up_shexp.weight", FE, FE})
		qx_lora_attach(m, &L.sh_down, il, P{"ffn_down_shexp.weight", 0, E})
	}
}

// Add the adapters' deltas of W for nt token columns (x: x_cs apart, y: y_cs apart); f32 x unless x_f16 (prefill).
// `mult`: the base op's output scale; mul_off / mul_cs: a per-token gate the base kernel multiplies its output by.
qx_lora :: proc(m: ^QxModel, cb: vk.CommandBuffer, W: QMat, x_off, x_cs, y_off, y_cs, nt: u32, x_f16 := false, mult: f32 = 1, mul_off: u32 = 0xFFFFFFFF, mul_cs: u32 = 0) {
	slots := m.lora_mats[W.lora - 1]
	jobs := make([]core.LoraJob, len(slots), context.temp_allocator)
	for sl, i in slots do jobs[i] = core.LoraJob{pair = sl.pair, x_off = x_off, x_stride = x_cs, y_off = y_off + sl.n_off, y_stride = y_cs, x_f16 = x_f16, mult = mult, has_mul = mul_off != 0xFFFFFFFF, mul_off = mul_off, mul_cs = mul_cs}
	core.lora_record(m.lora, cb, jobs, nt)
}

// qx_mv + the LoRA delta of W (plain input x_plain), the base op's barrier forced on.
qx_mv_l :: proc(m: ^QxModel, cb: vk.CommandBuffer, W: QMat, x_plain, in_off, out_off, nt: u32, rotated := false, mul_off: u32 = 0xFFFFFFFF, mul_cs: u32 = 0) {
	fs := m.fs
	qx_mv(m, cb, W, QX_MV_MODE_DENSE, in_off, out_off, mul_off = mul_off, nt = nt, in_cs = fs, out_cs = fs, mul_cs = mul_cs, rotated = rotated)
	if W.lora != 0 do qx_lora(m, cb, W, x_plain, fs, out_off, fs, nt, mul_off = mul_off, mul_cs = mul_cs)
}

// Routed experts of nt tokens (token z in frame z).
qx_emv :: proc(m: ^QxModel, cb: vk.CommandBuffer, L: ^QxLayer, gu: bool, in_off_, in_ks_, out_off, out_ks: u32, nt: u32 = 1, bar := true, rotated := false) {
	ex := &L.ex
	K: u32 = u32(gu ? QX_E : QX_FE)
	N: u32 = u32(gu ? QX_FE : QX_E)
	in_off, in_ks := in_off_, in_ks_
	rot: u32 = qx_is_eq_code(gu ? ex.gu_t : ex.dn_t) && !rotated ? 1 : 0 // Elastic experts: the kernel rotates x (RHT256) as it loads it
	f0 := gu ? ex.gate : ex.down
	f1 := ex.up
	t := gu ? ex.gu_t : ex.dn_t
	lpr := qx_lpr(K / 64)
	li := u32(slice_index(m, L))
	push := [24]u32{0, 0, K, N, in_off, in_ks, out_off, out_ks, f0.qs, f0.qh, f0.meta, f0.d2, f1.qs, f1.qh, f1.meta, f1.d2, L.sel_off, QX_TBL_BYTE / 8 + li * u32(QX_NE), nt, 0xFFFFFFFF, core.f32w(1), 0, m.fs, 1 | lpr << 8} // word 18: the step's token count
	rows_wg := (32 / lpr) * 8
	tiles := (N + rows_wg - 1) / rows_wg
	// Dedupe MODE 3 (down, K=512, small smem) across verify tokens; keep MODE 2 (gate/up, K=2048) at NT=1 for occupancy.
	core.cmd_dispatch(cb, m.ctx, qx_mv_pipe(m, t, gu ? QX_MV_MODE_EXP_GU : QX_MV_MODE_EXP_DN, K, min(nt, gu ? QX_GU_NT : QX_DN_NT), 256, gu ? ex.up_t : 0, rot), tiles, u32(QX_TOPK), nt, push[:])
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
	// Elastic down / inject projection: hc_pre also writes the RHT256-rotated normalised streams (K = 8192 would not fit the
	// matvec kernel's shared memory for several columns)
	eq_di := qx_is_eq_code(di.type)
	pp := [6]u32{a.r + f0, norm, a.xn + f0, fs, core.f32w(m.eps), eq_di ? a.xnr + f0 : 0xFFFFFFFF}
	core.cmd_dispatch(cb, c, m.sh.hc_pre, QX_HC, 1, nt, pp[:])
	core.cmd_barrier(cb)
	if di.type == 8 && di.K == u32(QX_HC * QX_E) && di.N <= u32(QX_HCLR + QX_HC) && nt >= 1 && nt <= QX_TMAX && di.lora == 0 {
		for c0: u32 = 0; c0 < nt; {
			cn := min(nt - c0, nt > QX_HC_NMAX ? (nt + 1) / 2 : nt)
			pd := [8]u32{u32(di.addr), u32(di.addr >> 32), di.c, di.N, a.xn + f0 + c0 * fs, a.lo + f0 + c0 * fs, a.hc_scr, fs}
			core.cmd_dispatch(cb, c, m.sh.hc_di[cn], (di.N + 3) / 4, QX_HC, 1, pd[:])
			core.cmd_barrier(cb)
			c0 += cn
		}
	} else if di.lora != 0 {
		// pre-silu rows, deltas (x = the plain normalised streams, scaled like the base op), then the silu on the down rows
		qx_mv(m, cb, di, QX_MV_MODE_DENSE, (eq_di ? a.xnr : a.xn) + f0, a.lo + f0, 1.0 / QX_HC, 0, nt = nt, in_cs = fs, out_cs = fs, rotated = eq_di)
		qx_lora(m, cb, di, a.xn + f0, fs, a.lo + f0, fs, nt, mult = 1.0 / QX_HC)
		core.lora_record_silu(m.lora, cb, a.lo + f0, fs, u32(QX_HCLR), nt)
	} else {
		qx_mv(m, cb, di, QX_MV_MODE_DENSE, (eq_di ? a.xnr : a.xn) + f0, a.lo + f0, 1.0 / QX_HC, u32(QX_HCLR), nt = nt, in_cs = fs, out_cs = fs, rotated = eq_di)
	}
	if up.type == 8 && up.K == u32(QX_HCLR) && up.N == u32(QX_HC * QX_E) && nt >= 1 && nt <= QX_TMAX {
		epw := QX_HCLR / 32 <= 8 ? 16 : 8 // elements per workgroup (see shaders/qwen4exp_hc_up_mix.comp)
		for c0: u32 = 0; c0 < nt; {
			cn := min(nt - c0, nt > QX_HC_NMAX ? (nt + 1) / 2 : nt)
			pu := [8]u32{u32(up.addr), u32(up.addr >> 32), up.c, a.lo + f0 + c0 * fs, a.xn + f0 + c0 * fs, a.mixed + f0 + c0 * fs, fs, 0}
			core.cmd_dispatch(cb, c, m.sh.hc_up_mix[cn], u32(QX_E / epw), 1, 1, pu[:])
			core.cmd_barrier(cb)
			c0 += cn
		}
	} else {
		qx_mv(m, cb, up, QX_MV_MODE_DENSE, a.lo + f0, a.gate + f0, nt = nt, in_cs = fs, out_cs = fs)
		pm := [5]u32{a.xn + f0, a.gate + f0, a.mixed + f0, fs, m.eq ? a.mixedr + f0 : 0xFFFFFFFF}
		core.cmd_dispatch(cb, c, m.sh.hc_mix, u32(QX_E / 256), 1, nt, pm[:])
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
			core.cmd_dispatch(cb, c, m.sh.gdn_conv, u32((2 * QX_NK * 128 + QX_NV * 128) / 256), 1, 1, pv[:])
			core.cmd_barrier(cb)
			pg := [12]u32{a.qkvz, a.ba, a.cv, fs, L.dt, L.ssm_a, L.ssm_norm, L.gdn_state, a.gdn_out, 0, L.pend_gdn, core.f32w(m.eps)}
			core.cmd_dispatch(cb, c, m.sh.gdn, u32(QX_NV), 1, 1, pg[:])
			core.cmd_barrier(cb)
		}
		return
	}
	if L.is_ple {
		if L.ple_key.lora != 0 || L.ple_value.lora != 0 {
			qx_mv_l(m, cb, L.ple_key, a.ple_in, a.ple_in, a.ple_key, nt)
			qx_mv_l(m, cb, L.ple_value, a.ple_in, a.ple_in, a.ple_val, nt)
		} else {
			qx_mv(m, cb, L.ple_key, QX_MV_MODE_DENSE, a.ple_in, a.ple_key, nt = nt, in_cs = fs, out_cs = fs, bar = false)
			qx_mv(m, cb, L.ple_value, QX_MV_MODE_DENSE, a.ple_in, a.ple_val, nt = nt, in_cs = fs, out_cs = fs)
		}
		pp := [12]u32{a.ple_key, a.ple_val, a.r, L.ple_nk, L.ple_nq, L.ple_nc, L.ple_conv, L.ple_hist, core.f32w(m.eps), fs, nt, L.pend_ple}
		core.cmd_dispatch(cb, c, m.sh.ple, QX_HC, 1, 1, pp[:])
		core.cmd_barrier(cb)
	}
	// token mixer
	qx_hc_mix(m, cb, L.hc_attn_norm, L.hc_attn_di, L.hc_attn_up, nt)
	if L.is_attn {
		qx_mv_l(m, cb, L.qkv, a.mixed, qx_in(L.qkv, a.mixed, a.mixedr), a.qkvz, nt, qx_is_eq_code(L.qkv.type))
		if nt == 1 {
			pa := [16]u32{a.qkvz, L.q_norm, L.k_norm, L.k_off, L.v_off, m.n_ctx, a.part, QX_ATT_SPLITS, core.f32w(m.rope_base), core.f32w(m.eps), core.f32w(1.0 / 16.0), 2, fs, 0, 0, 0}
			core.cmd_dispatch(cb, c, m.sh.attn, u32(QX_NKV), QX_ATT_SPLITS, 1, pa[:])
			core.cmd_barrier(cb)
		} else {
			// every token's k, v into the cache first: later tokens attend to earlier ones of this step
			pa := [16]u32{a.qkvz, L.q_norm, L.k_norm, L.k_off, L.v_off, m.n_ctx, a.part, QX_ATT_SPLITS, core.f32w(m.rope_base), core.f32w(m.eps), core.f32w(1.0 / 16.0), 0, fs, 0, 0, 0}
			core.cmd_dispatch(cb, c, m.sh.attn, u32(QX_NKV), 1, nt, pa[:])
			core.cmd_barrier(cb)
			pa[11] = 1
			core.cmd_dispatch(cb, c, m.sh.attn, u32(QX_NKV), QX_ATT_SPLITS, nt, pa[:])
			core.cmd_barrier(cb)
		}
		pc := [8]u32{a.part, QX_ATT_SPLITS, a.qkvz, a.attn_out, fs, qx_is_eq_code(L.wo.type) ? a.attn_outr : 0xFFFFFFFF, 0, 0}
		core.cmd_dispatch(cb, c, m.sh.attn_comb, u32(QX_NH), 1, nt, pc[:])
		core.cmd_barrier(cb)
		qx_mv_l(m, cb, L.wo, a.attn_out, qx_in(L.wo, a.attn_out, a.attn_outr), a.blk_out, nt, qx_is_eq_code(L.wo.type))
	} else {
		if L.qkvz.lora != 0 || L.ba.lora != 0 {
			qx_mv_l(m, cb, L.qkvz, a.mixed, qx_in(L.qkvz, a.mixed, a.mixedr), a.qkvz, nt, qx_is_eq_code(L.qkvz.type))
			qx_mv_l(m, cb, L.ba, a.mixed, a.mixed, a.ba, nt)
		} else {
			qx_mv(m, cb, L.qkvz, QX_MV_MODE_DENSE, qx_in(L.qkvz, a.mixed, a.mixedr), a.qkvz, nt = nt, in_cs = fs, out_cs = fs, bar = false, rotated = qx_is_eq_code(L.qkvz.type))
			qx_mv(m, cb, L.ba, QX_MV_MODE_DENSE, a.mixed, a.ba, nt = nt, in_cs = fs, out_cs = fs)
		}
		pv := [8]u32{a.qkvz, L.conv_w, L.conv_state, a.cv, fs, nt, L.pend_conv, 0}
		core.cmd_dispatch(cb, c, m.sh.gdn_conv, u32((2 * QX_NK * 128 + QX_NV * 128) / 256), 1, 1, pv[:])
		core.cmd_barrier(cb)
		pg := [12]u32{a.qkvz, a.ba, a.cv, fs, L.dt, L.ssm_a, L.ssm_norm, L.gdn_state, a.gdn_out, nt, L.pend_gdn, core.f32w(m.eps)}
		core.cmd_dispatch(cb, c, m.sh.gdn, u32(QX_NV), 1, 1, pg[:])
		core.cmd_barrier(cb)
		if qx_is_eq_code(L.ssm_out.type) {
			// 4096 inputs a column (gdn_out is written by 32 value-head workgroups of 128, not by blocks of 256): rotate on its own
			qx_rht(m, cb, a.gdn_out, fs, 0, a.rot, fs, 0, u32(QX_NV * 128 / 256), 1, nt)
			core.cmd_barrier(cb)
			qx_mv(m, cb, L.ssm_out, QX_MV_MODE_DENSE, a.rot, a.blk_out, nt = nt, in_cs = fs, out_cs = fs, rotated = true)
			if L.ssm_out.lora != 0 do qx_lora(m, cb, L.ssm_out, a.gdn_out, fs, a.blk_out, fs, nt)
		} else do qx_mv_l(m, cb, L.ssm_out, a.gdn_out, a.gdn_out, a.blk_out, nt)
	}
	ph := [4]u32{a.r, a.blk_out, a.lo + u32(QX_HCLR), fs}
	core.cmd_dispatch(cb, c, m.sh.hc_post, u32(QX_E / 256), 1, nt, ph[:])
	core.cmd_barrier(cb)
	// MoE
	qx_hc_mix(m, cb, L.hc_ffn_norm, L.hc_ffn_di, L.hc_ffn_up, nt)
	tb := u32(QX_TBL_BYTE / 8 + il * QX_NE)
	pr := [8]u32{a.mixed, L.router, L.shexp_g, L.sel_off, tb, qx_mb_req(m, il), fs, 0}
	// independent pairs share a barrier: router | shared gate/up, routed down | shared down
	if L.sh_gu.lora != 0 {
		// gate | up pre-activations, the deltas, then silu(gate) * up (the fused SwiGLU epilogue cannot take a delta)
		pre_cs := 2 * u32(QX_FE)
		qx_mv(m, cb, L.sh_gu, QX_MV_MODE_DENSE, qx_in(L.sh_gu, a.mixed, a.mixedr), a.lora_pre, nt = nt, in_cs = fs, out_cs = pre_cs, rotated = qx_is_eq_code(L.sh_gu.type))
		qx_lora(m, cb, L.sh_gu, a.mixed, fs, a.lora_pre, pre_cs, nt)
		core.lora_record_swiglu(m.lora, cb, a.lora_pre, pre_cs, u32(QX_FE), a.sh_h, fs, false, nt)
	} else do qx_mv(m, cb, L.sh_gu, QX_MV_MODE_SWIGLU, qx_in(L.sh_gu, a.mixed, a.mixedr), a.sh_h, nt = nt, in_cs = fs, out_cs = fs, bar = false, rotated = qx_is_eq_code(L.sh_gu.type))
	core.cmd_dispatch(cb, c, m.sh.router, u32((QX_NE + 1 + 1) / 2), 1, nt, pr[:]) // 2 rows a workgroup (4 subgroups each)
	core.cmd_barrier(cb)
	qx_emv(m, cb, L, true, qx_in_t(L.ex.gu_t, a.mixed, a.mixedr), 0, a.moe_h, u32(QX_FE), nt, rotated = qx_is_eq_code(L.ex.gu_t))
	qx_emv(m, cb, L, false, a.moe_h, u32(QX_FE), a.ypart, u32(QX_E), nt, bar = false)
	qx_mv(m, cb, L.sh_down, QX_MV_MODE_DENSE, a.sh_h, a.ysh, mul_off = L.sel_off + u32(2 * QX_TOPK + 1), nt = nt, in_cs = fs, out_cs = fs, mul_cs = fs)
	if L.sh_down.lora != 0 do qx_lora(m, cb, L.sh_down, a.sh_h, fs, a.ysh, fs, nt, mul_off = L.sel_off + u32(2 * QX_TOPK + 1), mul_cs = fs)
	pm := [8]u32{a.ypart, a.ysh, L.sel_off, tb, qx_mb_resp(m, il), a.r, a.lo + u32(QX_HCLR), fs}
	core.cmd_dispatch(cb, c, m.sh.moe_comb, u32(QX_E / 256), 1, nt, pm[:])
	core.cmd_barrier(cb)
	if m.fw.loaded && il < m.n_layer {
		for t in 0 ..< nt {
			core.freeweights_apply(&m.fw, cb, c, il, a.r + t * fs, u32(QX_E), QX_HC)
		}
	}
}

// DFlash 2 taps: after layer il, collapse the streams of nt rows (src, row stride rs) into the tap rows.
qx_record_tap :: proc(m: ^QxModel, cb: vk.CommandBuffer, il: int, src, rs, nt: u32) {
	for tl, k in m.tap_after {
		if tl != il do continue
		pt := [6]u32{src, rs, m.act.tap, u32(len(m.tap_after) * QX_E), u32(k * QX_E), m.tap_mode}
		core.cmd_dispatch(cb, m.ctx, m.sh.tap, u32(QX_E / 256), nt, 1, pt[:])
		core.cmd_barrier(cb)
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
		pe := [8]u32{QX_P_EMB, a.r, u32(QX_P_PLE), a.ple_in, m.fs, 0, 0, 0}
		core.cmd_dispatch(cb, c, m.sh.embed, u32(QX_E / 256), 1, nt, pe[:])
		core.cmd_barrier(cb)
	}
	for il in 0 ..< m.n_layer {
		qx_record_layer(m, cb, il, nt)
		if nt > 0 && len(m.tap_after) > 0 do qx_record_tap(m, cb, il, a.r, m.fs, nt)
		if m.dbg_on && nt == 1 {
			region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.r * 4), dstOffset = vk.DeviceSize(il * QX_HC * QX_E * 4), size = vk.DeviceSize(QX_HC * QX_E * 4)}
			vk.CmdCopyBuffer(cb, m.acts.buf, m.dbg.buf, 1, &region)
			core.cmd_barrier(cb)
		}
	}
	if nt > 0 {
		if m.n_moe > m.n_layer {
			regions: [QX_TMAX]vk.BufferCopy
			for t in 0 ..< nt do regions[t] = {srcOffset = vk.DeviceSize(a.r + t * m.fs) * 4, dstOffset = vk.DeviceSize(a.hbuf + t * u32(QX_HC * QX_E)) * 4, size = vk.DeviceSize(QX_HC * QX_E * 4)}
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
	qx_mv(m, cb, W, QX_MV_MODE_DENSE, qx_in(W, a.mixed, a.mixedr) + f0, a.logits + f0, nt = nt, in_cs = fs, out_cs = fs, rotated = qx_is_eq_code(W.type))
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
	pi := [8]u32{chain ? a.mtph : a.hbuf, u32(QX_HC * QX_E), QX_P_EMB, a.mtp_in, m.nx.hnorm, m.nx.enorm, fs, core.f32w(m.eps)}
	core.cmd_dispatch(cb, c, m.sh.mtp_in, 1, 1, nt, pi[:])
	core.cmd_barrier(cb)
	// eh_proj per stream: 4 columns of 4096 -> the 4 streams of 2048
	for t in 0 ..< nt do qx_mv(m, cb, m.nx.eh_proj, QX_MV_MODE_DENSE, a.mtp_in + t * fs, a.r + t * fs, nt = QX_HC, in_cs = u32(2 * QX_E), out_cs = u32(QX_E))
	qx_record_layer(m, cb, m.n_layer, nt)
	region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.r + (nt - 1) * fs) * 4, dstOffset = vk.DeviceSize(a.mtph) * 4, size = vk.DeviceSize(QX_HC * QX_E * 4)}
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
	core.snap_invalidate(&m.snap)
	qx_df2_reset(m)
}

// Serve prefix checkpoint: flush the pending recurrent commit (pend = 0), then copy the committed conv / GDN / PLE-history
// regions of every layer and remember pos + hist. KV is flat per absolute position (no ring), so it is not copied.
qx_snap_save :: proc(m: ^QxModel) -> bool {
	qx_flush(m)
	if len(m.snap.regions) == 0 {
		gdn_ch := u32(2 * QX_NK * 128 + QX_NV * 128)
		for L in m.layers {
			if !L.is_attn {
				core.snap_add_acts(&m.snap, L.conv_state, gdn_ch * 3)
				core.snap_add_acts(&m.snap, L.gdn_state, u32(QX_NV) * 128 * 128)
			}
			if L.is_ple do core.snap_add_acts(&m.snap, L.ple_hist, u32(QX_HC * QX_E) * 9)
		}
	}
	if !core.snap_save_regions(m.ctx, m.work_cb, &m.snap, &m.acts, &m.kvbuf, m.pos) do return false
	clear(&m.snap_hist)
	append(&m.snap_hist, ..m.hist[:])
	return true
}

qx_snap_restore :: proc(m: ^QxModel) -> bool {
	pos, ok := core.snap_restore_regions(m.ctx, m.work_cb, &m.snap, &m.acts, &m.kvbuf)
	if !ok do return false
	m.pos = pos
	m.pend = 0
	clear(&m.hist)
	append(&m.hist, ..m.snap_hist[:])
	return true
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
qx_ple_row_bytes :: proc(m: ^QxModel) -> int {return qx_row_bytes(m.ple_tbl.type, QX_PLED)}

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
	qx_dequant_row(u32(m.tok_embd.type), raw_data(m.tok_embd.data[int(tok) * row_bytes:]), emb, i32(QX_E))
	for row, h in rows do qx_dequant_row(u32(m.ple_tbl.type), raw_data(m.ple_tbl.data[int(row) * prb:]), ple[h * QX_PLED:], i32(QX_PLED))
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
	buf: [QX_TMAX * 2 * QX_E_MAX]f32
	for t in 0 ..< T {
		qx_inputs(m, toks[t], &buf[t * 2 * QX_E], &buf[t * 2 * QX_E + QX_E])
		append(&m.hist, toks[t])
	}
	mem.copy(&p[QX_P_EMB * 4], &buf[0], T * 2 * QX_E * 4)
	t0 := time.tick_now()
	la := m.la_on && T == 1
	if la do qx_la_begin(m)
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
		row: [QX_NL_MAX * 16]u16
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
	if la do qx_la_end(m, T)
	if m.la_on do qx_la_learn(m, T)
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
	qx_dequant_row(u32(m.tok_embd.type), raw_data(m.tok_embd.data[int(tok) * row_bytes:]), dst, i32(QX_E))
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
	buf: [QX_TMAX * 2 * QX_E_MAX]f32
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
	if m.la_active { // decode step with lookahead: keep polling the mailboxes while waiting (no blocking wait below 5 s)
		t0 := time.tick_now()
		for r == .NOT_READY && time.duration_seconds(time.tick_since(t0)) < 5 {
			qx_la_poll(m)
			r = vk.GetFenceStatus(ctx.device, ctx.fence)
		}
	}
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
	if m.la_on do fmt.eprintfln("lookahead: %d prefetched, %d hits (%.1f%%); %d predicted, %d late or unused, %d skipped (no free copy buffer)",
		m.la_prefetched, m.la_hits, 100 * f64(m.la_hits) / f64(max(m.la_prefetched, 1)), m.la_pred, m.la_late, m.la_skipped)
	if m.step_s > 0 do fmt.eprintfln("decode step (submit to done, T = 1): %.2f ms", m.step_s * 1e3)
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
	eff_draft := a.draft > 0 ? a.draft : (a.draft_model != "" ? 3 : 0)
	// -md: a DFlash 2 drafter (general.architecture dflash) or the MTP sidecar (qwen4exp)
	df_taps, df_size, is_df := qx_df2_peek(a.draft_model)
	want_mtp := !is_df && (eff_draft > 0 || os.get_env("GOJO_MTP_LOAD", context.temp_allocator) != "")
	if is_df do m.reserve = df_size + (320 << 20)
	if !qx_load(&m, ctx, a.model, u32(n_ctx), a.cache_mib, a.threads, qx_ubatch(a), want_mtp, want_mtp ? a.draft_model : "", is_df ? df_taps[:] : nil) do return
	defer qx_destroy(&m)
	if is_df && !qx_df2_attach(&m, a.draft_model, a.draft_p_min_set ? a.draft_p_min : -1, a.draft) do return
	prompt := qx_read_tokens(a)
	use_pf := os.get_env("GOJO_PF_OFF", context.temp_allocator) == "" 
	if len(prompt) == 0 do prompt = []i32{9707}
	reps := max(a.reps, 1)
	draft := is_df ? 0 : min(eff_draft, QX_TMAX - 1)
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
		if m.df != nil {
			qx_df2_gen(&m, logits, a.n_gen, &out)
		} else if draft == 0 {
			margins := os.get_env("GOJO_MARGINS", context.temp_allocator) != ""
			for _ in 0 ..< a.n_gen {
				best := i32(slice.max_index(logits))
				if margins {
					// debug: logit gap between the best and the runner-up token (a near-tie flips under float reordering)
					second := f32(-1e30)
					for v, i in logits do if i32(i) != best && v > second do second = v
					fmt.eprintfln("margin %d tok %d gap %.4f", len(out), best, logits[best] - second)
				}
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
SPV_QX_MM_GSQ :: #load("../../build/shaders/qwen4exp_mm_gsq.spv")
SPV_QX_MM_IQ  :: #load("../../build/shaders/qwen4exp_mm_iq.spv")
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
	for L in m.layers do if !L.vram do b.slot_bytes = max(b.slot_bytes, L.rec)
	b.n_stage = b.slot_bytes > 0 ? (QX_STAGE_MIB << 20) / b.slot_bytes : 0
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
	E, HCE, FE := u32(QX_E), u32(QX_HC * QX_E), u32(QX_FE)
	gdn_v := u32(QX_NV * 128)
	gdn_ch := u32(2 * QX_NK * 128) + gdn_v
	b.g_rows = u32(QX_TOPK) * R + u32(QX_NE * 16) + 128
	b.r = A(o, R * HCE)
	b.xn = A(o, R * HCE)
	b.xnh = A(o, R * HCE / 2)
	b.lo = A(o, R * u32(QX_LO_LD))
	b.loh = A(o, R * u32(QX_HCLR) / 2)
	// gate (hyper-connection gates) / cv (GDN conv output) / xg + hg (gathered expert inputs / hidden): never live together
	u2 := max(R * max(HCE, gdn_ch), b.g_rows * (E / 2) + b.g_rows * (FE / 2))
	b.gate = A(o, u2)
	b.cv = b.gate
	b.xg = b.gate
	b.hg = b.xg + b.g_rows * (E / 2)
	b.mixh = A(o, R * E / 2)
	// big (token-mixer projections) / yg (expert outputs) / PLE key, value, conv input / inputs / LM-head rows
	qkv_n := u32(QX_NH * 512 + 2 * QX_NKV * 256)
	u1 := max(R * max(qkv_n, gdn_ch + gdn_v), b.g_rows * E, R * (2 * HCE + E), R * 2 * E, QX_LM_ROWS * u32(m.n_vocab))
	b.big = A(o, u1)
	b.yg = b.big
	b.inp = A(o, (R + 1) * 2 * E) // the inputs, + the next token's row (the MTP block pairs row q with token q + 1)
	b.lm = b.big
	b.pkey = b.big
	b.pval = b.pkey + R * HCE
	b.xc = b.pval + R * E
	b.ba = A(o, R * u32(2 * QX_NV))
	b.gdnh = A(o, R * max(u32(QX_NH * 256), gdn_v) / 2)
	b.blk = A(o, R * E)
	b.rlog = A(o, R * u32(QX_RLOG_LD))
	b.sel = A(o, R * u32(QX_SEL_LD))
	b.cnt = A(o, u32(m.n_moe) * u32(2 * QX_NE))
	b.jobs = A(o, u32(QX_NE + 64))
	b.shh = A(o, R * FE / 2)
	b.ysh = A(o, R * E)
	b.pleh = A(o, R * E / 2)
}

qx_batch_init :: proc(m: ^QxModel) {
	c := m.ctx
	b := &m.pf
	b.acc16 = os.get_env("GOJO_PF_ACC32", context.temp_allocator) != "" ? 0 : 1
	b.init = qx_pipe(c, "pf_init", SPV_QX_B_INIT, nil, 32)
	b.hc_pre = qx_pipe(c, "pf_hc_pre", SPV_QX_B_HC_PRE, nil, 32)
	b.cvt = qx_pipe(c, "pf_cvt", SPV_QX_B_CVT, nil, 32)
	b.hc_mix = qx_pipe(c, "pf_hc_mix", SPV_QX_B_HC_MIX, nil, 32)
	b.hc_post = qx_pipe(c, "pf_hc_post", SPV_QX_B_HC_POST, nil, 32)
	b.gdn_conv = qx_pipe(c, "pf_gdn_conv", SPV_QX_B_GDN_CONV, nil, 32)
	b.gdn = qx_pipe(c, "pf_gdn", SPV_QX_B_GDN, nil, 32)
	b.attn_prep = qx_pipe(c, "pf_attn_prep", SPV_QX_B_ATTN_PREP, nil, 32)
	b.attn = qx_pipe(c, "pf_attn", SPV_QX_B_ATTN, nil, 32)
	b.router = qx_pipe(c, "pf_router", SPV_QX_B_ROUTER, nil, 32)
	b.gather = qx_pipe(c, "pf_gather", SPV_QX_B_GATHER, nil, 32)
	b.combine = qx_pipe(c, "pf_combine", SPV_QX_B_COMBINE, nil, 32)
	b.ple_a = qx_pipe(c, "pf_ple_a", SPV_QX_B_PLE_A, nil, 32)
	b.ple_b = qx_pipe(c, "pf_ple_b", SPV_QX_B_PLE_B, nil, 32)
	b.pull_assign = qx_pipe(c, "pf_pull_assign", SPV_QX_B_PULL_ASSIGN, nil, 32)
	b.pull_copy = qx_pipe(c, "pf_pull_copy", SPV_QX_B_PULL_COPY, nil, 32)
	b.mtp_in = qx_pipe(c, "pf_mtp_in", SPV_QX_B_MTP_IN, nil, 32)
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
	b.inbuf = core.buffer_create(c, int(b.ub + 1) * 2 * QX_E * 4, .Host)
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
	is_iq :: proc(t: u32) -> bool {return t == 16 || t == 17 || t == 18 || t == 21 || t == 22}
	is_gsq :: proc(t: u32) -> bool {return t == 2 || t == 10 || t == 11 || t == 20 || t == 42 || t == 43}
	spv := (is_iq(type) || (epi == 2 && is_iq(t1))) ? SPV_QX_MM_IQ : (is_gsq(type) || (epi == 2 && is_gsq(t1))) ? SPV_QX_MM_GSQ : SPV_QX_MM
	p := qx_pipe(m.ctx, fmt.aprintf("pf_mm_t%d%s_e%d%s", type, t1 != type ? fmt.tprintf("u%d", t1) : "", epi, mode == 1 ? "_exp" : ""), spv, {epi, b.acc16, 2, type, fm, 128, 4, mode, t1, 0, 1}, 32)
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
	if W.lora != 0 && epi == 2 {
		// gate | up pre-activations (f32), the deltas, then silu(gate) * up -> f16 hidden
		pre := m.act.lora_pre
		push[3], push[7], push[8] = W.N, pre, W.N
		core.cmd_dispatch(cb, m.ctx, mm_pipe(m, W.type, 0, 0, QX_MM_DENSE_FM), (W.N + 127) / 128, (M + 127) / 128, 1, push[:])
		core.cmd_barrier(cb)
		qx_lora(m, cb, W, a_h, lda, pre, W.N, M, x_f16 = true)
		core.lora_record_swiglu(m.lora, cb, pre, W.N, N, c_off, ldc, true, M)
		return
	}
	core.cmd_dispatch(cb, m.ctx, mm_pipe(m, W.type, epi, 0, QX_MM_DENSE_FM), (cols + 127) / 128, (M + 127) / 128, 1, push[:])
	core.cmd_barrier(cb)
	if W.lora != 0 && epi == 0 do qx_lora(m, cb, W, a_h, lda, c_off, ldc, M, x_f16 = true, mult = scale)
}

// Expert GEMMs over the gathered rows: gate/up (SwiGLU -> f16 hidden) or down (f32).
@(private = "file")
pf_gemm_exp :: proc(m: ^QxModel, cb: vk.CommandBuffer, il: int, gu: bool, n, a_h, lda, c_off, ldc: u32) {
	b := &m.pf
	ex := &m.layers[il].ex
	K: u32 = u32(gu ? QX_E : QX_FE)
	N: u32 = u32(gu ? QX_FE : QX_E)
	f0 := gu ? ex.gate : ex.down
	f1 := ex.up
	cnt := b.cnt + u32(il * 2 * QX_NE)
	tbl := b.ptbl + u32(il * QX_NE)
	push := [24]u32{0, 0, 0, N, K, a_h, lda, c_off, ldc, cnt, tbl, 0, f0.qs, f0.qh, f0.meta, f0.d2, f1.qs, f1.qh, f1.meta, f1.d2, core.f32w(1), 0, 0, 0}
	t := gu ? ex.gu_t : ex.dn_t
	t1 := gu ? ex.up_t : 0
	epi: u32 = gu ? 2 : 0
	cols := gu ? 2 * N : N
	bm := u32(16 * QX_MM_EXP_FM * 2)
	core.cmd_dispatch(cb, m.ctx, mm_pipe(m, t, epi, 1, QX_MM_EXP_FM, t1), cols / 128, (n + bm - 1) / bm, u32(QX_NE), push[:])
	core.cmd_barrier(cb)
}

@(private = "file")
pf_mix :: proc(m: ^QxModel, cb: vk.CommandBuffer, n: u32, norm: u32, di, up: QMat) {
	c := m.ctx
	b := &m.pf
	pp := [5]u32{b.r, norm, b.xn, b.xnh * 2, core.f32w(m.eps)}
	core.cmd_dispatch(cb, c, b.hc_pre, QX_HC, n, 1, pp[:])
	core.cmd_barrier(cb)
	hclr := u32(QX_HCLR)
	pf_gemm(m, cb, di, 0, n, b.xnh * 2, u32(QX_HC * QX_E), b.lo, u32(QX_LO_LD), 1.0 / QX_HC)
	pv := [8]u32{b.lo, u32(QX_LO_LD), b.loh * 2, hclr, hclr, hclr, 0, 0}
	core.cmd_dispatch(cb, c, b.cvt, (hclr + 255) / 256, n, 1, pv[:])
	core.cmd_barrier(cb)
	pf_gemm(m, cb, up, 0, n, b.loh * 2, hclr, b.gate, u32(QX_HC * QX_E))
	pm := [4]u32{b.xn, b.gate, b.mixh * 2, 0}
	core.cmd_dispatch(cb, c, b.hc_mix, u32(QX_E / 256), n, 1, pm[:])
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
		region := vk.BufferCopy{srcOffset = 0, dstOffset = vk.DeviceSize(b.inp) * 4, size = vk.DeviceSize(n + 1) * vk.DeviceSize(2 * QX_E * 4)}
		vk.CmdCopyBuffer(cb, b.inbuf.buf, m.acts.buf, 1, &region)
		vk.CmdFillBuffer(cb, m.acts.buf, vk.DeviceSize(b.cnt) * 4, vk.DeviceSize(m.n_moe * 2 * QX_NE * 4), 0)
		core.cmd_barrier(cb)
		pi := [4]u32{b.inp, b.r, b.pleh * 2, 0}
		core.cmd_dispatch(cb, c, b.init, u32(QX_E / 256), n, 1, pi[:])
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
			pf_gemm(m, cb, m.nx.eh_proj, 0, 4 * n, b.big * 2, u32(2 * QX_E), b.r, u32(QX_E))
		}
		pos_add: u32 = il == m.n_layer ? 1 : 0
		if L.is_ple {
			pf_gemm(m, cb, L.ple_key, 0, n, b.pleh * 2, u32(QX_E), b.pkey, u32(QX_HC * QX_E))
			pf_gemm(m, cb, L.ple_value, 0, n, b.pleh * 2, u32(QX_E), b.pval, u32(QX_E))
			pa := [8]u32{b.pkey, b.pval, b.r, L.ple_nk, L.ple_nq, L.ple_nc, b.xc, core.f32w(m.eps)}
			core.cmd_dispatch(cb, c, b.ple_a, QX_HC, n, 1, pa[:])
			core.cmd_barrier(cb)
			pb := [8]u32{b.xc, b.r, L.ple_conv, L.ple_hist, n, 0, 0, 0}
			core.cmd_dispatch(cb, c, b.ple_b, u32(QX_HC * QX_E / 256), 1, 1, pb[:])
			core.cmd_barrier(cb)
		}
		// token mixer
		pf_mix(m, cb, n, L.hc_attn_norm, L.hc_attn_di, L.hc_attn_up)
		if L.is_attn {
			pf_gemm(m, cb, L.qkv, 0, n, b.mixh * 2, u32(QX_E), b.big, u32(QX_NH * 512 + 2 * QX_NKV * 256))
			pp := [12]u32{b.big, L.q_norm, L.k_norm, L.k_off, L.v_off, m.n_ctx, pos_add, 0, core.f32w(m.rope_base), core.f32w(m.eps), core.f32w(1.0 / 16.0), 0}
			core.cmd_dispatch(cb, c, b.attn_prep, u32(QX_NKV), n, 1, pp[:])
			core.cmd_barrier(cb)
			pa := [8]u32{b.big, L.k_off, L.v_off, m.n_ctx, b.gdnh * 2, pos_add, 0, 0}
			core.cmd_dispatch(cb, c, b.attn, u32(QX_NKV), n, 1, pa[:])
			core.cmd_barrier(cb)
			pf_gemm(m, cb, L.wo, 0, n, b.gdnh * 2, u32(QX_NH * 256), b.blk, u32(QX_E))
		} else {
			gdn_v := u32(QX_NV * 128)
			gdn_ch := u32(2 * QX_NK * 128) + gdn_v
			pf_gemm(m, cb, L.qkvz, 0, n, b.mixh * 2, u32(QX_E), b.big, gdn_ch + gdn_v)
			pf_gemm(m, cb, L.ba, 0, n, b.mixh * 2, u32(QX_E), b.ba, u32(2 * QX_NV))
			pv := [8]u32{b.big, L.conv_w, L.conv_state, b.cv, n, 0, 0, 0}
			core.cmd_dispatch(cb, c, b.gdn_conv, gdn_ch / 256, 1, 1, pv[:])
			core.cmd_barrier(cb)
			pg := [12]u32{b.big, b.ba, b.cv, n, L.dt, L.ssm_a, L.ssm_norm, L.gdn_state, b.gdnh * 2, 0, 0, core.f32w(m.eps)}
			core.cmd_dispatch(cb, c, b.gdn, u32(QX_NV), 1, 1, pg[:])
			core.cmd_barrier(cb)
			pf_gemm(m, cb, L.ssm_out, 0, n, b.gdnh * 2, gdn_v, b.blk, u32(QX_E))
		}
		ph := [4]u32{b.r, b.blk, b.lo + u32(QX_HCLR), u32(QX_LO_LD)}
		core.cmd_dispatch(cb, c, b.hc_post, u32(QX_E / 256), n, 1, ph[:])
		core.cmd_barrier(cb)
		// MoE
		pf_mix(m, cb, n, L.hc_ffn_norm, L.hc_ffn_di, L.hc_ffn_up)
		cnt := b.cnt + u32(il * 2 * QX_NE)
		pf_gemm(m, cb, L.router16, 0, n, b.mixh * 2, u32(QX_E), b.rlog, u32(QX_RLOG_LD))
		pr := [4]u32{b.rlog, u32(QX_RLOG_LD), b.sel, cnt}
		core.cmd_dispatch(cb, c, b.router, n, 1, 1, pr[:])
		core.cmd_barrier(cb)
		pgt := [4]u32{b.mixh * 2, b.xg * 2, b.sel, cnt}
		core.cmd_dispatch(cb, c, b.gather, n, 1, 1, pgt[:])
		core.cmd_barrier(cb)
		if b.pull && b.n_stage > 0 {
			ltbl := u32(il * QX_NE)
			pa := [8]u32{cnt, b.src_tbl + ltbl, b.ptbl + ltbl, b.ring_tbl, u32(b.n_stage), b.jobs, 0, 0}
			core.cmd_dispatch(cb, c, b.pull_assign, 1, 1, 1, pa[:])
			core.cmd_barrier(cb)
			pc := [4]u32{b.src_tbl + ltbl, b.ring_tbl, b.jobs, u32(L.rec / 16)}
			core.cmd_dispatch(cb, c, b.pull_copy, 512, 1, 1, pc[:])
			core.cmd_barrier(cb)
		}
		pf_gemm(m, cb, L.sh_gu, 2, n, b.mixh * 2, u32(QX_E), b.shh * 2, u32(QX_FE))
		pf_gemm(m, cb, L.sh_down, 0, n, b.shh * 2, u32(QX_FE), b.ysh, u32(QX_E))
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
		pf_gemm_exp(m, cb, il, true, n, b.xg * 2, u32(QX_E), b.hg * 2, u32(QX_FE))
		pf_gemm_exp(m, cb, il, false, n, b.hg * 2, u32(QX_FE), b.yg, u32(QX_E))
		// the ring slots are free once the expert GEMMs are done: end the segment here (it signals)
		split(b, segs, &cb, &nseg, 0, c)
		pc := [8]u32{b.yg, b.ysh, b.sel, cnt, b.r, b.lo + u32(QX_HCLR), u32(QX_LO_LD), 0}
		core.cmd_dispatch(cb, c, b.combine, u32(QX_E / 256), n, 1, pc[:])
		core.cmd_barrier(cb)
		if m.fw.loaded && il < m.n_layer {
			core.freeweights_apply(&m.fw, cb, c, il, b.r, u32(QX_E), n * QX_HC)
		}
		if il < m.n_layer && len(m.tap_after) > 0 do qx_record_tap(m, cb, il, b.r, u32(QX_HC * QX_E), n)
	}
	if b.nl == m.n_layer do qx_record_batch_head(m, cb, n, all_logits)
	region := vk.BufferCopy{srcOffset = vk.DeviceSize(b.cnt) * 4, dstOffset = vk.DeviceSize(b.io_cnt) * 4, size = vk.DeviceSize(m.n_moe * 2 * QX_NE * 4)}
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
		hce := u32(QX_HC * QX_E)
		regions := [2]vk.BufferCopy{{srcOffset = vk.DeviceSize(b.r + (n - 1) * hce) * 4, dstOffset = vk.DeviceSize(a.r) * 4, size = vk.DeviceSize(hce) * 4}, {srcOffset = vk.DeviceSize(b.r + (n - 1) * hce) * 4, dstOffset = vk.DeviceSize(a.hbuf) * 4, size = vk.DeviceSize(hce) * 4}}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.acts.buf, 2, &regions[0])
		core.cmd_barrier(cb)
		qx_record_head(m, cb)
	} else {
		pp := [5]u32{b.r, m.hc_head_norm, b.xn, b.xnh * 2, core.f32w(m.eps)}
		core.cmd_dispatch(cb, c, b.hc_pre, QX_HC, n, 1, pp[:])
		core.cmd_barrier(cb)
		pf_gemm(m, cb, m.hc_head_down, 1, n, b.xnh * 2, u32(QX_HC * QX_E), b.loh * 2, u32(QX_HCLR), 1.0 / QX_HC, u32(QX_HCLR))
		pf_gemm(m, cb, m.hc_head_up, 0, n, b.loh * 2, u32(QX_HCLR), b.gate, u32(QX_HC * QX_E))
		pm := [4]u32{b.xn, b.gate, b.mixh * 2, 0}
		core.cmd_dispatch(cb, c, b.hc_mix, u32(QX_E / 256), n, 1, pm[:])
		core.cmd_barrier(cb)
		nv := u32(m.n_vocab)
		for r0: u32 = 0; r0 < n; r0 += QX_LM_ROWS {
			rows := min(QX_LM_ROWS, n - r0)
			pf_gemm(m, cb, m.output, 0, rows, b.mixh * 2 + r0 * u32(QX_E), u32(QX_E), b.lm, nv)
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
	pos_end := m.pos + u32(len(toks))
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
		if m.df != nil {
			// DFlash 2: QX_TMAX-token steps, each step's taps feed the drafter
			logits: []f32
			end := m.pos + u32(len(toks))
			for i := 0; i < len(toks); {
				T := min(QX_TMAX, len(toks) - i)
				p0 := m.pos
				L := qx_step(m, toks[i:][:T])
				qx_accept(m, T, T)
				qx_df2_inject(m, p0, u32(T), end)
				logits = L[(T - 1) * nv:][:nv]
				i += T
			}
			return logits
		}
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
			qx_inputs(m, t, inp[i * 2 * QX_E:], inp[i * 2 * QX_E + QX_E:])
			append(&m.hist, t)
		}
		// the next token's embedding (the MTP block's last row; unknown after the prompt: that row's KV is rewritten
		// by the first draft)
		if b.nl > m.n_layer && start + int(n) < len(toks) do qx_emb_row(m, toks[start + int(n)], inp[int(n) * 2 * QX_E:])
		p := m.params.mapped
		(cast(^u32)&p[0])^ = m.pos
		(cast(^u32)&p[4])^ = n
		(cast(^u32)&p[8])^ = m.pos + n
		segs := make([dynamic]QxSeg, context.temp_allocator)
		core.lora_pf_begin(m.lora)
		qx_record_batch(m, n, all_logits, &segs)
		core.lora_pf_end(m.lora)
		qx_pf_submit(m, segs[:])
		if m.df != nil do qx_df2_inject(m, m.pos, n, pos_end)
		m.pos += n
		if os.get_env("GOJO_PF_STATS", context.temp_allocator) != "" {
			nonres, used, ub_bytes, used_bytes := 0, 0, 0, 0
			for il in 0 ..< m.n_layer do for e in 0 ..< QX_NE {
				if pf_resident(m, il * QX_NE + e) do continue
				nonres += 1
				ub_bytes += m.layers[il].rec
				if io[int(b.io_cnt) + il * 2 * QX_NE + e] > 0 {used += 1; used_bytes += m.layers[il].rec}
			}
			fmt.eprintfln("ubatch %d tok: %d/%d non-resident experts used (%.1f / %.1f GB)", n, used, nonres, f64(used_bytes) / 1e9, f64(ub_bytes) / 1e9)
		}
		for il in 0 ..< b.nl do for e in 0 ..< QX_NE {
			cn := io[int(b.io_cnt) + il * 2 * QX_NE + e]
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
	if m.eq do return false // Elastic weights have no batched (GEMM) kernels yet: the prompt runs as decode steps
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

// /v1/embeddings backend: residual of the last token (or every token) after layer `layer` (< 0: the last layer), the
// 4 hyper-connection streams collapsed by their mean. Tokens go through a dedicated T = 1 command buffer that copies
// the streams after every layer; it is recorded on first use, so normal decode pays nothing. The result lives in the
// temp allocator. The caller resets the backend afterwards (the KV state now holds `toks`).
qx_prefill_hidden :: proc(m: ^QxModel, toks: []i32, layer: int, all_tokens: bool) -> (hidden: []f32, n_toks: int, ok: bool) {
	n := len(toks)
	if n == 0 || layer >= m.n_layer || int(m.pos) + n > int(m.n_ctx) do return
	il := layer < 0 ? m.n_layer - 1 : layer
	if m.emb_cb == nil {
		if m.dbg.size == 0 do m.dbg = core.buffer_create(m.ctx, m.n_layer * QX_HC * QX_E * 4, .Host)
		saved := m.dbg_on
		m.dbg_on = true
		m.emb_cb = core.cmd_alloc(m.ctx)
		qx_record_step(m, m.emb_cb, 1)
		m.dbg_on = saved
	}
	saved_cb, saved_la := m.step_cb[1], m.la_on
	m.step_cb[1] = m.emb_cb
	m.la_on = false
	defer {m.step_cb[1] = saved_cb; m.la_on = saved_la}
	qx_df2_serve_pre(m)
	start := 0
	if !all_tokens && n > 1 {
		_ = qx_prefill(m, toks[:n - 1], false)
		start = n - 1
	}
	rows := all_tokens ? n : 1
	out := make([]f32, rows * QX_E, context.temp_allocator)
	for i in start ..< n {
		_ = qx_decode(m, toks[i])
		d := ([^]f32)(m.dbg.mapped)[il * QX_HC * QX_E:]
		r := out[(all_tokens ? i : 0) * QX_E:]
		for k in 0 ..< QX_E do r[k] = (d[k] + d[QX_E + k] + d[2 * QX_E + k] + d[3 * QX_E + k]) * 0.25
	}
	return out, rows, true
}

cmd_qx_serve :: proc(ctx: ^core.VkCtx, a: core.Args) {
	tok: core.Tokenizer
	if !core.tokenizer_load(&tok, a.model) do return
	m: QxModel
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : 4096)
	// -md: a DFlash 2 drafter (greedy speculative decoding; the MTP sidecar is not wired into serve)
	df_taps, df_size, is_df := qx_df2_peek(a.draft_model)
	if is_df do m.reserve = df_size + (320 << 20)
	if !qx_load(&m, ctx, a.model, n_ctx, a.cache_mib, a.threads, qx_ubatch(a), false, "", is_df ? df_taps[:] : nil) do return
	if is_df && !qx_df2_attach(&m, a.draft_model, a.draft_p_min_set ? a.draft_p_min : -1, a.draft) do return
	defer qx_destroy(&m)
	be := core.ServeBackend{
		userdata = &m,
		reset    = proc(ud: rawptr) {qx_reset((^QxModel)(ud))},
		prefill  = proc(ud: rawptr, toks: []i32) -> i32 {
			m := (^QxModel)(ud)
			qx_df2_serve_pre(m)
			return i32(slice.max_index(qx_prefill(m, toks, false)))
		},
		decode   = proc(ud: rawptr, id: i32) -> i32 {
			m := (^QxModel)(ud)
			if m.df != nil do return qx_df2_decode(m, id)
			return i32(slice.max_index(qx_decode(m, id)))
		},
		prefill_logits = proc(ud: rawptr, toks: []i32) -> []f32 {
			m := (^QxModel)(ud)
			qx_df2_serve_pre(m)
			return qx_prefill(m, toks, false)
		},
		decode_logits  = proc(ud: rawptr, id: i32) -> []f32 {return qx_decode((^QxModel)(ud), id)},
		n_layer        = m.n_layer,
		prefill_hidden = proc(ud: rawptr, toks: []i32, layer: int, all_tokens: bool) -> ([]f32, int, bool) {
			return qx_prefill_hidden((^QxModel)(ud), toks, layer, all_tokens)
		},
		snap_save      = proc(ud: rawptr) -> bool {qx_df2_snap_save((^QxModel)(ud)); return qx_snap_save((^QxModel)(ud))},
		snap_restore   = proc(ud: rawptr) -> bool {
			ok := qx_snap_restore((^QxModel)(ud))
			if ok do qx_df2_snap_restore((^QxModel)(ud))
			return ok
		},
	}
	// DFlash 2 verifies drafts against the greedy argmax: no host-logit decode hook (serve falls back to greedy
	// sampling); prefill_logits stays so /v1/decision works with -md.
	if m.df != nil do be.decode_logits = nil
	core.serve_run(&tok, be, a.model, a.host, a.port, int(n_ctx), a.alias)
}
