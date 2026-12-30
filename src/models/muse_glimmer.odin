package gojo_models

// Specialized Muse Glimmer 1.5 30B backend (dense GPU+CPU layer split + DFlash 2 ready).
//
// Key optimizations over --generic:
//   1. GPU layers + 202k LM head: hardware-agnostic core.gemm_mat(). Q4_K tensors take the ultra-fast
//      core.gemm_q4k() path (auto-selects fastest verified kernel); every other GSQ-RCO quant (Q2_K, Q3_K,
//      Q5_K, Q6_K, Q4_0, Q8_0, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS, F16, F32) keeps its raw GGUF bytes in the same
//      <= 2 GiB BDA VRAM chunks and runs through the quant_cm_f16 / generic_mv kernels. Zero weight repacking,
//      no 4 GiB VRAM cap, shared Q8_1 pre-quantization (only when a Q4_K projection exists) and fused barriers
//      across Q/K/V/gate and FFN gate/up.
//   2. CPU-offloaded layers: fused AVX2/F16C Q4_K x Q8_K batched matmul (cpu/muse_cpu.c)
//      with a persistent thread pool, reading each 144-byte Q4_K superblock ONCE across up to
//      M tokens simultaneously (critical for DFlash 2 block-16 verification on 8 GB GPUs).
//      Non-Q4_K CPU layers use muse_cpu_mm (row dequant -> f32 dot, same pool) for every GSQ-RCO type.
//   3. Exact Muse Glimmer 1.5 graph: weightless embd_norm, 3:1 SWA (interleaved RoPE) / Global
//      (NoPE) with QK-norm, full-dim sigmoid attn_gate before wo, post-attn/post-FFN RMSNorm
//      (eps=1e-8), logit_scale, final_logit_softcapping, and always-on freeweights projection.
//
// Future optimization opportunities (RX 7900 XT baseline: 133.6 t/s decode, 707 t/s pp128):
//   - GPU-side DFlash 2 selector walk: eliminates the 12.1 MB draft logit readback + CPU top-K
//     scan in muse_dflash2_inject_and_draft (~10.2 ms -> ~8.5 ms/cyc, ~140+ t/s decode).
//   - ubatch=128 + BN=64 prefill tile in core/gemm: halves weight reads again for pp128+
//     (~707 t/s -> ~1,000+ t/s pp128).
//   - Further verify bandwidth closing (~38.8 ms/cyc vs ~21 ms GDDR6 theoretical floor):
//     split-K / dual-warp prefetch or quantized weight repacking (optional opt-in).

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strings"
import "core:time"
import vk "vendor:vulkan"
import core "../core"

foreign import muse_cpu "../../build/libmuse_cpu.a"
@(default_calling_convention = "c")
foreign muse_cpu {
	muse_cpu_q4k_mm :: proc(M, N, K: u32, W: [^]u8, X: [^]f32, Y: [^]f32, n_threads: i32) ---
	// any raw-GGUF type (Q4_K is routed to the fused kernel); returns -1 for an unsupported type / row length
	muse_cpu_mm :: proc(ty, M, N, K: u32, W: [^]u8, X: [^]f32, Y: [^]f32, n_threads: i32) -> i32 ---
}

// CPU Y[M, N] = X[M, K] @ W^T for a host-resident (zero-copy GGUF mmap) projection of any supported quant type.
@(private = "file")
muse_cpu_mat :: proc(W: core.GenMat, M: int, X, Y: [^]f32, threads: i32) {
	if muse_cpu_mm(u32(W.type), u32(M), W.N, W.K, W.host_w, X, Y, threads) != 0 {
		fmt.panicf("muse: CPU matmul does not support %v with K=%d", W.type, W.K)
	}
}

MuseLayer :: struct {
	on_gpu:         bool,
	is_swa:         bool,
	use_rope:       bool,
	// GPU F32 norm offsets (in first few MiB of weights)
	attn_norm:      u32,
	ffn_norm:       u32,
	post_attn_norm: u32,
	post_ffn_norm:  u32,
	q_norm, k_norm: u32,
	// GPU weight BDA addresses (raw GGUF bytes of any GSQ-RCO type, addressed via GenMat.byte_off)
	wq, wk, wv, wo, wgate: core.GenMat,
	ffn_gate, ffn_up, ffn_down: core.GenMat,
	k_off, v_off:   u32,
	kv_cap:         u32,
	// CPU-resident zero-copy weights & host norms/KV
	h_attn_norm, h_ffn_norm, h_post_attn_norm, h_post_ffn_norm: []f32,
	h_q_norm, h_k_norm: []f32,
	h_k_cache, h_v_cache: []f16,
}

MuseAct :: struct {
	x, xn, q, k, v, agate, mid, op_out: u32,
	fgate, fup, fh, logits, argmax: u32,
	xq, xd, xs: u32, // pre-quantized Q8_1 (i8x4, f32 scale, f32 sum)
	attn_part: u32,  // split-K attention partials (m, l, acc[128]) per (t, h, split), stride 130 f32
	total: u32,
}

MuseModel :: struct {
	ctx:           ^core.VkCtx,
	gguf:          core.GGUF_File,
	n_embd:        u32,
	n_layer:       u32,
	n_head:        u32,
	n_kv:          u32,
	hd:            u32,
	n_ff:          u32,
	n_vocab:       u32,
	n_ctx:         u32,
	ubatch:        u32,
	eps:           f32,
	post_norm_eps: f32,
	rope_base:     f32,
	logit_scale:   f32,
	final_softcap: f32,
	swa_window:    u32,
	n_gpu:         u32,
	cpu_threads:   i32,
	tok_embd:      core.GenMat,
	output_norm:   u32,
	output:        core.GenMat,
	layers:        []MuseLayer,
	// Host scratch for CPU layers
	hx, hxn, hq, hk, hv, hagate, hmid, hop, hfg, hfu, hfh: []f32,
	// Optional DFlash 2 hidden-state taps (pre-layer residual for target_layer_ids)
	tap_layers:    []int,
	tap_buf:       []f32,       // [ubatch * len(tap_layers) * n_embd] interleaved per token (hybrid CPU mode)
	tap_gpu_buf:   core.Buffer, // .Device (interleaved [t][ti][D]) when 100% GPU, .Host staging when hybrid
	tap_on_gpu:    bool,
	weights, acts, kvbuf, params, io: core.Buffer,
	w_chunks:      [dynamic]core.Buffer,
	act:           MuseAct,
	p_mv:          core.Pipeline, // embed lookup fallback (generic_mv)
	p_ops:         core.Pipeline, // norms, RoPE, KV store, SwiGLU, sigmoid gate (generic_ops)
	p_attn:        core.Pipeline, // GQA SWA/global attention (generic_attn)
	p_m_attn:      core.Pipeline, // split-K GQA-grouped flash attention + fused sigmoid gate (muse_attn, hd == 128)
	use_m_attn:    bool,
	p_dops:        core.Pipeline, // batched GPU argmax (dflash_ops op=5,6)
	gemm:          core.GemmCtx,  // capability-driven GEMM dispatch: Q4_K fast path + multi-quant (zero vendor checks in model)
	has_q4k:       bool,          // any GPU-resident projection is Q4_K (needs the Q8_1 activation pre-quantize)
	fw:            core.FreeWeights,
	work_cb:       vk.CommandBuffer,
	pos:           u32,
}

@(private = "file")
muse_f_opt :: proc(g: ^core.GGUF_File, key: string, def: f64) -> f64 {
	v, ok := g.kv[key]
	if !ok do return def
	#partial switch x in v {
	case f64: return x
	case u64: return f64(x)
	case i64: return f64(x)
	}
	return def
}

@(private = "file")
muse_pk_f32 :: proc(p: ^core.Packer, t: ^core.GGUF_Tensor, dry: bool) -> u32 {
	n := int(t.dims[0] * t.dims[1])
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
	case:
		fmt.panicf("muse: unsupported norm type %v", t.type)
	}
	return u32(off / 4)
}

@(private = "file")
muse_pack_norms :: proc(m: ^MuseModel, p: ^core.Packer, dry: bool) {
	g := &m.gguf
	tn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}

	// Phase 1: Pack all small F32 norms + freeweights (< 4 MiB, bound to descriptor 0)
	m.output_norm = muse_pk_f32(p, core.gguf_tensor(g, "output_norm.weight"), dry)
	for il in 0 ..< int(m.n_layer) {
		L := &m.layers[il]
		if !L.on_gpu do continue
		L.attn_norm = muse_pk_f32(p, core.gguf_tensor(g, tn(il, "attn_norm.weight")), dry)
		L.ffn_norm = muse_pk_f32(p, core.gguf_tensor(g, tn(il, "ffn_norm.weight")), dry)
		L.post_attn_norm = muse_pk_f32(p, core.gguf_tensor(g, tn(il, "post_attention_norm.weight")), dry)
		L.post_ffn_norm = muse_pk_f32(p, core.gguf_tensor(g, tn(il, "post_ffw_norm.weight")), dry)
		L.q_norm = muse_pk_f32(p, core.gguf_tensor(g, tn(il, "attn_q_norm.weight")), dry)
		L.k_norm = muse_pk_f32(p, core.gguf_tensor(g, tn(il, "attn_k_norm.weight")), dry)
	}
	core.freeweights_pack(&m.fw, p, dry)
	if !dry do core.uploader_flush(m.ctx, &p.up)
}

@(private = "file")
muse_pack_q4k_chunks :: proc(m: ^MuseModel, up: ^core.Uploader) -> int {
	g := &m.gguf
	tn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}

	Item :: struct {
		dst: ^core.GenMat,
		t:   ^core.GGUF_Tensor,
		off: int,
	}
	items := make([dynamic]Item, 0, 2 + int(m.n_gpu) * 8)
	defer delete(items)

	append(&items, Item{&m.tok_embd, core.gguf_tensor(g, "token_embd.weight"), 0})
	append(&items, Item{&m.output, core.gguf_tensor(g, "output.weight"), 0})
	for il in 0 ..< int(m.n_layer) {
		L := &m.layers[il]
		if L.on_gpu {
			append(&items, Item{&L.wq, core.gguf_tensor(g, tn(il, "attn_q.weight")), 0})
			append(&items, Item{&L.wk, core.gguf_tensor(g, tn(il, "attn_k.weight")), 0})
			append(&items, Item{&L.wv, core.gguf_tensor(g, tn(il, "attn_v.weight")), 0})
			append(&items, Item{&L.wo, core.gguf_tensor(g, tn(il, "attn_output.weight")), 0})
			append(&items, Item{&L.wgate, core.gguf_tensor(g, tn(il, "attn_gate.weight")), 0})
			append(&items, Item{&L.ffn_gate, core.gguf_tensor(g, tn(il, "ffn_gate.weight")), 0})
			append(&items, Item{&L.ffn_up, core.gguf_tensor(g, tn(il, "ffn_up.weight")), 0})
			append(&items, Item{&L.ffn_down, core.gguf_tensor(g, tn(il, "ffn_down.weight")), 0})
		} else {
			L.h_attn_norm = core.gen_tensor_to_f32(core.gguf_tensor(g, tn(il, "attn_norm.weight")))
			L.h_ffn_norm = core.gen_tensor_to_f32(core.gguf_tensor(g, tn(il, "ffn_norm.weight")))
			L.h_post_attn_norm = core.gen_tensor_to_f32(core.gguf_tensor(g, tn(il, "post_attention_norm.weight")))
			L.h_post_ffn_norm = core.gen_tensor_to_f32(core.gguf_tensor(g, tn(il, "post_ffw_norm.weight")))
			L.h_q_norm = core.gen_tensor_to_f32(core.gguf_tensor(g, tn(il, "attn_q_norm.weight")))
			L.h_k_norm = core.gen_tensor_to_f32(core.gguf_tensor(g, tn(il, "attn_k_norm.weight")))
			L.wq = core.gen_host_mat(core.gguf_tensor(g, tn(il, "attn_q.weight")))
			L.wk = core.gen_host_mat(core.gguf_tensor(g, tn(il, "attn_k.weight")))
			L.wv = core.gen_host_mat(core.gguf_tensor(g, tn(il, "attn_v.weight")))
			L.wo = core.gen_host_mat(core.gguf_tensor(g, tn(il, "attn_output.weight")))
			L.wgate = core.gen_host_mat(core.gguf_tensor(g, tn(il, "attn_gate.weight")))
			L.ffn_gate = core.gen_host_mat(core.gguf_tensor(g, tn(il, "ffn_gate.weight")))
			L.ffn_up = core.gen_host_mat(core.gguf_tensor(g, tn(il, "ffn_up.weight")))
			L.ffn_down = core.gen_host_mat(core.gguf_tensor(g, tn(il, "ffn_down.weight")))
		}
	}

	// Split large raw-GGUF weights (any quant type) into <= 512 MiB VRAM chunks so AMDGPU/RADV TTM never pads/evicts a giant BO (2 GiB BOs bloat VRAM on RADV).
	MAX_CHUNK :: 512 << 20
	total_bytes := 0
	i := 0
	for i < len(items) {
		j := i
		sz := 0
		for j < len(items) {
			n := core.align_up(core.tensor_gpu_bytes(items[j].t), 256)
			if j > i && sz + n > MAX_CHUNK do break
			items[j].off = sz
			sz += n
			j += 1
		}
		buf := core.buffer_create(m.ctx, max(sz, 256), .Device, bda = true)
		bda := core.buffer_address(m.ctx, buf)
		append(&m.w_chunks, buf)
		chunk_ptr := &m.w_chunks[len(m.w_chunks) - 1]
		for k in i ..< j {
			t := items[k].t
			if core.elastic_is(t) { // Magnitude Elastic EQ1..EQ8: repacked blocks + row factors (core/elastic.odin), sliced to the planes the policy allows
				pl := core.elastic_plan(t)
				items[k].dst^ = core.elastic_genmat(t, pl, bda + u64(items[k].off))
				core.elastic_upload(m.ctx, up, chunk_ptr, items[k].off, g, t, pl)
				continue
			}
			items[k].dst^ = core.GenMat{
				type = t.type,
				K = u32(t.dims[0]),
				N = u32(t.dims[1]),
				byte_off = bda + u64(items[k].off),
				bias_off = 0xFFFFFFFF,
			}
			for o := 0; o < len(t.data); o += 32 << 20 {
				n := min(32 << 20, len(t.data) - o)
				dst := core.uploader_alloc(m.ctx, up, chunk_ptr, items[k].off + o, n)
				copy(dst, t.data[o:][:n])
			}
		}
		core.uploader_flush(m.ctx, up)
		total_bytes += sz
		i = j
	}
	return total_bytes
}

muse_load :: proc(m: ^MuseModel, ctx: ^core.VkCtx, path: string, n_ctx: u32, ubatch: u32, gpu_layers: int = -1, threads: int = 0, extra_vram_reserve: int = 0) -> bool {
	m.ctx = ctx
	ok: bool
	m.gguf, ok = core.gguf_open(path)
	if !ok do return false
	g := &m.gguf

	m.n_embd = u32(core.gguf_u(g, "muse-glimmer.embedding_length"))
	m.n_layer = u32(core.gguf_u(g, "muse-glimmer.block_count"))
	m.n_head = u32(core.gguf_u(g, "muse-glimmer.attention.head_count"))
	m.n_kv = u32(core.gguf_u(g, "muse-glimmer.attention.head_count_kv"))
	m.hd = u32(core.gguf_u_opt(g, "muse-glimmer.attention.key_length", 128))
	m.n_ff = u32(core.gguf_u(g, "muse-glimmer.feed_forward_length"))
	m.n_vocab = u32(core.gguf_tensor(g, "token_embd.weight").dims[1])
	m.n_ctx = n_ctx
	m.ubatch = min(ubatch, 128)
	m.eps = f32(muse_f_opt(g, "muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5))
	m.post_norm_eps = 1e-8
	m.rope_base = f32(muse_f_opt(g, "muse-glimmer.rope.freq_base", 500000.0))
	m.logit_scale = f32(muse_f_opt(g, "muse-glimmer.logit_scale", 1.0))
	m.final_softcap = f32(muse_f_opt(g, "muse-glimmer.final_logit_softcapping", 0.0))
	m.swa_window = u32(core.gguf_u_opt(g, "muse-glimmer.attention.sliding_window", 2048))
	m.cpu_threads = i32(threads)

	m.layers = make([]MuseLayer, m.n_layer)
	if swa_v, has := g.kv["muse-glimmer.attention.sliding_window_pattern"]; has {
		if arr, is_arr := swa_v.([]core.GGUF_Value); is_arr {
			for il in 0 ..< min(len(arr), int(m.n_layer)) {
				m.layers[il].is_swa = arr[il].(bool)
				m.layers[il].use_rope = m.layers[il].is_swa
			}
		}
	} else {
		for il in 0 ..< int(m.n_layer) {
			m.layers[il].is_swa = (il % 4) != 3
			m.layers[il].use_rope = m.layers[il].is_swa
		}
	}

	// Estimated GPU KV cache (f16 K + V) if every layer is resident
	swa_sz := u32(core.gguf_u_opt(g, "muse-glimmer.attention.sliding_window", 2048))
	kv_row := m.n_kv * m.hd
	layer_kv :: proc(m: ^MuseModel, il: int, swa_sz, n_ctx, kv_row: u32) -> int {
		cap := (m.layers[il].is_swa && swa_sz > 0) ? min(swa_sz + m.ubatch, n_ctx) : n_ctx
		return int(cap) * int(kv_row) * 2 * 2 // K + V, f16
	}
	vram := 0
	for i in 0 ..< int(ctx.mem_props.memoryHeapCount) {
		h := ctx.mem_props.memoryHeaps[i]
		if .DEVICE_LOCAL in h.flags do vram = max(vram, int(h.size))
	}
	kvo_est := 0 // kv elements
	for il in 0 ..< int(m.n_layer) do kvo_est += layer_kv(m, il, swa_sz, n_ctx, kv_row) / 2
	if core.eq_policy.vram_fit {
		// --eq-vram-fit: Elastic planes step down (bitplane slicing) until weights + KV + activations fit the device, so no layer spills to RAM
		if ts := core.elastic_tensors(g); len(ts) > 0 {
			defer delete(ts)
			max_k := int(max(m.n_ff, max(m.n_embd, m.n_head * m.hd)))
			acts := int(m.ubatch) * (int(m.n_vocab) + 3 * int(m.n_ff) + 4 * int(m.n_head * m.hd) + 4 * int(m.n_embd) + 2 * int(m.n_kv * m.hd) + max_k / 2) * 4 + (core.EQ_ROT_BYTES + (64 << 20))
			if !core.elastic_fit(ts[:], kvo_est * 2 + acts + (1 << 20) * int(m.n_layer), max(core.elastic_vram_bytes(vram) - (768 << 20) - extra_vram_reserve, 0)) {
				fmt.eprintln("muse-glimmer: --eq-vram-fit: the model does not fit this GPU even at 1 plane a tensor (EQ1)")
			}
		}
	}

	// Auto GPU/CPU dense layer split if gpu_layers < 0
	if gpu_layers >= 0 {
		m.n_gpu = u32(min(gpu_layers, int(m.n_layer)))
	} else {
		budget := max(vram - (1536 << 20) - extra_vram_reserve, 0)
		layer_w := proc(g: ^core.GGUF_File, il: int) -> int {
			lb := 0
			for s in ([8]string{"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_gate.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
				if t := core.gen_opt_t(g, fmt.tprintf("blk.%d.%s", il, s)); t != nil do lb += core.tensor_gpu_bytes(t)
			}
			return lb + (1 << 20)
		}
		used := core.tensor_gpu_bytes(core.gguf_tensor(g, "token_embd.weight")) + core.tensor_gpu_bytes(core.gguf_tensor(g, "output.weight"))
		all_w := used
		for il in 0 ..< int(m.n_layer) do all_w += layer_w(g, il)
		ng: u32 = 0
		if all_w + kvo_est * 2 + extra_vram_reserve <= max(vram - (512 << 20), 0) {
			ng = m.n_layer
		} else {
			for il in 0 ..< int(m.n_layer) {
				lb := layer_w(g, il) + layer_kv(m, il, swa_sz, n_ctx, kv_row)
				if used + lb <= budget {used += lb; ng += 1} else do break
			}
		}
		m.n_gpu = ng
	}
	for il in 0 ..< int(m.n_layer) do m.layers[il].on_gpu = u32(il) < m.n_gpu
	if m.n_gpu < m.n_layer {
		for il in int(m.n_gpu) ..< int(m.n_layer) {
			if t := core.gen_opt_t(g, fmt.tprintf("blk.%d.attn_q.weight", il)); t != nil && core.elastic_is(t) {
				fmt.eprintfln("muse-glimmer: Elastic (EQ1..EQ8) layers run on the GPU only, but %d of %d layers do not fit VRAM: pass --eq-vram-fit (or --eq-max-bits N) to slice them down, or a smaller tier",
					m.n_layer - m.n_gpu, m.n_layer)
				return false
			}
		}
	}

	core.freeweights_init(&m.fw, path, g, "muse-glimmer", m.n_embd, m.n_layer)

	p := core.Packer{ctx = ctx, dst = &m.weights}
	muse_pack_norms(m, &p, true)
	nsize := core.align_up(p.off, 256)
	m.weights = core.buffer_create(ctx, max(nsize, 256), .Device, bda = true)
	t0 := time.now()
	p.off = 0
	core.uploader_init(ctx, &p.up, 64 << 20)
	muse_pack_norms(m, &p, false)
	qsize := muse_pack_q4k_chunks(m, &p.up)
	core.uploader_destroy(ctx, &p.up)
	wsize := nsize + qsize
	if m.n_gpu == m.n_layer do core.gguf_close(&m.gguf)
	fmt.eprintfln("muse-glimmer: %dL (%d GPU + %d CPU) d=%d h=%d/%d hd=%d ff=%d V=%d | %.1f MiB VRAM (%d chunks) in %.2fs",
		m.n_layer, m.n_gpu, m.n_layer - m.n_gpu, m.n_embd, m.n_head, m.n_kv, m.hd, m.n_ff, m.n_vocab,
		f64(wsize) / (1 << 20), len(m.w_chunks), time.duration_seconds(time.since(t0)))

	// KV cache (f16)
	kvo: u32 = 0
	for &L in m.layers {
		L.kv_cap = (L.is_swa && m.swa_window > 0) ? min(m.swa_window + m.ubatch, n_ctx) : n_ctx
		if L.on_gpu {
			L.k_off = kvo; kvo += L.kv_cap * m.n_kv * m.hd
			L.v_off = kvo; kvo += L.kv_cap * m.n_kv * m.hd
		} else {
			L.h_k_cache = make([]f16, L.kv_cap * m.n_kv * m.hd)
			L.h_v_cache = make([]f16, L.kv_cap * m.n_kv * m.hd)
		}
	}
	m.kvbuf = core.buffer_create(ctx, max(int(kvo) * 2, 256), .Device)

	if m.n_gpu < m.n_layer {
		M := int(m.ubatch)
		m.hx = make([]f32, M * int(m.n_embd))
		m.hxn = make([]f32, M * int(m.n_embd))
		m.hq = make([]f32, M * int(m.n_head * m.hd))
		m.hk = make([]f32, M * int(m.n_kv * m.hd))
		m.hv = make([]f32, M * int(m.n_kv * m.hd))
		m.hagate = make([]f32, M * int(m.n_head * m.hd))
		m.hmid = make([]f32, M * int(m.n_head * m.hd))
		m.hop = make([]f32, M * int(m.n_embd))
		m.hfg = make([]f32, M * int(m.n_ff))
		m.hfu = make([]f32, M * int(m.n_ff))
		m.hfh = make([]f32, M * int(m.n_ff))
	}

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
	a.mid = A(&o, M * m.n_head * m.hd)
	a.op_out = A(&o, M * m.n_embd)
	a.fgate = A(&o, M * m.n_ff)
	a.fup = A(&o, M * m.n_ff)
	a.fh = A(&o, M * m.n_ff)
	a.logits = A(&o, M * m.n_vocab)
	a.argmax = A(&o, M * 128)
	max_k := max(m.n_ff, max(m.n_embd, m.n_head * m.hd))
	a.xq = A(&o, M * (max_k / 4))
	a.xd = A(&o, M * (max_k / 32))
	a.xs = A(&o, M * (max_k / 32))
	if m.hd == 128 && m.n_kv > 0 && m.n_head % m.n_kv == 0 {
		slots := max(M * 4, 16 * 32)
		a.attn_part = A(&o, slots * m.n_head * MUSE_ATTN_PART)
	}
	a.total = o

	m.acts = core.buffer_create(ctx, int(o) * 4, .Device)
	m.params = core.buffer_create(ctx, 16 + int(M) * 4 + 256, .Device_Host)
	m.io = core.buffer_create(ctx, int(M * m.n_vocab) * 4, .Host)
	core.vk_bind_buffers(ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})

	m.has_q4k = (m.output.type == .Q4_K) || (m.tok_embd.type == .Q4_K)
	has_non_q4k := m.output.type != .Q4_K
	has_eq := m.tok_embd.eq != 0 || m.output.eq != 0 // Magnitude Elastic EQ1..EQ8 anywhere: core.gemm's RHT256 + trellis kernels
	for &L in m.layers {
		if !L.on_gpu do continue
		for W in ([8]core.GenMat{L.wq, L.wk, L.wv, L.wo, L.wgate, L.ffn_gate, L.ffn_up, L.ffn_down}) {
			if W.eq != 0 do has_eq = true
			if W.type == .Q4_K do m.has_q4k = true
			else do has_non_q4k = true
		}
	}
	// Avoid compiling/dispatching generic_mv.comp when tok_embd and all GPU mats are Q4_K (eliminates 4.1 GiB RADV scratch BO!).
	if m.tok_embd.eq == 0 && (m.tok_embd.type != .Q4_K || (m.tok_embd.K % 256) != 0) {
		m.p_mv = core.pipeline_create(ctx, "muse_mv", core.SPV_GEN_MV)
	}
	m.p_ops = core.pipeline_create(ctx, "muse_ops", core.SPV_GEN_OPS)
	if m.hd == 128 && m.n_kv > 0 && m.n_head % m.n_kv == 0 {
		m.p_m_attn = core.pipeline_create(ctx, "muse_attn_splitk", SPV_MUSE_ATTN)
		m.use_m_attn = true
	} else {
		m.p_attn = core.pipeline_create(ctx, "muse_attn", core.SPV_GEN_ATTN)
	}
	m.p_dops = core.pipeline_create(ctx, "muse_dops", core.SPV_DFLASH_OPS)
	core.gemm_init(&m.gemm, ctx, want_q4k = true, want_multi = has_non_q4k, want_elastic = has_eq)
	core.freeweights_pipeline(&m.fw, ctx)
	m.work_cb = core.cmd_alloc(ctx)
	muse_reset(m)
	fmt.eprintfln("muse-glimmer: gemm=%s", core.gemm_q4k_name(&m.gemm))
	return true
}

// Serve prefix-cache rewind (target only; the DFlash drafter keeps its own state, so serve wires this only without -md).
// Full-attention KV is flat per absolute position. An SWA ring (slot = pos % kv_cap) keeps every row still needed at new_pos
// only while fewer than ubatch tokens were written past it, or while the ring never wrapped.
muse_rewind :: proc(m: ^MuseModel, new_pos: int) -> bool {
	if new_pos < 0 || new_pos > int(m.pos) do return false
	for L in m.layers {
		if L.is_swa && m.swa_window > 0 && m.pos > L.kv_cap && int(m.pos) - new_pos > int(m.ubatch) do return false
	}
	m.pos = u32(new_pos)
	return true
}

muse_reset :: proc(m: ^MuseModel) {
	m.pos = 0
	cb := m.work_cb
	core.cmd_begin(m.ctx, cb, true)
	vk.CmdFillBuffer(cb, m.acts.buf, 0, vk.DeviceSize(m.acts.size), 0)
	vk.CmdFillBuffer(cb, m.kvbuf.buf, 0, vk.DeviceSize(m.kvbuf.size), 0)
	core.cmd_end(cb)
	core.submit_wait(m.ctx, cb)
	for &L in m.layers {
		if !L.on_gpu {
			if len(L.h_k_cache) > 0 do slice.zero(L.h_k_cache)
			if len(L.h_v_cache) > 0 do slice.zero(L.h_v_cache)
		}
	}
}

muse_destroy :: proc(m: ^MuseModel) {
	core.buffer_destroy(m.ctx, &m.weights)
	for &ch in m.w_chunks do core.buffer_destroy(m.ctx, &ch)
	delete(m.w_chunks)
	core.buffer_destroy(m.ctx, &m.acts)
	core.buffer_destroy(m.ctx, &m.kvbuf)
	core.buffer_destroy(m.ctx, &m.params)
	core.buffer_destroy(m.ctx, &m.io)
	core.buffer_destroy(m.ctx, &m.tap_gpu_buf)
	if m.n_gpu < m.n_layer do core.gguf_close(&m.gguf)
}

muse_enable_taps :: proc(m: ^MuseModel, tap_layers: []int) {
	m.tap_layers = tap_layers
	n_taps := len(tap_layers)
	if n_taps == 0 do return
	m.tap_on_gpu = (m.n_gpu == m.n_layer)
	sz := int(m.ubatch) * n_taps * int(m.n_embd) * 4
	if m.tap_on_gpu {
		m.tap_gpu_buf = core.buffer_create(m.ctx, sz, .Device)
	} else {
		m.tap_buf = make([]f32, int(m.ubatch) * n_taps * int(m.n_embd))
		m.tap_gpu_buf = core.buffer_create(m.ctx, sz, .Host)
	}
}

@(private = "file")
muse_tap_index :: proc(m: ^MuseModel, il: int) -> int {
	for tl, i in m.tap_layers {
		if tl == il do return i
	}
	return -1
}

@(private = "file")
muse_quant_x :: proc(m: ^MuseModel, cb: vk.CommandBuffer, x_off, K, M: u32) {
	a := &m.act
	if m.has_q4k do core.gemm_q4k_prep(&m.gemm, cb, x_off, a.xq, a.xd, a.xs, K, M)
}

// Projection dispatch: Q4_K -> core.gemm_q4k (via gemm_mat, identical kernels); every other type -> multi-quant kernels.
@(private = "file")
muse_q4k_mm :: proc(m: ^MuseModel, cb: vk.CommandBuffer, W: core.GenMat, x_off, y_off, M: u32) {
	a := &m.act
	core.gemm_mat(&m.gemm, cb, W, x_off, a.xq, a.xd, a.xs, y_off, M)
}

@(private = "file")
muse_rmsnorm :: proc(m: ^MuseModel, cb: vk.CommandBuffer, x_off, y_off, w_off, D, M: u32, add_off: u32 = 0, post_add: bool = false, eps: f32 = -1) {
	e := eps > 0 ? eps : m.eps
	pc := [12]u32{0, x_off, add_off, y_off, w_off, 0xFFFFFFFF, D, 0, 0, post_add ? 1 : 0, core.f32w(e), 0}
	core.cmd_dispatch(cb, m.ctx, m.p_ops, 1, M, 1, pc[:])
	core.cmd_barrier(cb)
}

@(private = "file")
muse_cpu_layer :: proc(m: ^MuseModel, il: int, M: int) {
	L := &m.layers[il]
	D := int(m.n_embd)
	nh, nkv, hd := int(m.n_head), int(m.n_kv), int(m.hd)

	core.cpu_rmsnorm(m.hx, m.hxn, L.h_attn_norm, D, M, m.eps)
	muse_cpu_mat(L.wq, M, raw_data(m.hxn), raw_data(m.hq), m.cpu_threads)
	muse_cpu_mat(L.wk, M, raw_data(m.hxn), raw_data(m.hk), m.cpu_threads)
	muse_cpu_mat(L.wv, M, raw_data(m.hxn), raw_data(m.hv), m.cpu_threads)
	muse_cpu_mat(L.wgate, M, raw_data(m.hxn), raw_data(m.hagate), m.cpu_threads)

	core.cpu_rope(m.hq, L.h_q_norm, nil, nh, hd, M, int(m.pos), false, L.use_rope, m.rope_base, m.eps)
	core.cpu_rope(m.hk, L.h_k_norm, nil, nkv, hd, M, int(m.pos), false, L.use_rope, m.rope_base, m.eps)

	kv_row := nkv * hd
	kv_cap := int(L.kv_cap)
	for t in 0 ..< M {
		slot := (int(m.pos) + t) % kv_cap
		for i in 0 ..< kv_row {
			L.h_k_cache[slot * kv_row + i] = f16(m.hk[t * kv_row + i])
			L.h_v_cache[slot * kv_row + i] = f16(m.hv[t * kv_row + i])
		}
	}

	scale := f32(1.0 / math.sqrt(f64(hd)))
	swa := L.is_swa ? int(m.swa_window) : 0
	acc := make([]f32, hd, context.temp_allocator)
	for t in 0 ..< M {
		end_pos := int(m.pos) + t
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
				vrow := L.h_v_cache[slot * kv_row + kvh * hd:slot * kv_row + (kvh + 1) * hd]
				dot: f32 = 0
				for i in 0 ..< hd do dot += qrow[i] * f32(krow[i])
				sc := dot * scale
				m_new := max(mv, sc)
				alpha := math.exp(mv - m_new)
				pv := math.exp(sc - m_new)
				lv = lv * alpha + pv
				mv = m_new
				for i in 0 ..< hd do acc[i] = acc[i] * alpha + pv * f32(vrow[i])
			}
			inv_l: f32 = lv > 0 ? 1.0 / lv : 0
			orow := m.hmid[(t * nh + h) * hd:(t * nh + h + 1) * hd]
			grow := m.hagate[(t * nh + h) * hd:(t * nh + h + 1) * hd]
			for i in 0 ..< hd do orow[i] = acc[i] * inv_l / (1.0 + math.exp(-grow[i]))
		}
	}

	muse_cpu_mat(L.wo, M, raw_data(m.hmid), raw_data(m.hop), m.cpu_threads)
	core.cpu_rmsnorm(m.hop, m.hx, L.h_post_attn_norm, D, M, m.post_norm_eps, m.hx)

	core.cpu_rmsnorm(m.hx, m.hxn, L.h_ffn_norm, D, M, m.eps)
	muse_cpu_mat(L.ffn_gate, M, raw_data(m.hxn), raw_data(m.hfg), m.cpu_threads)
	muse_cpu_mat(L.ffn_up, M, raw_data(m.hxn), raw_data(m.hfu), m.cpu_threads)
	nff := int(m.n_ff)
	for i in 0 ..< M * nff {
		g := m.hfg[i]
		m.hfh[i] = (g / (1.0 + math.exp(-g))) * m.hfu[i]
	}
	muse_cpu_mat(L.ffn_down, M, raw_data(m.hfh), raw_data(m.hop), m.cpu_threads)
	core.cpu_rmsnorm(m.hop, m.hx, L.h_post_ffn_norm, D, M, m.post_norm_eps, m.hx)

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

muse_forward_impl :: proc(m: ^MuseModel, toks: []i32, all_logits: bool, transform_logits: bool, gpu_argmax: bool) -> (logits: []f32, argmax_ids: []i32) {
	M := u32(len(toks))
	assert(M >= 1 && M <= m.ubatch)
	pw := ([^]u32)(m.params.mapped)
	pw[0] = m.pos
	pw[1] = M
	pw[2] = m.pos + M
	pw[3] = 0
	pt := ([^]i32)(&pw[4])
	for tok, i in toks do pt[i] = tok

	c := m.ctx
	a := &m.act
	if len(m.tap_layers) > 0 {
		core.vk_bind_buffers(c, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
	}
	cb := m.work_cb
	core.cmd_begin(c, cb, true)

	// 1. Token embeddings + weightless embd_norm
	emb_addr := m.tok_embd.byte_off
	if m.tok_embd.eq != 0 {
		core.gemm_elastic_embed(&m.gemm, cb, m.tok_embd, a.x, M)
	} else if m.tok_embd.type == .Q4_K && (m.tok_embd.K % 256) == 0 {
		pe := [12]u32{u32(emb_addr), u32(emb_addr >> 32), m.tok_embd.N, m.tok_embd.K, M, 0, a.x, 0, 0, 5, 0, 0}
		core.cmd_dispatch(cb, c, m.gemm.p_q4k_dp4a[1], 1, M, 1, pe[:])
	} else {
		pe := [12]u32{u32(emb_addr), u32(emb_addr >> 32), u32(m.tok_embd.type), m.tok_embd.N, m.tok_embd.K, 0, a.x, 1, 0, 0, core.f32w(1.0), 0xFFFFFFFF}
		core.cmd_dispatch(cb, c, m.p_mv, 1, M, 1, pe[:])
	}
	core.cmd_barrier(cb)
	muse_rmsnorm(m, cb, a.x, a.x, 0xFFFFFFFF, m.n_embd, M)

	// 2a. GPU layers [0 .. n_gpu - 1]
	has_gpu_tap := false
	for il in 0 ..< int(m.n_gpu) {
		L := &m.layers[il]
		if ti := muse_tap_index(m, il); ti >= 0 {
			has_gpu_tap = true
			if m.tap_on_gpu {
				// Copy directly into interleaved [t][ti][D] layout in VRAM (zero PCIe bounce!).
				regs: [128]vk.BufferCopy
				tap_w := u32(len(m.tap_layers)) * m.n_embd
				for t in 0 ..< M {
					regs[t] = vk.BufferCopy{
						srcOffset = vk.DeviceSize((a.x + t * m.n_embd) * 4),
						dstOffset = vk.DeviceSize((t * tap_w + u32(ti) * m.n_embd) * 4),
						size      = vk.DeviceSize(m.n_embd * 4),
					}
				}
				vk.CmdCopyBuffer(cb, m.acts.buf, m.tap_gpu_buf.buf, M, &regs[0])
			} else {
				tbytes := vk.DeviceSize(M * m.n_embd * 4)
				rc := vk.BufferCopy{
					srcOffset = vk.DeviceSize(a.x * 4),
					dstOffset = vk.DeviceSize(u32(ti) * M * m.n_embd * 4),
					size      = tbytes,
				}
				vk.CmdCopyBuffer(cb, m.acts.buf, m.tap_gpu_buf.buf, 1, &rc)
			}
		}
		muse_rmsnorm(m, cb, a.x, a.xn, L.attn_norm, m.n_embd, M)
		// Single Q8_1 pre-quantize shared by Q, K, V, and attn_gate!
		muse_quant_x(m, cb, a.xn, m.n_embd, M)
		muse_q4k_mm(m, cb, L.wq, a.xn, a.q, M)
		muse_q4k_mm(m, cb, L.wk, a.xn, a.k, M)
		muse_q4k_mm(m, cb, L.wv, a.xn, a.v, M)
		muse_q4k_mm(m, cb, L.wgate, a.xn, a.agate, M)
		core.cmd_barrier(cb)

		rflags: u32 = L.use_rope ? 0 : 2 // interleaved NORM RoPE on SWA, NoPE on global
		pq := [12]u32{4, a.q, 0, 0, L.q_norm, 0xFFFFFFFF, m.n_head, 0, m.hd, rflags, core.f32w(m.rope_base), core.f32w(m.eps)}
		core.cmd_dispatch(cb, c, m.p_ops, m.n_head, M, 1, pq[:])
		pk := [12]u32{4, a.k, 0, 0, L.k_norm, 0xFFFFFFFF, m.n_kv, 0, m.hd, rflags, core.f32w(m.rope_base), core.f32w(m.eps)}
		core.cmd_dispatch(cb, c, m.p_ops, m.n_kv, M, 1, pk[:])
		core.cmd_barrier(cb)

		pkv := [12]u32{5, a.k, a.v, L.k_off, L.v_off, 0xFFFFFFFF, m.n_kv * m.hd, 0, L.kv_cap, 0, 0, 0}
		core.cmd_dispatch(cb, c, m.p_ops, (m.n_kv * m.hd + 255) / 256, M, 1, pkv[:])
		core.cmd_barrier(cb)

		swa_arg := L.is_swa ? m.swa_window : 0
		if m.use_m_attn {
			// Split-K, GQA-grouped flash attention; the sigmoid gate is fused (no separate op-7 dispatch).
			seq_len := m.pos + M
			if L.is_swa && m.swa_window > 0 do seq_len = min(seq_len, m.swa_window + M)
			n_splits: u32 = M <= 16 ? clamp(seq_len / 64, 1, MUSE_MAX_SPLITS) : clamp(seq_len / 256, 1, 4)
			hpk := m.n_head / m.n_kv
			qpw := min(u32(4), hpk)
			gpk := (hpk + qpw - 1) / qpw
			pm := [14]u32{
				a.q, m.n_head * m.hd, L.k_off, L.v_off, a.mid, a.agate, m.n_head,
				m.n_kv, L.kv_cap, swa_arg, core.f32w(1.0 / math.sqrt(f32(m.hd))),
				n_splits, a.attn_part, 0,
			}
			core.cmd_dispatch(cb, c, m.p_m_attn, m.n_kv * gpk, n_splits, M, pm[:])
			core.cmd_barrier(cb)
			if n_splits > 1 {
				pm[13] = 1
				core.cmd_dispatch(cb, c, m.p_m_attn, m.n_head, M, 1, pm[:])
				core.cmd_barrier(cb)
			}
		} else {
			pa := [14]u32{
				a.q, m.n_head * m.hd, L.k_off, L.v_off, a.mid, 0xFFFFFFFF, m.n_head,
				m.n_head, m.n_kv, m.hd, L.kv_cap, swa_arg,
				core.f32w(1.0 / math.sqrt(f32(m.hd))), 0,
			}
			core.cmd_dispatch(cb, c, m.p_attn, m.n_head, M, 1, pa[:])
			core.cmd_barrier(cb)

			pg := [12]u32{7, a.mid, a.agate, a.mid, 0xFFFFFFFF, 0xFFFFFFFF, M * m.n_head * m.hd, 0, 0, 0, 0, 0}
			core.cmd_dispatch(cb, c, m.p_ops, (M * m.n_head * m.hd + 255) / 256, 1, 1, pg[:])
			core.cmd_barrier(cb)
		}

		muse_quant_x(m, cb, a.mid, m.n_head * m.hd, M)
		muse_q4k_mm(m, cb, L.wo, a.mid, a.op_out, M)
		core.cmd_barrier(cb)
		muse_rmsnorm(m, cb, a.op_out, a.x, L.post_attn_norm, m.n_embd, M, add_off = a.x, post_add = true, eps = m.post_norm_eps)

		// FFN: single Q8_1 pre-quantize shared by gate and up!
		muse_rmsnorm(m, cb, a.x, a.xn, L.ffn_norm, m.n_embd, M)
		muse_quant_x(m, cb, a.xn, m.n_embd, M)
		muse_q4k_mm(m, cb, L.ffn_gate, a.xn, a.fgate, M)
		muse_q4k_mm(m, cb, L.ffn_up, a.xn, a.fup, M)
		core.cmd_barrier(cb)

		pact := [12]u32{2, a.fgate, a.fup, a.fh, 0xFFFFFFFF, 0xFFFFFFFF, m.n_ff, 0, 0, 0, 0, 0}
		core.cmd_dispatch(cb, c, m.p_ops, (m.n_ff + 255) / 256, M, 1, pact[:])
		core.cmd_barrier(cb)

		muse_quant_x(m, cb, a.fh, m.n_ff, M)
		muse_q4k_mm(m, cb, L.ffn_down, a.fh, a.op_out, M)
		core.cmd_barrier(cb)
		muse_rmsnorm(m, cb, a.op_out, a.x, L.post_ffn_norm, m.n_embd, M, add_off = a.x, post_add = true, eps = m.post_norm_eps)

		core.freeweights_apply(&m.fw, cb, c, il, a.x, m.n_embd, M)
	}

	// 2b. CPU-offloaded layers [n_gpu .. n_layer - 1] (single PCIe round-trip!)
	if m.n_gpu < m.n_layer {
		xbytes := vk.DeviceSize(M * m.n_embd * 4)
		r_down := vk.BufferCopy{srcOffset = vk.DeviceSize(a.x * 4), dstOffset = 0, size = xbytes}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &r_down)
		hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
		core.cmd_end(cb)
		core.submit_wait(c, cb)

		n_x := int(M * m.n_embd)
		copy(m.hx[:n_x], slice.reinterpret([]f32, m.io.mapped[:n_x * 4]))
		n_taps := len(m.tap_layers)
		D := int(m.n_embd)
		for il in int(m.n_gpu) ..< int(m.n_layer) {
			if ti := muse_tap_index(m, il); ti >= 0 {
				for t in 0 ..< int(M) {
					dst := m.tap_buf[(t * n_taps + ti) * D:(t * n_taps + ti + 1) * D]
					copy(dst, m.hx[t * D:(t + 1) * D])
				}
			}
			muse_cpu_layer(m, il, int(M))
		}
		copy(slice.reinterpret([]f32, m.io.mapped[:n_x * 4]), m.hx[:n_x])

		core.cmd_begin(c, cb, true)
		r_up := vk.BufferCopy{srcOffset = 0, dstOffset = vk.DeviceSize(a.x * 4), size = xbytes}
		vk.CmdCopyBuffer(cb, m.io.buf, m.acts.buf, 1, &r_up)
		ub := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.SHADER_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &ub, 0, nil, 0, nil)
	}

	// 3. Final norm + LM head (Q4_K fast path or any GSQ-RCO quant) (+ GPU argmax or full logit readback)
	n_out_toks := all_logits ? M : 1
	if all_logits {
		muse_rmsnorm(m, cb, a.x, a.xn, m.output_norm, m.n_embd, M)
		muse_quant_x(m, cb, a.xn, m.n_embd, M)
		muse_q4k_mm(m, cb, m.output, a.xn, a.logits, M)
		core.cmd_barrier(cb)
	} else {
		last_x := a.x + (M - 1) * m.n_embd
		muse_rmsnorm(m, cb, last_x, a.xn, m.output_norm, m.n_embd, 1)
		muse_quant_x(m, cb, a.xn, m.n_embd, 1)
		muse_q4k_mm(m, cb, m.output, a.xn, a.logits, 1)
		core.cmd_barrier(cb)
	}
	if gpu_argmax {
		pa1 := [9]u32{5, a.logits, a.argmax, 0xFFFFFFFF, 0xFFFFFFFF, m.n_vocab, 0, 0, 0}
		core.cmd_dispatch(cb, c, m.p_dops, 64, n_out_toks, 1, pa1[:])
		core.cmd_barrier(cb)
		pa2 := [9]u32{6, a.argmax, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, m.n_vocab, 0, 0, 0}
		core.cmd_dispatch(cb, c, m.p_dops, 1, n_out_toks, 1, pa2[:])
		hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.SHADER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.COMPUTE_SHADER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	} else {
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.logits * 4), dstOffset = 0, size = vk.DeviceSize(n_out_toks * m.n_vocab * 4)}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
		hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	}
	core.cmd_end(cb)
	t_sub0 := time.tick_now()
	core.submit_wait(c, cb)
	t_sub_ms := time.duration_milliseconds(time.tick_since(t_sub0))
	m.pos += M

	t_tap0 := time.tick_now()
	if has_gpu_tap && !m.tap_on_gpu {
		n_taps := len(m.tap_layers)
		D := int(m.n_embd)
		src_all := slice.reinterpret([]f32, m.tap_gpu_buf.mapped[:int(M) * n_taps * D * 4])
		for il in 0 ..< int(m.n_gpu) {
			if ti := muse_tap_index(m, il); ti >= 0 {
				base := ti * int(M) * D
				for t in 0 ..< int(M) {
					dst := m.tap_buf[(t * n_taps + ti) * D:(t * n_taps + ti + 1) * D]
					copy(dst, src_all[base + t * D:base + (t + 1) * D])
				}
			}
		}
	}
	if os.get_env("GOJO_MUSE_PROF", context.temp_allocator) != "" && all_logits {
		fmt.eprintfln("  [prof M=%d] gpu=%.2f ms tap_copy=%.2f ms", M, t_sub_ms, time.duration_milliseconds(time.tick_since(t_tap0)))
	}

	if gpu_argmax {
		return nil, slice.reinterpret([]i32, m.io.mapped[:int(n_out_toks) * 4])
	}
	n_out := int(n_out_toks * m.n_vocab)
	out := slice.reinterpret([]f32, m.io.mapped[:n_out * 4])
	if transform_logits {
		if m.logit_scale != 1.0 {
			ls := m.logit_scale
			for &v in out do v *= ls
		}
		if m.final_softcap > 0 {
			cap := m.final_softcap
			for &v in out do v = cap * f32(math.tanh(f64(v / cap)))
		}
	}
	return out, nil
}

muse_forward :: proc(m: ^MuseModel, toks: []i32, all_logits: bool, transform_logits: bool = true) -> []f32 {
	out, _ := muse_forward_impl(m, toks, all_logits, transform_logits, false)
	return out
}

muse_forward_argmax :: proc(m: ^MuseModel, toks: []i32, all_logits: bool) -> []i32 {
	_, ids := muse_forward_impl(m, toks, all_logits, false, true)
	return ids
}

@(private = "file")
muse_argmax :: proc(v: []f32) -> int {
	bi := 0
	bv := v[0]
	for i in 1 ..< len(v) {
		if v[i] > bv {bv = v[i]; bi = i}
	}
	return bi
}

muse_verify_eval :: proc(ctx: ^core.VkCtx, a: core.Args, prompt, ref_toks: []i32, ref_logits: []f32, V: int) -> (res: core.VerifyResult) {
	n_gen := len(ref_toks)
	n_ctx := a.n_ctx > 0 ? a.n_ctx : max(len(prompt) + n_gen + 16, 512)
	m: MuseModel
	if !muse_load(&m, ctx, a.model, u32(n_ctx), u32(a.ubatch), a.gpu_layers, a.threads) do return
	defer muse_destroy(&m)

	logits: []f32
	for off := 0; off < len(prompt); off += int(m.ubatch) {
		end := min(off + int(m.ubatch), len(prompt))
		logits = muse_forward(&m, prompt[off:end], false)
	}

	sum_kld: f64 = 0
	max_kld: f64 = 0
	same_top := 0
	k0, st0 := core.kl_divergence_logits(ref_logits[:V], logits[:V])
	sum_kld += k0; max_kld = max(max_kld, k0)
	if st0 do same_top += 1

	t0 := time.tick_now()
	for step in 1 ..< n_gen {
		tk := [1]i32{ref_toks[step - 1]}
		logits = muse_forward(&m, tk[:], false)
		ks, sts := core.kl_divergence_logits(ref_logits[step * V:(step + 1) * V], logits[:V])
		sum_kld += ks; max_kld = max(max_kld, ks)
		if sts do same_top += 1
	}
	dt := time.duration_seconds(time.tick_since(t0))
	res.mean_kld = sum_kld / f64(n_gen)
	res.max_kld = max_kld
	res.same_top_pct = 100.0 * f64(same_top) / f64(n_gen)
	res.tps = n_gen > 1 && dt > 0 ? f64(n_gen - 1) / dt : 0
	res.ok = true
	return
}

cmd_muse_gen :: proc(ctx: ^core.VkCtx, a: core.Args) {
	prompt := core.generic_parse_prompt(a)
	defer delete(prompt)
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : max(len(prompt) + a.n_gen + 32, 512))
	extra_vram := 0
	if a.draft_model != "" {
		if fi, err := os.stat(a.draft_model, context.temp_allocator); err == nil {
			extra_vram = int(fi.size) + (192 << 20)
		} else {
			extra_vram = 3200 << 20
		}
	}
	m: MuseModel
	if !muse_load(&m, ctx, a.model, n_ctx, u32(a.ubatch), a.gpu_layers, a.threads, extra_vram) do return
	defer muse_destroy(&m)

	if a.draft_model != "" {
		muse_dflash2_generate(&m, a, prompt[:])
		return
	}

	t0 := time.tick_now()
	tok: i32 = 0
	for off := 0; off < len(prompt); off += int(m.ubatch) {
		end := min(off + int(m.ubatch), len(prompt))
		tok = muse_forward_argmax(&m, prompt[off:end], false)[0]
	}
	pf_ms := time.duration_milliseconds(time.tick_since(t0))

	out_toks := make([]i32, a.n_gen)
	defer delete(out_toks)
	out_toks[0] = tok

	t1 := time.tick_now()
	for step in 1 ..< a.n_gen {
		tk := [1]i32{tok}
		tok = muse_forward_argmax(&m, tk[:], false)[0]
		out_toks[step] = tok
	}
	gen_ms := time.duration_milliseconds(time.tick_since(t1))
	fmt.eprintfln("muse-glimmer: prefill %d tok in %.1f ms (%.1f t/s) | gen %d tok in %.1f ms (%.2f t/s)",
		len(prompt), pf_ms, f64(len(prompt)) * 1000.0 / max(pf_ms, 0.001),
		a.n_gen, gen_ms, f64(max(a.n_gen - 1, 1)) * 1000.0 / max(gen_ms, 0.001))
	for tok_id, i in out_toks {
		if i > 0 do fmt.print(",")
		fmt.print(tok_id)
	}
	fmt.println()
}

cmd_muse_kld :: proc(ctx: ^core.VkCtx, a: core.Args) {
	if a.file == "" {fmt.eprintln("muse kld: need -f base.kld"); return}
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

	m: MuseModel
	if !muse_load(&m, ctx, a.model, u32(n_ctx), u32(min(a.ubatch, n_ctx)), a.gpu_layers, a.threads) do return
	defer muse_destroy(&m)
	assert(int(m.n_vocab) == n_vocab)

	st: core.KLD_Stats
	t0 := time.tick_now()
	for ch in 0 ..< n_chunk {
		muse_reset(&m)
		ctoks := tokens[ch * n_ctx:(ch + 1) * n_ctx]
		c_before := st.count
		k_before := st.sum_kld
		s_before := st.n_same_top
		for p0 := 0; p0 < n_ctx - 1; p0 += int(m.ubatch) {
			p1 := min(p0 + int(m.ubatch), n_ctx - 1)
			logits := muse_forward(&m, ctoks[p0:p1], true)
			for t in p0 ..< p1 {
				if t < first do continue
				ei := t - first
				base := lp[ch * per_chunk + ei * nv:][:nv]
				core.kld_token(logits[(t - p0) * n_vocab:(t - p0 + 1) * n_vocab], base, int(ctoks[t + 1]), &st)
			}
		}
		dn := st.count - c_before
		fmt.eprintfln("chunk %d/%d  mean KLD %.6f  same top %.2f%%",
			ch + 1, n_chunk, (st.sum_kld - k_before) / f64(dn), 100.0 * f64(st.n_same_top - s_before) / f64(dn))
	}
	mean := st.sum_kld / f64(st.count)
	sd := math.sqrt(max(st.sum_kld2 / f64(st.count) - mean * mean, 0.0))
	fmt.printfln("muse-glimmer KLD (%d chunks, %d pos, %.1fs): %.6f ± %.6f | same top %.2f%% | PPL %.4f (base %.4f)",
		n_chunk, st.count, time.duration_seconds(time.tick_since(t0)),
		mean, sd, 100.0 * f64(st.n_same_top) / f64(st.count),
		math.exp(st.sum_nll / f64(st.count)), math.exp(st.sum_nll_base / f64(st.count)))
}

MuseServeCtx :: struct {
	m:           MuseModel,
	df:          MuseDFlash2,
	has_df:      bool,
	draft_limit: int,
	draft_buf:   []i32,
	verify_buf:  []i32,
	pending_inj: int,
	q_toks:      [32]i32,
	q_head:      int,
	q_len:       int,
	q_expect_in: i32,
}

cmd_muse_serve :: proc(ctx: ^core.VkCtx, a: core.Args) {
	tok: core.Tokenizer
	if !core.tokenizer_load(&tok, a.model) do return
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : 4096)
	extra_vram := 0
	if a.draft_model != "" {
		if fi, err := os.stat(a.draft_model, context.temp_allocator); err == nil {
			extra_vram = int(fi.size) + (192 << 20)
		} else {
			extra_vram = 3200 << 20
		}
	}
	sc: MuseServeCtx
	if !muse_load(&sc.m, ctx, a.model, n_ctx, u32(a.ubatch), a.gpu_layers, a.threads, extra_vram) do return
	defer muse_destroy(&sc.m)
	if a.draft_model != "" {
		if !muse_dflash2_load(&sc.df, ctx, a.draft_model, sc.m.n_ctx, sc.m.n_vocab, a.draft_p_min) do return
		sc.has_df = true
		sc.draft_limit = a.draft
		sc.draft_buf = make([]i32, sc.df.block_size)
		sc.verify_buf = make([]i32, sc.df.block_size)
		muse_enable_taps(&sc.m, sc.df.target_layers[:])
	}
	defer if sc.has_df {
		muse_dflash2_destroy(&sc.df)
		delete(sc.draft_buf)
		delete(sc.verify_buf)
	}
	be := core.ServeBackend{
		userdata = &sc,
		reset = proc(u: rawptr) {
			s := (^MuseServeCtx)(u)
			muse_reset(&s.m)
			if s.has_df {
				s.df.ctx_pos = 0
				s.pending_inj = 0
				s.q_head = 0
				s.q_len = 0
			}
		},
		prefill = proc(u: rawptr, toks: []i32) -> i32 {
			s := (^MuseServeCtx)(u)
			if s.has_df {
				// If previous turn stopped mid-queue (EOS / max_tok), rewind unconsumed KV positions and flush accepted taps.
				if s.q_len > 0 {
					s.m.pos -= u32(s.q_len)
					s.pending_inj = max(s.pending_inj - s.q_len, 0)
					s.q_head = 0
					s.q_len = 0
				}
				if s.pending_inj > 0 {
					muse_dflash2_inject(&s.df, &s.m, s.pending_inj)
					s.pending_inj = 0
				}
			}
			out_tok: i32 = 0
			for off := 0; off < len(toks); off += int(s.m.ubatch) {
				end := min(off + int(s.m.ubatch), len(toks))
				out_tok = muse_forward_argmax(&s.m, toks[off:end], false)[0]
				if s.has_df do muse_dflash2_inject(&s.df, &s.m, end - off)
			}
			return out_tok
		},
		decode = proc(u: rawptr, id: i32) -> i32 {
			s := (^MuseServeCtx)(u)
			if !s.has_df {
				tk := [1]i32{id}
				return muse_forward_argmax(&s.m, tk[:], false)[0]
			}
			if s.q_len > 0 && id == s.q_expect_in {
				next := s.q_toks[s.q_head]
				s.q_head += 1
				s.q_len -= 1
				s.q_expect_in = next
				return next
			}
			if s.q_len > 0 {
				s.m.pos -= u32(s.q_len)
				s.pending_inj = max(s.pending_inj - s.q_len, 0)
				s.q_head = 0
				s.q_len = 0
			}
			k := muse_dflash2_inject_and_draft(&s.df, &s.m, s.pending_inj, id, s.draft_buf[:])
			if s.draft_limit > 0 && k > s.draft_limit do k = s.draft_limit
			// Never exceed n_ctx - 1 during verify
			avail := int(s.m.n_ctx) - int(s.m.pos) - 1
			if k > avail do k = max(avail, 0)

			s.verify_buf[0] = id
			for i in 0 ..< k do s.verify_buf[1 + i] = s.draft_buf[i]
			pos_before := s.m.pos
			vpreds := muse_forward_argmax(&s.m, s.verify_buf[:1 + k], true)

			acc := 0
			next_tok: i32 = 0
			for i in 0 ..< k {
				pred := vpreds[i]
				if pred == s.draft_buf[i] {
					acc += 1
				} else {
					next_tok = pred
					break
				}
			}
			if acc == k do next_tok = vpreds[k]

			s.m.pos = pos_before + u32(1 + acc)
			s.pending_inj = 1 + acc

			if acc == 0 {
				s.q_head = 0
				s.q_len = 0
				return next_tok
			}
			// Return draft_buf[0] now; queue draft_buf[1..acc-1] followed by bonus next_tok.
			out0 := s.draft_buf[0]
			qn := 0
			for i in 1 ..< acc {
				s.q_toks[qn] = s.draft_buf[i]
				qn += 1
			}
			s.q_toks[qn] = next_tok
			qn += 1
			s.q_head = 0
			s.q_len = qn
			s.q_expect_in = out0
			return out0
		},
	}
	if !sc.has_df do be.rewind = proc(u: rawptr, new_pos: int) -> bool {return muse_rewind(&(^MuseServeCtx)(u).m, new_pos)}
	// Host logits (scaled + softcapped) enable stochastic sampling. DFlash 2 verifies drafts against greedy argmax, so with
	// -md the logit hooks stay nil and serve falls back to greedy decoding (also reported by /props).
	if !sc.has_df {
		be.prefill_logits = proc(u: rawptr, toks: []i32) -> []f32 {
			s := (^MuseServeCtx)(u)
			logits: []f32
			for off := 0; off < len(toks); off += int(s.m.ubatch) {
				logits = muse_forward(&s.m, toks[off:min(off + int(s.m.ubatch), len(toks))], false)
			}
			return logits
		}
		be.decode_logits = proc(u: rawptr, id: i32) -> []f32 {
			s := (^MuseServeCtx)(u)
			tk := [1]i32{id}
			return muse_forward(&s.m, tk[:], false)
		}
	}
	core.serve_run(&tok, be, a.model, a.host, a.port, int(n_ctx), a.alias)
}

// ---------------------------------------------------------------- DFlash 2 Drafter for Muse Glimmer 1.5

DF2_Q8Mat :: struct {
	qs_off: u32, // uvec4 units in df.weights
	d_off:  u32, // f16 units in df.weights
	N, K:   u32,
	raw:    bool,
	gen:    core.GenMat, // valid when raw
}

// Alias: a DFlash 2 matrix is either a repacked Q8_0 (raw == false) or a raw-GGUF BDA GenMat (raw == true: Q4_K, BF16, ...).
DF2_Mat :: DF2_Q8Mat

DF2_RawItem :: struct {
	dst: ^DF2_Mat,
	t:   ^core.GGUF_Tensor,
	off: int,
}

DF2_Layer :: struct {
	attn_norm, ffn_norm: u32,
	q_norm, k_norm:      u32,
	attn_conv_base:      u32, // f32 [2, 2, D]
	ffn_conv_base:       u32, // f32 [2, 2, D]
	attn_conv_proj:      DF2_Mat,
	ffn_conv_proj:       DF2_Mat,
	wq, wk, wv, wo:      DF2_Mat,
	ffn_gate, ffn_up, ffn_down: DF2_Mat,
	ck_off, cv_off:      u32, // f16 offsets in df.kvbuf
}

MuseDFlash2 :: struct {
	ctx:             ^core.VkCtx,
	gguf:            core.GGUF_File,
	n_layer:         u32,
	n_embd:          u32,
	n_head:          u32,
	n_kv:            u32,
	hd:              u32,
	n_ff:            u32,
	block_size:      u32,
	conv_group_size: u32,
	selector_rank:   u32,
	selector_top_k:  u32,
	swa_win:         u32,
	mask_token_id:   i32,
	eps:             f32,
	rope_base:       f32,
	logit_scale:     f32,
	final_softcap:   f32,
	p_min:           f32,
	target_layers:   [dynamic]int,
	enc_norm:        u32,
	output_norm:     u32,
	fc:              DF2_Mat,
	sel_hidden:      DF2_Mat,
	// Zero-copy mmap pointers for selector_prev / selector_next [rank, n_vocab] Q8_0 (CPU fallback / qwen35 reuse)
	h_sel_prev:      [^]u8,
	h_sel_next:      [^]u8,
	// Optional GPU-resident Q8_0 selector tables for zero-readback GPU selector walk (skip 12.1 MB logit copy)
	sel_buf:         core.Buffer,
	sel_prev_bda:    u64,
	sel_next_bda:    u64,
	sel_slices:      u32,
	use_gpu_sel:     bool,
	sel_type:        core.GGML_Type, // selector table type (Q8_0 or BF16)
	w_chunks:        [dynamic]core.Buffer, // raw-GGUF BDA weights (Q4_K / BF16 / ...), <= 512 MiB each
	raw_items:       [dynamic]DF2_RawItem,
	need_q4k, need_q8, need_multi: bool,
	layers:          []DF2_Layer,
	weights, acts, kvbuf, params, io: core.Buffer,
	p_gops:          core.Pipeline,
	p_dattn:         core.Pipeline,
	p_dops:          core.Pipeline,
	p_sel:           core.Pipeline,
	gemm:            core.GemmCtx, // capability-driven Q8_0 GEMM dispatch
	work_cb:         vk.CommandBuffer,
	ctx_pos:         u32,
	kv_cap:          u32,
	// Activation offsets in df.acts (f32)
	a_tap, a_ctx, a_x, a_xn, a_dyn, a_op, a_q, a_bk, a_bv, a_mid: u32,
	a_fg, a_fu, a_fh, a_gate, a_logits, a_sel_cand: u32,
	a_xq, a_xd, a_xs: u32,
	inj_rows:        u32, // rows of the inject buffers (>= block_size)
}

SPV_MUSE_ATTN :: #load("../../build/shaders/muse_attn.spv")
MUSE_ATTN_PART :: 130 // f32 per (t, h, split) partial: m, l, acc[128]
MUSE_MAX_SPLITS :: 32

SPV_DFLASH2_SEL :: #load("../../build/shaders/dflash2_sel.spv")

@(private = "file")
df2_pk_mat :: proc(df: ^MuseDFlash2, p: ^core.Packer, dst: ^DF2_Mat, t: ^core.GGUF_Tensor, dry: bool) {
	N := int(t.dims[1] > 0 ? t.dims[1] : 1)
	K := int(t.dims[0])
	if t.type != .Q8_0 {
		// Raw GGUF bytes in a 512 MiB BDA chunk (uploaded by df2_upload_raw after the packed pass).
		dst.raw = true
		dst.N = u32(N)
		dst.K = u32(K)
		if dry {
			append(&df.raw_items, DF2_RawItem{dst = dst, t = t})
			if t.type == .Q4_K do df.need_q4k = true
			else do df.need_multi = true
		}
		return
	}
	df.need_q8 = true
	assert(K % 32 == 0)
	nb := K / 32
	qs_o := core.pk_alloc(p, N * nb * 32)
	d_o := core.pk_alloc(p, N * nb * 2)
	if !dry {
		CH :: 1024
		for r0 := 0; r0 < N; r0 += CH {
			nr := min(CH, N - r0)
			core.uploader_reserve(p.ctx, &p.up, p.dst, nr * nb * 34 + 64)
			qs := core.uploader_alloc(p.ctx, &p.up, p.dst, qs_o + r0 * nb * 32, nr * nb * 32)
			ds := core.uploader_alloc(p.ctx, &p.up, p.dst, d_o + r0 * nb * 2, nr * nb * 2)
			for r in 0 ..< nr {
				for b in 0 ..< nb {
					src := t.data[((r0 + r) * nb + b) * 34:]
					copy(ds[(r * nb + b) * 2:][:2], src[0:2])
					copy(qs[(r * nb + b) * 32:][:32], src[2:34])
				}
			}
		}
	}
	dst^ = DF2_Mat{qs_off = u32(qs_o / 16), d_off = u32(d_o / 2), N = u32(N), K = u32(K)}
}

@(private = "file")
df2_pack_weights :: proc(df: ^MuseDFlash2, p: ^core.Packer, dry: bool) {
	g := &df.gguf
	tn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}

	// Phase 1: Pack all small F32 norms and conv_base tensors first
	df.enc_norm = muse_pk_f32(p, core.gguf_tensor(g, "enc.output_norm.weight"), dry)
	df.output_norm = muse_pk_f32(p, core.gguf_tensor(g, "output_norm.weight"), dry)
	for il in 0 ..< int(df.n_layer) {
		L := &df.layers[il]
		L.attn_norm = muse_pk_f32(p, core.gguf_tensor(g, tn(il, "attn_norm.weight")), dry)
		L.ffn_norm = muse_pk_f32(p, core.gguf_tensor(g, tn(il, "ffn_norm.weight")), dry)
		L.q_norm = muse_pk_f32(p, core.gguf_tensor(g, tn(il, "attn_q_norm.weight")), dry)
		L.k_norm = muse_pk_f32(p, core.gguf_tensor(g, tn(il, "attn_k_norm.weight")), dry)
		// attn_conv_base / ffn_conv_base are 3D [D, 2, 2]: pack all D*4 floats
		acb := core.gguf_tensor(g, tn(il, "attn_conv_base"))
		off_a := core.pk_alloc(p, len(acb.data))
		if !dry do copy(core.uploader_alloc(p.ctx, &p.up, p.dst, off_a, len(acb.data)), acb.data)
		L.attn_conv_base = u32(off_a / 4)
		fcb := core.gguf_tensor(g, tn(il, "ffn_conv_base"))
		off_f := core.pk_alloc(p, len(fcb.data))
		if !dry do copy(core.uploader_alloc(p.ctx, &p.up, p.dst, off_f, len(fcb.data)), fcb.data)
		L.ffn_conv_base = u32(off_f / 4)
	}
	if !dry do core.uploader_flush(df.ctx, &p.up)

	// Phase 2: Repack Q8_0 matrices for hardware dp4a
	df2_pk_mat(df, p, &df.fc, core.gguf_tensor(g, "fc.weight"), dry)
	df2_pk_mat(df, p, &df.sel_hidden, core.gguf_tensor(g, "selector_hidden.weight"), dry)
	for il in 0 ..< int(df.n_layer) {
		L := &df.layers[il]
		df2_pk_mat(df, p, &L.attn_conv_proj, core.gguf_tensor(g, tn(il, "attn_conv_proj.weight")), dry)
		df2_pk_mat(df, p, &L.wq, core.gguf_tensor(g, tn(il, "attn_q.weight")), dry)
		df2_pk_mat(df, p, &L.wk, core.gguf_tensor(g, tn(il, "attn_k.weight")), dry)
		df2_pk_mat(df, p, &L.wv, core.gguf_tensor(g, tn(il, "attn_v.weight")), dry)
		df2_pk_mat(df, p, &L.wo, core.gguf_tensor(g, tn(il, "attn_output.weight")), dry)
		df2_pk_mat(df, p, &L.ffn_conv_proj, core.gguf_tensor(g, tn(il, "ffn_conv_proj.weight")), dry)
		df2_pk_mat(df, p, &L.ffn_gate, core.gguf_tensor(g, tn(il, "ffn_gate.weight")), dry)
		df2_pk_mat(df, p, &L.ffn_up, core.gguf_tensor(g, tn(il, "ffn_up.weight")), dry)
		df2_pk_mat(df, p, &L.ffn_down, core.gguf_tensor(g, tn(il, "ffn_down.weight")), dry)
		if !dry do core.uploader_flush(df.ctx, &p.up)
	}
}

@(private = "file")
df2_upload_raw :: proc(df: ^MuseDFlash2, up: ^core.Uploader) {
	MAX_CHUNK :: 512 << 20
	items := df.raw_items[:]
	i := 0
	for i < len(items) {
		j := i
		sz := 0
		for j < len(items) {
			n := core.align_up(core.tensor_gpu_bytes(items[j].t), 256)
			if j > i && sz + n > MAX_CHUNK do break
			items[j].off = sz
			sz += n
			j += 1
		}
		buf := core.buffer_create(df.ctx, max(sz, 256), .Device, bda = true)
		bda := core.buffer_address(df.ctx, buf)
		append(&df.w_chunks, buf)
		chunk_ptr := &df.w_chunks[len(df.w_chunks) - 1]
		for k in i ..< j {
			t := items[k].t
			items[k].dst.gen = core.GenMat{
				type = t.type,
				K = u32(t.dims[0]),
				N = u32(t.dims[1] > 0 ? t.dims[1] : 1),
				byte_off = bda + u64(items[k].off),
				bias_off = 0xFFFFFFFF,
			}
			for o := 0; o < len(t.data); o += 32 << 20 {
				n := min(32 << 20, len(t.data) - o)
				copy(core.uploader_alloc(df.ctx, up, chunk_ptr, items[k].off + o, n), t.data[o:][:n])
			}
		}
		core.uploader_flush(df.ctx, up)
		i = j
	}
	delete(df.raw_items)
	df.raw_items = nil
}

muse_dflash2_load :: proc(df: ^MuseDFlash2, ctx: ^core.VkCtx, path: string, n_ctx: u32, n_vocab: u32, p_min: f32, inj_rows: u32 = 0) -> bool {
	df.ctx = ctx
	ok: bool
	df.gguf, ok = core.gguf_open(path)
	if !ok do return false
	g := &df.gguf

	df.n_layer = u32(core.gguf_u(g, "dflash.block_count"))
	df.n_embd = u32(core.gguf_u(g, "dflash.embedding_length"))
	df.n_head = u32(core.gguf_u(g, "dflash.attention.head_count"))
	df.n_kv = u32(core.gguf_u(g, "dflash.attention.head_count_kv"))
	df.hd = u32(core.gguf_u_opt(g, "dflash.attention.key_length", 128))
	df.n_ff = u32(core.gguf_u(g, "dflash.feed_forward_length"))
	df.block_size = u32(core.gguf_u_opt(g, "dflash.block_size", 16))
	df.conv_group_size = u32(core.gguf_u_opt(g, "dflash.conv_group_size", 16))
	df.selector_rank = u32(core.gguf_u_opt(g, "dflash.selector_rank", 256))
	df.selector_top_k = u32(core.gguf_u_opt(g, "dflash.selector_top_k", 16))
	df.swa_win = u32(core.gguf_u_opt(g, "dflash.attention.sliding_window", 2048))
	df.mask_token_id = i32(core.gguf_u_opt(g, "tokenizer.ggml.mask_token_id", 201818))
	df.eps = f32(muse_f_opt(g, "dflash.attention.layer_norm_rms_epsilon", 1e-5))
	df.rope_base = f32(muse_f_opt(g, "dflash.rope.freq_base", 500000.0))
	df.logit_scale = f32(muse_f_opt(g, "dflash.logit_scale", 1.0))
	df.final_softcap = f32(muse_f_opt(g, "dflash.final_logit_softcapping", 0.0))
	df.p_min = p_min

	if tv, has := g.kv["dflash.target_layers"]; has {
		if arr, is_arr := tv.([]core.GGUF_Value); is_arr {
			for v in arr do append(&df.target_layers, int(core.gv_int(v)))
		}
	}

	t_sp := core.gguf_tensor(g, "selector_predecessor.weight")
	t_sn := core.gguf_tensor(g, "selector_successor.weight")
	df.h_sel_prev = raw_data(t_sp.data)
	df.h_sel_next = raw_data(t_sn.data)
	df.sel_type = t_sp.type
	sel_ok := (t_sp.type == .Q8_0 || t_sp.type == .BF16) && t_sn.type == t_sp.type
	df.layers = make([]DF2_Layer, df.n_layer)

	// Upload raw Q8_0 selector tables into VRAM for GPU-side selector walk (unless GOJO_DF2_CPU_SEL=1)
	if sel_ok && os.get_env("GOJO_DF2_CPU_SEL", context.temp_allocator) == "" && df.selector_top_k <= 32 && df.selector_rank <= 1024 && df.selector_rank % 32 == 0 {
		sp_sz := core.align_up(len(t_sp.data), 256)
		sn_sz := core.align_up(len(t_sn.data), 256)
		df.sel_buf = core.buffer_create(ctx, sp_sz + sn_sz, .Device, bda = true)
		up_s: core.Uploader
		core.uploader_init(ctx, &up_s, 64 << 20)
		for off := 0; off < len(t_sp.data); off += 32 << 20 {
			o := min(32 << 20, len(t_sp.data) - off)
			copy(core.uploader_alloc(ctx, &up_s, &df.sel_buf, off, o), t_sp.data[off:][:o])
		}
		for off := 0; off < len(t_sn.data); off += 32 << 20 {
			o := min(32 << 20, len(t_sn.data) - off)
			copy(core.uploader_alloc(ctx, &up_s, &df.sel_buf, sp_sz + off, o), t_sn.data[off:][:o])
		}
		core.uploader_flush(ctx, &up_s)
		core.uploader_destroy(ctx, &up_s)
		base_bda := core.buffer_address(ctx, df.sel_buf)
		df.sel_prev_bda = base_bda
		df.sel_next_bda = base_bda + u64(sp_sz)
		df.sel_slices = min(u32(64), u32(2048) / max(df.selector_top_k, 1))
		df.use_gpu_sel = true
	}

	p := core.Packer{ctx = ctx, dst = &df.weights}
	df2_pack_weights(df, &p, true)
	wsize := core.align_up(p.off, 256)
	df.weights = core.buffer_create(ctx, max(wsize, 256), .Device)
	t0 := time.now()
	p.off = 0
	core.uploader_init(ctx, &p.up, 64 << 20)
	df2_pack_weights(df, &p, false)
	df2_upload_raw(df, &p.up)
	core.uploader_destroy(ctx, &p.up)
	df_vram := wsize + df.sel_buf.size
	for ch in df.w_chunks do df_vram += ch.size
	fmt.eprintfln("dflash2 [muse-glimmer]: %dL B=%d taps=%v rank=%d topk=%d | %.1f MiB VRAM in %.2fs",
		df.n_layer, df.block_size, df.target_layers[:], df.selector_rank, df.selector_top_k,
		f64(df_vram) / (1 << 20), time.duration_seconds(time.since(t0)))

	// Context KV cache (f16)
	df.kv_cap = df.swa_win > 0 ? min(df.swa_win + df.block_size, n_ctx) : n_ctx
	kvo: u32 = 0
	for &L in df.layers {
		L.ck_off = kvo; kvo += df.kv_cap * df.n_kv * df.hd
		L.cv_off = kvo; kvo += df.kv_cap * df.n_kv * df.hd
	}
	df.kvbuf = core.buffer_create(ctx, max(int(kvo) * 2, 256), .Device)

	// Activations (f32)
	B := df.block_size
	n_taps := u32(len(df.target_layers))
	n_groups := df.n_embd / df.conv_group_size
	o: u32 = 0
	A :: proc(o: ^u32, n: u32) -> u32 {r := o^; o^ += (n + 63) &~ 63; return r}
	RM := max(B, inj_rows) // rows one inject submit holds (the block itself is B rows)
	df.inj_rows = RM
	df.a_tap = A(&o, RM * n_taps * df.n_embd)
	df.a_ctx = A(&o, RM * df.n_embd)
	df.a_x = A(&o, B * df.n_embd)
	df.a_xn = A(&o, B * df.n_embd)
	df.a_dyn = A(&o, B * 4 * n_groups)
	df.a_op = A(&o, B * df.n_embd)
	df.a_q = A(&o, B * df.n_head * df.hd)
	df.a_bk = A(&o, RM * df.n_kv * df.hd)
	df.a_bv = A(&o, RM * df.n_kv * df.hd)
	df.a_mid = A(&o, B * df.n_head * df.hd)
	df.a_fg = A(&o, B * df.n_ff)
	df.a_fu = A(&o, B * df.n_ff)
	df.a_fh = A(&o, B * df.n_ff)
	df.a_gate = A(&o, B * df.selector_rank)
	df.a_logits = A(&o, (B - 1) * n_vocab)
	if df.use_gpu_sel {
		df.a_sel_cand = A(&o, (B - 1) * df.sel_slices * df.selector_top_k * 2)
	}
	max_k := max(n_taps * df.n_embd, max(df.n_ff, df.n_embd))
	df.a_xq = A(&o, RM * (max_k / 4))
	df.a_xd = A(&o, RM * (max_k / 32))
	df.a_xs = A(&o, RM * (max_k / 32))

	df.acts = core.buffer_create(ctx, int(o) * 4, .Device)
	df.params = core.buffer_create(ctx, 16 + int(B) * 4 + 256, .Device_Host)
	io_floats := max(int(B - 1) * int(n_vocab) + int(B) * int(df.selector_rank), int(RM) * int(n_taps * df.n_embd))
	df.io = core.buffer_create(ctx, io_floats * 4, .Host)

	df.p_gops = core.pipeline_create(ctx, "df2_gops", core.SPV_GEN_OPS)
	df.p_dattn = core.pipeline_create(ctx, "df2_attn", core.SPV_DFLASH_ATTN)
	df.p_dops = core.pipeline_create(ctx, "df2_dops", core.SPV_DFLASH_OPS)
	if df.use_gpu_sel do df.p_sel = core.pipeline_create(ctx, "df2_sel", SPV_DFLASH2_SEL)
	core.gemm_init(&df.gemm, ctx, want_q4k = df.need_q4k, want_q8 = df.need_q8, want_multi = df.need_multi)
	df.work_cb = core.cmd_alloc(ctx)
	df.ctx_pos = 0
	return true
}

muse_dflash2_destroy :: proc(df: ^MuseDFlash2) {
	core.buffer_destroy(df.ctx, &df.weights)
	for &ch in df.w_chunks do core.buffer_destroy(df.ctx, &ch)
	delete(df.w_chunks)
	core.buffer_destroy(df.ctx, &df.acts)
	core.buffer_destroy(df.ctx, &df.kvbuf)
	core.buffer_destroy(df.ctx, &df.params)
	core.buffer_destroy(df.ctx, &df.io)
	if df.sel_buf.size > 0 do core.buffer_destroy(df.ctx, &df.sel_buf)
	delete(df.target_layers)
	delete(df.layers)
	core.gguf_close(&df.gguf)
}

// Pre-quantize X[M, K] -> Q8_1 once for every distinct kernel kind among `mats` (repacked Q8_0 / raw Q4_K).
// Other raw types (BF16, ...) read FP32 X directly; a barrier is still emitted so the producer of X is visible.
/* shared with qwen4exp_df2.odin */
df2_mat_prep :: proc(df: ^MuseDFlash2, cb: vk.CommandBuffer, x_off, K, M: u32, mats: ..DF2_Mat) {
	did_q8, did_q4k := false, false
	for W in mats {
		if !W.raw && !did_q8 {
			core.gemm_q8_prep(&df.gemm, cb, x_off, df.a_xq, df.a_xd, K, M)
			did_q8 = true
		} else if W.raw && W.gen.type == .Q4_K && !did_q4k {
			core.gemm_q4k_prep(&df.gemm, cb, x_off, df.a_xq, df.a_xd, df.a_xs, K, M)
			did_q4k = true
		}
	}
	if !did_q8 do core.cmd_barrier(cb)
}

// Y[M, N] = X @ W^T for either matrix flavour (needs a prior df2_mat_prep over the same X).
/* shared with qwen4exp_df2.odin */
df2_mat :: proc(df: ^MuseDFlash2, cb: vk.CommandBuffer, W: DF2_Mat, x_off, y_off, M: u32) {
	if W.raw {
		core.gemm_mat(&df.gemm, cb, W.gen, x_off, df.a_xq, df.a_xd, df.a_xs, y_off, M)
	} else {
		core.gemm_q8(&df.gemm, cb, W.qs_off, W.d_off, W.N, W.K, df.a_xq, df.a_xd, y_off, M)
	}
}

/* shared with qwen4exp_df2.odin */
df2_rmsnorm :: proc(df: ^MuseDFlash2, cb: vk.CommandBuffer, x_off, y_off, w_off, D, M: u32) {
	pc := [12]u32{0, x_off, 0, y_off, w_off, 0xFFFFFFFF, D, 0, 0, 0, core.f32w(df.eps), 0}
	core.cmd_dispatch(cb, df.ctx, df.p_gops, 1, M, 1, pc[:])
	core.cmd_barrier(cb)
}

/* shared with qwen4exp_df2.odin */
df2_dyn_conv :: proc(df: ^MuseDFlash2, cb: vk.CommandBuffer, x_off, y_off, base_off, dyn_off, B, side: u32) {
	aux := (df.conv_group_size << 1) | (side & 1)
	pc := [9]u32{7, x_off, y_off, base_off, dyn_off, df.n_embd, B, aux, core.f32w(1.0)}
	core.cmd_dispatch(cb, df.ctx, df.p_dops, (df.n_embd + 255) / 256, B, 1, pc[:])
	core.cmd_barrier(cb)
}

@(private = "file")
df2_record_inject :: proc(df: ^MuseDFlash2, m: ^MuseModel, cb: vk.CommandBuffer, off_tok: int, M: u32) {
	c := df.ctx
	tap_w := int(df.fc.K)
	n_f := int(M) * tap_w
	if m.tap_on_gpu {
		up := vk.BufferCopy{
			srcOffset = vk.DeviceSize(off_tok * tap_w * 4),
			dstOffset = vk.DeviceSize(df.a_tap * 4),
			size      = vk.DeviceSize(n_f * 4),
		}
		vk.CmdCopyBuffer(cb, m.tap_gpu_buf.buf, df.acts.buf, 1, &up)
	} else {
		up := vk.BufferCopy{srcOffset = 0, dstOffset = vk.DeviceSize(df.a_tap * 4), size = vk.DeviceSize(n_f * 4)}
		vk.CmdCopyBuffer(cb, df.io.buf, df.acts.buf, 1, &up)
	}
	ub := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.SHADER_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &ub, 0, nil, 0, nil)
	df2_record_inject_body(df, cb, M)
}

// Target taps already in df.acts[a_tap ..] (M rows): fc + norm, then every layer's context K / V into its cache.
df2_record_inject_body :: proc(df: ^MuseDFlash2, cb: vk.CommandBuffer, M: u32) {
	c := df.ctx
	df2_mat_prep(df, cb, df.a_tap, df.fc.K, M, df.fc)
	df2_mat(df, cb, df.fc, df.a_tap, df.a_ctx, M)
	core.cmd_barrier(cb)
	df2_rmsnorm(df, cb, df.a_ctx, df.a_ctx, df.enc_norm, df.n_embd, M)

	// Pre-quantize a_ctx once for all 5 layers' wk/wv!
	mats := make([dynamic]DF2_Mat, 0, 2 * int(df.n_layer), context.temp_allocator)
	for &LL in df.layers {append(&mats, LL.wk); append(&mats, LL.wv)}
	df2_mat_prep(df, cb, df.a_ctx, df.n_embd, M, ..mats[:])
	for il in 0 ..< int(df.n_layer) {
		L := &df.layers[il]
		df2_mat(df, cb, L.wk, df.a_ctx, df.a_bk, M)
		df2_mat(df, cb, L.wv, df.a_ctx, df.a_bv, M)
		core.cmd_barrier(cb)
		pk := [12]u32{4, df.a_bk, 0, 0, L.k_norm, 0xFFFFFFFF, df.n_kv, 0, df.hd, 1, core.f32w(df.rope_base), core.f32w(df.eps)}
		core.cmd_dispatch(cb, c, df.p_gops, df.n_kv, M, 1, pk[:])
		core.cmd_barrier(cb)
		pkv := [12]u32{5, df.a_bk, df.a_bv, L.ck_off, L.cv_off, 0xFFFFFFFF, df.n_kv * df.hd, 0, df.kv_cap, 0, 0, 0}
		core.cmd_dispatch(cb, c, df.p_gops, (df.n_kv * df.hd + 255) / 256, M, 1, pkv[:])
		core.cmd_barrier(cb)
	}
}

muse_dflash2_inject :: proc(df: ^MuseDFlash2, m: ^MuseModel, n_tok: int) {
	if n_tok <= 0 do return
	c := df.ctx
	core.vk_bind_buffers(c, {&df.weights, &df.acts, &df.kvbuf, &df.params, &df.io})
	tap_w := int(df.fc.K)
	B := int(df.block_size)

	for off := 0; off < n_tok; off += B {
		M := u32(min(B, n_tok - off))
		pw := ([^]u32)(df.params.mapped)
		pw[0] = df.ctx_pos
		pw[1] = M
		pw[2] = df.ctx_pos + M
		pw[3] = 0

		if !m.tap_on_gpu {
			n_f := int(M) * tap_w
			copy(slice.reinterpret([]f32, df.io.mapped[:n_f * 4]), m.tap_buf[off * tap_w:off * tap_w + n_f])
		}

		cb := df.work_cb
		core.cmd_begin(c, cb, true)
		df2_record_inject(df, m, cb, off, M)
		core.cmd_end(cb)
		core.submit_wait(c, cb)
		df.ctx_pos += M
	}
}

@(private = "file")
dequant_q8_0_row :: proc(base: [^]u8, row: int, K: int, dst: []f32) {
	nb := K / 32
	p := base[row * nb * 34:]
	for b in 0 ..< nb {
		bp := p[b * 34:]
		d := f32((cast(^f16)&bp[0])^)
		q := ([^]i8)(&bp[2])
		o := dst[b * 32:]
		for j in 0 ..< 32 do o[j] = d * f32(q[j])
	}
}

@(private = "file")
dequant_sel_row :: proc(t: core.GGML_Type, base: [^]u8, row: int, K: int, dst: []f32) {
	if t == .BF16 {
		src := ([^]u16)(base)[row * K:]
		for i in 0 ..< K do dst[i] = transmute(f32)(u32(src[i]) << 16)
		return
	}
	dequant_q8_0_row(base, row, K, dst)
}

muse_dflash2_inject_and_draft :: proc(df: ^MuseDFlash2, m: ^MuseModel, n_inj: int, anchor_tok: i32, out_draft: []i32) -> (n_out: int) {
	c := df.ctx
	core.vk_bind_buffers(c, {&df.weights, &df.acts, &df.kvbuf, &df.params, &df.io})
	B := df.block_size
	n_draft := int(B) - 1
	V := int(m.n_vocab)

	pw := ([^]u32)(df.params.mapped)
	pt := ([^]i32)(&pw[4])
	pt[0] = anchor_tok
	for i in 1 ..< int(B) do pt[i] = df.mask_token_id

	cb := df.work_cb
	core.cmd_begin(c, cb, true)

	if n_inj > 0 {
		M_inj := u32(n_inj)
		pw[0] = df.ctx_pos
		pw[1] = M_inj
		pw[2] = df.ctx_pos + M_inj
		pw[3] = 0
		if !m.tap_on_gpu {
			n_f := n_inj * int(df.fc.K)
			copy(slice.reinterpret([]f32, df.io.mapped[:n_f * 4]), m.tap_buf[:n_f])
		}
		df2_record_inject(df, m, cb, 0, M_inj)
		df.ctx_pos += M_inj
		// Update params header in-place on GPU so inject + draft run in ONE Vulkan submit!
		draft_hdr := [4]u32{df.ctx_pos, B, df.ctx_pos + B, 0}
		b1 := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.SHADER_READ, .SHADER_WRITE}, dstAccessMask = {.TRANSFER_WRITE}}
		vk.CmdPipelineBarrier(cb, {.COMPUTE_SHADER}, {.TRANSFER}, {}, 1, &b1, 0, nil, 0, nil)
		vk.CmdUpdateBuffer(cb, df.params.buf, 0, 16, &draft_hdr[0])
		b2 := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.SHADER_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &b2, 0, nil, 0, nil)
	} else {
		pw[0] = df.ctx_pos
		pw[1] = B
		pw[2] = df.ctx_pos + B
		pw[3] = 0
	}

	// 1. Shared target tok_embd lookup via 64-bit BDA (no embd_norm for DFlash 2)
	emb_addr := m.tok_embd.byte_off
	if m.tok_embd.eq != 0 {
		core.gemm_elastic_embed(&m.gemm, cb, m.tok_embd, df.a_x, B)
	} else if m.tok_embd.type == .Q4_K && (m.tok_embd.K % 256) == 0 {
		pe := [12]u32{u32(emb_addr), u32(emb_addr >> 32), m.tok_embd.N, m.tok_embd.K, B, 0, df.a_x, 0, 0, 5, 0, 0}
		core.cmd_dispatch(cb, c, m.gemm.p_q4k_dp4a[1], 1, B, 1, pe[:])
	} else {
		pe := [12]u32{u32(emb_addr), u32(emb_addr >> 32), u32(m.tok_embd.type), m.tok_embd.N, m.tok_embd.K, 0, df.a_x, 1, 0, 0, core.f32w(1.0), 0xFFFFFFFF}
		core.cmd_dispatch(cb, c, m.p_mv, 1, B, 1, pe[:])
	}
	core.cmd_barrier(cb)

	// 2. 5 DFlash 2 transformer layers with dynamic grouped conv + non-causal block attention
	s_start: u32 = (df.swa_win > 0 && df.ctx_pos > df.swa_win) ? (df.ctx_pos - df.swa_win) : 0
	for il in 0 ..< int(df.n_layer) {
		L := &df.layers[il]
		df2_rmsnorm(df, cb, df.a_x, df.a_xn, L.attn_norm, df.n_embd, B)
		df2_mat_prep(df, cb, df.a_xn, df.n_embd, B, L.attn_conv_proj)
		df2_mat(df, cb, L.attn_conv_proj, df.a_xn, df.a_dyn, B)
		core.cmd_barrier(cb)
		df2_dyn_conv(df, cb, df.a_xn, df.a_op, L.attn_conv_base, df.a_dyn, B, 0)

		df2_mat_prep(df, cb, df.a_op, df.n_embd, B, L.wq, L.wk, L.wv)
		df2_mat(df, cb, L.wq, df.a_op, df.a_q, B)
		df2_mat(df, cb, L.wk, df.a_op, df.a_bk, B)
		df2_mat(df, cb, L.wv, df.a_op, df.a_bv, B)
		core.cmd_barrier(cb)

		pq := [12]u32{4, df.a_q, 0, 0, L.q_norm, 0xFFFFFFFF, df.n_head, 0, df.hd, 1, core.f32w(df.rope_base), core.f32w(df.eps)}
		core.cmd_dispatch(cb, c, df.p_gops, df.n_head, B, 1, pq[:])
		pk := [12]u32{4, df.a_bk, 0, 0, L.k_norm, 0xFFFFFFFF, df.n_kv, 0, df.hd, 1, core.f32w(df.rope_base), core.f32w(df.eps)}
		core.cmd_dispatch(cb, c, df.p_gops, df.n_kv, B, 1, pk[:])
		core.cmd_barrier(cb)

		pa := [14]u32{
			df.a_q, df.a_bk, df.a_bv, L.ck_off, L.cv_off, df.a_mid,
			df.n_head, df.n_kv, df.hd, df.ctx_pos, B, df.kv_cap,
			core.f32w(1.0 / math.sqrt(f32(df.hd))), s_start,
		}
		core.cmd_dispatch(cb, c, df.p_dattn, df.n_head, (B + 3) / 4, 1, pa[:])
		core.cmd_barrier(cb)

		df2_mat_prep(df, cb, df.a_mid, df.n_head * df.hd, B, L.wo)
		df2_mat(df, cb, L.wo, df.a_mid, df.a_op, B)
		core.cmd_barrier(cb)
		df2_dyn_conv(df, cb, df.a_op, df.a_xn, L.attn_conv_base, df.a_dyn, B, 1)
		padd := [12]u32{1, df.a_x, df.a_xn, df.a_x, 0xFFFFFFFF, 0xFFFFFFFF, B * df.n_embd, 0, 0, 0, core.f32w(1.0), 0}
		core.cmd_dispatch(cb, c, df.p_gops, (B * df.n_embd + 255) / 256, 1, 1, padd[:])
		core.cmd_barrier(cb)

		// FFN
		df2_rmsnorm(df, cb, df.a_x, df.a_xn, L.ffn_norm, df.n_embd, B)
		df2_mat_prep(df, cb, df.a_xn, df.n_embd, B, L.ffn_conv_proj)
		df2_mat(df, cb, L.ffn_conv_proj, df.a_xn, df.a_dyn, B)
		core.cmd_barrier(cb)
		df2_dyn_conv(df, cb, df.a_xn, df.a_op, L.ffn_conv_base, df.a_dyn, B, 0)

		df2_mat_prep(df, cb, df.a_op, df.n_embd, B, L.ffn_gate, L.ffn_up)
		df2_mat(df, cb, L.ffn_gate, df.a_op, df.a_fg, B)
		df2_mat(df, cb, L.ffn_up, df.a_op, df.a_fu, B)
		core.cmd_barrier(cb)
		pact := [12]u32{2, df.a_fg, df.a_fu, df.a_fh, 0xFFFFFFFF, 0xFFFFFFFF, df.n_ff, 0, 0, 0, 0, 0}
		core.cmd_dispatch(cb, c, df.p_gops, (df.n_ff + 255) / 256, B, 1, pact[:])
		core.cmd_barrier(cb)

		df2_mat_prep(df, cb, df.a_fh, df.n_ff, B, L.ffn_down)
		df2_mat(df, cb, L.ffn_down, df.a_fh, df.a_op, B)
		core.cmd_barrier(cb)
		df2_dyn_conv(df, cb, df.a_op, df.a_xn, L.ffn_conv_base, df.a_dyn, B, 1)
		core.cmd_dispatch(cb, c, df.p_gops, (B * df.n_embd + 255) / 256, 1, 1, padd[:])
		core.cmd_barrier(cb)
	}

	// 3. Final norm + selector_hidden + shared target LM head for positions 1..B-1
	df2_rmsnorm(df, cb, df.a_x, df.a_xn, df.output_norm, df.n_embd, B)
	df2_mat_prep(df, cb, df.a_xn, df.n_embd, B, df.sel_hidden)
	df2_mat(df, cb, df.sel_hidden, df.a_xn, df.a_gate, B)
	core.cmd_barrier(cb)

	// Run shared target m.output via BDA (hardware-agnostic core.gemm_mat: Q4_K fast path or any GSQ-RCO quant)
	M_lm := B - 1
	core.gemm_mat_prep(&m.gemm, cb, m.output, df.a_xn + df.n_embd, df.a_xq, df.a_xd, df.a_xs, M_lm)
	core.gemm_mat(&m.gemm, cb, m.output, df.a_xn + df.n_embd, df.a_xq, df.a_xd, df.a_xs, df.a_logits, M_lm)
	core.cmd_barrier(cb)

	// 4. GPU-side selector walk (zero 12.1 MB logit readback!) or CPU fallback (GOJO_DF2_CPU_SEL=1)
	if df.use_gpu_sel {
		pc_s := [17]u32{
			df.sel_type == .BF16 ? 0x100 : 0, df.a_logits, df.a_gate, df.a_sel_cand,
			m.n_vocab, B, df.selector_rank, df.selector_top_k,
			u32(df.sel_prev_bda), u32(df.sel_prev_bda >> 32),
			u32(df.sel_next_bda), u32(df.sel_next_bda >> 32),
			u32(anchor_tok),
			core.f32w(df.logit_scale), core.f32w(df.final_softcap), core.f32w(df.p_min),
			df.sel_slices,
		}
		core.cmd_dispatch(cb, c, df.p_sel, df.sel_slices, M_lm, 1, pc_s[:])
		core.cmd_barrier(cb)
		pc_s[0] |= 1
		core.cmd_dispatch(cb, c, df.p_sel, 1, 1, 1, pc_s[:])
		hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.SHADER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.COMPUTE_SHADER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
		core.cmd_end(cb)
		td0 := time.tick_now()
		core.submit_wait(c, cb)
		td_gpu := time.duration_milliseconds(time.tick_since(td0))
		raw := slice.reinterpret([]u32, df.io.mapped[:int(B) * 4])
		n_out = min(int(raw[0]), n_draft)
		for i in 0 ..< n_out do out_draft[i] = i32(raw[1 + i])
		if os.get_env("GOJO_MUSE_PROF", context.temp_allocator) != "" {
			fmt.eprintfln("  [draft B=%d] gpu=%.2f ms (gpu_sel=on)", B, td_gpu)
		}
		return n_out
	}

	// Readback gate [B, rank] + logits [B-1, V] in one submit (CPU selector fallback)
	gate_bytes := vk.DeviceSize(B * df.selector_rank * 4)
	logit_bytes := vk.DeviceSize(M_lm * m.n_vocab * 4)
	cg := vk.BufferCopy{srcOffset = vk.DeviceSize(df.a_gate * 4), dstOffset = 0, size = gate_bytes}
	cl := vk.BufferCopy{srcOffset = vk.DeviceSize(df.a_logits * 4), dstOffset = gate_bytes, size = logit_bytes}
	vk.CmdCopyBuffer(cb, df.acts.buf, df.io.buf, 1, &cg)
	vk.CmdCopyBuffer(cb, df.acts.buf, df.io.buf, 1, &cl)
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	core.cmd_end(cb)
	td0 := time.tick_now()
	core.submit_wait(c, cb)
	td_gpu := time.duration_milliseconds(time.tick_since(td0))
	td1 := time.tick_now()

	// 4. CPU DFlash 2 selector walk (top-K=16, rank=256, ~1 ms total)
	R := int(df.selector_rank)
	K := int(df.selector_top_k)
	gates := slice.reinterpret([]f32, df.io.mapped[:int(B) * R * 4])
	logits_all := slice.reinterpret([]f32, df.io.mapped[int(gate_bytes):int(gate_bytes) + n_draft * V * 4])

	prev_vec := make([]f32, R, context.temp_allocator)
	next_vec := make([]f32, R, context.temp_allocator)
	cond := make([]f32, R, context.temp_allocator)
	cand_ids := make([]i32, K, context.temp_allocator)
	cand_vals := make([]f32, K, context.temp_allocator)
	scores := make([]f32, K, context.temp_allocator)

	prev_tok := anchor_tok
	n_out = 0
	for pos in 1 ..< int(B) {
		lrow := logits_all[(pos - 1) * V:pos * V]
		// Extract top-K candidates in a single pass
		for k in 0 ..< K {cand_ids[k] = 0; cand_vals[k] = -1e30}
		min_k := 0
		min_v: f32 = -1e30
		for v in 0 ..< V {
			val := lrow[v]
			if val > min_v {
				cand_ids[min_k] = i32(v)
				cand_vals[min_k] = val
				min_v = cand_vals[0]; min_k = 0
				for k in 1 ..< K {
					if cand_vals[k] < min_v {min_v = cand_vals[k]; min_k = k}
				}
			}
		}

		// Optional target output transforms (only if set in DFlash GGUF)
		if df.logit_scale != 1.0 {
			for k in 0 ..< K do cand_vals[k] *= df.logit_scale
		}
		if df.final_softcap > 0 {
			cap := df.final_softcap
			for k in 0 ..< K do cand_vals[k] = cap * f32(math.tanh(f64(cand_vals[k] / cap)))
		}

		// Compute conditioned predecessor vector: prev[prev_tok] * gate[pos]
		dequant_sel_row(df.sel_type, df.h_sel_prev, int(prev_tok), R, prev_vec)
		grow := gates[pos * R:(pos + 1) * R]
		for j in 0 ..< R do cond[j] = prev_vec[j] * grow[j]

		// Score all K successor candidates
		best_k := 0
		best_s: f32 = -1e30
		for k in 0 ..< K {
			dequant_sel_row(df.sel_type, df.h_sel_next, int(cand_ids[k]), R, next_vec)
			dot: f32 = 0
			for j in 0 ..< R do dot += next_vec[j] * cond[j]
			sc := cand_vals[k] + dot
			scores[k] = sc
			if sc > best_s {best_s = sc; best_k = k}
		}

		if df.p_min > 0 {
			se: f64 = 0
			for k in 0 ..< K do se += math.exp(f64(scores[k] - best_s))
			if 1.0 / se < f64(df.p_min) do break
		}

		win := cand_ids[best_k]
		out_draft[n_out] = win
		n_out += 1
		prev_tok = win
	}
	if os.get_env("GOJO_MUSE_PROF", context.temp_allocator) != "" {
		fmt.eprintfln("  [draft B=%d] gpu=%.2f ms cpu_sel=%.2f ms", B, td_gpu, time.duration_milliseconds(time.tick_since(td1)))
	}
	return n_out
}

muse_dflash2_generate :: proc(m: ^MuseModel, a: core.Args, prompt: []i32) {
	df: MuseDFlash2
	if !muse_dflash2_load(&df, m.ctx, a.draft_model, m.n_ctx, m.n_vocab, a.draft_p_min) do return
	defer muse_dflash2_destroy(&df)
	muse_enable_taps(m, df.target_layers[:])

	t0 := time.tick_now()
	tok: i32 = 0
	for off := 0; off < len(prompt); off += int(m.ubatch) {
		end := min(off + int(m.ubatch), len(prompt))
		cnt := end - off
		tok = muse_forward_argmax(m, prompt[off:end], false)[0]
		muse_dflash2_inject(&df, m, cnt)
	}
	pf_ms := time.duration_milliseconds(time.tick_since(t0))

	out_toks: [dynamic]i32
	defer delete(out_toks)
	append(&out_toks, tok)

	draft_buf := make([]i32, df.block_size)
	verify_buf := make([]i32, df.block_size)
	defer delete(draft_buf)
	defer delete(verify_buf)

	t1 := time.tick_now()
	n_cycles := 0
	tot_prop := 0
	tot_acc := 0
	draft_ms_tot: f64 = 0
	verify_ms_tot: f64 = 0
	pending_inj := 0

	for len(out_toks) < a.n_gen {
		free_all(context.temp_allocator)
		td0 := time.tick_now()
		k := muse_dflash2_inject_and_draft(&df, m, pending_inj, tok, draft_buf[:])
		draft_ms_tot += time.duration_milliseconds(time.tick_since(td0))

		rem := a.n_gen - len(out_toks)
		if a.draft > 0 && k > a.draft do k = a.draft
		if k > rem - 1 do k = max(rem - 1, 0)

		verify_buf[0] = tok
		for i in 0 ..< k do verify_buf[1 + i] = draft_buf[i]

		pos_before := m.pos
		tv0 := time.tick_now()
		vpreds := muse_forward_argmax(m, verify_buf[:1 + k], true)
		verify_ms_tot += time.duration_milliseconds(time.tick_since(tv0))

		acc := 0
		next_tok: i32 = 0
		for i in 0 ..< k {
			pred := vpreds[i]
			if pred == draft_buf[i] {
				acc += 1
			} else {
				next_tok = pred
				break
			}
		}
		if acc == k {
			next_tok = vpreds[k]
		}

		// Exact KV rollback (zero compute!); accepted taps are fused into next cycle's draft submit!
		m.pos = pos_before + u32(1 + acc)
		pending_inj = 1 + acc

		for i in 0 ..< acc do append(&out_toks, draft_buf[i])
		if len(out_toks) < a.n_gen {
			tok = next_tok
			append(&out_toks, tok)
		}
		n_cycles += 1
		tot_prop += k
		tot_acc += acc
	}
	gen_ms := time.duration_milliseconds(time.tick_since(t1))
	n_gen_toks := max(len(out_toks) - 1, 1)
	fmt.eprintfln("muse-glimmer+dflash2: prefill %d tok in %.1f ms (%.1f t/s) | gen %d tok in %.1f ms (%.2f t/s) | %.2f tok/cyc (%d/%d acc) | draft=%.1f ms/cyc verify=%.1f ms/cyc",
		len(prompt), pf_ms, f64(len(prompt)) * 1000.0 / max(pf_ms, 0.001),
		len(out_toks), gen_ms, f64(n_gen_toks) * 1000.0 / max(gen_ms, 0.001),
		f64(n_gen_toks) / f64(max(n_cycles, 1)), tot_acc, tot_prop,
		draft_ms_tot / f64(max(n_cycles, 1)), verify_ms_tot / f64(max(n_cycles, 1)))
	for tid, i in out_toks {
		if i > 0 do fmt.print(",")
		fmt.print(tid)
	}
	fmt.println()
}
