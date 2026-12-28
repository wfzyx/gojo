package gojo_models

// Specialized Vulkan backend for Mistral 5 NemoChonk (arch = "nemochonk"; Nano-95B-A7B-Preview).
//
// Layer structure (llama.cpp src/models/nemochonk.cpp): 3-stream wide residual ("hyper connection"); every block is a mixer
// (GDP = gated delta-product recurrence with 3 householder updates, or DSA = MQA over the top-2048 keys picked by a
// lightning indexer, NoPE) followed by an optional FFN (dense clamped-ReLU^2, or latent MoE: 512 experts, top-10, sigmoid
// router with score-space bias, experts run in a 768-wide latent space, plus one shared expert).
//
// Memory tiers (the 26.8 GB UD-IQ2_XXS and larger quants run on 20 GiB VRAM + host RAM):
//   * VRAM: embeddings, LM head, every dense/mixer/shared-expert/latent matrix (raw GGUF bytes, BDA chunks), KV caches,
//     GDP states, activations, and a per-expert hot cache (fixed-size slots, up+down of one expert) over all MoE layers.
//   * pinned host RAM (Mem_Kind.Host): EVERY routed expert (the backing store). The GPU shader reads an expert through a
//     64-bit address looked up in a per-layer table: a VRAM slot if the expert is cached, else its pinned host copy read
//     directly over PCIe (no staging, no CPU compute, no stall on a miss).
//   * Hot cache: EWMA use counts per (layer, expert) are updated from the router ids after every batch; the hottest
//     non-resident experts are copied into free slots by the transfer (SDMA) queue while the next batch computes, and the
//     table entries flip (and the coldest victims are released) once the copy finished and the compute queue is idle.
//     Budget: auto (device-local heap - allocations - 1.5 GiB) or `--cache-mib N` / GOJO_CACHE_MIB=N for the slot pool.
//
// Q4_K matmuls use the portable FP16 kernels for every batch size (gemm `exact`; GOJO_NC_EXACT=0 restores the dp4a kernels):
// that makes a row's logits bit-identical whatever the batch it is computed in, which speculative verify batches rely on.
// Dense matmuls with M <= NC_MAX_T tokens (decode, MTP draft, verify) use nemochonk_dmv.comp (Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS/IQ3_S/IQ3_XXS/IQ2_S/IQ2_XXS: wave-per-row-group
// matvec, weights read once for all tokens, FP16-rounded operands + FP32 accumulate like the GEMMs it replaces; GOJO_NC_DMV=0 disables);
// larger batches (prefill) and other types go through core.gemm_mat (coopmat / dp4a kernels per type). Embeddings and routed experts use
// nemochonk_mv.comp, which decodes every GGML type listed in nemochonk_dq_ext.glsl straight from the mapped bytes.

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:time"
import vk "vendor:vulkan"
import core "../core"

SPV_NC_OPS  :: #load("../../build/shaders/nemochonk_ops.spv")
SPV_NC_ATTN :: #load("../../build/shaders/nemochonk_attn.spv")
SPV_NC_MV   :: #load("../../build/shaders/nemochonk_mv.spv")
SPV_NC_DMV  :: #load("../../build/shaders/nemochonk_dmv.spv")

NC_ARCH :: "nemochonk"

// Kernel-side constants (nemochonk_ops.comp / nemochonk_attn.comp): the loader refuses configurations that differ.
NC_HEAD_DIM  :: 256
NC_N_HEAD    :: 16
NC_IDX_DIM   :: 128
NC_IDX_HEADS :: 4
NC_GDP_STATE :: 128
NC_GDP_VHEAD :: 64
NC_GDP_UPD   :: 3
NC_MAX_SPLIT :: 16
NC_MAX_T     :: 4 // longest verify batch (1 + draft depth); the GDP state keeps NC_MAX_T - 1 prefix snapshots

NcExp :: struct {
	addr:   u64, // pinned host copy (the backing store)
	buf:    vk.Buffer,
	type:   core.GGML_Type,
	K, N:   u32,
	stride: u32, // bytes per expert
}

NC_DECAY        :: f32(0.995) // EWMA decay per token
NC_MAX_SWAPS    :: 64         // swaps (promote + evict) per SDMA batch once the pool is full
NC_MAX_GROW     :: 192        // promotions per SDMA batch while free slots remain (cold start)
NC_CHUNK_BYTES  :: 1 << 30

NcSwap :: struct {
	w, slot, victim: int, // w = mi * n_expert + expert
}

// Per-expert VRAM hot cache over all MoE layers (see the header comment).
NcCache :: struct {
	on:                      bool,
	ne, n_moe:               int,
	n_pinned:                int,   // MoE layers resident in VRAM for good (excluded from the hot cache)
	slot_bytes:              u64,
	n_slots, per_chunk:      int,
	bufs:                    [dynamic]core.Buffer,
	addrs:                   []u64, // slot -> BDA
	slot_of, owner:          []i32, // w -> slot / -1, slot -> w / -1
	state:                   []u8,  // per w: 0 idle, 1 copy in flight (destination), 2 victim of an in-flight copy, 3 pinned in VRAM (MTP)
	score:                   []f32, // per w: EWMA use count
	spare:                   [dynamic]int,
	pending:                 [dynamic]NcSwap,
	reserve:                 int,   // free slots kept so that a batch always has somewhere to land
	tab:                     core.Buffer, // u64 per (mi, up/down, expert): the address the shader reads
	tab_addr:                u64,
	idlog:                   core.Buffer, // router ids of every MoE layer of the last batch (host visible)
	xfer_cb:                 vk.CommandBuffer,
	xfer_fence:              vk.Fence,
	xfer_sem:                vk.Semaphore,
	xfer_value, sem_waited, pub_value: u64,
	busy:                    bool,
	// statistics
	n_hit, n_miss, n_promote, n_evict: u64,
}

NcLayer :: struct {
	is_attn, has_ffn, is_moe: bool,
	n_ff, n_ff_exp:           u32,
	// f32 side weights (offsets in weights[] floats)
	hc_attn_read, hc_attn_write, hc_attn_mix:                 u32,
	hc_ffn_read, hc_ffn_write, hc_ffn_mix, hc_moe_read:       u32,
	attn_norm, ffn_norm, pre_exp_norm, routed_norm:           u32,
	ssm_conv, ssm_a, ssm_dt_b, ssm_norm:                      u32,
	idx_qn_w, idx_qn_b, idx_kn_w, idx_kn_b, idx_proj:        u32,
	gate_inp, exp_bias:                                       u32,
	// quantized matrices
	wq, wk, wv, wo, wg, w_alpha, w_beta: core.GenMat,
	idx_k, idx_qb:                       core.GenMat,
	ffn_up, ffn_down:                    core.GenMat,
	sh_up, sh_down, lat_down, lat_up:    core.GenMat,
	up_exps, down_exps:                  NcExp,
	mi:                                  int, // MoE layer ordinal (-1: no routed experts)
	resident:                            bool, // routed experts live in VRAM for good (no host copy, no hot-cache slots)
	dn_off:                              u32, // down expert offset inside a cache slot
	// persistent state
	conv_state, ssm_state: u32, // act[] f32 offsets (GDP layers)
	kv_k, kv_v, kv_idx:    u32, // kv[] f16 offsets (attention layers)
}

// Standalone MTP sidecar (blk.<n_layer>: one DSA attention + latent MoE block with plain residuals, fed by
// eh_proj([enorm(embed(tok)) ; hnorm(h_trunk)])). Shares token_embd / output with the trunk; its experts join the hot cache.
NcMtp :: struct {
	on:                     bool,
	gguf:                   core.GGUF_File,
	L:                      NcLayer,
	eh:                     core.GenMat,
	enorm, hnorm, shnorm:   u32, // weights[] f32 offsets
	pos:                    u32, // committed (h, token) pairs in the MTP KV cache
	out_row:                u32, // last row of the most recent MTP batch (a.mhout)
	// statistics
	rounds, drafted, accepted, emitted: u64,
	by_n:                   [NC_MAX_T]u64, // rounds that accepted exactly n drafts
	ns_draft, ns_verify:    i64,
	draft_vocab:            u32, // > 0: the draft head scores only vocab rows [0, draft_vocab) (verify still uses the full vocab)
}

NcAct :: struct {
	streams, cur, sc, upd:                          u32,
	g_q, g_k, g_v, g_alpha, g_beta, g_gate:         u32,
	g_mixed, g_g, g_b, g_rec, g_out:                u32,
	q, k, v, attn_out:                              u32,
	iqn, iq, ik, iw, scores, thr, part:             u32,
	rl, lat, ids, wts, mid, dn, lat2, moe_o:        u32,
	sh_up, sh_out, ffn_up:                          u32,
	fin, logits:                                    u32,
	xq, xd, xs:                                     u32,
	me, mcat, mx, mres, mhout, hin:                 u32, // MTP scratch ([B][D] rows; mcat is [B][2D])
	state_base, state_total, snap_base, total:      u32,
}

NemoChonkModel :: struct {
	ctx:      ^core.VkCtx,
	gguf:     core.GGUF_File,
	n_layer:  u32,
	n_embd, n_vocab:                u32,
	n_head, hd:                     u32,
	n_expert, top_k, latent, f_exp: u32,
	idx_heads, idx_dim, idx_topk:   u32,
	gdp_heads, gdp_inner, gdp_chan: u32,
	n_ctx, ubatch:                  u32,
	eps_rms, eps_ln:                f32,
	exp_scale:                      f32,
	exp_norm, bias_on_logits:       bool,
	decay_min:                      f32,
	relu_clamp:                     f32,

	layers:                         []NcLayer,
	tok_embd, output:               core.GenMat,
	hc_head_read, output_norm:      u32,
	fw:                             core.FreeWeights,
	cap:                            core.Buffer, // fw-extract: host [n_layer][3][n_embd] f32, last token's 3 hyper-connection streams after each layer
	cap_on:                         bool,        // record `cap` in nc_record (off by default: no extra commands recorded)

	weights, acts, kvbuf, params, io: core.Buffer,
	grids:                           core.Buffer, // IQ lookup tables (BDA), see nemochonk_dq.glsl
	grid_addr:                       u64,
	w_chunks, exp_bufs:              [dynamic]core.Buffer,
	act:                             NcAct,
	p_ops, p_attn:                   core.Pipeline,
	p_mv:                            [768]core.Pipeline, // by (type, activation staging size class, NT - 1)
	p_dmv:                           map[u64]core.Pipeline, // dense small-batch matvec by (type, K, NT, lanes per row)
	dmv_off:                         bool,
	dmv_mask:                        u32, // bit per type: 0 Q4_K, 1 Q5_K, 2 Q6_K, 3 Q8_0, 4 IQ4_XS, 5 IQ3_S, 6 IQ3_XXS, 7 IQ2_S, 8 IQ2_XXS (GOJO_NC_DMV_MASK, debug)
	gemm:                            core.GemmCtx,
	cb:                              vk.CommandBuffer,
	pos:                             u32,
	mtp:                             NcMtp,
	fin_all, snap:                   bool, // keep every row of the final hidden state / snapshot the GDP state per prefix
	snap_buf:                        core.Buffer, // serve prefix checkpoint of the GDP state (lazy, state_total f32), see nemochonk_snap_save
	snap_pos:                        u32,
	snap_ok:                         bool,
	rb_k:                            u32,  // pending GDP rollback: restore the snapshot taken after this many batch tokens (0: none)
	exp_host, dense_bytes, exp_res:  int, // exp_res: routed-expert bytes pinned in VRAM (layers kept out of host GTT)
	c:                               NcCache,
	ns_record, ns_gpu, ns_end:       i64, // host record / submit+GPU wait / cache bookkeeping time
}

// ---------------------------------------------------------------- GGUF helpers

@(private = "file")
nc_arr_u :: proc(g: ^core.GGUF_File, key: string, i: int, def: u64 = 0) -> u64 {
	v, ok := g.kv[key]
	if !ok do return def
	#partial switch x in v {
	case u64: return x
	case i64: return u64(x)
	case []core.GGUF_Value:
		if i < len(x) {
			#partial switch e in x[i] {
			case u64: return e
			case i64: return u64(e)
			}
		}
	}
	return def
}

@(private = "file")
nc_f :: proc(g: ^core.GGUF_File, key: string, def: f64) -> f64 {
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
nc_b :: proc(g: ^core.GGUF_File, key: string, def: bool) -> bool {
	v, ok := g.kv[key]
	if !ok do return def
	#partial switch x in v {
	case bool: return x
	case u64: return x != 0
	case i64: return x != 0
	}
	return def
}

@(private = "file")
nc_tn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}

@(private = "file")
nc_has :: proc(g: ^core.GGUF_File, name: string) -> bool {
	_, ok := g.tensors[name]
	return ok
}

// F32 side tensor -> weights[] (converting F16/BF16), returns the f32 offset.
@(private = "file")
nc_pk_f32 :: proc(p: ^core.Packer, t: ^core.GGUF_Tensor, dry: bool) -> u32 {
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
	case: fmt.panicf("nemochonk: side tensor %s must be F32/F16/BF16, is %v", t.name, t.type)
	}
	return u32(off / 4)
}

@(private = "file")
nc_pack_side :: proc(m: ^NemoChonkModel, p: ^core.Packer, dry: bool) {
	g := &m.gguf
	pk :: proc(m: ^NemoChonkModel, p: ^core.Packer, name: string, dry: bool) -> u32 {
		return nc_pk_f32(p, core.gguf_tensor(&m.gguf, name), dry)
	}
	m.hc_head_read = pk(m, p, "hc_head_read.weight", dry)
	m.output_norm  = pk(m, p, "output_norm.weight", dry)
	for i in 0 ..< int(m.n_layer) {
		L := &m.layers[i]
		L.hc_attn_read  = pk(m, p, nc_tn(i, "hc_attn_read.weight"), dry)
		L.hc_attn_write = pk(m, p, nc_tn(i, "hc_attn_write.weight"), dry)
		L.hc_attn_mix   = pk(m, p, nc_tn(i, "hc_attn_mix.weight"), dry)
		L.attn_norm     = pk(m, p, nc_tn(i, "attn_norm.weight"), dry)
		if L.is_attn {
			L.idx_qn_w = pk(m, p, nc_tn(i, "indexer.q_norm.weight"), dry)
			L.idx_qn_b = pk(m, p, nc_tn(i, "indexer.q_norm.bias"), dry)
			L.idx_kn_w = pk(m, p, nc_tn(i, "indexer.k_norm.weight"), dry)
			L.idx_kn_b = pk(m, p, nc_tn(i, "indexer.k_norm.bias"), dry)
			L.idx_proj = pk(m, p, nc_tn(i, "indexer.proj.weight"), dry)
		} else {
			L.ssm_conv = pk(m, p, nc_tn(i, "ssm_conv1d.weight"), dry)
			L.ssm_a    = pk(m, p, nc_tn(i, "ssm_a.weight"), dry)
			L.ssm_dt_b = pk(m, p, nc_tn(i, "ssm_dt.bias"), dry)
			L.ssm_norm = pk(m, p, nc_tn(i, "ssm_norm.weight"), dry)
		}
		if L.has_ffn {
			L.hc_ffn_read  = pk(m, p, nc_tn(i, "hc_ffn_read.weight"), dry)
			L.hc_ffn_write = pk(m, p, nc_tn(i, "hc_ffn_write.weight"), dry)
			L.hc_ffn_mix   = pk(m, p, nc_tn(i, "hc_ffn_mix.weight"), dry)
			L.ffn_norm     = pk(m, p, nc_tn(i, "ffn_norm.weight"), dry)
		}
		if L.is_moe {
			L.hc_moe_read  = pk(m, p, nc_tn(i, "hc_moe_read.weight"), dry)
			L.pre_exp_norm = pk(m, p, nc_tn(i, "ffn_pre_exp_norm.weight"), dry)
			L.routed_norm  = pk(m, p, nc_tn(i, "ffn_routed_norm.weight"), dry)
			L.gate_inp     = pk(m, p, nc_tn(i, "ffn_gate_inp.weight"), dry)
			L.exp_bias     = pk(m, p, nc_tn(i, "exp_probs_b.bias"), dry)
		}
	}
	if m.mtp.on {
		mg := &m.mtp.gguf
		il := int(m.n_layer)
		L := &m.mtp.L
		pkm :: proc(mg: ^core.GGUF_File, p: ^core.Packer, name: string, dry: bool) -> u32 {
			return nc_pk_f32(p, core.gguf_tensor(mg, name), dry)
		}
		L.attn_norm    = pkm(mg, p, nc_tn(il, "attn_norm.weight"), dry)
		L.idx_qn_w     = pkm(mg, p, nc_tn(il, "indexer.q_norm.weight"), dry)
		L.idx_qn_b     = pkm(mg, p, nc_tn(il, "indexer.q_norm.bias"), dry)
		L.idx_kn_w     = pkm(mg, p, nc_tn(il, "indexer.k_norm.weight"), dry)
		L.idx_kn_b     = pkm(mg, p, nc_tn(il, "indexer.k_norm.bias"), dry)
		L.idx_proj     = pkm(mg, p, nc_tn(il, "indexer.proj.weight"), dry)
		L.ffn_norm     = pkm(mg, p, nc_tn(il, "ffn_norm.weight"), dry)
		L.pre_exp_norm = pkm(mg, p, nc_tn(il, "ffn_pre_exp_norm.weight"), dry)
		L.routed_norm  = pkm(mg, p, nc_tn(il, "ffn_routed_norm.weight"), dry)
		L.gate_inp     = pkm(mg, p, nc_tn(il, "ffn_gate_inp.weight"), dry)
		L.exp_bias     = pkm(mg, p, nc_tn(il, "exp_probs_b.bias"), dry)
		m.mtp.enorm    = pkm(mg, p, nc_tn(il, "nextn.enorm.weight"), dry)
		m.mtp.hnorm    = pkm(mg, p, nc_tn(il, "nextn.hnorm.weight"), dry)
		m.mtp.shnorm   = pkm(mg, p, nc_tn(il, "nextn.shared_head_norm.weight"), dry)
	}
	_ = g
	core.freeweights_pack(&m.fw, p, dry)
	if !dry do core.uploader_flush(m.ctx, &p.up)
}

// Dense quantized matrices -> <= 512 MiB device chunks addressed by BDA (raw GGUF bytes, no repacking).
@(private = "file")
nc_pack_dense :: proc(m: ^NemoChonkModel, up: ^core.Uploader) {
	g := &m.gguf
	Item :: struct {dst: ^core.GenMat, t: ^core.GGUF_Tensor, off: int}
	items := make([dynamic]Item, 0, 16 + int(m.n_layer) * 12)
	defer delete(items)
	add :: proc(items: ^[dynamic]Item, g: ^core.GGUF_File, dst: ^core.GenMat, name: string) {
		append(items, Item{dst, core.gguf_tensor(g, name), 0})
	}
	add(&items, g, &m.tok_embd, "token_embd.weight")
	add(&items, g, &m.output, "output.weight")
	for i in 0 ..< int(m.n_layer) {
		L := &m.layers[i]
		add(&items, g, &L.wq, nc_tn(i, "attn_q.weight"))
		add(&items, g, &L.wk, nc_tn(i, "attn_k.weight"))
		add(&items, g, &L.wv, nc_tn(i, "attn_v.weight"))
		add(&items, g, &L.wo, nc_tn(i, "attn_output.weight"))
		if L.is_attn {
			add(&items, g, &L.idx_k, nc_tn(i, "indexer.attn_k.weight"))
			add(&items, g, &L.idx_qb, nc_tn(i, "indexer.attn_q_b.weight"))
		} else {
			add(&items, g, &L.wg, nc_tn(i, "attn_gate.weight"))
			add(&items, g, &L.w_alpha, nc_tn(i, "ssm_alpha.weight"))
			add(&items, g, &L.w_beta, nc_tn(i, "ssm_beta.weight"))
		}
		if L.is_moe {
			add(&items, g, &L.sh_up, nc_tn(i, "ffn_up_shexp.weight"))
			add(&items, g, &L.sh_down, nc_tn(i, "ffn_down_shexp.weight"))
			add(&items, g, &L.lat_down, nc_tn(i, "ffn_latent_down.weight"))
			add(&items, g, &L.lat_up, nc_tn(i, "ffn_latent_up.weight"))
		} else if L.has_ffn {
			add(&items, g, &L.ffn_up, nc_tn(i, "ffn_up.weight"))
			add(&items, g, &L.ffn_down, nc_tn(i, "ffn_down.weight"))
		}
	}

	if m.mtp.on {
		mg := &m.mtp.gguf
		il := int(m.n_layer)
		L := &m.mtp.L
		add(&items, mg, &L.wq, nc_tn(il, "attn_q.weight"))
		add(&items, mg, &L.wk, nc_tn(il, "attn_k.weight"))
		add(&items, mg, &L.wv, nc_tn(il, "attn_v.weight"))
		add(&items, mg, &L.wo, nc_tn(il, "attn_output.weight"))
		add(&items, mg, &L.idx_k, nc_tn(il, "indexer.attn_k.weight"))
		add(&items, mg, &L.idx_qb, nc_tn(il, "indexer.attn_q_b.weight"))
		add(&items, mg, &L.sh_up, nc_tn(il, "ffn_up_shexp.weight"))
		add(&items, mg, &L.sh_down, nc_tn(il, "ffn_down_shexp.weight"))
		add(&items, mg, &L.lat_down, nc_tn(il, "ffn_latent_down.weight"))
		add(&items, mg, &L.lat_up, nc_tn(il, "ffn_latent_up.weight"))
		add(&items, mg, &m.mtp.eh, nc_tn(il, "nextn.eh_proj.weight"))
	}

	if os.get_env("GOJO_NC_VERBOSE", context.temp_allocator) != "" {
		hist: map[core.GGML_Type]int
		defer delete(hist)
		for it in items do hist[it.t.type] += 1
		for k, v in hist do fmt.eprintfln("nemochonk: dense type %v x%d", k, v)
		for i in 0 ..< int(m.n_layer) do if m.layers[i].is_moe {
			fmt.eprintfln("nemochonk: layer %d up %v down %v", i, core.gguf_tensor(g, nc_tn(i, "ffn_up_exps.weight")).type, core.gguf_tensor(g, nc_tn(i, "ffn_down_exps.weight")).type)
		}
	}

	MAX_CHUNK :: 512 << 20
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
		m.dense_bytes += sz
		i = j
	}
}

@(private = "file")
nc_vram_heap :: proc(ctx: ^core.VkCtx) -> int {
	best := 0
	for i in 0 ..< ctx.mem_props.memoryHeapCount {
		h := ctx.mem_props.memoryHeaps[i]
		if .DEVICE_LOCAL in h.flags do best = max(best, int(h.size))
	}
	return best
}

// Largest non-device-local Vulkan heap (GTT on AMD): the ceiling for pinned host expert copies.
@(private = "file")
nc_host_heap :: proc(ctx: ^core.VkCtx) -> int {
	best := 0
	for i in 0 ..< ctx.mem_props.memoryHeapCount {
		h := ctx.mem_props.memoryHeaps[i]
		if .DEVICE_LOCAL not_in h.flags do best = max(best, int(h.size))
	}
	return best
}

// One routed-expert tensor: the pinned host RAM backing store (copied once). Shared with the transfer queue family.
@(private = "file")
nc_place_expert :: proc(m: ^NemoChonkModel, t: ^core.GGUF_Tensor) -> NcExp {
	n := len(t.data)
	buf := core.buffer_create(m.ctx, n, .Host, bda = true, shared = true)
	copy(buf.mapped[:n], t.data)
	m.exp_host += n
	append(&m.exp_bufs, buf)
	elems, bytes := core.ggml_block_size(t.type)
	K, N := u32(t.dims[0]), u32(t.dims[1])
	return NcExp{
		addr   = core.buffer_address(m.ctx, buf),
		buf    = buf.buf,
		type   = t.type,
		K      = K, N = N,
		stride = u32(int(K) / elems * bytes * int(N)),
	}
}

// A routed-expert tensor kept in VRAM (device-local, never swapped).
@(private = "file")
nc_place_expert_dev :: proc(m: ^NemoChonkModel, up: ^core.Uploader, t: ^core.GGUF_Tensor) -> NcExp {
	n := len(t.data)
	buf := core.buffer_create(m.ctx, n, .Device, bda = true)
	for o := 0; o < n; o += 32 << 20 {
		k := min(32 << 20, n - o)
		copy(core.uploader_alloc(m.ctx, up, &buf, o, k), t.data[o:][:k])
	}
	core.uploader_flush(m.ctx, up)
	m.dense_bytes += n
	append(&m.exp_bufs, buf)
	elems, bytes := core.ggml_block_size(t.type)
	K, N := u32(t.dims[0]), u32(t.dims[1])
	return NcExp{
		addr   = core.buffer_address(m.ctx, buf),
		buf    = buf.buf,
		type   = t.type,
		K      = K, N = N,
		stride = u32(int(K) / elems * bytes * int(N)),
	}
}

// ---------------------------------------------------------------- load

nemochonk_load :: proc(ctx: ^core.VkCtx, path: string, n_ctx_req: int, ubatch_req: int, cache_mib: int, mtp_path := "") -> (m: NemoChonkModel, ok: bool) {
	t0 := time.tick_now()
	m.ctx = ctx
	g, gok := core.gguf_open(path)
	if !gok do return
	m.gguf = g
	gp := &m.gguf
	if v, has := gp.kv["general.architecture"]; !has || v.(string) != NC_ARCH {
		fmt.eprintln("nemochonk: general.architecture is not nemochonk")
		return
	}
	key :: proc(k: string) -> string {return fmt.tprintf("%s.%s", NC_ARCH, k)}

	block_count := int(nc_arr_u(gp, key("block_count"), 0))
	m.n_embd    = u32(nc_arr_u(gp, key("embedding_length"), 0))
	m.n_head    = u32(nc_arr_u(gp, key("attention.head_count"), 0))
	m.hd        = u32(nc_arr_u(gp, key("attention.key_length"), 0))
	m.n_expert  = u32(nc_arr_u(gp, key("expert_count"), 0))
	m.top_k     = u32(nc_arr_u(gp, key("expert_used_count"), 0))
	m.latent    = u32(nc_arr_u(gp, key("moe_latent_size"), 0))
	m.idx_heads = u32(nc_arr_u(gp, key("attention.indexer.head_count"), 0))
	m.idx_dim   = u32(nc_arr_u(gp, key("attention.indexer.key_length"), 0))
	m.idx_topk  = u32(nc_arr_u(gp, key("attention.indexer.top_k"), 0))
	m.gdp_heads = u32(nc_arr_u(gp, key("ssm.group_count"), 0))
	m.gdp_inner = u32(nc_arr_u(gp, key("ssm.inner_size"), 0))
	m.eps_rms   = f32(nc_f(gp, key("attention.layer_norm_rms_epsilon"), 1e-5))
	m.eps_ln    = f32(nc_f(gp, key("attention.layer_norm_epsilon"), 1e-6))
	m.exp_scale = f32(nc_f(gp, key("expert_weights_scale"), 1.0))
	m.exp_norm  = nc_b(gp, key("expert_weights_norm"), false)
	m.decay_min = f32(nc_f(gp, key("ssm.decay_min"), 0.0))
	m.relu_clamp = 16.0 // hparams.relu_clamp in llama_model_nemochonk::load_arch_hparams
	m.gdp_chan  = m.gdp_heads * (NC_GDP_STATE * (1 + NC_GDP_UPD) + NC_GDP_VHEAD * NC_GDP_UPD)

	bias_space := "score"
	if v, has := gp.kv[key("router_bias_space")]; has do if s, is_s := v.(string); is_s do bias_space = s
	if bias_space != "score" && bias_space != "logit" {
		fmt.eprintfln("nemochonk: unsupported router_bias_space %q", bias_space)
		return
	}
	m.bias_on_logits = bias_space == "logit"

	bad := ""
	switch {
	case nc_arr_u(gp, key("expert_gating_func"), 2) != 2:                                     bad = "expert_gating_func must be sigmoid (2)"
	case nc_arr_u(gp, key("hyper_connection.count"), 3) != 3:                                  bad = "hyper_connection.count must be 3"
	case nc_arr_u(gp, key("expert_shared_count"), 1) != 1:                                     bad = "expert_shared_count must be 1"
	case nc_arr_u(gp, key("ssm.state_size"), 0) != NC_GDP_STATE:                               bad = "ssm.state_size must be 128"
	case nc_arr_u(gp, key("ssm.conv_kernel"), 0) != 4:                                         bad = "ssm.conv_kernel must be 4"
	case m.gdp_inner != NC_GDP_VHEAD * m.gdp_heads || nc_arr_u(gp, key("ssm.time_step_rank"), 0) != u64(m.gdp_heads): bad = "ssm.inner_size must be 64*group_count and time_step_rank == group_count"
	case m.hd != NC_HEAD_DIM || m.n_head != NC_N_HEAD:                                          bad = "kernels support 16 heads x 256 head_dim (Nano-95B); Flash-422B (32 heads) is not supported yet"
	case m.idx_heads != NC_IDX_HEADS || m.idx_dim != NC_IDX_DIM || m.idx_topk == 0:           bad = "kernels support a 4 x 128 indexer (Nano-95B)"
	case m.n_embd == 0 || m.n_embd > 4096 || m.n_expert == 0 || m.n_expert > 1024 || m.top_k == 0 || m.top_k > 16: bad = "unsupported embedding / expert dimensions"
	case m.latent == 0 || m.latent > 4096:                                                     bad = "bad moe_latent_size"
	}
	if bad != "" {
		fmt.eprintln("nemochonk:", bad)
		return
	}

	// blocks that carry hc_* tensors are the trunk; a trailing MTP block (nextn.*) is ignored
	n_layer := 0
	for i in 0 ..< block_count {
		if nc_has(gp, nc_tn(i, "hc_attn_read.weight")) {n_layer = i + 1} else do break
	}
	if n_layer == 0 {fmt.eprintln("nemochonk: no trunk layers found"); return}
	m.n_layer = u32(n_layer)
	m.layers = make([]NcLayer, n_layer)

	tok_t := core.gguf_tensor(gp, "token_embd.weight")
	m.n_vocab = u32(tok_t.dims[1])

	// ---- optional standalone MTP sidecar (blk.<n_layer>.*)
	if mtp_path != "" {
		mg, mok := core.gguf_open(mtp_path)
		if !mok {fmt.eprintln("nemochonk: cannot open MTP sidecar", mtp_path); return}
		m.mtp.gguf = mg
		mgp := &m.mtp.gguf
		il := n_layer
		must := [?]string{"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_norm.weight", "exp_probs_b.bias",
			"ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_gate_inp.weight",
			"ffn_latent_down.weight", "ffn_latent_up.weight", "ffn_norm.weight", "ffn_pre_exp_norm.weight", "ffn_routed_norm.weight",
			"indexer.attn_k.weight", "indexer.attn_q_b.weight", "indexer.k_norm.weight", "indexer.k_norm.bias", "indexer.q_norm.weight",
			"indexer.q_norm.bias", "indexer.proj.weight", "nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight",
			"nextn.shared_head_norm.weight"}
		for nm in must {
			if !nc_has(mgp, nc_tn(il, nm)) {fmt.eprintfln("nemochonk: MTP sidecar lacks %s", nc_tn(il, nm)); return}
		}
		if t := core.gguf_tensor(mgp, nc_tn(il, "nextn.eh_proj.weight")); u32(t.dims[0]) != 2 * m.n_embd || u32(t.dims[1]) != m.n_embd {
			fmt.eprintln("nemochonk: MTP eh_proj shape mismatch"); return
		}
		L := &m.mtp.L
		L.is_attn, L.has_ffn, L.is_moe = true, true, true
		L.n_ff_exp = u32(nc_arr_u(mgp, key("expert_feed_forward_length"), il, 0))
		if nc_arr_u(mgp, key("attention.head_count_kv"), il, 0) != 1 || L.n_ff_exp == 0 {
			fmt.eprintln("nemochonk: MTP block must be a 1-KV-head attention + MoE layer"); return
		}
		if t := core.gguf_tensor(mgp, nc_tn(il, "ffn_up_exps.weight")); u32(t.dims[0]) != m.latent || u32(t.dims[1]) != L.n_ff_exp || u32(t.dims[2]) != m.n_expert {
			fmt.eprintln("nemochonk: MTP ffn_up_exps shape mismatch"); return
		}
		m.f_exp = max(m.f_exp, L.n_ff_exp)
		m.mtp.on = true
		if v := os.get_env("GOJO_NC_DRAFT_VOCAB", context.temp_allocator); v != "" {
			if n, ok := strconv.parse_int(v); ok && n > 0 do m.mtp.draft_vocab = u32(n)
		}
		m.fin_all = true
	}

	max_ff: u32 = 0
	n_attn, n_gdp := 0, 0
	for i in 0 ..< n_layer {
		L := &m.layers[i]
		kvh := nc_arr_u(gp, key("attention.head_count_kv"), i, 0)
		if kvh > 1 {fmt.eprintfln("nemochonk: layer %d has %d KV heads (MQA expected)", i, kvh); return}
		L.is_attn  = kvh == 1
		L.n_ff     = u32(nc_arr_u(gp, key("feed_forward_length"), i, 0))
		L.n_ff_exp = u32(nc_arr_u(gp, key("expert_feed_forward_length"), i, 0))
		L.is_moe   = L.n_ff_exp > 0
		L.has_ffn  = L.is_moe || L.n_ff > 0
		if L.is_moe {
			m.f_exp = max(m.f_exp, L.n_ff_exp)
			if t := core.gguf_tensor(gp, nc_tn(i, "ffn_up_exps.weight")); u32(t.dims[0]) != m.latent || u32(t.dims[1]) != L.n_ff_exp || u32(t.dims[2]) != m.n_expert {
				fmt.eprintfln("nemochonk: layer %d ffn_up_exps shape mismatch", i); return
			}
		}
		max_ff = max(max_ff, L.n_ff)
		if L.is_attn do n_attn += 1
		else do n_gdp += 1
	}

	m.n_ctx = n_ctx_req > 0 ? u32(n_ctx_req) : 32768
	m.ubatch = ubatch_req > 0 ? u32(min(ubatch_req, 256)) : 64
	if m.mtp.on do m.ubatch = max(m.ubatch, NC_MAX_T) // a verify batch must fit one ubatch
	// the f16 K/V/indexer cache is one storage buffer: keep it below the device's storage-buffer range and 2^32 elements
	if n_attn > 0 {
		per_tok := u64(n_attn + (m.mtp.on ? 1 : 0)) * (2 * NC_HEAD_DIM + NC_IDX_DIM)
		max_ctx := min(u64(ctx.props.limits.maxStorageBufferRange) / 2, u64(1) << 32 - 1) / per_tok
		if u64(m.n_ctx) > max_ctx {
			fmt.eprintfln("nemochonk: context clamped %d -> %d (KV cache storage-buffer limit)", m.n_ctx, max_ctx)
			m.n_ctx = u32(max_ctx)
		}
	}

	core.freeweights_init(&m.fw, path, gp, NC_ARCH, m.n_embd, m.n_layer)

	// ---- side f32 weights
	pk := core.Packer{ctx = ctx, dst = &m.weights}
	nc_pack_side(&m, &pk, true)
	m.weights = core.buffer_create(ctx, max(core.align_up(pk.off, 256), 256), .Device, bda = true)
	pk.off = 0
	core.uploader_init(ctx, &pk.up, 64 << 20)
	nc_pack_side(&m, &pk, false)
	side_bytes := m.weights.size

	// ---- IQ grid lookup tables (tiny BDA buffer instead of huge GLSL const arrays, which hang RADV/ACO)
	{
		NC_GRID_WORDS :: 8576
		m.grids = core.buffer_create(ctx, NC_GRID_WORDS * 4, .Device, bda = true)
		m.grid_addr = core.buffer_address(ctx, m.grids)
		tmp: [NC_GRID_WORDS]u32
		qx_copy_nc_grids_c(raw_data(tmp[:]))
		copy(core.uploader_alloc(ctx, &pk.up, &m.grids, 0, NC_GRID_WORDS * 4), slice.reinterpret([]u8, tmp[:]))
		core.uploader_flush(ctx, &pk.up)
	}

	// ---- dense matrices
	nc_pack_dense(&m, &pk.up)

	// ---- KV cache + persistent GDP state + activations
	D := m.n_embd
	B := m.ubatch
	V := m.n_vocab
	H := m.gdp_heads
	kv_f16: u64 = 0
	for i in 0 ..< n_layer {
		L := &m.layers[i]
		if L.is_attn {
			L.kv_k   = u32(kv_f16); kv_f16 += u64(m.n_ctx) * NC_HEAD_DIM
			L.kv_v   = u32(kv_f16); kv_f16 += u64(m.n_ctx) * NC_HEAD_DIM
			L.kv_idx = u32(kv_f16); kv_f16 += u64(m.n_ctx) * NC_IDX_DIM
		}
	}
	if m.mtp.on {
		L := &m.mtp.L
		L.kv_k   = u32(kv_f16); kv_f16 += u64(m.n_ctx) * NC_HEAD_DIM
		L.kv_v   = u32(kv_f16); kv_f16 += u64(m.n_ctx) * NC_HEAD_DIM
		L.kv_idx = u32(kv_f16); kv_f16 += u64(m.n_ctx) * NC_IDX_DIM
	}
	m.kvbuf = core.buffer_create(ctx, max(int(kv_f16 * 2), 256), .Device)

	off: u32 = 0
	alloc_a :: proc(off: ^u32, n: u32) -> u32 {
		r := (off^ + 63) & ~u32(63)
		off^ = r + n
		return r
	}
	a := &m.act
	max_k := max(D, max_ff, m.f_exp, m.n_head * m.hd, m.gdp_inner, m.latent)
	max_k = (max_k + 255) & ~u32(255)
	a.streams = alloc_a(&off, B * 3 * D)
	a.cur     = alloc_a(&off, B * D)
	a.sc      = alloc_a(&off, B * D)
	a.upd     = alloc_a(&off, B * D)
	a.g_q     = alloc_a(&off, B * H * NC_GDP_STATE)
	a.g_k     = alloc_a(&off, B * H * NC_GDP_STATE * NC_GDP_UPD)
	a.g_v     = alloc_a(&off, B * H * NC_GDP_VHEAD * NC_GDP_UPD)
	a.g_alpha = alloc_a(&off, B * H)
	a.g_beta  = alloc_a(&off, B * H * NC_GDP_UPD)
	a.g_gate  = alloc_a(&off, B * m.gdp_inner)
	a.g_mixed = alloc_a(&off, B * m.gdp_chan)
	a.g_g     = alloc_a(&off, B * H)
	a.g_b     = alloc_a(&off, B * H * NC_GDP_UPD)
	a.g_rec   = alloc_a(&off, B * m.gdp_inner)
	a.g_out   = alloc_a(&off, B * m.gdp_inner)
	a.q       = alloc_a(&off, B * m.n_head * m.hd)
	a.k       = alloc_a(&off, B * m.hd)
	a.v       = alloc_a(&off, B * m.hd)
	a.attn_out = alloc_a(&off, B * m.n_head * m.hd)
	a.iqn     = alloc_a(&off, B * D)
	a.iq      = alloc_a(&off, B * m.idx_heads * m.idx_dim)
	a.ik      = alloc_a(&off, B * m.idx_dim)
	a.iw      = alloc_a(&off, B * m.idx_heads)
	a.scores  = alloc_a(&off, B * m.n_ctx)
	a.thr     = alloc_a(&off, B)
	a.part    = alloc_a(&off, max(B, 8 * NC_MAX_SPLIT) * m.n_head * (m.hd + 2))
	a.rl      = alloc_a(&off, B * m.n_expert)
	a.lat     = alloc_a(&off, B * m.latent)
	a.ids     = alloc_a(&off, B * m.top_k)
	a.wts     = alloc_a(&off, B * m.top_k)
	a.mid     = alloc_a(&off, B * m.top_k * m.f_exp)
	a.dn      = alloc_a(&off, B * m.top_k * m.latent)
	a.lat2    = alloc_a(&off, B * m.latent)
	a.moe_o   = alloc_a(&off, B * D)
	a.sh_up   = alloc_a(&off, B * m.f_exp)
	a.sh_out  = alloc_a(&off, B * D)
	a.ffn_up  = alloc_a(&off, B * max(max_ff, 64))
	a.fin     = alloc_a(&off, B * D)
	a.logits  = alloc_a(&off, B * V)
	a.xq      = alloc_a(&off, B * max_k / 4)
	a.xd      = alloc_a(&off, B * max_k / 32)
	a.xs      = alloc_a(&off, B * max_k / 32)
	if m.mtp.on {
		a.me    = alloc_a(&off, B * D)
		a.mcat  = alloc_a(&off, B * 2 * D)
		a.mx    = alloc_a(&off, B * D)
		a.mres  = alloc_a(&off, B * D)
		a.mhout = alloc_a(&off, B * D)
		a.hin   = alloc_a(&off, B * D)
	}
	a.state_base = off
	for i in 0 ..< n_layer {
		L := &m.layers[i]
		if !L.is_attn {
			L.conv_state = alloc_a(&off, m.gdp_chan * 3)
			L.ssm_state  = alloc_a(&off, H * NC_GDP_VHEAD * NC_GDP_STATE)
		}
	}
	a.state_total = off - a.state_base
	if m.mtp.on {
		a.snap_base = alloc_a(&off, (NC_MAX_T - 1) * a.state_total)
	}
	a.total = off

	m.acts   = core.buffer_create(ctx, int(a.total) * 4, .Device)
	m.params = core.buffer_create(ctx, (4 + int(B)) * 4 + 256, .Device_Host)
	m.io     = core.buffer_create(ctx, int(B) * int(V) * 4, .Host)
	core.vk_bind_buffers(ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})

	// ---- routed experts: all of them in pinned host RAM (backing store), VRAM hot cache on top
	{
		c := &m.c
		c.ne = int(m.n_expert)
		// Host budget: pinned copies of routed experts must fit the host heap (GTT) with headroom for command buffers/staging/OS.
		// Whole MoE layers (from layer 0) that do not fit are kept in VRAM for good instead (0 bytes of GTT).
		host_budget := nc_host_heap(ctx) / 4 * 3
		if v := os.get_env("GOJO_NC_HOST_MIB", context.temp_allocator); v != "" do host_budget = core.atoi(v) << 20
		exp_total := 0
		for i in 0 ..< n_layer {
			if !m.layers[i].is_moe do continue
			exp_total += len(core.gguf_tensor(gp, nc_tn(i, "ffn_up_exps.weight")).data) + len(core.gguf_tensor(gp, nc_tn(i, "ffn_down_exps.weight")).data)
		}
		need_res := max(exp_total - host_budget, 0)
		if need_res > 0 {
			fmt.eprintfln("nemochonk: routed experts %.1f MiB exceed host budget %.1f MiB (host heap %.1f MiB): pinning layers in VRAM",
				f64(exp_total) / (1 << 20), f64(host_budget) / (1 << 20), f64(nc_host_heap(ctx)) / (1 << 20))
		}
		for i in 0 ..< n_layer {
			L := &m.layers[i]
			L.mi = -1
			if !L.is_moe do continue
			L.mi = c.n_moe
			c.n_moe += 1
			tu := core.gguf_tensor(gp, nc_tn(i, "ffn_up_exps.weight"))
			td := core.gguf_tensor(gp, nc_tn(i, "ffn_down_exps.weight"))
			if m.exp_res < need_res {
				L.resident  = true
				L.up_exps   = nc_place_expert_dev(&m, &pk.up, tu)
				L.down_exps = nc_place_expert_dev(&m, &pk.up, td)
				m.exp_res  += len(tu.data) + len(td.data)
				c.n_pinned += 1
			} else {
				L.up_exps   = nc_place_expert(&m, tu)
				L.down_exps = nc_place_expert(&m, td)
				L.dn_off    = u32(core.align_up(int(L.up_exps.stride), 256))
				c.slot_bytes = max(c.slot_bytes, u64(core.align_up(int(L.dn_off + L.down_exps.stride), 256)))
				continue
			}
			L.dn_off = u32(core.align_up(int(L.up_exps.stride), 256))
		}
		if m.mtp.on { // the MTP block's MXFP4 experts are the last "MoE layer" of the shared hot cache
			il := int(m.n_layer)
			L := &m.mtp.L
			L.mi = c.n_moe
			c.n_moe += 1
			// ~1.6 GiB of MXFP4: resident in VRAM for good (its table entries are pinned, it takes no hot-cache slots)
			L.up_exps   = nc_place_expert_dev(&m, &pk.up, core.gguf_tensor(&m.mtp.gguf, nc_tn(il, "ffn_up_exps.weight")))
			L.down_exps = nc_place_expert_dev(&m, &pk.up, core.gguf_tensor(&m.mtp.gguf, nc_tn(il, "ffn_down_exps.weight")))
			L.dn_off    = u32(core.align_up(int(L.up_exps.stride), 256))
		}
	}
	core.uploader_destroy(ctx, &pk.up)
	nc_cache_init(&m, cache_mib)

	m.p_ops  = core.pipeline_create(ctx, "nemochonk_ops", SPV_NC_OPS)
	m.p_attn = core.pipeline_create(ctx, "nemochonk_attn", SPV_NC_ATTN)
	m.dmv_off = os.get_env("GOJO_NC_DMV", context.temp_allocator) == "0"
	m.dmv_mask = 511
	if v := os.get_env("GOJO_NC_DMV_MASK", context.temp_allocator); v != "" do m.dmv_mask = u32(strconv.parse_uint(v, 10) or_else 511)
	core.gemm_init(&m.gemm, ctx, want_q4k = true, want_q8 = false, want_multi = true, exact = os.get_env("GOJO_NC_EXACT", context.temp_allocator) != "0")
	core.freeweights_pipeline(&m.fw, ctx)
	m.cb = core.cmd_alloc(ctx)
	nemochonk_reset(&m)

	fmt.eprintfln("nemochonk: loaded %d layers (%d attn + %d gdp), d=%d, experts %d/%d top-%d latent %d, ctx=%d ubatch=%d | dense %.1f MiB + side %.1f MiB | experts: %.1f MiB pinned host + VRAM hot cache %d / %d slots (%.1f MiB, %.2f MiB each) | kv %.1f MiB, act %.1f MiB | %.2fs",
		n_layer, n_attn, n_gdp, D, m.top_k, m.n_expert, m.top_k, m.latent, m.n_ctx, m.ubatch,
		f64(m.dense_bytes) / (1 << 20), f64(side_bytes) / (1 << 20),
		f64(m.exp_host) / (1 << 20), m.c.n_slots, m.c.n_moe * m.c.ne, f64(u64(m.c.n_slots) * m.c.slot_bytes) / (1 << 20), f64(m.c.slot_bytes) / (1 << 20),
		f64(kv_f16 * 2) / (1 << 20), f64(u64(a.total) * 4) / (1 << 20), time.duration_seconds(time.tick_since(t0)))
	return m, true
}

nemochonk_destroy :: proc(m: ^NemoChonkModel) {
	if m.cap.size > 0 do core.buffer_destroy(m.ctx, &m.cap)
	ctx := m.ctx
	vk.DeviceWaitIdle(ctx.device)
	if m.snap_buf.size > 0 do core.buffer_destroy(ctx, &m.snap_buf)
	core.buffer_destroy(ctx, &m.weights)
	core.buffer_destroy(ctx, &m.acts)
	core.buffer_destroy(ctx, &m.kvbuf)
	core.buffer_destroy(ctx, &m.params)
	core.buffer_destroy(ctx, &m.io)
	for &b in m.w_chunks do core.buffer_destroy(ctx, &b)
	for &b in m.exp_bufs do core.buffer_destroy(ctx, &b)
	nc_cache_destroy(m)
	delete(m.w_chunks)
	delete(m.exp_bufs)
	delete(m.layers)
	core.gguf_close(&m.gguf)
	if m.mtp.on do core.gguf_close(&m.mtp.gguf)
}

// Clear the GDP recurrent state and conv history and rewind the position (KV slots are overwritten before use).
nemochonk_reset :: proc(m: ^NemoChonkModel) {
	m.pos = 0
	m.mtp.pos = 0
	m.rb_k = 0
	m.snap_ok = false
	if m.act.state_total == 0 do return
	core.cmd_begin(m.ctx, m.cb, true)
	vk.CmdFillBuffer(m.cb, m.acts.buf, vk.DeviceSize(u64(m.act.state_base) * 4), vk.DeviceSize(u64(m.act.state_total) * 4), 0)
	core.cmd_barrier(m.cb)
	core.cmd_end(m.cb)
	core.submit_wait(m.ctx, m.cb)
}

// Prefix checkpoint for serve: copy the GDP state / conv history (acts[state_base .. +state_total]) to snap_buf and remember pos.
// KV rows are indexed by absolute position (no ring), so restoring pos is enough for the attention layers.
nemochonk_snap_save :: proc(m: ^NemoChonkModel) -> bool {
	a := &m.act
	if a.state_total == 0 || m.mtp.on do return false
	if m.snap_buf.size == 0 do m.snap_buf = core.buffer_create(m.ctx, int(a.state_total) * 4, .Device)
	nemochonk_snap_copy(m, m.acts.buf, u64(a.state_base) * 4, m.snap_buf.buf, 0)
	m.snap_pos = m.pos
	m.snap_ok = true
	return true
}

nemochonk_snap_restore :: proc(m: ^NemoChonkModel) -> bool {
	a := &m.act
	if !m.snap_ok || m.snap_buf.size == 0 do return false
	nemochonk_snap_copy(m, m.snap_buf.buf, 0, m.acts.buf, u64(a.state_base) * 4)
	m.pos = m.snap_pos
	m.rb_k = 0
	return true
}

@(private = "file")
nemochonk_snap_copy :: proc(m: ^NemoChonkModel, src: vk.Buffer, src_off: u64, dst: vk.Buffer, dst_off: u64) {
	region := vk.BufferCopy{srcOffset = vk.DeviceSize(src_off), dstOffset = vk.DeviceSize(dst_off), size = vk.DeviceSize(u64(m.act.state_total) * 4)}
	core.cmd_begin(m.ctx, m.cb, true)
	vk.CmdCopyBuffer(m.cb, src, dst, 1, &region)
	core.cmd_barrier(m.cb)
	core.cmd_end(m.cb)
	core.submit_wait(m.ctx, m.cb)
}

// ---------------------------------------------------------------- expert hot cache

@(private = "file")
nc_cache_init :: proc(m: ^NemoChonkModel, cache_mib: int) {
	c := &m.c
	ctx := m.ctx
	ne := c.ne
	nw := c.n_moe * ne
	if nw == 0 do return
	nw_swap := nw - c.n_pinned * ne - (m.mtp.on ? ne : 0) // experts the hot cache can hold (resident layers never take slots)

	// address table: u64 per (moe layer, up/down, expert), initially the pinned host copy
	c.tab = core.buffer_create(ctx, max(nw * 2 * 8, 256), .Device_Host, bda = true)
	c.tab_addr = core.buffer_address(ctx, c.tab)
	tab := cast([^]u64)c.tab.mapped
	for i in 0 ..< len(m.layers) + 1 {
		if i == len(m.layers) && !m.mtp.on do break
		L := i < len(m.layers) ? &m.layers[i] : &m.mtp.L
		if L.mi < 0 do continue
		for e in 0 ..< ne {
			tab[(L.mi * 2) * ne + e]     = L.up_exps.addr + u64(e) * u64(L.up_exps.stride)
			tab[(L.mi * 2 + 1) * ne + e] = L.down_exps.addr + u64(e) * u64(L.down_exps.stride)
		}
	}
	c.idlog = core.buffer_create(ctx, max(c.n_moe * int(m.ubatch) * int(m.top_k) * 4, 256), .Host)

	// slot pool budget: --cache-mib, GOJO_CACHE_MIB (0 disables the cache), else device-local heap - allocations - headroom
	budget: int
	if cache_mib >= 0 {
		budget = cache_mib << 20
	} else if v := os.get_env("GOJO_CACHE_MIB", context.temp_allocator); v != "" {
		budget = core.atoi(v) << 20
	} else if v := os.get_env("GOJO_NC_EXPERT_MIB", context.temp_allocator); v != "" {
		budget = core.atoi(v) << 20
	} else {
		budget = max(nc_vram_heap(ctx) - ctx.allocated - (2048 << 20), 0)
	}
	n_slots := c.slot_bytes > 0 ? min(budget / int(c.slot_bytes), nw_swap) : 0

	c.slot_of = make([]i32, nw)
	c.state   = make([]u8, nw)
	c.score   = make([]f32, nw)
	if m.mtp.on do for e in 0 ..< ne do c.state[m.mtp.L.mi * ne + e] = 3 // VRAM-pinned: never planned, promoted or evicted
	for &L in m.layers do if L.resident do for e in 0 ..< ne do c.state[L.mi * ne + e] = 3
	for &x in c.slot_of do x = -1
	if n_slots < 8 do return // cache disabled: every expert is read from host RAM

	c.n_slots = n_slots
	c.per_chunk = max(1, int(u64(NC_CHUNK_BYTES) / c.slot_bytes))
	c.addrs = make([]u64, n_slots)
	c.owner = make([]i32, n_slots)
	for s := 0; s < n_slots; s += c.per_chunk {
		ns := min(c.per_chunk, n_slots - s)
		b := core.buffer_create(ctx, ns * int(c.slot_bytes), .Device, bda = true, shared = true)
		append(&c.bufs, b)
		base := core.buffer_address(ctx, b)
		for j in 0 ..< ns do c.addrs[s + j] = base + u64(j) * c.slot_bytes
	}
	for i := n_slots - 1; i >= 0; i -= 1 {
		c.owner[i] = -1
		append(&c.spare, i)
	}
	c.reserve = n_slots >= nw_swap ? 0 : min(NC_MAX_SWAPS, n_slots / 4)

	cbai := vk.CommandBufferAllocateInfo{sType = .COMMAND_BUFFER_ALLOCATE_INFO, commandPool = ctx.xfer_pool, level = .PRIMARY, commandBufferCount = 1}
	_ = vk.AllocateCommandBuffers(ctx.device, &cbai, &c.xfer_cb)
	fci := vk.FenceCreateInfo{sType = .FENCE_CREATE_INFO}
	_ = vk.CreateFence(ctx.device, &fci, nil, &c.xfer_fence)
	sti := vk.SemaphoreTypeCreateInfo{sType = .SEMAPHORE_TYPE_CREATE_INFO, semaphoreType = .TIMELINE, initialValue = 0}
	sci := vk.SemaphoreCreateInfo{sType = .SEMAPHORE_CREATE_INFO, pNext = &sti}
	_ = vk.CreateSemaphore(ctx.device, &sci, nil, &c.xfer_sem)
	c.on = true
}

@(private = "file")
nc_cache_destroy :: proc(m: ^NemoChonkModel) {
	c := &m.c
	ctx := m.ctx
	for &b in c.bufs do core.buffer_destroy(ctx, &b)
	core.buffer_destroy(ctx, &c.tab)
	core.buffer_destroy(ctx, &c.idlog)
	if c.xfer_fence != 0 do vk.DestroyFence(ctx.device, c.xfer_fence, nil)
	if c.xfer_sem != 0 do vk.DestroySemaphore(ctx.device, c.xfer_sem, nil)
	delete(c.bufs)
	delete(c.addrs)
	delete(c.slot_of)
	delete(c.owner)
	delete(c.state)
	delete(c.score)
	delete(c.spare)
	delete(c.pending)
}

// A finished SDMA batch becomes visible: table entries point at the new slots, victims fall back to host RAM.
// Only called while the compute queue is idle.
@(private = "file")
nc_publish :: proc(m: ^NemoChonkModel) {
	c := &m.c
	if !c.busy do return
	if vk.GetFenceStatus(m.ctx.device, c.xfer_fence) != .SUCCESS do return
	_ = vk.ResetFences(m.ctx.device, 1, &c.xfer_fence)
	c.pub_value = c.xfer_value
	ne := c.ne
	tab := cast([^]u64)c.tab.mapped
	for sw in c.pending {
		L := nc_layer_of(m, sw.w / ne)
		e := sw.w % ne
		tab[(L.mi * 2) * ne + e]     = c.addrs[sw.slot]
		tab[(L.mi * 2 + 1) * ne + e] = c.addrs[sw.slot] + u64(L.dn_off)
		c.slot_of[sw.w] = i32(sw.slot)
		c.owner[sw.slot] = i32(sw.w)
		c.state[sw.w] = 0
		c.n_promote += 1
		if sw.victim >= 0 {
			VL := nc_layer_of(m, sw.victim / ne)
			ve := sw.victim % ne
			tab[(VL.mi * 2) * ne + ve]     = VL.up_exps.addr + u64(ve) * u64(VL.up_exps.stride)
			tab[(VL.mi * 2 + 1) * ne + ve] = VL.down_exps.addr + u64(ve) * u64(VL.down_exps.stride)
			vs := int(c.slot_of[sw.victim])
			c.slot_of[sw.victim] = -1
			c.owner[vs] = -1
			c.state[sw.victim] = 0
			append(&c.spare, vs)
			c.n_evict += 1
		}
	}
	clear(&c.pending)
	c.busy = false
}

@(private = "file")
nc_layer_of :: proc(m: ^NemoChonkModel, mi: int) -> ^NcLayer {
	for &L in m.layers do if L.mi == mi do return &L
	if m.mtp.on && m.mtp.L.mi == mi do return &m.mtp.L
	return nil
}

// copy the pending experts (host backing store -> free slots) on the SDMA queue; the compute queue waits for the semaphore
@(private = "file")
nc_cache_start :: proc(m: ^NemoChonkModel) {
	c := &m.c
	if len(c.pending) == 0 do return
	cb := c.xfer_cb
	_ = vk.ResetCommandBuffer(cb, {})
	bi := vk.CommandBufferBeginInfo{sType = .COMMAND_BUFFER_BEGIN_INFO, flags = {.ONE_TIME_SUBMIT}}
	_ = vk.BeginCommandBuffer(cb, &bi)
	for sw in c.pending {
		L := nc_layer_of(m, sw.w / c.ne)
		e := u64(sw.w % c.ne)
		dst := c.bufs[sw.slot / c.per_chunk].buf
		off := u64(sw.slot % c.per_chunk) * c.slot_bytes
		ru := vk.BufferCopy{srcOffset = vk.DeviceSize(e * u64(L.up_exps.stride)), dstOffset = vk.DeviceSize(off), size = vk.DeviceSize(L.up_exps.stride)}
		rd := vk.BufferCopy{srcOffset = vk.DeviceSize(e * u64(L.down_exps.stride)), dstOffset = vk.DeviceSize(off + u64(L.dn_off)), size = vk.DeviceSize(L.down_exps.stride)}
		vk.CmdCopyBuffer(cb, L.up_exps.buf, dst, 1, &ru)
		vk.CmdCopyBuffer(cb, L.down_exps.buf, dst, 1, &rd)
		c.state[sw.w] = 1
		if sw.victim >= 0 do c.state[sw.victim] = 2
	}
	_ = vk.EndCommandBuffer(cb)
	cbv := cb
	c.xfer_value += 1
	tsi := vk.TimelineSemaphoreSubmitInfo{sType = .TIMELINE_SEMAPHORE_SUBMIT_INFO, signalSemaphoreValueCount = 1, pSignalSemaphoreValues = &c.xfer_value}
	si := vk.SubmitInfo{sType = .SUBMIT_INFO, pNext = &tsi, commandBufferCount = 1, pCommandBuffers = &cbv, signalSemaphoreCount = 1, pSignalSemaphores = &c.xfer_sem}
	_ = vk.QueueSubmit(m.ctx.xfer_queue, 1, &si, c.xfer_fence)
	c.busy = true
}

// keep the `n` best entries of `list` ordered by score (descending: hottest first; ascending: coldest first)
@(private = "file")
nc_topn :: proc(list: ^[dynamic]int, score: []f32, w, n: int, hottest: bool) {
	better :: proc(a, b: f32, hottest: bool) -> bool {return hottest ? a > b : a < b}
	if len(list) >= n && !better(score[w], score[list[len(list) - 1]], hottest) do return
	if len(list) < n do append(list, w)
	j := len(list) - 1
	for j > 0 && better(score[w], score[list[j - 1]], hottest) {list[j] = list[j - 1]; j -= 1}
	list[j] = w
}

// pair the hottest non-resident experts with free slots (growth) or with the coldest resident experts (swap)
@(private = "file")
nc_plan :: proc(m: ^NemoChonkModel) {
	c := &m.c
	if c.busy || len(c.spare) == 0 || len(c.pending) > 0 do return
	nw := c.n_moe * c.ne
	growth := max(len(c.spare) - c.reserve, 0)
	nmax := min(growth > 0 ? NC_MAX_GROW : NC_MAX_SWAPS, len(c.spare))
	hot := make([dynamic]int, 0, nmax, context.temp_allocator)
	cold := make([dynamic]int, 0, NC_MAX_SWAPS, context.temp_allocator)
	for w in 0 ..< nw {
		if c.state[w] != 0 do continue
		if c.slot_of[w] < 0 {
			if c.score[w] > 0.3 do nc_topn(&hot, c.score, w, nmax, true)
		} else if growth < nmax {
			nc_topn(&cold, c.score, w, NC_MAX_SWAPS, false)
		}
	}
	ci := 0
	for h in hot {
		victim := -1
		if len(c.pending) >= growth {
			if ci >= len(cold) do break
			v := cold[ci]
			if c.score[h] <= c.score[v] * 1.25 + 0.1 do break
			victim = v
			ci += 1
		}
		append(&c.pending, NcSwap{w = h, slot = pop(&c.spare), victim = victim})
	}
	nc_cache_start(m)
}

// Batch end: decayed use counts from the logged router ids, hit statistics, then publish / plan the next SDMA batch.
@(private = "file")
nc_token_end :: proc(m: ^NemoChonkModel, M: u32, mi_lo, mi_hi: int) {
	c := &m.c
	if c.n_moe == 0 do return
	ne, topk := c.ne, int(m.top_k)
	dec := math.pow(NC_DECAY, f32(M))
	if c.on do for &s in c.score do s *= dec
	ids := cast([^]u32)c.idlog.mapped
	for mi in mi_lo ..< mi_hi {
		reg := ids[mi * int(m.ubatch) * topk:]
		for i in 0 ..< int(M) * topk {
			e := int(reg[i])
			if e >= ne do continue
			w := mi * ne + e
			if c.state[w] == 3 {c.n_hit += 1; continue}
			c.score[w] += 1
			if c.slot_of[w] >= 0 do c.n_hit += 1
			else do c.n_miss += 1
		}
	}
	if !c.on do return
	nc_publish(m)
	nc_plan(m)
}

// queue submit: waits for the SDMA batches published since the last submit
@(private = "file")
nc_qsubmit :: proc(m: ^NemoChonkModel, cb: vk.CommandBuffer) {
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
	if r := vk.QueueSubmit(m.ctx.queue, 1, &si, m.ctx.fence); r != .SUCCESS {
		fmt.eprintln("nemochonk: queue submit failed:", r)
		os.exit(1)
	}
}

@(private = "file")
nc_qwait :: proc(m: ^NemoChonkModel) {
	ctx := m.ctx
	r := vk.Result.NOT_READY
	for i := 0; i < 200000 && r == .NOT_READY; i += 1 do r = vk.GetFenceStatus(ctx.device, ctx.fence)
	if r == .NOT_READY do r = vk.WaitForFences(ctx.device, 1, &ctx.fence, true, 10_000_000_000)
	if r != .SUCCESS {
		fmt.eprintln("nemochonk: fence wait failed:", r)
		os.exit(1)
	}
	_ = vk.ResetFences(ctx.device, 1, &ctx.fence)
}

NcStats :: struct {
	hit, miss, promote, evict: u64,
}

nemochonk_stats :: proc(m: ^NemoChonkModel) -> NcStats {
	c := &m.c
	return {c.n_hit, c.n_miss, c.n_promote, c.n_evict}
}

nemochonk_print_stats :: proc(m: ^NemoChonkModel, label: string, base, end: NcStats) {
	c := &m.c
	hit, miss := end.hit - base.hit, end.miss - base.miss
	resident := 0
	for s in c.slot_of do if s >= 0 do resident += 1
	fmt.eprintfln("nemochonk cache [%s]: VRAM hit %.1f%% (%d / %d expert picks) | cached %d / %d experts (%d slots) | promotes %d, evictions %d",
		label, 100 * f64(hit) / f64(max(hit + miss, 1)), hit, hit + miss, resident, c.n_moe * c.ne, c.n_slots,
		end.promote - base.promote, end.evict - base.evict)
}

// ---------------------------------------------------------------- command recording

@(private = "file")
NcOpsPC :: struct {
	op, a, b, c, d, e:  u32,
	w0, w1, w2:         u32,
	D, M, N:            u32,
	f0, f1:             f32,
	u0, u1, u2, u3:     u32,
}

@(private = "file")
NcAttnPC :: struct {
	op, pos, M, n_ctx:          u32,
	q_off, k_off, v_off:        u32,
	kv_k, kv_v, kv_idx:         u32,
	iq_off, iw_off, ik_off:     u32,
	sc_off, thr_off, part_off, out_off: u32,
	topk, n_splits, max_nv:     u32,
	scale, iw_scale:            f32,
}

@(private = "file")
NcMvPC :: struct {
	mode, addr_lo, addr_hi, w_type: u32,
	K, N, x_off, y_off:             u32,
	ids_off, n_slot, M:             u32,
	x_tok, x_slot, y_tok, y_slot:   u32,
	exp_stride:                     u32,
	lim:                            f32,
	grid_lo, grid_hi:               u32,
}

// ---- GOJO_NC_KPROF=1: per-dispatch GPU timestamps (BOTTOM_OF_PIPE after each op), summed by label per batch size M.
NC_KP_MAX :: 4000
nc_kp_on:      bool
nc_kp_ser:     bool
nc_kp_pool:    vk.QueryPool
nc_kp_n:       u32
nc_kp_names:   [NC_KP_MAX + 1]string
nc_kp_tot:     map[string]f64 // "label M=<M>" -> us
nc_kp_cnt:     map[string]int
nc_kp_wall:    map[u32]f64
nc_kp_fwd:     map[u32]int

nc_kp_begin :: proc(m: ^NemoChonkModel, cb: vk.CommandBuffer) {
	if !nc_kp_on do return
	if nc_kp_pool == 0 {
		qpi := vk.QueryPoolCreateInfo{sType = .QUERY_POOL_CREATE_INFO, queryType = .TIMESTAMP, queryCount = NC_KP_MAX + 1}
		_ = vk.CreateQueryPool(m.ctx.device, &qpi, nil, &nc_kp_pool)
	}
	vk.CmdResetQueryPool(cb, nc_kp_pool, 0, NC_KP_MAX + 1)
	vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, nc_kp_pool, 0)
	nc_kp_names[0] = "start"
	nc_kp_n = 1
}

nc_kp_ts :: proc(m: ^NemoChonkModel, cb: vk.CommandBuffer, name: string) {
	if !nc_kp_on || nc_kp_n >= NC_KP_MAX do return
	if nc_kp_ser do core.cmd_barrier(cb) // GOJO_NC_KPROF=2: serialize so each interval is exactly one op
	vk.CmdWriteTimestamp(cb, {.BOTTOM_OF_PIPE}, nc_kp_pool, nc_kp_n)
	nc_kp_names[nc_kp_n] = name
	nc_kp_n += 1
}

nc_kp_end :: proc(m: ^NemoChonkModel, tag: string, M: u32) {
	if !nc_kp_on || nc_kp_n < 2 do return
	n := nc_kp_n
	ts := make([]u64, n, context.temp_allocator)
	_ = vk.GetQueryPoolResults(m.ctx.device, nc_kp_pool, 0, n, int(n) * 8, raw_data(ts), 8, {._64, .WAIT})
	for i in 1 ..< n {
		k := fmt.aprintf("%s M=%d %s", tag, M, nc_kp_names[i])
		nc_kp_tot[k] += f64(ts[i] - ts[i - 1]) * m.ctx.timestamp_ns / 1000.0
		nc_kp_cnt[k] += 1
	}
	nc_kp_wall[M] += f64(ts[n - 1] - ts[0]) * m.ctx.timestamp_ns / 1000.0
	nc_kp_fwd[M] += 1
	nc_kp_n = 0
}

nc_kp_report :: proc() {
	if !nc_kp_on do return
	keys := make([dynamic]string, context.temp_allocator)
	for k in nc_kp_tot do append(&keys, k)
	slice.sort_by(keys[:], proc(a, b: string) -> bool {return nc_kp_tot[a] > nc_kp_tot[b]})
	for M, w in nc_kp_wall do fmt.eprintfln("kprof M=%d: %d batches, %.2f ms/batch GPU", M, nc_kp_fwd[M], w / 1000.0 / f64(nc_kp_fwd[M]))
	for k, i in keys {
		if i >= 40 do break
		fmt.eprintfln("  %-44s %9.1f us total  %6d disp  %7.2f us/disp", k, nc_kp_tot[k], nc_kp_cnt[k], nc_kp_tot[k] / f64(nc_kp_cnt[k]))
	}
	clear(&nc_kp_tot); clear(&nc_kp_cnt); clear(&nc_kp_wall); clear(&nc_kp_fwd)
}

@(private = "file")
nc_ops :: proc(m: ^NemoChonkModel, cb: vk.CommandBuffer, gx, gy: u32, pc: NcOpsPC, bar := true) {
	p := pc
	gy := gy
	if p.op == 4 && p.M >= 1 && p.M <= NC_MAX_T { // f32 matvec: one workgroup per row serves the whole small batch
		p.u0 = 1
		gy = 1
	}
	core.cmd_dispatch(cb, m.ctx, m.p_ops, gx, gy, 1, slice.from_ptr(cast(^u32)&p, size_of(NcOpsPC) / 4))
	if bar do core.cmd_barrier(cb)
	if nc_kp_on do nc_kp_ts(m, cb, fmt.tprintf("ops%d", pc.op))
}

@(private = "file")
nc_attn_op :: proc(m: ^NemoChonkModel, cb: vk.CommandBuffer, gx, gy: u32, pc: NcAttnPC, bar := true) {
	p := pc
	core.cmd_dispatch(cb, m.ctx, m.p_attn, gx, gy, 1, slice.from_ptr(cast(^u32)&p, size_of(NcAttnPC) / 4))
	if bar do core.cmd_barrier(cb)
	if nc_kp_on do nc_kp_ts(m, cb, fmt.tprintf("attn%d", pc.op))
}

@(private = "file")
nc_mv :: proc(m: ^NemoChonkModel, cb: vk.CommandBuffer, gx, gy, gz: u32, pc: NcMvPC, bar := true) {
	p := pc
	p.grid_lo, p.grid_hi = u32(m.grid_addr), u32(m.grid_addr >> 32)
	wt := p.w_type
	assert(int(wt) < 48)
	sx_n: u32 = p.K <= 1024 ? 1024 : (p.K <= 2048 ? 2048 : (p.K <= 4096 ? 4096 : 8192))
	cls := sx_n == 1024 ? 0 : (sx_n == 2048 ? 1 : (sx_n == 4096 ? 2 : 3))
	// expert modes with a small verify batch read each (layer, expert) once for every token that picked it;
	// cap sx_n <= 1024 so shared float sx[sx_n * NT] stays <= 16 KiB and keeps full RDNA3 wave occupancy.
	nt: u32 = (p.mode != 0 && gz >= 2 && gz <= 4) ? gz : 1
	pi := int(wt) + 48 * (cls + 4 * int(nt - 1))
	if m.p_mv[pi].pipe == 0 {
		spec := [3]u32{wt, sx_n, nt}
		m.p_mv[pi] = core.pipeline_create(m.ctx, "nemochonk_mv", SPV_NC_MV, spec[:])
	}
	core.cmd_dispatch(cb, m.ctx, m.p_mv[pi], gx, gy, gz, slice.from_ptr(cast(^u32)&p, size_of(NcMvPC) / 4))
	if bar do core.cmd_barrier(cb)
	if nc_kp_on do nc_kp_ts(m, cb, fmt.tprintf("mv%d/%v nt%d", p.mode, core.GGML_Type(wt), nt))
}

// Y[M, N] = X[M, K] @ W^T for a quantized dense matrix (Q4_K needs the Q8_1 activation pre-pass on its own scratch).
NcDmvPC :: struct {
	addr_lo, addr_hi, N, x_off4, x_tok4, y_off, y_tok: u32,
	grid_lo, grid_hi:                                  u32,
}

// Small-batch (M <= NC_MAX_T) dense matvec with weight reuse across the batch (nemochonk_dmv.comp). false: type / shape not covered.
@(private = "file")
nc_dmv :: proc(m: ^NemoChonkModel, cb: vk.CommandBuffer, W: core.GenMat, x_off, y_off, M: u32) -> bool {
	if m.dmv_off || M < 1 || M > NC_MAX_T || W.mt12 != 0 || W.bias_off != 0xFFFFFFFF || x_off % 4 != 0 do return false
	#partial switch W.type {
	case .Q4_K, .Q5_K, .Q6_K, .IQ4_XS:
		if W.K % 256 != 0 do return false
		bit: u32 = W.type == .Q4_K ? 1 : (W.type == .Q5_K ? 2 : (W.type == .Q6_K ? 4 : 16))
		if m.dmv_mask & bit == 0 do return false
	case .Q8_0:
		if W.K % 32 != 0 || m.dmv_mask & 8 == 0 do return false
	case .IQ3_S, .IQ3_XXS, .IQ2_S, .IQ2_XXS:
		if W.K % 256 != 0 do return false
		bit: u32 = W.type == .IQ3_S ? 32 : (W.type == .IQ3_XXS ? 64 : (W.type == .IQ2_S ? 128 : 256))
		if m.dmv_mask & bit == 0 do return false
	case:
		return false
	}
	lpr: u32 = W.N >= 6144 ? 8 : (W.N >= 2048 ? 16 : 32)
	key := u64(W.type) | u64(W.K) << 8 | u64(M) << 40 | u64(lpr) << 48
	pl, ok := m.p_dmv[key]
	if !ok {
		spec := [4]u32{u32(W.type), M, lpr, W.K}
		pl = core.pipeline_create(m.ctx, "nemochonk_dmv", SPV_NC_DMV, spec[:])
		m.p_dmv[key] = pl
	}
	pc := NcDmvPC{u32(W.byte_off), u32(W.byte_off >> 32), W.N, x_off / 4, W.K / 4, y_off, W.N, u32(m.grid_addr), u32(m.grid_addr >> 32)}
	core.cmd_dispatch(cb, m.ctx, pl, (W.N + (64 / lpr) - 1) / (64 / lpr), 1, 1, slice.from_ptr(cast(^u32)&pc, size_of(NcDmvPC) / 4))
	if nc_kp_on do nc_kp_ts(m, cb, fmt.tprintf("dmv %v N%d K%d", W.type, W.N, W.K))
	return true
}

@(private = "file")
nc_mm :: proc(m: ^NemoChonkModel, cb: vk.CommandBuffer, W: core.GenMat, x_off, y_off, M: u32) {
	a := &m.act
	if nc_dmv(m, cb, W, x_off, y_off, M) do return
	if W.type == .Q4_K {
		core.cmd_barrier(cb) // the previous Q4_K GEMM may still be reading the shared Q8_1 scratch
		core.gemm_mat_prep(&m.gemm, cb, W, x_off, a.xq, a.xd, a.xs, M)
	}
	core.gemm_mat(&m.gemm, cb, W, x_off, a.xq, a.xd, a.xs, y_off, M)
	if nc_kp_on do nc_kp_ts(m, cb, fmt.tprintf("mm %v N%d K%d", W.type, W.N, W.K))
}

@(private = "file")
nc_hc_read :: proc(m: ^NemoChonkModel, cb: vk.CommandBuffer, streams_off, w_read, w_norm, out_off, rows: u32, bar := true) {
	nc_ops(m, cb, rows, 1, NcOpsPC{op = 0, a = streams_off, c = out_off, w0 = w_read, w1 = w_norm, D = m.n_embd, f0 = m.eps_rms}, bar)
}

@(private = "file")
nc_hc_write :: proc(m: ^NemoChonkModel, cb: vk.CommandBuffer, w_mix, w_write, upd_off, M: u32) {
	D := m.n_embd
	nc_ops(m, cb, (M * D + 255) / 256, 1, NcOpsPC{op = 1, a = m.act.streams, b = upd_off, w0 = w_mix, w1 = w_write, D = D, M = M})
}

// GDP mixer: x = cur[M, D] -> a.upd[M, D]
@(private = "file")
nc_gdp :: proc(m: ^NemoChonkModel, cb: vk.CommandBuffer, L: ^NcLayer, M: u32) {
	a := &m.act
	H := m.gdp_heads
	nc_mm(m, cb, L.wq, a.cur, a.g_q, M)
	nc_mm(m, cb, L.wk, a.cur, a.g_k, M)
	nc_mm(m, cb, L.wv, a.cur, a.g_v, M)
	nc_mm(m, cb, L.w_alpha, a.cur, a.g_alpha, M)
	nc_mm(m, cb, L.w_beta, a.cur, a.g_beta, M)
	nc_mm(m, cb, L.wg, a.cur, a.g_gate, M)
	core.cmd_barrier(cb)

	conv := NcOpsPC{op = 7, a = a.g_q, b = a.g_k, c = a.g_v, d = a.g_mixed, e = L.conv_state, w0 = L.ssm_conv, D = m.gdp_chan, M = M, N = H}
	nc_ops(m, cb, (m.gdp_chan + 255) / 256, M, conv)
	st := conv
	st.op = 8
	snap := m.snap && M > 1
	if snap {st.u0, st.u1, st.u2 = a.snap_base - a.state_base, a.state_total, 1}
	nc_ops(m, cb, (m.gdp_chan + 255) / 256, 1, st, bar = false) // history update reads the raw q|k|v only
	nc_ops(m, cb, H, M, NcOpsPC{
		op = 9, a = a.g_mixed, b = a.g_alpha, c = a.g_beta, d = a.g_g, e = a.g_b,
		w0 = L.ssm_dt_b, w1 = L.ssm_a, N = H, M = M, f0 = m.decay_min < 0 ? m.decay_min : 0,
	})
	rec := NcOpsPC{op = 10, a = a.g_mixed, b = a.g_b, c = a.g_g, d = a.g_rec, e = L.ssm_state, N = H, M = M}
	if snap {rec.u0, rec.u1, rec.u2 = a.snap_base - a.state_base, a.state_total, 1}
	nc_ops(m, cb, H, 1, rec)
	nc_ops(m, cb, H, M, NcOpsPC{op = 11, a = a.g_rec, b = a.g_gate, c = a.g_out, w0 = L.ssm_norm, N = H, M = M, f0 = m.eps_rms})
	nc_mm(m, cb, L.wo, a.g_out, a.upd, M)
	core.cmd_barrier(cb)
}

// DSA mixer (MQA over the indexer's top-k keys): cur[M, D] -> a.upd[M, D]
@(private = "file")
nc_attention :: proc(m: ^NemoChonkModel, cb: vk.CommandBuffer, L: ^NcLayer, M, pos: u32) {
	a := &m.act
	D := m.n_embd
	nc_mm(m, cb, L.wq, a.cur, a.q, M)
	nc_mm(m, cb, L.wk, a.cur, a.k, M)
	nc_mm(m, cb, L.wv, a.cur, a.v, M)
	// indexer: q = attn_q_b . LN(cur), key = LN(attn_k . cur), per-head weights = proj . cur (scaled in the score kernel)
	nc_ops(m, cb, M, 1, NcOpsPC{op = 3, a = a.cur, c = a.iqn, w0 = L.idx_qn_w, w1 = L.idx_qn_b, D = D, M = M, f0 = m.eps_ln}, bar = false)
	nc_mm(m, cb, L.idx_k, a.cur, a.ik, M)
	nc_ops(m, cb, m.idx_heads, M, NcOpsPC{op = 4, a = a.cur, c = a.iw, w0 = L.idx_proj, D = D, M = M, N = m.idx_heads}, bar = false)
	core.cmd_barrier(cb)
	nc_mm(m, cb, L.idx_qb, a.iqn, a.iq, M)
	nc_ops(m, cb, M, 1, NcOpsPC{op = 3, a = a.ik, c = a.ik, w0 = L.idx_kn_w, w1 = L.idx_kn_b, D = m.idx_dim, M = M, f0 = m.eps_ln})

	max_nv := pos + M
	apc := NcAttnPC{
		pos = pos, M = M, n_ctx = m.n_ctx,
		q_off = a.q, k_off = a.k, v_off = a.v,
		kv_k = L.kv_k, kv_v = L.kv_v, kv_idx = L.kv_idx,
		iq_off = a.iq, iw_off = a.iw, ik_off = a.ik,
		sc_off = a.scores, thr_off = a.thr, part_off = a.part, out_off = a.attn_out,
		topk = m.idx_topk, max_nv = max_nv,
		scale = 1.0 / math.sqrt(f32(m.hd)), iw_scale = 1.0 / math.sqrt(f32(m.idx_dim * m.idx_heads)),
	}
	kvw := apc
	kvw.op = 0
	nc_attn_op(m, cb, (M * (2 * NC_HEAD_DIM + NC_IDX_DIM) + 255) / 256, 1, kvw)
	if max_nv > m.idx_topk {
		sc := apc
		sc.op = 1
		nc_attn_op(m, cb, (max_nv + 255) / 256, M, sc)
		tk := apc
		tk.op = 2
		nc_attn_op(m, cb, M, 1, tk)
	}
	splits: u32 = 1
	if M <= 8 {
		if max_nv >= 2048 do splits = 16
		else if max_nv >= 512 do splits = 8
		else if max_nv >= 128 do splits = 4
	}
	apc.n_splits = splits
	at := apc
	at.op = 3
	nc_attn_op(m, cb, splits, M, at)
	cm := apc
	cm.op = 4
	nc_attn_op(m, cb, M, 1, cm)
	nc_mm(m, cb, L.wo, a.attn_out, a.upd, M)
	core.cmd_barrier(cb)
}

// Latent MoE: cur = ffn-normed stream read, sc = pre-expert-normed shortcut read -> a.upd
@(private = "file")
nc_moe :: proc(m: ^NemoChonkModel, cb: vk.CommandBuffer, L: ^NcLayer, M: u32) {
	a := &m.act
	D := m.n_embd
	K := m.top_k
	// router logits and latent down-projection both read the shortcut; the shared expert reads cur
	nc_ops(m, cb, m.n_expert, M, NcOpsPC{op = 4, a = a.sc, c = a.rl, w0 = L.gate_inp, D = D, M = M, N = m.n_expert}, bar = false)
	nc_mm(m, cb, L.lat_down, a.sc, a.lat, M)
	nc_mm(m, cb, L.sh_up, a.cur, a.sh_up, M)
	core.cmd_barrier(cb)
	nc_ops(m, cb, M, 1, NcOpsPC{
		op = 5, a = a.rl, c = a.ids, d = a.wts, w0 = L.exp_bias, D = m.n_expert, M = M, N = K,
		f0 = m.exp_scale, u0 = m.bias_on_logits ? 1 : 0, u1 = m.exp_norm ? 1 : 0,
	}, bar = false)
	nc_ops(m, cb, (M * L.n_ff_exp + 255) / 256, 1, NcOpsPC{op = 2, a = a.sh_up, c = a.sh_up, D = M * L.n_ff_exp, f0 = m.relu_clamp})
	// log the picks for the cache (host reads them after the batch)
	c := &m.c
	region := vk.BufferCopy{
		srcOffset = vk.DeviceSize(u64(a.ids) * 4), dstOffset = vk.DeviceSize(u64(L.mi) * u64(m.ubatch) * u64(K) * 4), size = vk.DeviceSize(u64(M) * u64(K) * 4),
	}
	vk.CmdCopyBuffer(cb, m.acts.buf, c.idlog.buf, 1, &region)
	tab_up := c.tab_addr + u64(L.mi * 2) * u64(c.ne) * 8
	tab_dn := tab_up + u64(c.ne) * 8
	up := L.up_exps
	nc_mv(m, cb, (up.N + 7) / 8, K, M, NcMvPC{
		mode = 1, addr_lo = u32(tab_up), addr_hi = u32(tab_up >> 32), w_type = u32(up.type),
		K = up.K, N = up.N, x_off = a.lat, y_off = a.mid, ids_off = a.ids, n_slot = K, M = M,
		x_tok = m.latent, x_slot = 0, y_tok = K * up.N, y_slot = up.N, exp_stride = up.stride, lim = m.relu_clamp,
	})
	dn := L.down_exps
	nc_mv(m, cb, (dn.N + 7) / 8, K, M, NcMvPC{
		mode = 2, addr_lo = u32(tab_dn), addr_hi = u32(tab_dn >> 32), w_type = u32(dn.type),
		K = dn.K, N = dn.N, x_off = a.mid, y_off = a.dn, ids_off = a.ids, n_slot = K, M = M,
		x_tok = K * dn.K, x_slot = dn.K, y_tok = K * dn.N, y_slot = dn.N, exp_stride = dn.stride,
	}, bar = false)
	nc_mm(m, cb, L.sh_down, a.sh_up, a.sh_out, M)
	core.cmd_barrier(cb)
	nc_ops(m, cb, M, 1, NcOpsPC{op = 6, a = a.dn, b = a.wts, c = a.lat2, w0 = L.routed_norm, D = m.latent, M = M, N = K, f0 = m.eps_rms})
	nc_mm(m, cb, L.lat_up, a.lat2, a.moe_o, M)
	core.cmd_barrier(cb)
	nc_ops(m, cb, (M * D + 255) / 256, 1, NcOpsPC{op = 12, a = a.sh_out, b = a.moe_o, c = a.upd, D = M * D})
}

// rows >= logit_from of this batch get logits (copied to io); logit_from < 0 or >= M: none.
@(private = "file")
nc_record :: proc(m: ^NemoChonkModel, cb: vk.CommandBuffer, M: u32, logit_from: int) {
	a := &m.act
	D := m.n_embd

	if m.rb_k > 0 { // the previous verify batch was only partly accepted: restore the GDP state / conv history after its first rb_k tokens
		region := vk.BufferCopy{
			srcOffset = vk.DeviceSize(u64(a.snap_base + (m.rb_k - 1) * a.state_total) * 4),
			dstOffset = vk.DeviceSize(u64(a.state_base) * 4),
			size      = vk.DeviceSize(u64(a.state_total) * 4),
		}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.acts.buf, 1, &region)
		core.cmd_barrier(cb)
		m.rb_k = 0
	}

	// embedding -> the 3 streams
	nc_mv(m, cb, M, 1, 1, NcMvPC{
		mode = 0, addr_lo = u32(m.tok_embd.byte_off), addr_hi = u32(m.tok_embd.byte_off >> 32), w_type = u32(m.tok_embd.type),
		K = D, N = m.n_vocab, y_off = a.streams, n_slot = 3, M = M, y_tok = 3 * D, y_slot = D,
	})

	for il in 0 ..< int(m.n_layer) {
		L := &m.layers[il]
		nc_hc_read(m, cb, a.streams, L.hc_attn_read, L.attn_norm, a.cur, M, bar = !L.is_moe)
		if L.is_moe do nc_hc_read(m, cb, a.streams, L.hc_moe_read, L.pre_exp_norm, a.sc, M)
		if L.is_attn do nc_attention(m, cb, L, M, m.pos)
		else do nc_gdp(m, cb, L, M)
		nc_hc_write(m, cb, L.hc_attn_mix, L.hc_attn_write, a.upd, M)

		if L.has_ffn {
			nc_hc_read(m, cb, a.streams, L.hc_ffn_read, L.ffn_norm, a.cur, M)
			if L.is_moe {
				nc_moe(m, cb, L, M)
			} else {
				nc_mm(m, cb, L.ffn_up, a.cur, a.ffn_up, M)
				core.cmd_barrier(cb)
				nc_ops(m, cb, (M * L.n_ff + 255) / 256, 1, NcOpsPC{op = 2, a = a.ffn_up, c = a.ffn_up, D = M * L.n_ff, f0 = m.relu_clamp})
				nc_mm(m, cb, L.ffn_down, a.ffn_up, a.upd, M)
				core.cmd_barrier(cb)
			}
			nc_hc_write(m, cb, L.hc_ffn_mix, L.hc_ffn_write, a.upd, M)
		}
		for s in 0 ..< u32(3) {
			core.freeweights_apply(&m.fw, cb, m.ctx, il, a.streams + s * D, 3 * D, M)
		}
		if m.cap_on {
			core.cmd_barrier(cb)
			rg := vk.BufferCopy{
				srcOffset = vk.DeviceSize((u64(a.streams) + u64(M - 1) * 3 * u64(D)) * 4),
				dstOffset = vk.DeviceSize(u64(il) * 3 * u64(D) * 4),
				size      = vk.DeviceSize(3 * u64(D) * 4),
			}
			vk.CmdCopyBuffer(cb, m.acts.buf, m.cap.buf, 1, &rg)
		}
	}

	has_logits := logit_from >= 0 && logit_from < int(M)
	if m.fin_all || has_logits {
		from := m.fin_all ? 0 : u32(logit_from) // fin rows are [from, M)
		nc_hc_read(m, cb, a.streams + from * 3 * D, m.hc_head_read, m.output_norm, a.fin, M - from)
	}
	if has_logits {
		rows := M - u32(logit_from)
		nc_mm(m, cb, m.output, a.fin + (m.fin_all ? u32(logit_from) * D : 0), a.logits, rows)
		core.cmd_barrier(cb)
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(u64(a.logits) * 4), dstOffset = 0, size = vk.DeviceSize(u64(rows) * u64(m.n_vocab) * 4)}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
	}
}

// ---------------------------------------------------------------- forward / prefill / decode

// Run one batch (<= ubatch tokens). Logits of rows >= logit_from land in m.io as [rows][n_vocab] f32.
nemochonk_forward :: proc(m: ^NemoChonkModel, toks: []i32, logit_from: int = -1) {
	M := u32(len(toks))
	assert(M >= 1 && M <= m.ubatch)
	assert(m.pos + M <= m.n_ctx, "nemochonk: context window exhausted")
	p := cast([^]u32)m.params.mapped
	p[0] = m.pos
	p[1] = M
	p[2] = m.pos + M
	p[3] = 0
	for i in 0 ..< len(toks) do p[4 + i] = u32(toks[i])
	t0 := time.tick_now()
	core.cmd_begin(m.ctx, m.cb, true)
	nc_kp_begin(m, m.cb)
	nc_record(m, m.cb, M, logit_from)
	core.cmd_end(m.cb)
	t1 := time.tick_now()
	nc_qsubmit(m, m.cb)
	nc_qwait(m)
	nc_kp_end(m, "trunk", M)
	t2 := time.tick_now()
	m.pos += M
	nc_token_end(m, M, 0, m.c.n_moe - (m.mtp.on ? 1 : 0))
	m.ns_record += i64(time.tick_diff(t0, t1))
	m.ns_gpu    += i64(time.tick_diff(t1, t2))
	m.ns_end    += i64(time.tick_diff(t2, time.tick_now()))
}

@(private = "file")
nc_logits_row :: proc(m: ^NemoChonkModel, row: int) -> []f32 {
	return (cast([^]f32)m.io.mapped)[row * int(m.n_vocab):][:m.n_vocab]
}

// Feed the prompt in ubatch chunks; returns the last position's logits (valid until the next call).
nemochonk_prefill_logits :: proc(m: ^NemoChonkModel, toks: []i32) -> []f32 {
	i := 0
	for i < len(toks) {
		n := min(int(m.ubatch), len(toks) - i)
		last := i + n == len(toks)
		nemochonk_forward(m, toks[i:i + n], last ? n - 1 : -1)
		if m.mtp.on { // MTP KV catch-up: pairs (h_p, x_{p+1}); x_0 has no predecessor, the last row waits (carry) for the next token
			skip := i == 0 ? 1 : 0
			nemochonk_mtp_run(m, toks[i + skip:i + n], NcMtpIn{fin_dst = 1, fin_rows = u32(n - 1), hin_row = u32(skip), commit = true, carry_row = n - 1})
		}
		i += n
	}
	return nc_logits_row(m, 0)
}

nemochonk_decode_logits :: proc(m: ^NemoChonkModel, tok: i32) -> []f32 {
	t := [1]i32{tok}
	nemochonk_forward(m, t[:], 0)
	return nc_logits_row(m, 0)
}

@(private = "file")
nc_argmax :: proc(l: []f32) -> i32 {return i32(slice.max_index(l))}

// ---------------------------------------------------------------- MTP draft head

// One MTP batch: x = eh_proj([rmsnorm(embed(tok)) * enorm ; rmsnorm(h) * hnorm]) (concat order: embedding first, like llama.cpp),
// then one plain-residual block: x + DSA(norm(x)), + latent MoE (router / latent-down read rmsnorm(x) * pre_exp_norm), and
// rmsnorm(.) * shared_head_norm -> a.mhout (the next draft step's `h`). Tokens are read from the params buffer (p[4..]),
// h rows from a.hin[hin_row ..], the KV entries land at mtp.pos + pos_off.
@(private = "file")
nc_mtp_record :: proc(m: ^NemoChonkModel, cb: vk.CommandBuffer, M, hin_row, pos: u32, logits: bool) {
	a := &m.act
	D := m.n_embd
	mt := &m.mtp
	L := &mt.L
	emb := m.tok_embd
	nc_mv(m, cb, M, 1, 1, NcMvPC{
		mode = 0, addr_lo = u32(emb.byte_off), addr_hi = u32(emb.byte_off >> 32), w_type = u32(emb.type),
		K = D, N = m.n_vocab, y_off = a.me, n_slot = 1, M = M, y_tok = D, y_slot = D,
	})
	nc_ops(m, cb, M, 1, NcOpsPC{op = 13, a = a.me, c = a.mcat, w0 = mt.enorm, D = D, M = M, f0 = m.eps_rms, u0 = 2 * D, u1 = D}, bar = false)
	nc_ops(m, cb, M, 1, NcOpsPC{op = 13, a = a.hin + hin_row * D, c = a.mcat + D, w0 = mt.hnorm, D = D, M = M, f0 = m.eps_rms, u0 = 2 * D, u1 = D})
	nc_mm(m, cb, mt.eh, a.mcat, a.mx, M)
	core.cmd_barrier(cb)
	nc_ops(m, cb, M, 1, NcOpsPC{op = 13, a = a.mx, c = a.cur, w0 = L.attn_norm, D = D, M = M, f0 = m.eps_rms, u0 = D, u1 = D}, bar = false)
	nc_ops(m, cb, M, 1, NcOpsPC{op = 13, a = a.mx, c = a.sc, w0 = L.pre_exp_norm, D = D, M = M, f0 = m.eps_rms, u0 = D, u1 = D})
	nc_attention(m, cb, L, M, pos)
	nc_ops(m, cb, (M * D + 255) / 256, 1, NcOpsPC{op = 12, a = a.mx, b = a.upd, c = a.mres, D = M * D})
	nc_ops(m, cb, M, 1, NcOpsPC{op = 13, a = a.mres, c = a.cur, w0 = L.ffn_norm, D = D, M = M, f0 = m.eps_rms, u0 = D, u1 = D})
	nc_moe(m, cb, L, M)
	nc_ops(m, cb, (M * D + 255) / 256, 1, NcOpsPC{op = 12, a = a.mres, b = a.upd, c = a.mres, D = M * D})
	nc_ops(m, cb, M, 1, NcOpsPC{op = 13, a = a.mres, c = a.mhout, w0 = mt.shnorm, D = D, M = M, f0 = m.eps_rms, u0 = D, u1 = D})
	if logits { // logits of the last row only (row 0 of io)
		out := m.output
		dv := m.n_vocab
		if mt.draft_vocab > 0 && mt.draft_vocab < m.n_vocab && out.mt12 == 0 {
			dv = mt.draft_vocab
			out.N = dv // rows are contiguous: the first dv rows are a prefix of the matrix
		}
		nc_mm(m, cb, out, a.mhout + (M - 1) * D, a.logits, 1)
		core.cmd_barrier(cb)
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(u64(a.logits) * 4), dstOffset = 0, size = vk.DeviceSize(u64(dv) * 4)}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
	}
}

NcMtpIn :: struct {
	fin_src, fin_dst, fin_rows: u32,  // first copy trunk rows a.fin[fin_src ..] -> a.hin[fin_dst ..] (fin_rows rows)
	from_out:                   bool, // copy the last row of the previous MTP batch (a.mhout) -> a.hin row 0
	hin_row:                    u32,  // the batch pairs its tokens with a.hin[hin_row ..]
	pos_off:                    u32,  // KV slot offset from mtp.pos (speculative chain steps)
	commit, logits:             bool, // advance mtp.pos / fetch the last row's logits
	carry_row:                  int,  // afterwards copy a.fin row -> a.hin row 0 (the next batch's first h); < 0: none
}

// Run one MTP batch (toks may be empty: then only the copies run). Returns the last row's logits (valid until the next run).
nemochonk_mtp_run :: proc(m: ^NemoChonkModel, toks: []i32, in_: NcMtpIn) -> []f32 {
	M := u32(len(toks))
	a := &m.act
	D := m.n_embd
	assert(M <= m.ubatch)
	assert(m.mtp.pos + in_.pos_off + M <= m.n_ctx, "nemochonk: MTP context window exhausted")
	p := cast([^]u32)m.params.mapped
	p[0] = m.mtp.pos
	p[1] = M
	p[2] = m.mtp.pos + M
	p[3] = 0
	for i in 0 ..< len(toks) do p[4 + i] = u32(toks[i])
	t0 := time.tick_now()
	core.cmd_begin(m.ctx, m.cb, true)
	nc_kp_begin(m, m.cb)
	copies := false
	cp :: proc(m: ^NemoChonkModel, cb: vk.CommandBuffer, src, dst, n: u32) {
		r := vk.BufferCopy{srcOffset = vk.DeviceSize(u64(src) * 4), dstOffset = vk.DeviceSize(u64(dst) * 4), size = vk.DeviceSize(u64(n) * 4)}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.acts.buf, 1, &r)
	}
	if in_.fin_rows > 0 {cp(m, m.cb, a.fin + in_.fin_src * D, a.hin + in_.fin_dst * D, in_.fin_rows * D); copies = true}
	if in_.from_out {cp(m, m.cb, a.mhout + m.mtp.out_row * D, a.hin, D); copies = true}
	if copies do core.cmd_barrier(m.cb)
	if M > 0 do nc_mtp_record(m, m.cb, M, in_.hin_row, m.mtp.pos + in_.pos_off, in_.logits)
	if in_.carry_row >= 0 {
		if M > 0 do core.cmd_barrier(m.cb)
		cp(m, m.cb, a.fin + u32(in_.carry_row) * D, a.hin, D)
	}
	core.cmd_end(m.cb)
	nc_qsubmit(m, m.cb)
	nc_qwait(m)
	nc_kp_end(m, "mtp", M)
	if M > 0 {
		m.mtp.out_row = M - 1
		if in_.commit do m.mtp.pos += M
		mi := m.mtp.L.mi
		nc_token_end(m, M, mi, mi + 1)
	}
	m.ns_gpu += i64(time.tick_diff(t0, time.tick_now()))
	return in_.logits ? nc_logits_row(m, 0) : nil
}

// Verify batch for speculative decoding: every row gets logits (m.io rows) and a trunk hidden state (a.fin), and the GDP state
// is snapshotted after every proper prefix so that nemochonk_spec_commit can roll back exactly.
nemochonk_verify :: proc(m: ^NemoChonkModel, toks: []i32) {
	assert(len(toks) <= NC_MAX_T)
	m.snap = len(toks) > 1
	nemochonk_forward(m, toks, 0)
	m.snap = false
}

// Keep the first `keep` tokens of the last verify batch (1 <= keep <= len): rewind the position, schedule the GDP rollback.
nemochonk_spec_commit :: proc(m: ^NemoChonkModel, batch_len, keep: int) {
	m.pos -= u32(batch_len - keep)
	m.rb_k = keep < batch_len ? u32(keep) : 0
}

// GOJO_NC_SPEC_CHECK=1: compare the logits of a verify batch (and of single-token decodes after a partial-accept rollback to
// k = 1..NC_MAX_T-1 kept tokens) with plain one-token decodes of the same continuation (the last 8 prompt tokens).
nc_spec_check :: proc(m: ^NemoChonkModel, prompt: []i32) {
	n := len(prompt)
	if n < 16 {fmt.eprintln("spec check: prompt needs >= 16 tokens"); return}
	L := n - 8
	T := NC_MAX_T
	ref: [8][]f32
	nemochonk_reset(m)
	nemochonk_prefill_logits(m, prompt[:L])
	for i in 0 ..< 8 do ref[i] = slice.clone(nemochonk_decode_logits(m, prompt[L + i]))
	defer for r in ref do delete(r)
	cmp :: proc(label: string, a, b: []f32) {
		d: f32
		for i in 0 ..< len(a) do d = max(d, abs(a[i] - b[i]))
		fmt.eprintfln("spec check %-28s max|dlogit| %.3e  argmax %s", label, d, nc_argmax(a) == nc_argmax(b) ? "same" : "DIFFERENT")
	}
	for k in 1 ..= T - 1 {
		nemochonk_reset(m)
		nemochonk_prefill_logits(m, prompt[:L])
		nemochonk_verify(m, prompt[L:L + T])
		for r in 0 ..< T do cmp(fmt.tprintf("k=%d verify row %d", k, r), nc_logits_row(m, r), ref[r])
		nemochonk_spec_commit(m, T, k)
		for i in k ..< 8 do cmp(fmt.tprintf("k=%d decode after rollback +%d", k, i - k), nemochonk_decode_logits(m, prompt[L + i]), ref[i])
	}
}

// Greedy speculative decoding with the MTP head: draft `depth` tokens (chained), verify [bonus, drafts...] in one trunk batch.
// The emitted tokens equal the plain greedy decode (modulo batch-size dependent float rounding of the verify rows).
nc_spec_generate :: proc(m: ^NemoChonkModel, logits: []f32, n_gen, depth: int, out: ^[dynamic]i32) {
	D := min(max(depth, 1), NC_MAX_T - 1)
	mt := &m.mtp
	bonus := nc_argmax(logits)
	append(out, bonus)
	first := true
	n_prev := 0
	drafts: [NC_MAX_T]i32
	for len(out) < n_gen {
		td := time.tick_now()
		ct: [NC_MAX_T]i32
		in_ := NcMtpIn{commit = true, logits = true, carry_row = -1}
		nct := 1
		if first {
			ct[0] = bonus // h = the carried last prefill row (a.hin row 0)
		} else {
			for i in 0 ..< n_prev do ct[i] = drafts[i]
			ct[n_prev] = bonus
			nct = n_prev + 1
			in_.fin_rows = u32(nct) // pairs (F_i, next token) for the rows the last verify accepted
		}
		lg := nemochonk_mtp_run(m, ct[:nct], in_)
		drafts[0] = nc_argmax(lg[:mt.draft_vocab > 0 ? min(mt.draft_vocab, m.n_vocab) : m.n_vocab])
		for j in 1 ..< D {
			lg = nemochonk_mtp_run(m, {drafts[j - 1]}, NcMtpIn{from_out = true, pos_off = u32(j - 1), logits = true, carry_row = -1})
			drafts[j] = nc_argmax(lg[:mt.draft_vocab > 0 ? min(mt.draft_vocab, m.n_vocab) : m.n_vocab])
		}
		tv := time.tick_now()
		mt.ns_draft += i64(time.tick_diff(td, tv))

		vt: [NC_MAX_T]i32
		vt[0] = bonus
		for j in 0 ..< D do vt[1 + j] = drafts[j]
		nemochonk_verify(m, vt[:D + 1])
		n := 0
		nb := nc_argmax(nc_logits_row(m, 0))
		for n < D && nb == drafts[n] {
			n += 1
			nb = nc_argmax(nc_logits_row(m, n))
		}
		nemochonk_spec_commit(m, D + 1, n + 1)
		mt.ns_verify += i64(time.tick_diff(tv, time.tick_now()))
		for j in 0 ..< n do append(out, drafts[j])
		append(out, nb)
		mt.rounds += 1
		mt.drafted += u64(D)
		mt.accepted += u64(n)
		mt.emitted += u64(n + 1)
		mt.by_n[n] += 1
		bonus = nb
		n_prev = n
		first = false
	}
	resize(out, min(len(out), n_gen))
}

// ---------------------------------------------------------------- commands

cmd_nemochonk_gen :: proc(ctx: ^core.VkCtx, a: core.Args) {
	m, ok := nemochonk_load(ctx, a.model, a.n_ctx, a.ubatch_set ? a.ubatch : 0, a.cache_mib, a.draft_model)
	if !ok {fmt.eprintln("nemochonk: failed to load", a.model); os.exit(1)}
	defer nemochonk_destroy(&m)

	tok: core.Tokenizer
	core.tokenizer_load(&tok, a.model)
	prompt := core.generic_parse_prompt(a)
	defer delete(prompt)
	if a.prompt != "" && a.tokens == "" && a.file == "" && tok.loaded { // --prompt "text": tokenize (BOS from the tokenizer)
		enc := core.tok_encode(&tok, a.prompt, add_bos = true)
		clear(&prompt)
		append(&prompt, ..enc[:])
		delete(enc)
	}

	if m.mtp.on && os.get_env("GOJO_NC_SPEC_CHECK", context.temp_allocator) != "" {
		nc_spec_check(&m, prompt[:])
		return
	}
	reps := max(a.reps, 1)
	nc_kp_on = os.get_env("GOJO_NC_KPROF", context.temp_allocator) != ""
	nc_kp_ser = os.get_env("GOJO_NC_KPROF", context.temp_allocator) == "2"
	for rep in 0 ..< reps {
		nemochonk_reset(&m)
		if rep == reps - 1 {clear(&nc_kp_tot); clear(&nc_kp_cnt); clear(&nc_kp_wall); clear(&nc_kp_fwd)}
		st_pf := nemochonk_stats(&m)
		t0 := time.tick_now()
		logits := nemochonk_prefill_logits(&m, prompt[:])
		st_tg := nemochonk_stats(&m)
		dt_pf := time.duration_seconds(time.tick_since(t0))
		out := make([dynamic]i32, 0, a.n_gen)
		defer delete(out)
		t1 := time.tick_now()
		if m.mtp.on {
			depth := a.draft > 0 ? a.draft : 2
			m.mtp.rounds, m.mtp.drafted, m.mtp.accepted, m.mtp.emitted, m.mtp.ns_draft, m.mtp.ns_verify = 0, 0, 0, 0, 0, 0
			m.mtp.by_n = {}
			nc_spec_generate(&m, logits, a.n_gen, depth, &out)
		} else {
			gap_dbg := os.get_env("GOJO_NC_GAP", context.temp_allocator) != ""
			for step in 0 ..< a.n_gen {
				next := nc_argmax(logits)
				if gap_dbg {
					b1, b2: f32 = -1e30, -1e30
					i1, i2: int
					for v, i in logits {
						if v > b1 {b2, i2 = b1, i1; b1, i1 = v, i} else if v > b2 {b2, i2 = v, i}
					}
					fmt.eprintfln("gap step %d: top1 %d %.5f top2 %d %.5f gap %.5f", step, i1, b1, i2, b2, b1 - b2)
				}
				append(&out, next)
				if step + 1 < a.n_gen do logits = nemochonk_decode_logits(&m, next)
			}
		}
		dt_gen := time.duration_seconds(time.tick_since(t1))
		if m.mtp.on {
			mt := &m.mtp
			fmt.eprintfln("nemochonk MTP accepted-drafts histogram (0/1/2/3): %d / %d / %d / %d", mt.by_n[0], mt.by_n[1], mt.by_n[2], mt.by_n[3])
			fmt.eprintfln("nemochonk MTP: %d rounds, %.2f tok/step, draft acceptance %.1f%% (%d / %d), draft %.1f ms/round, verify %.1f ms/round",
				mt.rounds, f64(mt.emitted) / f64(max(mt.rounds, 1)), 100 * f64(mt.accepted) / f64(max(mt.drafted, 1)), mt.accepted, mt.drafted,
				f64(mt.ns_draft) / 1e6 / f64(max(mt.rounds, 1)), f64(mt.ns_verify) / 1e6 / f64(max(mt.rounds, 1)))
		}
		nemochonk_print_stats(&m, "prefill", st_pf, st_tg)
		nemochonk_print_stats(&m, "decode", st_tg, nemochonk_stats(&m))
		fmt.eprintfln("nemochonk time (whole rep): record %.1f ms, submit+GPU %.1f ms, cache bookkeeping %.1f ms", f64(m.ns_record) / 1e6, f64(m.ns_gpu) / 1e6, f64(m.ns_end) / 1e6)
		m.ns_record, m.ns_gpu, m.ns_end = 0, 0, 0
		if rep == reps - 1 do nc_kp_report()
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
			rep, len(prompt), f64(len(prompt)) / max(dt_pf, 1e-9), dt_pf, len(out), f64(len(out)) / max(dt_gen, 1e-9), dt_gen)
	}
}

// ---------------------------------------------------------------- fw-extract

// Capture convention: the projection (freeweights_apply) runs on each of the 3 hyper-connection streams with the
// same direction, exactly like qwen4exp does for its QX_HC streams. So the captured vector is the MEAN of the 3
// streams of the last prompt token after layer il, and the derived direction projects out of every stream.
@(private = "file")
nc_fw_capture :: proc(user: rawptr, ids: []i32, out: []f32) -> bool {
	m := cast(^NemoChonkModel)user
	nemochonk_reset(m)
	for off := 0; off < len(ids); off += int(m.ubatch) {
		nemochonk_forward(m, ids[off:min(off + int(m.ubatch), len(ids))], -1) // no logits needed
	}
	D := int(m.n_embd)
	cap := (cast([^]f32)m.cap.mapped)[:int(m.n_layer) * 3 * D]
	for il in 0 ..< int(m.n_layer) {
		r := cap[il * 3 * D:][:3 * D]
		for i in 0 ..< D do out[il * D + i] = (r[i] + r[D + i] + r[2 * D + i]) * (1.0 / 3.0)
	}
	return true
}

// Run `gojo fw-extract` natively on NemoChonk: loads the model with freeweights off, captures every prompt's
// per-layer residual and writes `.decensor.gguf` (direction.1 .. direction.n_layer).
nemochonk_fw_extract :: proc(ctx: ^core.VkCtx, a: core.Args, pos_ids, neg_ids: [dynamic][dynamic]i32, family: string) {
	longest := 0
	for ids in pos_ids do longest = max(longest, len(ids))
	for ids in neg_ids do longest = max(longest, len(ids))
	core.freeweights_disabled = true
	m, ok := nemochonk_load(ctx, a.model, longest + 16, a.ubatch_set ? a.ubatch : 0, a.cache_mib)
	if !ok {fmt.eprintln("fw-extract: nemochonk: failed to load", a.model); os.exit(1)}
	defer nemochonk_destroy(&m)
	m.cap = core.buffer_create(ctx, int(m.n_layer) * 3 * int(m.n_embd) * 4, .Host)
	m.cap_on = true
	core.fw_extract_run(a, NC_ARCH, family, int(m.n_embd), int(m.n_layer), pos_ids, neg_ids, nc_fw_capture, &m)
}

cmd_nemochonk_fw_extract :: proc(ctx: ^core.VkCtx, a: core.Args) {
	pos_ids, neg_ids, _ := core.fw_prepare_prompts(a)
	nemochonk_fw_extract(ctx, a, pos_ids, neg_ids, core.fw_family(a.model))
}

// KL divergence against a llama-perplexity --kl-divergence-base file, scoring the second half of each chunk.
cmd_nemochonk_kld :: proc(ctx: ^core.VkCtx, a: core.Args) {
	data, err := os.read_entire_file_from_path(a.file, context.allocator)
	if err != nil {fmt.eprintln("cannot read", a.file); return}
	if len(data) < 20 || string(data[:8]) != "_logits_" {fmt.eprintln("not a logits file"); return}
	n_ctx := int((cast(^u32)&data[8])^)
	n_vocab := int((cast(^i32)&data[12])^)
	n_chunk := int((cast(^i32)&data[16])^)
	tokens := ([^]i32)(&data[20])[:n_chunk * n_ctx]
	lp := ([^]u16)(&data[20 + n_chunk * n_ctx * 4])
	nv := 2 * ((n_vocab + 1) / 2) + 4
	first := n_ctx / 2
	per_chunk := (n_ctx - 1 - first) * nv
	if a.chunks >= 0 do n_chunk = min(n_chunk, a.chunks)

	m, ok := nemochonk_load(ctx, a.model, n_ctx, a.ubatch_set ? a.ubatch : 0, a.cache_mib)
	if !ok {fmt.eprintln("nemochonk: failed to load", a.model); return}
	defer nemochonk_destroy(&m)
	if int(m.n_vocab) != n_vocab {
		fmt.eprintfln("nemochonk: vocab mismatch (model %d, base file %d)", m.n_vocab, n_vocab)
		return
	}
	bos: i32 = 1
	if v, has := m.gguf.kv["tokenizer.ggml.bos_token_id"]; has do if x, is_u := v.(u64); is_u do bos = i32(x)

	st: core.KLD_Stats
	t0 := time.tick_now()
	for c in 0 ..< n_chunk {
		nemochonk_reset(&m)
		toks := tokens[c * n_ctx:][:n_ctx]
		if tokens[c * n_ctx] == bos do toks[0] = bos
		n := n_ctx - 1 // positions 0..n-1 predict tokens 1..n
		i := 0
		for i < n {
			cnt := min(int(m.ubatch), n - i)
			from := max(first - i, 0) // first row of this batch that is scored
			nemochonk_forward(&m, toks[i:i + cnt], from < cnt ? from : -1)
			if from < cnt {
				for r in from ..< cnt {
					pos := i + r
					core.kld_token(nc_logits_row(&m, r - from), lp[c * per_chunk + (pos - first) * nv:][:nv], int(toks[pos + 1]), &st)
				}
			}
			i += cnt
		}
		fmt.eprintfln("chunk %d/%d  mean KLD %.6f  same top %.2f%%", c + 1, n_chunk, st.sum_kld / f64(st.count), 100 * f64(st.n_same_top) / f64(st.count))
	}
	dt := time.duration_seconds(time.tick_since(t0))
	N := f64(st.count)
	mean_kld := st.sum_kld / N
	sd_kld := math.sqrt(max(st.sum_kld2 / N - mean_kld * mean_kld, 0) / max(N - 1, 1))
	slice.sort(st.klds[:])
	q :: proc(v: []f32, p: f64) -> f32 {return v[min(int(p * f64(len(v) - 1) + 0.5), len(v) - 1)]}
	fmt.printfln("====== gojo-nemochonk KL divergence vs %s ======", a.file)
	fmt.printfln("chunks: %d  tokens scored: %d  time: %.1fs", n_chunk, st.count, dt)
	fmt.printfln("PPL(gojo)        : %.4f", math.exp(st.sum_nll / N))
	fmt.printfln("PPL(base)        : %.4f", math.exp(st.sum_nll_base / N))
	fmt.printfln("Mean    KLD      : %.6f ± %.6f", mean_kld, sd_kld)
	fmt.printfln("99.0%%   KLD      : %.6f", q(st.klds[:], 0.99))
	fmt.printfln("Median  KLD      : %.6f", q(st.klds[:], 0.5))
	fmt.printfln("Same top p       : %.3f %%", 100 * f64(st.n_same_top) / N)
}

// /v1/embeddings backend: the mean of the 3 hyper-connection streams after layer `layer` (< 0: the last layer) for the
// last token, or for every token (one forward per token: the capture hook records only a forward's last row). The
// capture buffer is allocated on first use; the result lives in the temp allocator. The caller resets the backend after.
nemochonk_prefill_hidden :: proc(m: ^NemoChonkModel, toks: []i32, layer: int, all_tokens: bool) -> (hidden: []f32, n_toks: int, ok: bool) {
	n := len(toks)
	if n == 0 || layer >= int(m.n_layer) || int(m.pos) + n > int(m.n_ctx) do return
	il := layer < 0 ? int(m.n_layer) - 1 : layer
	D := int(m.n_embd)
	if m.cap.size == 0 do m.cap = core.buffer_create(m.ctx, int(m.n_layer) * 3 * D * 4, .Host)
	m.cap_on = true
	defer m.cap_on = false
	cap := (cast([^]f32)m.cap.mapped)[:int(m.n_layer) * 3 * D]
	rows := all_tokens ? n : 1
	out := make([]f32, rows * D, context.temp_allocator)
	grab :: proc(cap: []f32, il, D: int, dst: []f32) {
		r := cap[il * 3 * D:][:3 * D]
		for i in 0 ..< D do dst[i] = (r[i] + r[D + i] + r[2 * D + i]) * (1.0 / 3.0)
	}
	if all_tokens {
		for i in 0 ..< n {
			nemochonk_forward(m, toks[i:i + 1], -1)
			grab(cap, il, D, out[i * D:][:D])
		}
	} else {
		for off := 0; off < n; off += int(m.ubatch) do nemochonk_forward(m, toks[off:min(off + int(m.ubatch), n)], -1)
		grab(cap, il, D, out)
	}
	return out, rows, true
}

cmd_nemochonk_serve :: proc(ctx: ^core.VkCtx, a: core.Args) {
	tok: core.Tokenizer
	if !core.tokenizer_load(&tok, a.model) do return
	m, ok := nemochonk_load(ctx, a.model, a.n_ctx, a.ubatch_set ? a.ubatch : 0, a.cache_mib)
	if !ok {fmt.eprintln("nemochonk: failed to load", a.model); os.exit(1)}
	defer nemochonk_destroy(&m)
	be := core.ServeBackend{
		userdata = &m,
		reset    = proc(ud: rawptr) {nemochonk_reset((^NemoChonkModel)(ud))},
		prefill  = proc(ud: rawptr, toks: []i32) -> i32 {return nc_argmax(nemochonk_prefill_logits((^NemoChonkModel)(ud), toks))},
		decode   = proc(ud: rawptr, id: i32) -> i32 {return nc_argmax(nemochonk_decode_logits((^NemoChonkModel)(ud), id))},
		prefill_logits = proc(ud: rawptr, toks: []i32) -> []f32 {return nemochonk_prefill_logits((^NemoChonkModel)(ud), toks)},
		decode_logits  = proc(ud: rawptr, id: i32) -> []f32 {return nemochonk_decode_logits((^NemoChonkModel)(ud), id)},
		snap_save      = proc(ud: rawptr) -> bool {return nemochonk_snap_save((^NemoChonkModel)(ud))},
		snap_restore   = proc(ud: rawptr) -> bool {return nemochonk_snap_restore((^NemoChonkModel)(ud))},
		n_embd   = int(m.n_embd),
		n_layer  = int(m.n_layer),
		prefill_hidden = proc(ud: rawptr, toks: []i32, layer: int, all_tokens: bool) -> ([]f32, int, bool) {
			return nemochonk_prefill_hidden((^NemoChonkModel)(ud), toks, layer, all_tokens)
		},
	}
	core.serve_run(&tok, be, a.model, a.host, a.port, int(m.n_ctx), a.alias)
}
