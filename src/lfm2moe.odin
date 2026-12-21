package gojo

// LFM2-MoE (LFM2.5-24B-A2B) with routed experts offloaded to host RAM.
//
// Memory tiers:
//   * VRAM: every dense weight (conv/attention operators, the 2 leading dense FFNs, routers, embedding/LM head),
//     KV cache, activations, and an expert cache of fixed-size slots holding a hot subset of the experts.
//   * pinned host RAM: every expert, repacked, one allocation per MoE layer. The CPU computes experts from it,
//     and the cache is filled from it by DMA.
// Per decode step the GPU routes each MoE layer, posts the selection to a host mailbox, computes the experts that
// are resident in the cache, and only at the very end of the layer (moe_combine) waits for the CPU's share.

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:time"
import vk "vendor:vulkan"

foreign import moecpu "../build/liblfm2moe_cpu.a"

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
	in_proj, out_proj: Q4Mat,
	conv_w:            u32,
	qkv, wo:           Q4Mat,
	q_norm, k_norm:    u32,
	gateup, down:      Q4Mat, // dense FFN
	n_ff:              u32,
	router_w, router_b: u32,
	k_off, v_off, cap: u32,
	state_off:         u32,
	sel_off:           u32,
}

M2Shaders :: struct {
	conv_in_first, conv_in, qkv_first, qkv, copy, dense_gateup, dense_down, head, embed: Pipeline,
	attn, attn_comb, router, exp_gateup, exp_down, combine: Pipeline,
}

M2Act :: struct {
	res:     [2]u32,
	op_out, mid, qkv, part, ffn_h, ffn_out, xn, moe_h, ypart, logits, scratch: u32,
	total:   u32,
}

MoeModel :: struct {
	ctx:          ^VkCtx,
	gguf:         GGUF_File,
	n_layer:      int,
	n_moe:        int,
	layers:       []M2Layer,
	tok_embd:     Q6Mat,
	output_norm:  u32,
	eps:          f32,
	rope_base:    f32,
	n_ctx:        u32,
	weights, acts, kvbuf, params, io: Buffer,
	act:          M2Act,
	sh:           M2Shaders,
	// expert tiers
	store:        []Buffer,  // per MoE layer: 64 expert records, pinned host memory
	exp_host:     [][^]u8,   // [n_moe * 64] host address of each record
	tbl:          []u64,     // [n_moe * 64] host mirror of the GPU address table (0 = CPU)
	tbl_gpu:      [^]u64,    // the GPU table (inside params)
	cache:        []Buffer,  // VRAM chunks of slots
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

@(private = "file")
m2_load_dense :: proc(m: ^MoeModel, p: ^Packer, dry: bool) {
	g := &m.gguf
	T :: proc(g: ^GGUF_File, name: string) -> ^GGUF_Tensor {return gguf_tensor(g, name)}
	n :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}
	m.output_norm = pk_f32(p, T(g, "token_embd_norm.weight"), dry)
	for il in 0 ..< m.n_layer {
		L := &m.layers[il]
		L.attn_norm = pk_f32(p, T(g, n(il, "attn_norm.weight")), dry)
		L.ffn_norm = pk_f32(p, T(g, n(il, "ffn_norm.weight")), dry)
		if L.is_attn {
			L.q_norm = pk_f32(p, T(g, n(il, "attn_q_norm.weight")), dry)
			L.k_norm = pk_f32(p, T(g, n(il, "attn_k_norm.weight")), dry)
			L.qkv = pk_q4(p, {T(g, n(il, "attn_q.weight")), T(g, n(il, "attn_k.weight")), T(g, n(il, "attn_v.weight"))}, dry)
			L.wo = pk_q4(p, {T(g, n(il, "attn_output.weight"))}, dry)
		} else {
			L.conv_w = pk_f32(p, T(g, n(il, "shortconv.conv.weight")), dry)
			L.in_proj = pk_q4(p, {T(g, n(il, "shortconv.in_proj.weight"))}, dry)
			L.out_proj = pk_q4(p, {T(g, n(il, "shortconv.out_proj.weight"))}, dry)
		}
		if L.is_moe {
			L.router_w = pk_f32(p, T(g, n(il, "ffn_gate_inp.weight")), dry)
			L.router_b = pk_f32(p, T(g, n(il, "exp_probs_b.bias")), dry)
		} else {
			L.gateup = pk_q4(p, {T(g, n(il, "ffn_gate.weight")), T(g, n(il, "ffn_up.weight"))}, dry)
			L.down = pk_q4(p, {T(g, n(il, "ffn_down.weight"))}, dry)
			L.n_ff = L.down.K
		}
		if !dry do uploader_flush(m.ctx, &p.up)
	}
	m.tok_embd = pk_q6(p, T(g, "token_embd.weight"), dry)
}

// Repack one MoE layer's experts from the GGUF straight into its pinned host allocation.
@(private = "file")
m2_load_experts :: proc(m: ^MoeModel, il: int, dst: [^]u8) {
	g := &m.gguf
	gate := gguf_tensor(g, fmt.tprintf("blk.%d.ffn_gate_exps.weight", il))
	up := gguf_tensor(g, fmt.tprintf("blk.%d.ffn_up_exps.weight", il))
	down := gguf_tensor(g, fmt.tprintf("blk.%d.ffn_down_exps.weight", il))
	for t in ([]^GGUF_Tensor{gate, up, down}) do assert(t.type == .Q4_0, fmt.tprintf("%s is %v, expected Q4_0", t.name, t.type))
	assert(gate.dims[0] == M2_EMBD && gate.dims[1] == M2_FE && gate.dims[2] == M2_NE)
	assert(down.dims[0] == M2_FE && down.dims[1] == M2_EMBD)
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

moe_load :: proc(m: ^MoeModel, ctx: ^VkCtx, path: string, n_ctx: u32, cache_mib: int, cpu_threads: int, ubatch: u32 = 512) -> bool {
	m.ctx = ctx
	ok: bool
	m.gguf, ok = gguf_open(path)
	if !ok do return false
	g := &m.gguf
	arch := g.kv["general.architecture"].(string)
	if arch != "lfm2moe" do return fail("unsupported architecture %s", arch)
	if gguf_u(g, "lfm2moe.embedding_length") != M2_EMBD do return fail("unexpected embedding length")
	if gguf_u(g, "lfm2moe.expert_count") != M2_NE || gguf_u(g, "lfm2moe.expert_used_count") != M2_TOPK do return fail("unexpected expert config")
	if gguf_u(g, "lfm2moe.expert_feed_forward_length") != M2_FE do return fail("unexpected expert width")
	if gguf_u(g, "lfm2moe.shortconv.l_cache") != 3 do return fail("unexpected conv length")
	if gguf_u(g, "lfm2moe.expert_gating_func") != 2 do return fail("expected sigmoid gating")
	m.n_layer = int(gguf_u(g, "lfm2moe.block_count"))
	m.eps = f32(gguf_f(g, "lfm2moe.attention.layer_norm_rms_epsilon"))
	m.rope_base = f32(gguf_f(g, "lfm2moe.rope.freq_base"))
	n_dense := int(gguf_u(g, "lfm2moe.leading_dense_block_count"))
	kvh := gguf_arr(g, "lfm2moe.attention.head_count_kv")
	m.layers = make([]M2Layer, m.n_layer)
	for il in 0 ..< m.n_layer {
		L := &m.layers[il]
		L.is_attn = gv_int(kvh[il]) != 0
		L.is_moe = il >= n_dense
		if L.is_moe {L.li = u32(m.n_moe); m.n_moe += 1}
	}
	m.n_ctx = n_ctx
	m.cpu_threads = cpu_threads

	// dense weights -> VRAM
	p := Packer{ctx = ctx, dst = &m.weights}
	m2_load_dense(m, &p, true)
	wsize := align_up(p.off, 256)
	m.weights = buffer_create(ctx, wsize, .Device)
	t0 := time.now()
	p.off = 0
	uploader_init(ctx, &p.up, 64 << 20)
	m2_load_dense(m, &p, false)
	uploader_destroy(ctx, &p.up)

	// experts -> pinned host memory, one allocation per MoE layer
	m.store = make([]Buffer, m.n_moe)
	m.exp_host = make([][^]u8, m.n_moe * M2_NE)
	m.tbl = make([]u64, m.n_moe * M2_NE)
	for il in 0 ..< m.n_layer {
		L := m.layers[il]
		if !L.is_moe do continue
		m.store[L.li] = buffer_create(ctx, M2_NE * EXP_BYTES, .Host, true, true)
		base := m.store[L.li].mapped
		m2_load_experts(m, il, base)
		for e in 0 ..< M2_NE do m.exp_host[int(L.li) * M2_NE + e] = base[e * EXP_BYTES:]
	}
	m.bias_host = make([]f32, m.n_moe * M2_NE)
	m.counts = make([]u64, m.n_moe * M2_NE)
	for il in 0 ..< m.n_layer {
		L := m.layers[il]
		if !L.is_moe do continue
		t := gguf_tensor(g, fmt.tprintf("blk.%d.exp_probs_b.bias", il))
		mem.copy(&m.bias_host[int(L.li) * M2_NE], raw_data(t.data), M2_NE * 4)
	}
	gguf_close(&m.gguf)
	fmt.eprintfln("weights: %.1f MiB dense in VRAM, %.1f MiB of experts in pinned RAM, loaded in %.2fs",
		f64(wsize) / (1 << 20), f64(m.n_moe * M2_NE * EXP_BYTES) / (1 << 20), time.duration_seconds(time.since(t0)))

	// KV cache (f16): full-context attention layers
	kvo: u32 = 0
	for &L in m.layers {
		if !L.is_attn do continue
		L.cap = n_ctx
		L.k_off = kvo; kvo += n_ctx * M2_KV * M2_HD
		L.v_off = kvo; kvo += n_ctx * M2_KV * M2_HD
	}
	m.kvbuf = buffer_create(ctx, int(kvo) * 2, .Device)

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
	for &L in m.layers {
		if !L.is_attn do L.state_off = A(&o, M2_EMBD * 2)
		if L.is_moe do L.sel_off = A(&o, M2_SEL)
	}
	m2_batch_layout(m, &o, ubatch)
	a.total = o
	m.acts = buffer_create(ctx, int(o) * 4, .Device)
	ptbl_byte := RESP_BYTE + m.n_moe * MB_STRIDE * 4 // 8-aligned
	m.pf.ptbl = u32(ptbl_byte / 8)
	m.params = buffer_create(ctx, ptbl_byte + m.n_moe * M2_NE * 8, .Device_Host_Mb)
	m.tbl_gpu = ([^]u64)(&m.params.mapped[TBL_BYTE])
	m.pf.io_cnt = u32(N_VOCAB + m.n_moe * MB_STRIDE)
	m.io = buffer_create(ctx, (N_VOCAB + m.n_moe * MB_STRIDE + m.n_moe * 128) * 4, .Host_Mb)
	vk_bind_buffers(ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
	m.work_cb = cmd_alloc(ctx)

	// expert cache in VRAM
	m.adapt = os.get_env("GOJO_NOADAPT", context.temp_allocator) == ""
	m.decay, m.margin = 0.99, 0.5
	if v := os.get_env("GOJO_DECAY", context.temp_allocator); v != "" do m.decay = f32(strconv.parse_f64(v) or_else 0.99)
	if v := os.get_env("GOJO_MARGIN", context.temp_allocator); v != "" do m.margin = f32(strconv.parse_f64(v) or_else 0.5)
	if v := os.get_env("GOJO_SPARE", context.temp_allocator); v != "" do MOE_SPARE = atoi(v)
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
	m.decode_cb = cmd_alloc(ctx)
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
	}
	if r := moe_cpu_start(&cfg); r != 0 do return fail("moe_cpu_start failed: %d", r)
	return true
}

moe_destroy :: proc(m: ^MoeModel) {
	moe_cpu_stop()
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
	m.n_slots = clamp(budget / EXP_BYTES, 0, m.n_moe * M2_NE)
	per_chunk := (2 << 30) / EXP_BYTES
	n_chunks := (m.n_slots + per_chunk - 1) / per_chunk
	m.cache = make([]Buffer, n_chunks)
	m.slot_addr = make([]u64, m.n_slots)
	m.slot_owner = make([]i32, m.n_slots)
	for c in 0 ..< n_chunks {
		ns := min(per_chunk, m.n_slots - c * per_chunk)
		m.cache[c] = buffer_create(ctx, ns * EXP_BYTES, .Device, true, true)
		base := buffer_address(ctx, m.cache[c])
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
	for i in 0 ..< m.n_slots - n_spare do append(&want, i32(idx[i]))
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
	cmd_begin(ctx, cb, true)
	for &sw in m.pending {
		sw.slot = pop(&m.spare)
		li := int(sw.w) / M2_NE
		e := int(sw.w) % M2_NE
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(e * EXP_BYTES), dstOffset = vk.DeviceSize((sw.slot % per_chunk) * EXP_BYTES), size = EXP_BYTES}
		vk.CmdCopyBuffer(cb, m.store[li].buf, m.cache[sw.slot / per_chunk].buf, 1, &region)
	}
	cmd_end(cb)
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
	cmd_begin(ctx, cb, true)
	for w, s in want {
		li := int(w) / M2_NE
		e := int(w) % M2_NE
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(e * EXP_BYTES), dstOffset = vk.DeviceSize((s % per_chunk) * EXP_BYTES), size = EXP_BYTES}
		vk.CmdCopyBuffer(cb, m.store[li].buf, m.cache[s / per_chunk].buf, 1, &region)
		m.slot_owner[s] = w
		m.slot_of[w] = i32(s)
		m.tbl[w] = m.slot_addr[s]
	}
	cmd_end(cb)
	t0 := time.tick_now()
	submit_wait(ctx, cb)
	dt := time.duration_seconds(time.tick_since(t0))
	if len(want) >= 16 do m.xfer_bw = f64(len(want) * EXP_BYTES) / dt
	fmt.eprintfln("expert cache: %d experts uploaded in %.2fs (%.1f GB/s)", len(want), dt, f64(len(want) * EXP_BYTES) / dt / 1e9)
	mem.copy(m.tbl_gpu, raw_data(m.tbl), len(m.tbl) * 8)
}

// ---------------------------------------------------------------- graph

SPV_MV_Q4H_M :: #load("../build/shaders/matvec_q4h.spv")
SPV_MV_Q6_M :: #load("../build/shaders/matvec_q6k.spv")
SPV_EMBED_M :: #load("../build/shaders/embed_q6k.spv")
SPV_ATTN64 :: #load("../build/shaders/attn_dec64.spv")
SPV_ATTN_COMB64 :: #load("../build/shaders/attn_comb64.spv")
SPV_MOE_ROUTER :: #load("../build/shaders/lfm2moe_router.spv")
SPV_MOE_EXPERT :: #load("../build/shaders/lfm2moe_expert.spv")
SPV_MOE_COMBINE :: #load("../build/shaders/lfm2moe_combine.spv")

MOE_GX_GU: u32 = 48
MOE_GX_DN: u32 = 64

@(private = "file")
m2_pipelines :: proc(m: ^MoeModel) {
	c := m.ctx
	s := &m.sh
	if v := os.get_env("GOJO_GX_GU", context.temp_allocator); v != "" do MOE_GX_GU = u32(atoi(v))
	if v := os.get_env("GOJO_GX_DN", context.temp_allocator); v != "" do MOE_GX_DN = u32(atoi(v))
	max_ff: u32 = 2048
	for L in m.layers do max_ff = max(max_ff, L.n_ff)
	// matvec spec: PRO, EPI, KMAX, RPW, KSPLIT
	s.conv_in_first = pipeline_create(c, "conv_in", SPV_MV_Q4H_M, {1, 4, 2048, 1, 1}, 32)
	s.conv_in = pipeline_create(c, "conv_in", SPV_MV_Q4H_M, {3, 4, 2048, 1, 1}, 32)
	s.qkv_first = pipeline_create(c, "qkv", SPV_MV_Q4H_M, {1, 0, 2048, 2, 1}, 32)
	s.qkv = pipeline_create(c, "qkv", SPV_MV_Q4H_M, {3, 0, 2048, 2, 1}, 32)
	s.copy = pipeline_create(c, "out_proj", SPV_MV_Q4H_M, {0, 0, 2048, 2, 1}, 32)
	s.dense_gateup = pipeline_create(c, "dense_gateup", SPV_MV_Q4H_M, {3, 1, 2048, 1, 1}, 32)
	s.dense_down = pipeline_create(c, "dense_down", SPV_MV_Q4H_M, {0, 0, max_ff, 2, 8}, 32)
	s.head = pipeline_create(c, "lm_head", SPV_MV_Q6_M, {3, 0, 2048, 4}, 32)
	s.embed = pipeline_create(c, "embed", SPV_EMBED_M, nil, 32)
	s.attn = pipeline_create(c, "attn", SPV_ATTN64, nil, 32)
	s.attn_comb = pipeline_create(c, "attn_comb", SPV_ATTN_COMB64, nil, 32)
	s.router = pipeline_create(c, "router", SPV_MOE_ROUTER, {3, 0, 2048}, 32)
	s.exp_gateup = pipeline_create(c, "exp_gateup", SPV_MOE_EXPERT, {0, 0, 2048, 1}, 32)
	s.exp_down = pipeline_create(c, "exp_down", SPV_MOE_EXPERT, {0, 1, M2_FE, 1}, 32)
	s.combine = pipeline_create(c, "combine", SPV_MOE_COMBINE, nil, 32)
}

@(private = "file")
m2_mv :: proc(m: ^MoeModel, cb: vk.CommandBuffer, p: Pipeline, W: Q4Mat, logical_n, rows_per_wg: u32, in_off, delta_off, prew, res_out, out_off: u32, convw: u32 = 0, state: u32 = 0) {
	push := [16]u32{W.K, logical_n, W.qs_off, W.d_off, in_off, delta_off, 0, prew, res_out, out_off, convw, state, 0, 0, 0, f32w(m.eps)}
	tiles := (logical_n + rows_per_wg - 1) / rows_per_wg
	cmd_dispatch(cb, m.ctx, p, min(tiles, MV_GRID), 1, 1, push[:])
	cmd_barrier(cb)
}

mb_req :: proc(m: ^MoeModel, li: u32) -> u32 {return N_VOCAB + li * MB_STRIDE}
mb_resp :: proc(m: ^MoeModel, li: u32) -> u32 {return RESP_BYTE / 4 + li * MB_STRIDE} // params buffer, u32 units
tbl_off :: proc(li: u32) -> u32 {return TBL_BYTE / 8 + li * M2_NE}

@(private = "file")
m2_record_decode :: proc(m: ^MoeModel, cb: vk.CommandBuffer) {
	c := m.ctx
	a := &m.act
	cmd_begin(c, cb, false)
	if prof.enabled {
		vk.CmdResetQueryPool(cb, c.query_pool, 0, 1024)
		vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, c.query_pool, 0)
		prof.names[0] = "start"
		prof.n = 1
	}
	{
		E := m.tok_embd
		push := [7]u32{E.K, E.ql_off, E.qh_off, E.sc_off, E.d_off, a.res[0], 0}
		cmd_dispatch(cb, c, m.sh.embed, 1, 1, 1, push[:])
		cmd_barrier(cb)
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
			push := [12]u32{a.qkv, L.q_norm, L.k_norm, L.k_off, L.v_off, L.cap, a.part, M2_ATT_SPLITS, f32w(m.rope_base), f32w(m.eps), f32w(1.0 / math.sqrt(f32(M2_HD))), 0}
			cmd_dispatch(cb, c, m.sh.attn, M2_KV, M2_ATT_SPLITS, 1, push[:])
			cmd_barrier(cb)
			pc := [4]u32{a.part, M2_ATT_SPLITS, a.mid, 0}
			cmd_dispatch(cb, c, m.sh.attn_comb, M2_HEAD, 1, 1, pc[:])
			cmd_barrier(cb)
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
			rp := [16]u32{M2_EMBD, M2_NE, L.router_w, L.router_b, a.res[cur], a.op_out, 0, L.ffn_norm, a.res[nxt], L.sel_off, a.xn, mb_req(m, li), tb, 0, 0, f32w(m.eps)}
			cmd_dispatch(cb, c, m.sh.router, M2_NE / 8, 1, 1, rp[:])
			cmd_barrier(cb)
			gp := [12]u32{M2_EMBD, M2_FE, 0, EXP_GU_D, a.xn, 0, a.moe_h, M2_FE, L.sel_off, M2_NE, tb, 0}
			cmd_dispatch(cb, c, m.sh.exp_gateup, MOE_GX_GU, M2_TOPK, 1, gp[:])
			cmd_barrier(cb)
			dp := [12]u32{M2_FE, M2_EMBD, EXP_DN_QS, EXP_DN_D, a.moe_h, M2_FE, a.ypart, M2_EMBD, L.sel_off, M2_NE, tb, 0}
			cmd_dispatch(cb, c, m.sh.exp_down, MOE_GX_DN, M2_TOPK, 1, dp[:])
			cmd_barrier(cb)
			cp := [8]u32{a.ypart, M2_EMBD, a.ffn_out, L.sel_off, M2_NE, tb, mb_resp(m, li), M2_EMBD}
			cmd_dispatch(cb, c, m.sh.combine, M2_EMBD / 256, 1, 1, cp[:])
			cmd_barrier(cb)
		}
		cur = nxt
	}
	{
		E := m.tok_embd
		push := [16]u32{E.K, E.N, E.ql_off, E.qh_off, a.res[cur], a.ffn_out, 0, m.output_norm, a.scratch, a.logits, E.sc_off, E.d_off, 0, 0, 0, f32w(m.eps)}
		cmd_dispatch(cb, c, m.sh.head, (E.N + 31) / 32, 1, 1, push[:])
		cmd_barrier(cb)
	}
	region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.logits * 4), dstOffset = 0, size = N_VOCAB * 4}
	vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE, .SHADER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER, .COMPUTE_SHADER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	cmd_end(cb)
}

// Re-record the decode graph (after a profiled prefill reused the timestamp queries and their names).
moe_rerecord_decode :: proc(m: ^MoeModel) {
	m2_record_decode(m, m.decode_cb)
}

moe_reset :: proc(m: ^MoeModel) {
	cb := m.work_cb
	cmd_begin(m.ctx, cb, true)
	vk.CmdFillBuffer(cb, m.acts.buf, 0, vk.DeviceSize(vk.WHOLE_SIZE), 0)
	vk.CmdFillBuffer(cb, m.kvbuf.buf, 0, vk.DeviceSize(vk.WHOLE_SIZE), 0)
	cmd_end(cb)
	submit_wait(m.ctx, cb)
	m.pos = 0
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
