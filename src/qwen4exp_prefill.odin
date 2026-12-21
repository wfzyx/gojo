package gojo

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

import "core:fmt"
import "core:mem"
import "core:os"
import "core:time"
import vk "vendor:vulkan"

SPV_QX_MM :: #load("../build/shaders/qwen4exp_mm.spv")
SPV_QX_B_INIT :: #load("../build/shaders/qwen4exp_b_init.spv")
SPV_QX_B_HC_PRE :: #load("../build/shaders/qwen4exp_b_hc_pre.spv")
SPV_QX_B_CVT :: #load("../build/shaders/qwen4exp_b_cvt.spv")
SPV_QX_B_HC_MIX :: #load("../build/shaders/qwen4exp_b_hc_mix.spv")
SPV_QX_B_HC_POST :: #load("../build/shaders/qwen4exp_b_hc_post.spv")
SPV_QX_B_GDN_CONV :: #load("../build/shaders/qwen4exp_b_gdn_conv.spv")
SPV_QX_B_GDN :: #load("../build/shaders/qwen4exp_b_gdn.spv")
SPV_QX_B_ATTN_PREP :: #load("../build/shaders/qwen4exp_b_attn_prep.spv")
SPV_QX_B_ATTN :: #load("../build/shaders/qwen4exp_b_attn.spv")
SPV_QX_B_ROUTER :: #load("../build/shaders/qwen4exp_b_router.spv")
SPV_QX_B_GATHER :: #load("../build/shaders/qwen4exp_b_gather.spv")
SPV_QX_B_COMBINE :: #load("../build/shaders/qwen4exp_b_combine.spv")
SPV_QX_B_PLE_A :: #load("../build/shaders/qwen4exp_b_ple_a.spv")
SPV_QX_B_PLE_B :: #load("../build/shaders/qwen4exp_b_ple_b.spv")
SPV_QX_B_PULL_ASSIGN :: #load("../build/shaders/qwen4exp_b_pull_assign.spv")
SPV_QX_B_PULL_COPY :: #load("../build/shaders/qwen4exp_b_pull_copy.spv")
SPV_QX_B_MTP_IN :: #load("../build/shaders/qwen4exp_b_mtp_in.spv")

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
	pull_assign, pull_copy: Pipeline,
	io_cnt:     u32, // u32 index of the routing counts copied to io
	inbuf:      Buffer,
	all_out:    Buffer,
	store_addr: []u64,
	mm:         map[u64]Pipeline,
	init, hc_pre, cvt, hc_mix, hc_post, gdn_conv, gdn, attn_prep, attn, router, gather, combine, ple_a, ple_b, mtp_in: Pipeline,
	nl:         int, // layers this prefill runs: the trunk, + the MTP block (fills its KV) unless all logits are wanted
	cb:         vk.CommandBuffer,
	acc16:      u32,
	// staging ring
	stage:      Buffer, // dedicated ring buffer (only when the cache is too small to lend its slots)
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
	if v := os.get_env("GOJO_STAGE_MIB", context.temp_allocator); v != "" do QX_STAGE_MIB = atoi(v)
	for L in m.layers do b.slot_bytes = max(b.slot_bytes, L.rec)
	b.n_stage = (QX_STAGE_MIB << 20) / b.slot_bytes
	nl := m.n_moe
	b.ring_start = make([]int, nl)
	b.ring_n = make([]int, nl)
	b.ring_wait = make([]int, nl)
	b.ccb = make([]vk.CommandBuffer, 2 * nl + 2)
	b.tcb = make([]vk.CommandBuffer, nl)
	for &cb in b.ccb do cb = cmd_alloc(ctx)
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
	b.stage = buffer_create(m.ctx, b.n_stage * b.slot_bytes, .Device, true, true)
	base := buffer_address(m.ctx, b.stage)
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
	cmd_begin(m.ctx, cb, true)
	nc := 0
	for i in 0 ..< b.n_stage {
		w := int(c.owner[b.ring_s0 + i])
		if w < 0 do continue
		il, e := w / QX_NE, w % QX_NE
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(e * c.bytes), dstOffset = vk.DeviceSize(b.ring_off[i]), size = vk.DeviceSize(c.bytes)}
		vk.CmdCopyBuffer(cb, m.store[il].buf, b.ring_buf[i], 1, &region)
		nc += 1
	}
	cmd_end(cb)
	if nc > 0 do submit_wait(m.ctx, cb)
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
	b.init = pipeline_create(c, "pf_init", SPV_QX_B_INIT, nil, 32)
	b.hc_pre = pipeline_create(c, "pf_hc_pre", SPV_QX_B_HC_PRE, nil, 32)
	b.cvt = pipeline_create(c, "pf_cvt", SPV_QX_B_CVT, nil, 32)
	b.hc_mix = pipeline_create(c, "pf_hc_mix", SPV_QX_B_HC_MIX, nil, 32)
	b.hc_post = pipeline_create(c, "pf_hc_post", SPV_QX_B_HC_POST, nil, 32)
	b.gdn_conv = pipeline_create(c, "pf_gdn_conv", SPV_QX_B_GDN_CONV, nil, 32)
	b.gdn = pipeline_create(c, "pf_gdn", SPV_QX_B_GDN, nil, 32)
	b.attn_prep = pipeline_create(c, "pf_attn_prep", SPV_QX_B_ATTN_PREP, nil, 32)
	b.attn = pipeline_create(c, "pf_attn", SPV_QX_B_ATTN, nil, 32)
	b.router = pipeline_create(c, "pf_router", SPV_QX_B_ROUTER, nil, 32)
	b.gather = pipeline_create(c, "pf_gather", SPV_QX_B_GATHER, nil, 32)
	b.combine = pipeline_create(c, "pf_combine", SPV_QX_B_COMBINE, nil, 32)
	b.ple_a = pipeline_create(c, "pf_ple_a", SPV_QX_B_PLE_A, nil, 32)
	b.ple_b = pipeline_create(c, "pf_ple_b", SPV_QX_B_PLE_B, nil, 32)
	b.pull_assign = pipeline_create(c, "pf_pull_assign", SPV_QX_B_PULL_ASSIGN, nil, 32)
	b.pull_copy = pipeline_create(c, "pf_pull_copy", SPV_QX_B_PULL_COPY, nil, 32)
	b.mtp_in = pipeline_create(c, "pf_mtp_in", SPV_QX_B_MTP_IN, nil, 32)
	b.pull = os.get_env("GOJO_PF_COPY", context.temp_allocator) != "engine"
	// every GEMM pipeline the graph uses, so the first prefill compiles nothing
	for &L in m.layers {
		for W in ([]QMat{L.hc_attn_di, L.hc_attn_up, L.qkv, L.wo, L.qkvz, L.ba, L.ssm_out, L.ple_key, L.ple_value, L.router16, L.sh_down}) do if W.K > 0 do mm_pipe(m, W.type, 0, 0, QX_MM_DENSE_FM)
		mm_pipe(m, L.sh_gu.type, 2, 0, QX_MM_DENSE_FM)
		mm_pipe(m, L.ex.gu_t, 2, 1, QX_MM_EXP_FM)
		mm_pipe(m, L.ex.dn_t, 0, 1, QX_MM_EXP_FM)
	}
	mm_pipe(m, m.hc_head_down.type, 1, 0, QX_MM_DENSE_FM)
	if m.n_moe > m.n_layer do mm_pipe(m, m.nx.eh_proj.type, 0, 0, QX_MM_DENSE_FM)
	b.store_addr = make([]u64, m.n_moe)
	for li in 0 ..< m.n_moe do b.store_addr[li] = buffer_address(c, m.store[li])
	b.inbuf = buffer_create(c, int(b.ub + 1) * 4096 * 4, .Host)
	b.cb = cmd_alloc(c)
}

QX_MM_DENSE_FM :: 4 // 128-row tiles
QX_MM_EXP_FM :: 2   // 64-row tiles (experts get ~8n/256 rows each)

@(private = "file")
mm_pipe :: proc(m: ^QxModel, type, epi, mode, fm: u32) -> Pipeline {
	b := &m.pf
	key := u64(type) << 32 | u64(epi) << 16 | u64(mode) << 8 | u64(fm)
	if p, ok := b.mm[key]; ok do return p
	p := pipeline_create(m.ctx, fmt.aprintf("pf_mm_t%d_e%d%s", type, epi, mode == 1 ? "_exp" : ""), SPV_QX_MM, {epi, b.acc16, 2, type, fm, 128, 4, mode}, 32)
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
			case: fmt.panicf("pf_gemm: SwiGLU pair of type %d", W.type)
			}
			s1 = {W.a + nb * 128, W.b + nb * qh, W.c + nb * meta, W.d + nb * d2}
		}
	}
	push := [24]u32{u32(W.addr), u32(W.addr >> 32), M, N, W.K, a_h, lda, c_off, ldc, 0, 0, n_silu, W.a, W.b, W.c, W.d, s1[0], s1[1], s1[2], s1[3], f32w(scale), 0, 0, 0}
	cols := epi == 2 ? 2 * N : N
	cmd_dispatch(cb, m.ctx, mm_pipe(m, W.type, epi, 0, QX_MM_DENSE_FM), (cols + 127) / 128, (M + 127) / 128, 1, push[:])
	cmd_barrier(cb)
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
	push := [24]u32{0, 0, 0, N, K, a_h, lda, c_off, ldc, cnt, tbl, 0, f0.qs, f0.qh, f0.meta, f0.d2, f1.qs, f1.qh, f1.meta, f1.d2, f32w(1), 0, 0, 0}
	t := gu ? ex.gu_t : ex.dn_t
	epi: u32 = gu ? 2 : 0
	cols := gu ? 2 * N : N
	bm := u32(16 * QX_MM_EXP_FM * 2)
	cmd_dispatch(cb, m.ctx, mm_pipe(m, t, epi, 1, QX_MM_EXP_FM), cols / 128, (n + bm - 1) / bm, QX_NE, push[:])
	cmd_barrier(cb)
}

@(private = "file")
pf_mix :: proc(m: ^QxModel, cb: vk.CommandBuffer, n: u32, norm: u32, di, up: QMat) {
	c := m.ctx
	b := &m.pf
	pp := [5]u32{b.r, norm, b.xn, b.xnh * 2, f32w(m.eps)}
	cmd_dispatch(cb, c, b.hc_pre, QX_HC, n, 1, pp[:])
	cmd_barrier(cb)
	pf_gemm(m, cb, di, 0, n, b.xnh * 2, 8192, b.lo, QX_LO_LD, 1.0 / QX_HC)
	pv := [8]u32{b.lo, QX_LO_LD, b.loh * 2, 256, 256, 256, 0, 0}
	cmd_dispatch(cb, c, b.cvt, 1, n, 1, pv[:])
	cmd_barrier(cb)
	pf_gemm(m, cb, up, 0, n, b.loh * 2, 256, b.gate, 8192)
	pm := [4]u32{b.xn, b.gate, b.mixh * 2, 0}
	cmd_dispatch(cb, c, b.hc_mix, QX_E / 256, n, 1, pm[:])
	cmd_barrier(cb)
}

@(private = "file")
qx_record_batch :: proc(m: ^QxModel, n: u32, all_logits: bool, segs: ^[dynamic]QxSeg) {
	c := m.ctx
	b := &m.pf
	a := &m.act
	nseg := 0
	cb := b.ccb[0]
	cmd_begin(c, cb, true)
	append(segs, QxSeg{cb = cb})
	split :: proc(b: ^QxBatch, segs: ^[dynamic]QxSeg, cb: ^vk.CommandBuffer, nseg: ^int, wait_t: u64, ctx: ^VkCtx) {
		cmd_end(cb^)
		nseg^ += 1
		cb^ = b.ccb[nseg^]
		cmd_begin(ctx, cb^, true)
		append(segs, QxSeg{cb = cb^, wait_t = wait_t})
	}
	if prof.enabled {
		vk.CmdResetQueryPool(cb, c.query_pool, 0, 1024)
		vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, c.query_pool, 0)
		prof.names[0] = "start"
		prof.n = 1
	}
	{
		region := vk.BufferCopy{srcOffset = 0, dstOffset = vk.DeviceSize(b.inp) * 4, size = vk.DeviceSize(n + 1) * 4096 * 4}
		vk.CmdCopyBuffer(cb, b.inbuf.buf, m.acts.buf, 1, &region)
		vk.CmdFillBuffer(cb, m.acts.buf, vk.DeviceSize(b.cnt) * 4, vk.DeviceSize(m.n_moe * 512 * 4), 0)
		cmd_barrier(cb)
		pi := [4]u32{b.inp, b.r, b.pleh * 2, 0}
		cmd_dispatch(cb, c, b.init, QX_E / 256, n, 1, pi[:])
		cmd_barrier(cb)
	}
	for il in 0 ..< b.nl {
		L := &m.layers[il]
		if il == m.n_layer {
			// the trunk is done: its head first (it reads the last row), then the MTP block's input over every row
			qx_record_batch_head(m, cb, n, all_logits)
			pi := [8]u32{b.r, b.inp, b.big * 2, m.nx.hnorm, m.nx.enorm, 0, 0, f32w(m.eps)}
			cmd_dispatch(cb, c, b.mtp_in, 1, n, 1, pi[:])
			cmd_barrier(cb)
			pf_gemm(m, cb, m.nx.eh_proj, 0, 4 * n, b.big * 2, 4096, b.r, QX_E)
		}
		pos_add: u32 = il == m.n_layer ? 1 : 0
		if L.is_ple {
			pf_gemm(m, cb, L.ple_key, 0, n, b.pleh * 2, QX_E, b.pkey, 8192)
			pf_gemm(m, cb, L.ple_value, 0, n, b.pleh * 2, QX_E, b.pval, QX_E)
			pa := [8]u32{b.pkey, b.pval, b.r, L.ple_nk, L.ple_nq, L.ple_nc, b.xc, f32w(m.eps)}
			cmd_dispatch(cb, c, b.ple_a, QX_HC, n, 1, pa[:])
			cmd_barrier(cb)
			pb := [8]u32{b.xc, b.r, L.ple_conv, L.ple_hist, n, 0, 0, 0}
			cmd_dispatch(cb, c, b.ple_b, 8192 / 256, 1, 1, pb[:])
			cmd_barrier(cb)
		}
		// token mixer
		pf_mix(m, cb, n, L.hc_attn_norm, L.hc_attn_di, L.hc_attn_up)
		if L.is_attn {
			pf_gemm(m, cb, L.qkv, 0, n, b.mixh * 2, QX_E, b.big, 9216)
			pp := [12]u32{b.big, L.q_norm, L.k_norm, L.k_off, L.v_off, m.n_ctx, pos_add, 0, f32w(m.rope_base), f32w(m.eps), f32w(1.0 / 16.0), 0}
			cmd_dispatch(cb, c, b.attn_prep, 2, n, 1, pp[:])
			cmd_barrier(cb)
			pa := [8]u32{b.big, L.k_off, L.v_off, m.n_ctx, b.gdnh * 2, pos_add, 0, 0}
			cmd_dispatch(cb, c, b.attn, 2, n, 1, pa[:])
			cmd_barrier(cb)
			pf_gemm(m, cb, L.wo, 0, n, b.gdnh * 2, 4096, b.blk, QX_E)
		} else {
			pf_gemm(m, cb, L.qkvz, 0, n, b.mixh * 2, QX_E, b.big, 12288)
			pf_gemm(m, cb, L.ba, 0, n, b.mixh * 2, QX_E, b.ba, 64)
			pv := [8]u32{b.big, L.conv_w, L.conv_state, b.cv, n, 0, 0, 0}
			cmd_dispatch(cb, c, b.gdn_conv, 8192 / 256, 1, 1, pv[:])
			cmd_barrier(cb)
			pg := [12]u32{b.big, b.ba, b.cv, n, L.dt, L.ssm_a, L.ssm_norm, L.gdn_state, b.gdnh * 2, 0, 0, f32w(m.eps)}
			cmd_dispatch(cb, c, b.gdn, 32, 1, 1, pg[:])
			cmd_barrier(cb)
			pf_gemm(m, cb, L.ssm_out, 0, n, b.gdnh * 2, 4096, b.blk, QX_E)
		}
		ph := [4]u32{b.r, b.blk, b.lo + 256, QX_LO_LD}
		cmd_dispatch(cb, c, b.hc_post, QX_E / 256, n, 1, ph[:])
		cmd_barrier(cb)
		// MoE
		pf_mix(m, cb, n, L.hc_ffn_norm, L.hc_ffn_di, L.hc_ffn_up)
		cnt := b.cnt + u32(il) * 512
		pf_gemm(m, cb, L.router16, 0, n, b.mixh * 2, QX_E, b.rlog, QX_LO_LD)
		pr := [4]u32{b.rlog, QX_LO_LD, b.sel, cnt}
		cmd_dispatch(cb, c, b.router, n, 1, 1, pr[:])
		cmd_barrier(cb)
		pgt := [4]u32{b.mixh * 2, b.xg * 2, b.sel, cnt}
		cmd_dispatch(cb, c, b.gather, n, 1, 1, pgt[:])
		cmd_barrier(cb)
		if b.pull && b.n_stage > 0 {
			ltbl := u32(il) * QX_NE
			pa := [8]u32{cnt, b.src_tbl + ltbl, b.ptbl + ltbl, b.ring_tbl, u32(b.n_stage), b.jobs, 0, 0}
			cmd_dispatch(cb, c, b.pull_assign, 1, 1, 1, pa[:])
			cmd_barrier(cb)
			pc := [4]u32{b.src_tbl + ltbl, b.ring_tbl, b.jobs, u32(L.rec / 16)}
			cmd_dispatch(cb, c, b.pull_copy, 512, 1, 1, pc[:])
			cmd_barrier(cb)
		}
		pf_gemm(m, cb, L.sh_gu, 2, n, b.mixh * 2, QX_E, b.shh * 2, QX_FE)
		pf_gemm(m, cb, L.sh_down, 0, n, b.shh * 2, QX_FE, b.ysh, QX_E)
		if b.ring_n[il] > 0 {
			// transfer segment: this layer's staged experts into their ring slots
			tc := b.tcb[il]
			cmd_begin(c, tc, true)
			k := 0
			rec := L.rec
			for e in 0 ..< QX_NE {
				if pf_resident(m, il * QX_NE + e) || k >= b.ring_n[il] do continue
				slot := (b.ring_start[il] + k) % b.n_stage
				region := vk.BufferCopy{srcOffset = vk.DeviceSize(e * rec), dstOffset = vk.DeviceSize(b.ring_off[slot]), size = vk.DeviceSize(rec)}
				vk.CmdCopyBuffer(tc, m.store[il].buf, b.ring_buf[slot], 1, &region)
				k += 1
			}
			cmd_end(tc)
			split(b, segs, &cb, &nseg, b.tval + u64(il) + 1, c)
		}
		segs[len(segs) - 1].sig_c = b.cval + u64(il) + 1
		pf_gemm_exp(m, cb, il, true, n, b.xg * 2, QX_E, b.hg * 2, QX_FE)
		pf_gemm_exp(m, cb, il, false, n, b.hg * 2, QX_FE, b.yg, QX_E)
		// the ring slots are free once the expert GEMMs are done: end the segment here (it signals)
		split(b, segs, &cb, &nseg, 0, c)
		pc := [8]u32{b.yg, b.ysh, b.sel, cnt, b.r, b.lo + 256, QX_LO_LD, 0}
		cmd_dispatch(cb, c, b.combine, QX_E / 256, n, 1, pc[:])
		cmd_barrier(cb)
		if m.fw.loaded && il < m.n_layer {
			freeweights_apply(&m.fw, cb, c, il, b.r, QX_E, n * QX_HC)
		}
	}
	if b.nl == m.n_layer do qx_record_batch_head(m, cb, n, all_logits)
	region := vk.BufferCopy{srcOffset = vk.DeviceSize(b.cnt) * 4, dstOffset = vk.DeviceSize(b.io_cnt) * 4, size = vk.DeviceSize(m.n_moe * 512 * 4)}
	vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE, .SHADER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER, .COMPUTE_SHADER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	cmd_end(cb)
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
		cmd_barrier(cb)
		qx_record_head(m, cb)
	} else {
		pp := [5]u32{b.r, m.hc_head_norm, b.xn, b.xnh * 2, f32w(m.eps)}
		cmd_dispatch(cb, c, b.hc_pre, QX_HC, n, 1, pp[:])
		cmd_barrier(cb)
		pf_gemm(m, cb, m.hc_head_down, 1, n, b.xnh * 2, 8192, b.loh * 2, 256, 1.0 / QX_HC, 256)
		pf_gemm(m, cb, m.hc_head_up, 0, n, b.loh * 2, 256, b.gate, 8192)
		pm := [4]u32{b.xn, b.gate, b.mixh * 2, 0}
		cmd_dispatch(cb, c, b.hc_mix, QX_E / 256, n, 1, pm[:])
		cmd_barrier(cb)
		nv := u32(m.n_vocab)
		for r0: u32 = 0; r0 < n; r0 += QX_LM_ROWS {
			rows := min(QX_LM_ROWS, n - r0)
			pf_gemm(m, cb, m.output, 0, rows, b.mixh * 2 + r0 * QX_E, QX_E, b.lm, nv)
			region := vk.BufferCopy{srcOffset = vk.DeviceSize(b.lm) * 4, dstOffset = vk.DeviceSize(r0) * vk.DeviceSize(nv) * 4, size = vk.DeviceSize(rows) * vk.DeviceSize(nv) * 4}
			vk.CmdCopyBuffer(cb, m.acts.buf, b.all_out.buf, 1, &region)
			cmd_barrier(cb)
		}
	}
}

// Prefill `toks` at m.pos. Returns the last token's logits, or (all_logits) every token's logits, row-major.
qx_prefill :: proc(m: ^QxModel, toks: []i32, all_logits := false) -> []f32 {
	b := &m.pf
	ctx := m.ctx
	assert(int(m.pos) + len(toks) <= int(m.n_ctx), "prompt exceeds the context")
	nv := m.n_vocab
	if all_logits && b.all_out.buf == 0 do b.all_out = buffer_create(ctx, int(b.ub) * nv * 4, .Host)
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
		if prof.enabled && os.get_env("GOJO_PROF_PF", context.temp_allocator) != "" do qx_prof_report(m)
	}
	if prof.enabled do qx_record_step(m, m.step_cb[max(m.prof_t, 1)], max(m.prof_t, 1))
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
	if v := os.get_env("GOJO_PF_MIN", context.temp_allocator); v != "" do QX_PF_MIN = atoi(v)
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
