package gojo_core

// `gojo quant-test`: GPU-vs-CPU exactness and bandwidth microbenchmarks for shaders/gptq_mv.comp and
// shaders/nanoquant_mv.comp.  Weights are random blobs in the quant_ext.odin layout; the reference is quant_ext.odin's
// qx_*_ref_mv (f32 weights, f64 accumulation).  Exits 1 when any case exceeds QT_TOL.

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import vk "vendor:vulkan"

QT_TOL :: 1e-4

@(private = "file")
Rng :: struct {s: u64}

@(private = "file")
rng_u32 :: proc(r: ^Rng) -> u32 {
	r.s ~= r.s << 13
	r.s ~= r.s >> 7
	r.s ~= r.s << 17
	return u32(r.s >> 16)
}

@(private = "file")
rng_f :: proc(r: ^Rng, lo, hi: f32) -> f32 {return lo + (hi - lo) * (f32(rng_u32(r)) / 4294967296.0)}

@(private = "file")
QT :: struct {
	ctx:            ^VkCtx,
	p_gptq, p_nq:   Pipeline,
	cb:             vk.CommandBuffer,
	fails:          int,
}

@(private = "file")
Case :: struct {
	blob:     []u8,
	type:     GGML_Type,
	K, N, R:  int,
}

@(private = "file")
make_gptq :: proc(r: ^Rng, K, N, G: int, desc_act, sym, f32_scales, zp1: bool) -> Case {
	s := GPTQ_Src{K = K, N = N, G = G, sym = sym, scales_f32 = f32_scales, zp1 = zp1}
	s.qweight = make([]u32, K / 8 * N)
	for &v in s.qweight do v = rng_u32(r)
	ng := K / G
	if !sym {
		s.qzeros = make([]u32, ng * N / 8)
		for &v in s.qzeros do v = rng_u32(r)
	}
	s.scales = make([]f32, ng * N)
	for &v in s.scales do v = rng_f(r, 0.002, 0.012)
	if desc_act {
		// act-order: channels are visited in a permuted order, so group(k) = position(k) / G
		perm := make([]i32, K)
		for i in 0 ..< K do perm[i] = i32(i)
		for i := K - 1; i > 0; i -= 1 {
			j := int(rng_u32(r)) % (i + 1)
			perm[i], perm[j] = perm[j], perm[i]
		}
		s.gidx = make([]i32, K)
		for k in 0 ..< K do s.gidx[k] = perm[k] / i32(G)
		delete(perm)
	}
	b := qx_gptq_pack(s)
	delete(s.qweight); delete(s.qzeros); delete(s.scales); delete(s.gidx)
	return {blob = b, type = .GPTQ_4, K = K, N = N}
}

@(private = "file")
make_nq :: proc(r: ^Rng, K, N, R: int, mid: bool) -> Case {
	s := NQ_Src{K = K, N = N, R = R}
	s.V = make([]u32, R * ((K + 31) / 32))
	for &v in s.V do v = rng_u32(r) // random padding bits too: the shader must ignore them
	s.U = make([]u32, N * ((R + 31) / 32))
	for &v in s.U do v = rng_u32(r)
	s.pre = make([]f32, K)
	for &v in s.pre do v = rng_f(r, 0.5, 1.5)
	if mid {
		s.mid = make([]f32, R)
		for &v in s.mid do v = rng_f(r, 0.5, 1.5)
	}
	// scale s_post so that the output has unit-order magnitude (x ~ U(-1,1), E[pre^2] = E[mid^2] = 13/12)
	amp := f32(1.0 / math.sqrt(f64(R) * f64(K) * 0.391))
	s.post = make([]f32, N)
	for &v in s.post do v = rng_f(r, 0.6, 1.4) * amp
	b := qx_nq_pack(s)
	delete(s.V); delete(s.U); delete(s.pre); delete(s.mid); delete(s.post)
	return {blob = b, type = .NANOQUANT, K = K, N = N, R = R}
}

@(private = "file")
Rig :: struct {
	wb, ab, dummy: Buffer,
	stride:        int, // bytes between blob copies
	copies:        int,
	x_off, y_off, t_off: u32,
	M:             int,
}

@(private = "file")
rig_make :: proc(t: ^QT, c: Case, M, copies: int) -> (g: Rig) {
	ctx := t.ctx
	g.M, g.copies = M, copies
	g.stride = align_up(len(c.blob), 256)
	g.wb = buffer_create(ctx, g.stride * copies, .Device, bda = true)
	up: Uploader
	uploader_init(ctx, &up, 64 << 20)
	for i in 0 ..< copies {
		dst := uploader_alloc(ctx, &up, &g.wb, i * g.stride, len(c.blob))
		copy(dst, c.blob)
	}
	uploader_destroy(ctx, &up)
	g.x_off = 0
	g.y_off = u32(align_up(M * c.K, 64))
	g.t_off = g.y_off + u32(align_up(M * c.N, 64))
	g.ab = buffer_create(ctx, int(g.t_off + u32(align_up(M * max(c.R, 1) * QX_KSPLIT_MAX, 64))) * 4, .Host)
	g.dummy = buffer_create(ctx, 256, .Device)
	vk_bind_buffers(ctx, {&g.wb, &g.ab, &g.dummy, &g.dummy, &g.dummy})
	return
}

@(private = "file")
rig_free :: proc(t: ^QT, g: ^Rig) {
	buffer_destroy(t.ctx, &g.wb)
	buffer_destroy(t.ctx, &g.ab)
	buffer_destroy(t.ctx, &g.dummy)
}

@(private = "file")
run_once :: proc(t: ^QT, g: ^Rig, c: Case, mode: u32, scale: f32) {
	cmd_begin(t.ctx, t.cb, true)
	qx_dispatch(t.ctx, t.cb, t.p_gptq, t.p_nq, c.type, buffer_address(t.ctx, g.wb), u32(c.N), u32(c.K), u32(c.R),
		g.x_off, g.y_off, g.t_off, u32(g.M), mode, scale)
	cmd_end(t.cb)
	submit_wait(t.ctx, t.cb)
}

// average GPU time of one matvec (all its dispatches + barriers) in us over `iters` back-to-back runs;
// `rotate` walks the blob copies (working set >> last-level cache), otherwise copy 0 is re-read from cache
@(private = "file")
time_us :: proc(t: ^QT, g: ^Rig, c: Case, iters: int, rotate: bool) -> f64 {
	base := buffer_address(t.ctx, g.wb)
	rec :: proc(t: ^QT, g: ^Rig, c: Case, base: u64, n: int, rotate: bool) {
		cmd_begin(t.ctx, t.cb, true)
		vk.CmdResetQueryPool(t.cb, t.ctx.query_pool, 0, 2)
		vk.CmdWriteTimestamp(t.cb, {.TOP_OF_PIPE}, t.ctx.query_pool, 0)
		for i in 0 ..< n {
			addr := base + u64((rotate ? i % g.copies : 0) * g.stride)
			qx_dispatch(t.ctx, t.cb, t.p_gptq, t.p_nq, c.type, addr, u32(c.N), u32(c.K), u32(c.R), g.x_off, g.y_off, g.t_off, u32(g.M), 0, 1)
		}
		vk.CmdWriteTimestamp(t.cb, {.BOTTOM_OF_PIPE}, t.ctx.query_pool, 1)
		cmd_end(t.cb)
		submit_wait(t.ctx, t.cb)
	}
	rec(t, g, c, base, max(g.copies, 64), rotate) // warm-up: touches every copy once, lets the clocks ramp
	rec(t, g, c, base, iters, rotate)
	ts: [2]u64
	res := vk.GetQueryPoolResults(t.ctx.device, t.ctx.query_pool, 0, 2, size_of(ts), &ts[0], 8, {._64, .WAIT})
	assert(res == .SUCCESS)
	return f64(ts[1] - ts[0]) * t.ctx.timestamp_ns / 1e3 / f64(iters)
}

@(private = "file")
check_case :: proc(t: ^QT, c: Case, label: string, M: int, r: ^Rng) {
	g := rig_make(t, c, M, 1)
	defer rig_free(t, &g)
	x := slice.reinterpret([]f32, g.ab.mapped[:int(g.y_off) * 4])
	for i in 0 ..< M * c.K do x[i] = rng_f(r, -1, 1)
	y := slice.reinterpret([]f32, g.ab.mapped[int(g.y_off) * 4:int(g.t_off) * 4])
	ref := make([]f32, c.N)
	defer delete(ref)
	for &v in y do v = 0

	run_once(t, &g, c, 0, 1)
	max_diff, max_ref: f32
	for tk in 0 ..< M {
		xr := x[tk * c.K:(tk + 1) * c.K]
		if c.type == .GPTQ_4 do qx_gptq_ref_mv(c.blob, xr, ref)
		else do qx_nq_ref_mv(c.blob, xr, ref)
		for n in 0 ..< c.N {
			max_diff = max(max_diff, abs(y[tk * c.N + n] - ref[n]))
			max_ref = max(max_ref, abs(ref[n]))
		}
	}
	// accumulate mode (2) with a scale: y += 0.5 * W x  =>  1.5 * ref
	run_once(t, &g, c, 2, 0.5)
	max_diff_acc: f32
	for tk in 0 ..< M {
		xr := x[tk * c.K:(tk + 1) * c.K]
		if c.type == .GPTQ_4 do qx_gptq_ref_mv(c.blob, xr, ref)
		else do qx_nq_ref_mv(c.blob, xr, ref)
		for n in 0 ..< c.N do max_diff_acc = max(max_diff_acc, abs(y[tk * c.N + n] - 1.5 * ref[n]))
	}
	ok := max_diff < QT_TOL && max_diff_acc < QT_TOL
	if !ok do t.fails += 1
	fmt.printfln("exact %-5s %-46s M=%d: max_diff=%.3e acc_diff=%.3e max|ref|=%.2f %s",
		c.type == .GPTQ_4 ? "gptq" : "nq", label, M, max_diff, max_diff_acc, max_ref, ok ? "OK" : "FAIL")
}

@(private = "file")
bench_case :: proc(t: ^QT, c: Case, label: string, r: ^Rng) {
	copies := clamp((384 << 20) / align_up(len(c.blob), 256), 2, 1024)
	g := rig_make(t, c, 1, copies)
	defer rig_free(t, &g)
	x := slice.reinterpret([]f32, g.ab.mapped[:c.K * 4])
	for i in 0 ..< c.K do x[i] = rng_f(r, -1, 1)
	warm := time_us(t, &g, c, 400, false)
	cold := time_us(t, &g, c, 400, true)
	gbs :: proc(bytes: int, us: f64) -> f64 {return f64(bytes) / us / 1e3}
	extra := ""
	if c.type == .NANOQUANT do extra = fmt.tprintf(" r=%d bpw=%.3f", c.R, qx_nq_bpw(c.K, c.N, c.R))
	fmt.printfln("bench %-5s %-40s%s blob=%.2f MiB (%d copies, %.0f MiB): cold %7.2f us %7.1f GB/s | warm %7.2f us %7.1f GB/s",
		c.type == .GPTQ_4 ? "gptq" : "nq", label, extra, f64(len(c.blob)) / (1 << 20), copies,
		f64(copies * g.stride) / (1 << 20), cold, gbs(len(c.blob), cold), warm, gbs(len(c.blob), warm))
}

cmd_quant_test :: proc(ctx: ^VkCtx) {
	t := QT{ctx = ctx}
	if v := os.get_env("GOJO_QX_STAGE", context.temp_allocator); v != "" do qx_dbg_stage = atoi(v)
	t.p_gptq = pipeline_create(ctx, "gptq_mv", SPV_GPTQ_MV)
	t.p_nq = pipeline_create(ctx, "nanoquant_mv", SPV_NQ_MV)
	t.cb = cmd_alloc(ctx)
	r := Rng{0x9E3779B97F4A7C15}
	fmt.printfln("quant-test on %s (subgroup %d), tolerance max_diff < %.0e", ctx.device_name, ctx.subgroup_size, QT_TOL)

	// ---- exactness
	GE :: struct {K, N, G: int, desc, sym, f32s, zp1: bool, M: int}
	gcases := [?]GE{
		{4096, 4096, 128, false, false, false, true, 1},
		{4096, 4096, 128, true, false, false, true, 1},
		{11008, 4096, 128, false, false, false, true, 2},
		{11008, 4096, 128, true, false, false, true, 2},
		{4096, 11008, 128, false, false, false, true, 1},
		{4096, 11008, 128, true, false, false, true, 1},
		{4096, 2048, 64, false, false, false, true, 3},
		{4096, 2048, 32, true, false, false, true, 3},
		{2048, 4104, 64, false, true, true, true, 2}, // symmetric, f32 scales, N not a multiple of 64
		{2048, 4104, 32, true, false, true, false, 2}, // GPTQ v2 zeros (no +1), f32 scales, desc_act
		{12288, 1024, 4096, false, false, false, true, 1}, // 3 groups spanning chunk boundaries
	}
	for gc in gcases {
		c := make_gptq(&r, gc.K, gc.N, gc.G, gc.desc, gc.sym, gc.f32s, gc.zp1)
		check_case(&t, c, fmt.tprintf("%dx%d G=%d desc_act=%v sym=%v f32s=%v zp1=%v", gc.K, gc.N, gc.G, gc.desc, gc.sym, gc.f32s, gc.zp1), gc.M, &r)
		delete(c.blob)
	}
	NE :: struct {K, N, R: int, mid: bool, M: int}
	ncases := [?]NE{
		{4096, 4096, 128, true, 1}, {4096, 4096, 256, true, 1}, {4096, 4096, 384, true, 1}, {4096, 4096, 512, true, 1},
		{4096, 4096, 1024, true, 1}, {4096, 4096, 1536, true, 1}, // 0.5 / 0.75 bpw
		{11008, 4096, 512, true, 2}, {4096, 11008, 512, true, 2},
		{11008, 4096, 1536, true, 1}, {4096, 11008, 2048, true, 1}, // 0.51 / 0.69 bpw
		{4090, 1000, 160, false, 3}, // K, r not multiples of 32 / 128: scalar path, no s_mid
		{2048, 300, 96, true, 2},
	}
	for nc in ncases {
		c := make_nq(&r, nc.K, nc.N, nc.R, nc.mid)
		check_case(&t, c, fmt.tprintf("%dx%d r=%d bpw=%.3f mid=%v", nc.K, nc.N, nc.R, qx_nq_bpw(nc.K, nc.N, nc.R), nc.mid), nc.M, &r)
		delete(c.blob)
	}

	// ---- throughput (K x N: down_proj 11008 -> 4096, up_proj 4096 -> 11008, attention 4096 -> 4096)
	fmt.println("--- throughput, M=1, GPU timestamps, incl. the barrier between dispatches ---")
	shapes := [?][2]int{{4096, 4096}, {4096, 11008}, {11008, 4096}}
	for sh in shapes {
		for desc in ([?]bool{false, true}) {
			c := make_gptq(&r, sh[0], sh[1], 128, desc, false, false, true)
			bench_case(&t, c, fmt.tprintf("K=%d N=%d G=128 desc_act=%v", sh[0], sh[1], desc), &r)
			delete(c.blob)
		}
	}
	for sh in shapes {
		for rank in ([?]int{128, 256, 512, 1024, 1536}) {
			c := make_nq(&r, sh[0], sh[1], rank, true)
			bench_case(&t, c, fmt.tprintf("K=%d N=%d", sh[0], sh[1]), &r)
			delete(c.blob)
		}
	}
	if t.fails > 0 {
		fmt.printfln("quant-test: %d case(s) FAILED", t.fails)
		os.exit(1)
	}
	fmt.println("quant-test: all cases OK")
}
