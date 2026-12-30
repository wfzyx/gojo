package gojo_core

// `gojo quant-test` Elastic section: Vulkan EQ1..EQ8 + RHT256 matmul / embedding gather vs an exact f64 CPU reference decoded straight
// from the GGUF block format (eq_ref_block: no shared code with the shaders), M = 1, 5, 16, 64, with row scales; bitplane slicing
// (EQ4 -> EQ3 -> EQ2 -> EQ1, EQ8 -> EQ6 -> EQ4, ...) against the CPU reference and bit-for-bit against a natively encoded lower tier.

import "core:fmt"
import "core:math"
import "core:slice"
import vk "vendor:vulkan"

EQT_TOL :: 5e-6 // max |y - ref| / max |ref|

@(private = "file")
Rng :: struct {s: u64}

@(private = "file")
rnd :: proc(r: ^Rng) -> u32 {
	r.s ~= r.s << 13
	r.s ~= r.s >> 7
	r.s ~= r.s << 17
	return u32(r.s >> 16)
}

@(private = "file")
rndf :: proc(r: ^Rng, lo, hi: f32) -> f32 {return lo + (hi - lo) * (f32(rnd(r)) / 4294967296.0)}

@(private = "file")
EQT :: struct {
	ctx:    ^VkCtx,
	gc:     GemmCtx,
	cb:     vk.CommandBuffer,
	dummy:  Buffer,
	params: Buffer,
	fails:  int,
	worst:  f64,
}

@(private = "file")
EQ_TYPES := [8]GGML_Type{.Elastic1, .Elastic2, .Elastic3, .Elastic4, .Elastic5, .Elastic6, .Elastic7, .Elastic8}
@(private = "file")
EQ_BYTES := [8]int{35, 68, 101, 134, 169, 202, 235, 268}

// random GGUF blocks of EQ`bits` (valid UE4M3 scale / relative scale bytes), rows x K
@(private = "file")
eq_blob :: proc(r: ^Rng, bits, rows, K: int) -> []u8 {
	sb := EQ_BYTES[bits - 1]
	nblk := rows * K / 256
	blob := make([]u8, nblk * sb)
	for &v in blob do v = u8(rnd(r))
	for b in 0 ..< nblk {
		blk := blob[b * sb:][:sb]
		blk[0] = u8((3 + rnd(r) % 8) << 3 | rnd(r) % 8) // scale 2^-4 .. 2^3 (never the NaN code)
		if bits > 4 do blk[134] = u8((2 + rnd(r) % 8) << 3 | rnd(r) % 8)
	}
	return blob
}

@(private = "file")
eq_tensor :: proc(blob: []u8, bits, rows, K: int) -> GGUF_Tensor {
	return GGUF_Tensor{name = "eq-test.weight", dims = {u64(K), u64(rows), 1, 1}, n_dims = 2, type = EQ_TYPES[bits - 1], data = blob, dual = true}
}

// upload a tensor's resident form (sliced to `n` planes) with row factors `fac` (before the slice exponent)
@(private = "file")
eq_upload :: proc(t: ^EQT, tn: ^GGUF_Tensor, n: int, fac: []f32) -> (wb: Buffer, W: GenMat, pl: ElasticPlan) {
	ctx := t.ctx
	pl = elastic_plan_bits(tn, n)
	wb = buffer_create(ctx, pl.total, .Device, bda = true)
	up: Uploader
	uploader_init(ctx, &up, 64 << 20)
	d := uploader_alloc(ctx, &up, &wb, 0, pl.nblk * pl.bb)
	elastic_repack_blocks(tn, pl, 0, pl.nblk, d)
	f2 := make([]f32, pl.rows)
	defer delete(f2)
	for i in 0 ..< pl.rows do f2[i] = fac[i] * f32(math.pow(2.0, f64(pl.exp)))
	copy(uploader_alloc(ctx, &up, &wb, pl.fac_off, pl.rows * 4), slice.to_bytes(f2))
	uploader_destroy(ctx, &up)
	W = elastic_genmat(tn, pl, buffer_address(ctx, wb))
	return
}

// run Y = X W^T on the GPU (x, y in a host-visible act buffer)
@(private = "file")
eq_run :: proc(t: ^EQT, Ws: []GenMat, x: []f32, M, K: int) -> [][]f32 {
	ctx := t.ctx
	ys := make([][]f32, len(Ws))
	yoff := align_up(M * K, 64)
	tot := yoff
	for W in Ws do tot += align_up(M * int(W.N), 64)
	ab := buffer_create(ctx, tot * 4, .Host)
	defer buffer_destroy(ctx, &ab)
	copy(slice.reinterpret([]f32, ab.mapped[:M * K * 4]), x)
	vk_bind_buffers(ctx, {&t.dummy, &ab, &t.dummy, &t.params, &t.dummy})
	cmd_begin(ctx, t.cb, true)
	o := yoff
	for W in Ws {
		gemm_mat_prep(&t.gc, t.cb, W, 0, 0, 0, 0, u32(M))
		gemm_mat(&t.gc, t.cb, W, 0, 0, 0, 0, u32(o), u32(M))
		o += align_up(M * int(W.N), 64)
	}
	cmd_end(t.cb)
	submit_wait(ctx, t.cb)
	o = yoff
	for W, i in Ws {
		ys[i] = make([]f32, M * int(W.N))
		copy(ys[i], slice.reinterpret([]f32, ab.mapped[o * 4:][:M * int(W.N) * 4]))
		o += align_up(M * int(W.N), 64)
	}
	return ys
}

// exact f64 reference: y[m][r] = fac[r] sum_j w[r][j] (R x[m])[j], w decoded from the GGUF blocks sliced to (tp0, tp1) planes
@(private = "file")
eq_ref :: proc(tn: ^GGUF_Tensor, pl: ElasticPlan, fac: []f32, x: []f32, M: int) -> []f64 {
	K, N := pl.K, pl.rows
	nb := K / 256
	sb := EQ_BYTES[pl.p0 + pl.p1 - 1]
	w := make([]f64, N * K)
	defer delete(w)
	for r in 0 ..< N do for b in 0 ..< nb {
		eq_ref_block(tn.data[(r * nb + b) * sb:][:sb], pl.p0, pl.p1, pl.tp0, pl.tp1, w[r * K + b * 256:][:256])
	}
	y := make([]f64, M * N)
	xr := make([]f64, K)
	defer delete(xr)
	for m in 0 ..< M {
		for i in 0 ..< K do xr[i] = f64(x[m * K + i])
		for b in 0 ..< nb do eq_ref_rht(xr[b * 256:][:256])
		for r in 0 ..< N {
			s: f64
			for j in 0 ..< K do s += w[r * K + j] * xr[j]
			y[m * N + r] = s * f64(fac[r])
		}
	}
	return y
}

@(private = "file")
eq_cmp :: proc(t: ^EQT, label: string, y: []f32, ref: []f64) {
	mx, err := 0.0, 0.0
	for i in 0 ..< len(ref) {
		mx = max(mx, abs(ref[i]))
		err = max(err, abs(f64(y[i]) - ref[i]))
	}
	rel := err / max(mx, 1e-30)
	t.worst = max(t.worst, rel)
	ok := rel < EQT_TOL && !math.is_nan(rel)
	if !ok do t.fails += 1
	fmt.printfln("  %-46s max|ref| %9.3e  max|diff| %9.3e  rel %9.3e  %s", label, mx, err, rel, ok ? "OK" : "FAIL")
}

@(private = "file")
eq_case :: proc(t: ^EQT, r: ^Rng, bits, n, K, N, M: int) {
	blob := eq_blob(r, bits, N, K)
	defer delete(blob)
	tn := eq_tensor(blob, bits, N, K)
	fac := make([]f32, N)
	defer delete(fac)
	for &f in fac do f = rndf(r, 0.25, 2)
	x := make([]f32, M * K)
	defer delete(x)
	for &v in x do v = rndf(r, -1, 1)
	wb, W, pl := eq_upload(t, &tn, n, fac)
	defer buffer_destroy(t.ctx, &wb)
	ys := eq_run(t, {W}, x, M, K)
	defer {for y in ys do delete(y); delete(ys)}
	ref := eq_ref(&tn, pl, fac, x, M)
	defer delete(ref)
	label := n == bits ? fmt.tprintf("EQ%d K=%d N=%d M=%d", bits, K, N, M) : fmt.tprintf("EQ%d sliced to %d planes K=%d N=%d M=%d", bits, n, K, N, M)
	eq_cmp(t, label, ys[0], ref)
}

// natively encoded EQ`n` block (n <= 4 planes of bank 0, or EQ(4 + q) from an EQ8) from a higher tier's block: same planes / init
// states, the scale carrying 2^(p0 - n) for a bank-0 slice (UE4M3 exponent + d, exact for the exponents the test uses)
@(private = "file")
eq_native_lower :: proc(src: []u8, bits, n: int) -> []u8 {
	sb := EQ_BYTES[bits - 1]
	nb := len(src) / sb
	p0 := min(bits, 4)
	dst_sb := EQ_BYTES[n - 1]
	dst := make([]u8, nb * dst_sb)
	ib0 := (10 * p0 + 7) / 8
	for b in 0 ..< nb {
		s := src[b * sb:][:sb]
		d := dst[b * dst_sb:][:dst_sb]
		if n <= 4 {
			ibn := (10 * n + 7) / 8
			d[0] = s[0] + u8((p0 - n) << 3) // x 2^(p0 - n)
			copy(d[1:1 + ibn], s[1:1 + ibn])
			if (10 * n) % 8 != 0 do d[ibn] &= u8((1 << u32((10 * n) % 8)) - 1) // clear the padding bits
			copy(d[1 + ibn:][:32 * n], s[1 + ib0:][:32 * n])
		} else { // keep bank 0, bank 1 keeps its first n - 4 planes
			q, nq := bits - 4, n - 4
			copy(d[:1 + ib0 + 32 * 4], s[:1 + ib0 + 32 * 4])
			o := 1 + ib0 + 128
			d[o] = s[o] // relative scale
			ibq, ibnq := (10 * q + 7) / 8, (10 * nq + 7) / 8
			copy(d[o + 1:][:ibnq], s[o + 1:][:ibnq])
			if (10 * nq) % 8 != 0 do d[o + ibnq] &= u8((1 << u32((10 * nq) % 8)) - 1)
			copy(d[o + 1 + ibnq:][:32 * nq], s[o + 1 + ibq:][:32 * nq])
		}
	}
	return dst
}

// slicing: GPU(EQ`bits` sliced to n planes) must equal GPU(native EQ n encoded from the same planes) bit for bit and the CPU reference
@(private = "file")
eq_slice_case :: proc(t: ^EQT, r: ^Rng, bits, n, K, N, M: int) {
	blob := eq_blob(r, bits, N, K)
	defer delete(blob)
	nat := eq_native_lower(blob, bits, n)
	defer delete(nat)
	tn := eq_tensor(blob, bits, N, K)
	tl := eq_tensor(nat, n, N, K)
	fac := make([]f32, N)
	defer delete(fac)
	for &f in fac do f = rndf(r, 0.25, 2)
	x := make([]f32, M * K)
	defer delete(x)
	for &v in x do v = rndf(r, -1, 1)
	wb1, W1, pl1 := eq_upload(t, &tn, n, fac)
	defer buffer_destroy(t.ctx, &wb1)
	wb2, W2, pl2 := eq_upload(t, &tl, n, fac)
	defer buffer_destroy(t.ctx, &wb2)
	// repacked bytes: identical but for the scale byte (the slice keeps S and moves 2^(p0 - n) into the row factors)
	d1 := make([]u8, pl1.nblk * pl1.bb)
	d2 := make([]u8, pl2.nblk * pl2.bb)
	defer {delete(d1); delete(d2)}
	elastic_repack_blocks(&tn, pl1, 0, pl1.nblk, d1)
	elastic_repack_blocks(&tl, pl2, 0, pl2.nblk, d2)
	bytes_ok := pl1.bb == pl2.bb
	if bytes_ok do for b in 0 ..< pl1.nblk do for i in 0 ..< pl1.bb {
		if i != 4 && d1[b * pl1.bb + i] != d2[b * pl1.bb + i] do bytes_ok = false
	}
	ys := eq_run(t, {W1, W2}, x, M, K)
	defer {for y in ys do delete(y); delete(ys)}
	ref := eq_ref(&tn, pl1, fac, x, M)
	defer delete(ref)
	label := fmt.tprintf("EQ%d -> EQ%d slice K=%d N=%d M=%d", bits, n, K, N, M)
	eq_cmp(t, label, ys[0], ref)
	exact := true
	for i in 0 ..< len(ys[0]) do if ys[0][i] != ys[1][i] do exact = false
	ok := exact && bytes_ok
	if !ok do t.fails += 1
	fmt.printfln("  %-46s vs native EQ%d: outputs bit-identical %v, repacked planes / states identical %v  %s", "", n, exact, bytes_ok, ok ? "OK" : "FAIL")
}

// Q / gate share one RHT256 (second gemm_mat reuses the first's rotation); a later recording with a new X must rotate again
@(private = "file")
eq_share_case :: proc(t: ^EQT, r: ^Rng) {
	K, N, M := 1536, 96, 4 // M = 4: one 4-token tile a matmul
	b1, b2 := 2, 4
	bl1, bl2 := eq_blob(r, b1, N, K), eq_blob(r, b2, N, K)
	defer {delete(bl1); delete(bl2)}
	t1, t2 := eq_tensor(bl1, b1, N, K), eq_tensor(bl2, b2, N, K)
	f1, f2 := make([]f32, N), make([]f32, N)
	defer {delete(f1); delete(f2)}
	for i in 0 ..< N {f1[i] = rndf(r, 0.5, 1.5); f2[i] = rndf(r, 0.5, 1.5)}
	wb1, W1, p1 := eq_upload(t, &t1, b1, f1)
	defer buffer_destroy(t.ctx, &wb1)
	wb2, W2, p2 := eq_upload(t, &t2, b2, f2)
	defer buffer_destroy(t.ctx, &wb2)
	for round in 0 ..< 2 {
		x := make([]f32, M * K)
		defer delete(x)
		for &v in x do v = rndf(r, -1, 1)
		before := t.ctx.n_dispatch
		ys := eq_run(t, {W1, W2, W1}, x, M, K)
		defer {for y in ys do delete(y); delete(ys)}
		// 3 matmuls, 1 RHT256: 1 rotation + 3 matmul dispatches
		disp := t.ctx.n_dispatch - before - 1 // - the cmd_begin
		r1, r2 := eq_ref(&t1, p1, f1, x, M), eq_ref(&t2, p2, f2, x, M)
		defer {delete(r1); delete(r2)}
		eq_cmp(t, fmt.tprintf("shared RHT256 round %d: EQ2 (Q)", round), ys[0], r1)
		eq_cmp(t, "shared RHT256: EQ4 (gate)", ys[1], r2)
		eq_cmp(t, "shared RHT256: EQ2 (up)", ys[2], r1)
		ok := disp == 4
		if !ok do t.fails += 1
		fmt.printfln("  %-46s %d dispatches for 3 matmuls on one X (1 RHT256 + 3 matmuls = 4)  %s", "", disp, ok ? "OK" : "FAIL")
	}
}

// token gather: row t of W = R^T w'_t, so gather[t] . x == (W' R x)[t] (the matmul row t) for a random x
@(private = "file")
eq_embed_case :: proc(t: ^EQT, r: ^Rng, bits, K, N: int) {
	blob := eq_blob(r, bits, N, K)
	defer delete(blob)
	tn := eq_tensor(blob, bits, N, K)
	fac := make([]f32, N)
	defer delete(fac)
	for &f in fac do f = rndf(r, 0.25, 2)
	wb, W, pl := eq_upload(t, &tn, bits, fac)
	defer buffer_destroy(t.ctx, &wb)
	M := 7
	x := make([]f32, K)
	defer delete(x)
	for &v in x do v = rndf(r, -1, 1)
	ref := eq_ref(&tn, pl, fac, x, 1)
	defer delete(ref)
	ab := buffer_create(t.ctx, (K * (M + 1) + 64) * 4, .Host)
	defer buffer_destroy(t.ctx, &ab)
	pw := ([^]u32)(t.params.mapped)
	pt := ([^]i32)(&pw[4])
	toks := [7]i32{0, i32(N - 1), 3, i32(N / 2), 17, 1, i32(N - 2)}
	for tk, i in toks do pt[i] = tk
	vk_bind_buffers(t.ctx, {&t.dummy, &ab, &t.dummy, &t.params, &t.dummy})
	cmd_begin(t.ctx, t.cb, true)
	gemm_elastic_embed(&t.gc, t.cb, W, 0, u32(M), 0, 1.0)
	cmd_end(t.cb)
	submit_wait(t.ctx, t.cb)
	emb := slice.reinterpret([]f32, ab.mapped[:M * K * 4])
	mx, err := 0.0, 0.0
	for i in 0 ..< M {
		// (R^T w') . x = w' . (R x) = the matmul row of the same token
		s: f64
		for j in 0 ..< K do s += f64(emb[i * K + j]) * f64(x[j])
		mx = max(mx, abs(ref[toks[i]]))
		err = max(err, abs(s - ref[toks[i]]))
	}
	rel := err / max(mx, 1e-30)
	t.worst = max(t.worst, rel)
	ok := rel < 5 * EQT_TOL && !math.is_nan(rel)
	if !ok do t.fails += 1
	fmt.printfln("  %-46s gather . x vs matmul row  max|diff| %9.3e  rel %9.3e  %s", fmt.tprintf("EQ%d embedding gather K=%d (%d tokens)", bits, K, M), err, rel, ok ? "OK" : "FAIL")
}

// --eq-vram-fit planner: fits the budget, only ever steps the tensors with the most planes down (largest first), reports "does not fit"
@(private = "file")
eq_fit_case :: proc(t: ^EQT) {
	saved := eq_policy
	defer {delete(eq_policy.caps); eq_policy = saved}
	eq_policy = {}
	mk :: proc(name: string, bits, K, rows: int) -> GGUF_Tensor {
		ty := EQ_TYPES[bits - 1]
		return GGUF_Tensor{name = name, dims = {u64(K), u64(rows), 1, 1}, n_dims = 2, type = ty, dual = true}
	}
	tn := [?]GGUF_Tensor{mk("a", 8, 4096, 4096), mk("b", 6, 4096, 4096), mk("c", 5, 4096, 1024), mk("d", 4, 4096, 11008), mk("e", 4, 4096, 4096), mk("f", 3, 4096, 4096), mk("g", 2, 4096, 11008)}
	ts: [len(tn)]^GGUF_Tensor
	for i in 0 ..< len(tn) do ts[i] = &tn[i]
	total :: proc(ts: []^GGUF_Tensor) -> int {
		n := 0
		for x in ts do n += elastic_plan(x).total
		return n
	}
	full := total(ts[:])
	other := 1 << 20
	ok := elastic_fit(ts[:], other, full + other) && len(eq_policy.caps) == 0 // already fits: nothing sliced
	budget := (full * 3) / 4
	fit := elastic_fit(ts[:], other, budget + other)
	kmax, lvl_ok := 0, true
	for x in ts do kmax = max(kmax, elastic_target_bits(x))
	orig := [?]int{8, 6, 5, 4, 4, 3, 2}
	for x, i in ts do if elastic_target_bits(x) != orig[i] && elastic_target_bits(x) < kmax - 1 do lvl_ok = false // reduced tensors sit within one plane of the top level
	ok = ok && fit && total(ts[:]) <= budget && lvl_ok && elastic_target_bits(ts[0]) < 8 && elastic_target_bits(ts[6]) == 2
	nofit := !elastic_fit(ts[:], other, 1 << 20)
	all1 := true
	for x in ts do if elastic_target_bits(x) != 1 do all1 = false
	ok = ok && nofit && all1
	if !ok do t.fails += 1
	fmt.printfln("  eq-vram-fit planner: 75%% budget -> weights %.0f -> %.0f MiB, planes cascade from the top, impossible budget -> EQ1 everywhere + 'does not fit'  %s",
		f64(full) / (1 << 20), f64(budget) / (1 << 20), ok ? "OK" : "FAIL")
}

elastic_quant_test :: proc(ctx: ^VkCtx) -> int {
	fmt.println("--- Magnitude Elastic EQ1..EQ8 + RHT256 (Vulkan vs exact f64 CPU reference) ---")
	t := EQT{ctx = ctx}
	gemm_init(&t.gc, ctx, want_q4k = false, want_elastic = true)
	t.cb = cmd_alloc(ctx)
	t.dummy = buffer_create(ctx, 256, .Device)
	t.params = buffer_create(ctx, 256, .Host)
	defer {buffer_destroy(ctx, &t.dummy); buffer_destroy(ctx, &t.params)}
	r := Rng{0xD1B54A32D192ED03}
	for bits in 1 ..= 8 {
		for M in ([?]int{1, 5, 16, 64}) do eq_case(&t, &r, bits, bits, 1280, 136, M)
	}
	for sh in ([?][2]int{{6656, 260}, {4096, 4098}, {256, 33}}) do for bits in ([?]int{2, 5, 8}) {
		for M in ([?]int{1, 16}) do eq_case(&t, &r, bits, bits, sh[0], sh[1], M)
	}
	fmt.println("  -- bitplane slicing (--eq-max-bits / --eq-vram-fit) --")
	for n in ([?]int{3, 2, 1}) do for M in ([?]int{1, 16}) do eq_slice_case(&t, &r, 4, n, 1280, 136, M)
	for n in ([?]int{3, 1}) do eq_slice_case(&t, &r, 3, n, 1280, 136, 5)
	for n in ([?]int{6, 5, 4, 3, 2, 1}) do eq_slice_case(&t, &r, 8, n, 1024, 100, 5)
	for n in ([?]int{4, 2}) do eq_slice_case(&t, &r, 6, n, 1024, 100, 16)
	eq_slice_case(&t, &r, 7, 5, 1024, 100, 1)
	for n in ([?]int{3, 2}) do eq_case(&t, &r, 4, n, 1280, 136, 5) // sliced vs CPU only
	eq_fit_case(&t)
	fmt.println("  -- RHT256 sharing, embedding gather --")
	eq_share_case(&t, &r)
	for bits in ([?]int{1, 2, 4, 5, 8}) do eq_embed_case(&t, &r, bits, 1536, 300)
	fmt.printfln("Elastic: worst relative error %.3e (tolerance %.0e), %d failure(s)", t.worst, EQT_TOL, t.fails)
	return t.fails
}
