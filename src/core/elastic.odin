package gojo_core

// Magnitude Elastic quantisation (EQ1..EQ8) on the core.gemm path: any model (muse-glimmer, --generic) reads an Elastic GGUF
// tensor through gemm_mat. See shaders/gemm/elastic_mv.comp for the block layout and decode rule.
//
// GGUF wire format (ggml ids 10101..10108, 256 weights a block, planes p = 1..4 binary 8:4:2:1 trellis planes):
//   EQ1..EQ4  [ UE4M3 scale | ceil(10 p / 8) B packed 10-bit init states | p planes x 32 B ]            35 / 68 / 101 / 134 B
//   EQ5..EQ8  [ EQ4 bank 0 (134 B) | bank 1: UE4M3 relative scale | init states | q = 1..4 planes x 32 B ]  169 / 202 / 235 / 268 B
//   weight = S (code0 + UE4M3(rel) / (64 2^q) code1);  (EQ6 / EQ8 files of the older Qwen4-35B-A3B-Magnitude use a legacy 197 / 263 B
//   residual layout: the qwen4exp backend only, see GGUF_Tensor.dual)
// Every Elastic tensor lives in the RHT256 basis (the input is rotated by R = (1/16) H D, see qwen4exp_rht.glsl) and has companion tensors
//   `<stem>.scale` (F32 [1], the tensor scale) and `<stem>.row_scale` (F16 [rows]); the loader folds both into one F32 factor per row.
//
// Bitplane slicing (`--eq-max-bits N`, `--eq-vram-fit`): the planes are MSB first (code = sum_k 2^(p-1-k) u_k, every plane has its own
// init state), so the first n planes of a p plane bank are exactly the code of an n plane bank, scaled by 2^(p-n): slicing drops the
// trailing planes and multiplies the row factors by 2^(p-n) (exact in f32). A bank 1 of q planes loses planes the same way with
// UE4M3(rel) unchanged (its step 1 / (64 2^q) and the 2^(q-n) code scale cancel); N <= 4 drops bank 1.

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:sort"
import "core:strings"
import vk "vendor:vulkan"

SPV_ELASTIC_MV    :: #load("../../build/shaders/elastic_mv.spv")
SPV_ELASTIC_RHT   :: #load("../../build/shaders/elastic_rht.spv")
SPV_ELASTIC_EMBED :: #load("../../build/shaders/elastic_embed.spv")

EQ_ROT_BYTES :: 16 << 20 // rotated-activation scratch: tokens x K floats (larger M x K runs in token chunks)

// ---- tensor classification

elastic_is :: proc(t: ^GGUF_Tensor) -> bool {
	#partial switch t.type {
	case .Elastic1, .Elastic2, .Elastic3, .Elastic4, .Elastic5, .Elastic6, .Elastic7, .Elastic8: return true
	}
	return false
}

// planes of bank 0 / bank 1 as stored (ok = false: not an Elastic tensor, or a legacy V3 EQ6 / EQ8 this path does not decode)
elastic_banks :: proc(t: ^GGUF_Tensor) -> (p0, p1: int, ok: bool) {
	#partial switch t.type {
	case .Elastic1: return 1, 0, true
	case .Elastic2: return 2, 0, true
	case .Elastic3: return 3, 0, true
	case .Elastic4: return 4, 0, true
	case .Elastic5: return 4, 1, true
	case .Elastic6: return 4, 2, t.dual
	case .Elastic7: return 4, 3, true
	case .Elastic8: return 4, 4, t.dual
	}
	return 0, 0, false
}

elastic_name :: proc(t: ^GGUF_Tensor) -> string {
	p0, p1, _ := elastic_banks(t)
	if p0 == 0 do #partial switch t.type {
	case .Elastic6: return "EQ6(legacy)"
	case .Elastic8: return "EQ8(legacy)"
	}
	return fmt.tprintf("EQ%d", p0 + p1)
}

// ---- slicing policy

EqPolicy :: struct {
	max_bits: int,            // --eq-max-bits: cap every tensor at this many planes (0 = off)
	vram_fit: bool,           // --eq-vram-fit: step tensors down at load time until the model fits free VRAM
	caps:     map[string]int, // per-tensor plane cap decided by the VRAM fit
}
eq_policy: EqPolicy

// planes a tensor is loaded with: its own count, capped by --eq-max-bits and the VRAM fit
elastic_target_bits :: proc(t: ^GGUF_Tensor) -> int {
	p0, p1, _ := elastic_banks(t)
	k := p0 + p1
	cap := k
	if eq_policy.max_bits > 0 do cap = min(cap, eq_policy.max_bits)
	if c, ok := eq_policy.caps[t.name]; ok do cap = min(cap, c)
	return max(cap, 1)
}

// (planes of bank 0, planes of bank 1, log2 of the row factor change) of the tensor sliced to n planes
elastic_slice :: proc(p0, p1, n: int) -> (tp0, tp1, exp: int) {
	tp0 = min(p0, n)
	tp1 = n > 4 ? min(p1, n - 4) : 0
	return tp0, tp1, p0 - tp0
}

elastic_block_bytes :: proc(tp0, tp1: int) -> int {return 8 + 32 * tp0 + (tp1 > 0 ? 8 + 32 * tp1 : 0)}

// ---- resident layout of one tensor

ElasticPlan :: struct {
	p0, p1:       int, // stored banks
	tp0, tp1:     int, // loaded banks
	exp:          int, // the row factors are multiplied by 2^exp
	bb:           int, // resident bytes a block
	nblk:         int,
	rows, K:      int,
	fac_off:      int, // byte offset of the F32 row factors
	total:        int, // bytes of the whole resident tensor (blocks, padding, factors)
}

elastic_plan :: proc(t: ^GGUF_Tensor) -> ElasticPlan {return elastic_plan_bits(t, elastic_target_bits(t))}

elastic_plan_bits :: proc(t: ^GGUF_Tensor, bits: int) -> ElasticPlan {
	p0, p1, ok := elastic_banks(t)
	if !ok do fmt.panicf("Elastic tensor %s (%s): the legacy V3 EQ6 / EQ8 layout is only supported by the qwen4exp backend", t.name, elastic_name(t))
	pl := ElasticPlan{p0 = p0, p1 = p1, K = int(t.dims[0]), rows = int(t.dims[1])}
	if t.dims[2] != 1 || t.dims[3] != 1 do fmt.panicf("Elastic tensor %s: stacked (expert) Elastic tensors are only supported by the qwen4exp backend", t.name)
	if pl.K % 256 != 0 do fmt.panicf("Elastic tensor %s: K = %d is not a multiple of 256", t.name, pl.K)
	pl.tp0, pl.tp1, pl.exp = elastic_slice(p0, p1, bits)
	pl.bb = elastic_block_bytes(pl.tp0, pl.tp1)
	pl.nblk = pl.rows * pl.K / 256
	pl.fac_off = align_up(pl.nblk * pl.bb, 256)
	pl.total = pl.fac_off + pl.rows * 4
	return pl
}

// bytes a tensor takes in VRAM (what the weights buffer will hold)
tensor_gpu_bytes :: proc(t: ^GGUF_Tensor) -> int {
	if elastic_is(t) {
		if _, _, ok := elastic_banks(t); ok do return elastic_plan(t).total
	}
	return len(t.data)
}

// Repack `n` GGUF blocks starting at block b0 of tensor t into the resident layout (dst: n x pl.bb bytes).
elastic_repack_blocks :: proc(t: ^GGUF_Tensor, pl: ElasticPlan, b0, n: int, dst: []u8) {
	sb := 0
	#partial switch t.type {
	case .Elastic1: sb = 35
	case .Elastic2: sb = 68
	case .Elastic3: sb = 101
	case .Elastic4: sb = 134
	case .Elastic5: sb = 169
	case .Elastic6: sb = 202
	case .Elastic7: sb = 235
	case .Elastic8: sb = 268
	}
	ib0 := (10 * pl.p0 + 7) / 8
	ib1 := (10 * pl.p1 + 7) / 8
	b1 := 1 + ib0 + 32 * pl.p0 // start of bank 1 in a GGUF block
	state :: proc(s: []u8, base, k: int) -> u32 {
		v: u32
		for bit in 0 ..< 10 {
			pos := 10 * k + bit
			v |= u32((s[base + pos / 8] >> u32(pos % 8)) & 1) << u32(bit)
		}
		return v
	}
	put32 :: proc(d: []u8, o: int, v: u32) {
		d[o] = u8(v); d[o + 1] = u8(v >> 8); d[o + 2] = u8(v >> 16); d[o + 3] = u8(v >> 24)
	}
	for b in 0 ..< n {
		s := t.data[(b0 + b) * sb:][:sb]
		d := dst[b * pl.bb:][:pl.bb]
		st: [4]u32
		for k in 0 ..< pl.tp0 do st[k] = state(s, 1, k)
		rel: u32 = pl.tp1 > 0 ? u32(s[b1]) : 0
		put32(d, 0, st[0] | st[1] << 10 | st[2] << 20)
		put32(d, 4, u32(s[0]) | rel << 8 | st[3] << 16)
		for g in 0 ..< 8 do for k in 0 ..< pl.tp0 {
			copy(d[8 + 4 * (g * pl.tp0 + k):][:4], s[1 + ib0 + 32 * k + 4 * g:][:4])
		}
		if pl.tp1 > 0 {
			o1 := 8 + 32 * pl.tp0
			st1: [4]u32
			for k in 0 ..< pl.tp1 do st1[k] = state(s, b1 + 1, k)
			put32(d, o1, st1[0] | st1[1] << 10 | st1[2] << 20)
			put32(d, o1 + 4, st1[3])
			for g in 0 ..< 8 do for k in 0 ..< pl.tp1 {
				copy(d[o1 + 8 + 4 * (g * pl.tp1 + k):][:4], s[b1 + 1 + ib1 + 32 * k + 4 * g:][:4])
			}
		}
	}
}

// ---- row factors

elastic_companion :: proc(g: ^GGUF_File, stem: string, names: [2]string) -> ^GGUF_Tensor {
	for n in names {
		if t, ok := &g.tensors[fmt.tprintf("%s.%s", stem, n)]; ok do return t
	}
	return nil
}

// F32 factor of every row: `<stem>.scale` (tensor scale) x `<stem>.row_scale` (per row) x 2^exp (bitplane slicing).
// The loader also accepts the plural names `.scales` / `.rscales`.
elastic_factors :: proc(g: ^GGUF_File, t: ^GGUF_Tensor, rows, exp: int) -> []f32 {
	stem := strings.has_suffix(t.name, ".weight") ? t.name[:len(t.name) - len(".weight")] : t.name
	sc := elastic_companion(g, stem, {"scale", "scales"})
	rs := elastic_companion(g, stem, {"row_scale", "rscales"})
	if sc == nil && rs == nil do fmt.panicf("Elastic tensor %s has no %s.scale / %s.row_scale companion tensors", t.name, stem, stem)
	f := make([]f32, rows)
	s0: f32 = 1
	if sc != nil {
		sv := gen_tensor_to_f32(sc)
		defer delete(sv)
		if len(sv) != 1 do fmt.panicf("%s: the tensor scale must have one value (got %d)", sc.name, len(sv))
		s0 = sv[0]
	}
	rv: []f32
	if rs != nil {
		rv = gen_tensor_to_f32(rs)
		if len(rv) != rows do fmt.panicf("%s: %d row scales for %d rows", rs.name, len(rv), rows)
	}
	defer delete(rv)
	sl := f32(math.pow(2.0, f64(exp)))
	for r in 0 ..< rows do f[r] = s0 * (rs != nil ? rv[r] : 1) * sl
	return f
}

// Stream the repacked tensor (blocks + factors) into dst at dst_off (elastic_plan(t).total bytes).
elastic_upload :: proc(ctx: ^VkCtx, up: ^Uploader, dst: ^Buffer, dst_off: int, g: ^GGUF_File, t: ^GGUF_Tensor, pl: ElasticPlan) {
	per := max(1, (32 << 20) / pl.bb)
	for b0 := 0; b0 < pl.nblk; b0 += per {
		n := min(per, pl.nblk - b0)
		d := uploader_alloc(ctx, up, dst, dst_off + b0 * pl.bb, n * pl.bb)
		elastic_repack_blocks(t, pl, b0, n, d)
	}
	fac := elastic_factors(g, t, pl.rows, pl.exp)
	defer delete(fac)
	d := uploader_alloc(ctx, up, dst, dst_off + pl.fac_off, pl.rows * 4)
	copy(d, slice.to_bytes(fac))
}

elastic_genmat :: proc(t: ^GGUF_Tensor, pl: ElasticPlan, byte_off: u64) -> GenMat {
	return GenMat{
		byte_off = byte_off, type = t.type, K = u32(pl.K), N = u32(pl.rows), bias_off = 0xFFFFFFFF,
		eq = 0x100 | u32(pl.tp0) | u32(pl.tp1) << 4, eq_fac = u32(pl.fac_off),
	}
}

// Packer variant (--generic): allocate, upload, return the matrix (byte_off relative to the weights buffer)
elastic_pack :: proc(p: ^Packer, g: ^GGUF_File, t: ^GGUF_Tensor, dry: bool) -> GenMat {
	pl := elastic_plan(t)
	off := pk_alloc(p, pl.total)
	if !dry do elastic_upload(p.ctx, &p.up, p.dst, off, g, t, pl)
	return elastic_genmat(t, pl, u64(off))
}

// ---- VRAM fit

// every Elastic projection of the model, in file order
elastic_tensors :: proc(g: ^GGUF_File) -> [dynamic]^GGUF_Tensor {
	r: [dynamic]^GGUF_Tensor
	for _, &t in g.tensors do if elastic_is(&t) do append(&r, &t)
	sort.quick_sort_proc(r[:], proc(a, b: ^GGUF_Tensor) -> int {return strings.compare(a.name, b.name)})
	return r
}

elastic_histogram :: proc(ts: []^GGUF_Tensor) -> string {
	cnt: [9]int
	for t in ts do cnt[elastic_target_bits(t)] += 1
	sb: strings.Builder
	strings.builder_init(&sb, context.temp_allocator)
	for k in 1 ..= 8 do if cnt[k] > 0 do fmt.sbprintf(&sb, "%sEQ%d:%d", len(sb.buf) > 0 ? " " : "", k, cnt[k])
	return strings.to_string(sb)
}

// device-local bytes the VRAM fit works against; GOJO_EQ_VRAM_MIB overrides it (tests, "what if this GPU were smaller")
elastic_vram_bytes :: proc(vram: int) -> int {
	if v := os.get_env("GOJO_EQ_VRAM_MIB", context.temp_allocator); v != "" do return atoi(v) << 20
	return vram
}

// Step Elastic tensors down by bitplanes until `other_bytes` + all resident weights <= budget: the tensors with the most planes lose
// one first (largest first), then the next level, down to 1 plane. Returns false when even all-EQ1 does not fit.
elastic_fit :: proc(ts: []^GGUF_Tensor, other_bytes, budget: int) -> bool {
	total :: proc(ts: []^GGUF_Tensor, other: int) -> int {
		n := other
		for t in ts do n += elastic_plan(t).total
		return n
	}
	before := elastic_histogram(ts)
	b0 := total(ts, other_bytes)
	fits := b0 <= budget
	for !fits {
		kmax := 0
		for t in ts do kmax = max(kmax, elastic_target_bits(t))
		if kmax <= 1 do break
		cands: [dynamic]^GGUF_Tensor
		defer delete(cands)
		for t in ts do if elastic_target_bits(t) == kmax do append(&cands, t)
		sort.quick_sort_proc(cands[:], proc(a, b: ^GGUF_Tensor) -> int {return elastic_plan(b).total - elastic_plan(a).total})
		for t in cands {
			eq_policy.caps[t.name] = kmax - 1
			if total(ts, other_bytes) <= budget {fits = true; break}
		}
	}
	b1 := total(ts, other_bytes)
	if b1 != b0 || eq_policy.max_bits > 0 {
		fmt.eprintfln("eq-vram-fit: Elastic planes %s -> %s | Elastic weights %.1f -> %.1f MiB (+ %.1f MiB KV / activations / other, budget %.1f MiB)%s",
			before, elastic_histogram(ts), f64(b0 - other_bytes) / (1 << 20), f64(b1 - other_bytes) / (1 << 20), f64(other_bytes) / (1 << 20),
			f64(budget) / (1 << 20), fits ? "" : " | DOES NOT FIT")
	}
	return fits
}

// ---- GPU side (lives in GemmCtx.eq)

ElasticGpu :: struct {
	ready:   bool,
	lut:     Buffer,
	rot:     Buffer,
	lut_a:   u64,
	rot_a:   u64,
	p_rht:   Pipeline,
	p_embed: [8]Pipeline,
	p_mv:    [8][5]Pipeline,
	// the RHT256 pass in `rot`: valid while nothing but gemm_elastic dispatched since (VkCtx.n_dispatch)
	have:    bool,
	cb:      vk.CommandBuffer,
	x_off, xs, K, mc: u32,
	nd:      u64,
}

elastic_gpu_init :: proc(g: ^GemmCtx) {
	e := &g.eq
	if e.ready do return
	ctx := g.ctx
	e.lut = buffer_create(ctx, 4096, .Device, bda = true)
	e.rot = buffer_create(ctx, EQ_ROT_BYTES, .Device, bda = true)
	up: Uploader
	uploader_init(ctx, &up, 1 << 20)
	copy(uploader_alloc(ctx, &up, &e.lut, 0, 4096), slice.to_bytes(ELASTIC_OFF8[:]))
	uploader_flush(ctx, &up)
	uploader_destroy(ctx, &up)
	e.lut_a = buffer_address(ctx, e.lut)
	e.rot_a = buffer_address(ctx, e.rot)
	e.p_rht = pipeline_create(ctx, "elastic_rht", SPV_ELASTIC_RHT)
	e.ready = true
}

elastic_combo :: proc(W: GenMat) -> (combo: int, p0, p1: u32) {
	p0, p1 = W.eq & 15, (W.eq >> 4) & 15
	assert(p0 >= 1 && p0 <= 4 && p1 <= 4 && (p1 == 0 || p0 == 4), "gemm_elastic: bad plane counts")
	return int(p1 == 0 ? p0 - 1 : 3 + p1), p0, p1
}

gemm_elastic_invalidate :: proc(g: ^GemmCtx) {g.eq.have = false}

// Y[M, N] = X[M, K] @ W^T for an Elastic matrix (W.eq != 0): the RHT256 of X is computed once and reused by every following call that
// reads the same X with nothing else dispatched in between (Q / K / V / gate, gate / up); M > 16 runs in tiles of 16 tokens that
// each decode the weights once.
gemm_elastic :: proc(g: ^GemmCtx, cb: vk.CommandBuffer, W: GenMat, x_off, y_off, M: u32, x_stride: u32 = 0, y_stride: u32 = 0) {
	e := &g.eq
	assert(e.ready, "gemm_elastic: Elastic kernels not created (gemm_init want_elastic = true)")
	ctx := g.ctx
	K, N := W.K, W.N
	assert(K % 256 == 0, "gemm_elastic: K must be a multiple of 256")
	xs := x_stride != 0 ? x_stride : K
	ys := y_stride != 0 ? y_stride : N
	combo, p0, p1 := elastic_combo(W)
	cap_tok := max(u32(1), u32(EQ_ROT_BYTES / 4) / K)
	fac := W.byte_off + u64(W.eq_fac)
	for t0: u32 = 0; t0 < M; {
		mc := min(cap_tok, M - t0)
		xo := x_off + t0 * xs
		hit := e.have && e.cb == cb && e.x_off == xo && e.K == K && e.xs == xs && e.mc >= mc && e.nd == ctx.n_dispatch
		if !hit {
			cmd_barrier(cb)
			pc := [5]u32{u32(e.rot_a), u32(e.rot_a >> 32), xo, xs, K}
			cmd_dispatch(cb, ctx, e.p_rht, K / 256, mc, 1, pc[:])
			cmd_barrier(cb)
			e.have, e.cb, e.x_off, e.xs, e.K, e.mc = true, cb, xo, xs, K, mc
		}
		for tt: u32 = 0; tt < mc; {
			rem := mc - tt
			nti := 0
			nt: u32 = 1
			for cand, ci in ([?]u32{1, 2, 4, 8, 16}) do if cand <= rem {nt, nti = cand, ci}
			if e.p_mv[combo][nti].pipe == 0 {
				sp := [3]u32{p0, p1, nt}
				e.p_mv[combo][nti] = pipeline_create(ctx, "elastic_mv", SPV_ELASTIC_MV, sp[:])
			}
			pc := [13]u32{
				u32(W.byte_off), u32(W.byte_off >> 32), u32(fac), u32(fac >> 32), u32(e.rot_a), u32(e.rot_a >> 32),
				u32(e.lut_a), u32(e.lut_a >> 32), N, K, y_off + (t0 + tt) * ys, ys, tt,
			}
			cmd_dispatch(cb, ctx, e.p_mv[combo][nti], min((N + 3) / 4, 32768), (((N + 3) / 4) + 32767) / 32768, 1, pc[:])
			tt += nt
		}
		e.nd = ctx.n_dispatch
		t0 += mc
	}
}

// Token-embedding lookup from an Elastic matrix: out[t] = scale * W[p_tokens[t]] (the Params buffer's token ids), M rows of K floats.
gemm_elastic_embed :: proc(g: ^GemmCtx, cb: vk.CommandBuffer, W: GenMat, y_off, M: u32, y_stride: u32 = 0, scale: f32 = 1) {
	e := &g.eq
	assert(e.ready, "gemm_elastic_embed: Elastic kernels not created (gemm_init want_elastic = true)")
	combo, p0, p1 := elastic_combo(W)
	if e.p_embed[combo].pipe == 0 {
		sp := [2]u32{p0, p1}
		e.p_embed[combo] = pipeline_create(g.ctx, "elastic_embed", SPV_ELASTIC_EMBED, sp[:])
	}
	fac := W.byte_off + u64(W.eq_fac)
	pc := [11]u32{
		u32(W.byte_off), u32(W.byte_off >> 32), u32(fac), u32(fac >> 32), u32(e.lut_a), u32(e.lut_a >> 32),
		W.N, W.K, y_off, y_stride != 0 ? y_stride : W.K, f32w(scale),
	}
	cmd_dispatch(cb, g.ctx, e.p_embed[combo], 1, M, 1, pc[:])
}

// ---- CPU reference (quant-test): exact f64 decode of GGUF blocks, written from the format description, not from the shader

eq_ue4m3_f64 :: proc(b: u8) -> f64 {
	raw := b & 0x7f
	e, m := int(raw >> 3), int(raw & 7)
	if raw == 0x7f do return math.nan_f64()
	if e == 0 do return f64(m) * math.pow(2.0, -9)
	return (1 + f64(m) / 8) * math.pow(2.0, f64(e - 7))
}

// code of weight i (0..255) of a bank of p planes whose planes start at `planes` (32 B each) and whose init states are bit-packed in `init`
eq_ref_code :: proc(init, planes: []u8, p, i: int) -> int {
	gp, s, l := i / 32, (i % 32) / 4, i % 4
	word :: proc(planes: []u8, k, g: int) -> u64 {
		o := 32 * k + 4 * g
		return u64(planes[o]) | u64(planes[o + 1]) << 8 | u64(planes[o + 2]) << 16 | u64(planes[o + 3]) << 24
	}
	code := 0
	for k in 0 ..< p {
		cin: u64
		if gp == 0 {
			for bit in 0 ..< 10 {
				pos := 10 * k + bit
				cin |= u64((init[pos / 8] >> u32(pos % 8)) & 1) << u32(bit)
			}
		} else {
			cin = word(planes, k, gp - 1) & 0x3ff
		}
		win := (((cin << 32) | word(planes, k, gp)) >> u32(28 - 4 * s)) & 0x3fff
		u := int((ELASTIC_OFF8[win & 0x3ff] >> u32(8 * l)) & 255)
		if (win >> u32(10 + l)) & 1 != 0 do u = 16 - u
		code = code * 2 + (u - 8) // sum_k 2^(p-1-k) (u_k - 8)
	}
	return code
}

// the 256 weights of one GGUF block of a canonical Elastic type (p0 + p1 planes) sliced to (tp0, tp1) planes, in the stored basis;
// the 2^(p0 - tp0) of a bank-0 slice is included (the GPU path carries it in the row factor)
eq_ref_block :: proc(blk: []u8, p0, p1, tp0, tp1: int, out: []f64) {
	ib0 := (10 * p0 + 7) / 8
	S := eq_ue4m3_f64(blk[0])
	b1 := 1 + ib0 + 32 * p0
	for i in 0 ..< 256 {
		v := S * math.pow(2.0, f64(p0 - tp0)) * f64(eq_ref_code(blk[1:1 + ib0], blk[1 + ib0:], tp0, i))
		if tp1 > 0 {
			ib1 := (10 * p1 + 7) / 8
			rel := eq_ue4m3_f64(blk[b1]) / (64 * math.pow(2.0, f64(tp1)))
			v += S * rel * f64(eq_ref_code(blk[b1 + 1:b1 + 1 + ib1], blk[b1 + 1 + ib1:], tp1, i))
		}
		out[i] = v
	}
}

// R x of one 256-block in f64: (1/16) H (D x)
eq_ref_rht :: proc(x: []f64) {
	neg := [8]u32{0x20BC34D8, 0xF2B42B43, 0x7C172A2E, 0x06F6B8B3, 0x927E0481, 0xA67BA805, 0x2A8A92A0, 0x363BB1DB}
	for i in 0 ..< 256 do if (neg[i >> 5] >> u32(i & 31)) & 1 != 0 do x[i] = -x[i]
	for h := 1; h < 256; h <<= 1 {
		for i in 0 ..< 256 do if i & h == 0 {
			a, b := x[i], x[i + h]
			x[i], x[i + h] = a + b, a - b
		}
	}
	for i in 0 ..< 256 do x[i] *= 0.0625
}
