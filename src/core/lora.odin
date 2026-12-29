package gojo_core

// Runtime LoRA adapters (--lora FILE[:SCALE], repeatable).
//
// An adapter is a standard GGUF LoRA (tools/convert_lora_gguf.py, llama.cpp layout): `<base tensor>.lora_a` [r, K] and
// `.lora_b` [N, r] (F16 or F32), `adapter.lora.alpha`.  The delta  y += alpha / r * SCALE * B (A x)  is added after the
// base projection by shaders/lora_apply.comp: stage 1 tmp = x A^T, stage 2 y[slice] += scale tmp B^T, both over a table
// of jobs so every projection that shares an input is one pair of dispatches.  The base weights are never modified, so
// any quantisation (Q4_K_M, EQ3, ...) takes the same adapter, and a run without --lora records no extra command.

import "core:fmt"
import "core:math"
import "core:os"
import "core:strconv"
import "core:strings"
import "core:time"
import vk "vendor:vulkan"

SPV_LORA_APPLY :: #load("../../build/shaders/lora_apply.spv")

LORA_MAX_JOBS :: 8 // jobs per dispatch pair (the tmp scratch holds M * sum(r) floats for them)
LORA_RMAX :: 256 // widest rank the stage-2 shared tile holds
LORA_JOB_BYTES :: 64
LORA_TT :: 8 // tokens per workgroup in lora_apply.comp

LoraSpec :: struct {
	path:  string,
	scale: f32,
}

// set from --lora by main
lora_req: [dynamic]LoraSpec

lora_parse_spec :: proc(s: string) -> LoraSpec {
	sp := LoraSpec{path = s, scale = 1.0}
	if i := strings.last_index_byte(s, ':'); i > 0 {
		if f, ok := strconv.parse_f32(s[i + 1:]); ok {
			sp.path = s[:i]
			sp.scale = f
		}
	}
	return sp
}

// Active adapters, reported by serve (/props, /lora-adapters).
LoraInfo :: struct {
	path:    string,
	scale:   f32,
	alpha:   f32,
	pairs:   int,
	applied: int, // tensor pairs attached to a projection (summed over the pipeline stages)
}
lora_loaded: [dynamic]LoraInfo

lora_esc :: proc(p: string) -> string {
	b: strings.Builder
	strings.builder_init(&b, context.temp_allocator)
	for c in p {
		if c == '"' || c == '\\' do strings.write_byte(&b, '\\')
		strings.write_rune(&b, c)
	}
	return strings.to_string(b)
}

lora_json :: proc() -> string {
	b: strings.Builder
	strings.builder_init(&b, context.temp_allocator)
	strings.write_byte(&b, '[')
	for l, i in lora_loaded {
		if i > 0 do strings.write_byte(&b, ',')
		fmt.sbprintf(&b, `{{"id":%d,"path":"%s","scale":%g,"alpha":%g,"tensor_pairs":%d,"applied":%d}}`, i, lora_esc(l.path), l.scale, l.alpha, l.pairs, l.applied)
	}
	strings.write_byte(&b, ']')
	return strings.to_string(b)
}

LoraPair :: struct {
	base:    string, // GGUF base tensor name, e.g. blk.3.attn_q.weight
	adapter: int,
	a_data, b_data: []u8,
	a_f16, b_f16:   bool,
	r, K, N: u32,
	scale:   f32, // alpha / r * user scale
	a_off, b_off: u64, // bytes in LoraSet.buf (after lora_upload)
	flags:   u32,
	used:    bool,
}

LoraAdapter :: struct {
	spec:    LoraSpec,
	name:    string,
	gguf:    GGUF_File,
	owned:   bool, // gguf opened by us (synthetic test pairs have none)
	alpha:   f32,
	n_pairs: int,
	applied: int,
}

LoraSet :: struct {
	ctx:      ^VkCtx,
	adapters: [dynamic]LoraAdapter,
	pairs:    [dynamic]LoraPair,
	by_base:  map[string][dynamic]int,
	buf:      Buffer,
	addr:     u64,
	tbl:      Buffer,
	tbl_addr: u64,
	tbl_cap:  u32, // jobs
	tbl_used: u32,
	pf_base:  u32, // jobs: [pf_base, tbl_cap) is a separate region for command buffers that are re-recorded (prefill), rewound by lora_pf_begin
	pf_used:  u32,
	pf_mode:  bool,
	tmp_off:  u32, // f32 offset of the scratch in act[]
	tmp_cap:  u32, // f32 elements
	r_max:    u32,
	pipe:     Pipeline,
	ring:     bool, // generic: the job table is a ring (every recorded command buffer finishes before the next is recorded)
	n_jobs_recorded: u64,
	n_dispatch:      u64,
}

LoraJob :: struct {
	pair:     ^LoraPair,
	x_off:    u32, // f32 (or f16 element) index of token 0's input
	x_stride: u32,
	y_off:    u32, // f32 index of token 0's output column 0 of the slice
	y_stride: u32,
	x_f16:    bool,
	mult:     f32, // extra factor on the delta (the base op's output scale); 0 = 1
	has_mul:  bool, // per-token factor act[mul_off + t * mul_cs] on the delta (a gate the base kernel multiplies its output by)
	mul_off, mul_cs: u32,
}

// Open the adapters; no GPU work yet.  Returns nil (and prints why) on any invalid adapter.
lora_open :: proc(specs: []LoraSpec, arch: string) -> ^LoraSet {
	s := new(LoraSet)
	for sp, ai in specs {
		ad := LoraAdapter{spec = sp}
		g, ok := gguf_open(sp.path)
		if !ok {fmt.eprintfln("error: --lora: cannot open %s", sp.path); return nil}
		ad.gguf, ad.owned = g, true
		gt, _ := g.kv["general.type"].(string)
		at, _ := g.kv["adapter.type"].(string)
		if gt != "adapter" || at != "lora" {
			fmt.eprintfln("error: --lora %s: not a GGUF LoRA (general.type=%q adapter.type=%q); convert HF PEFT adapters with tools/convert_lora_gguf.py", sp.path, gt, at)
			return nil
		}
		if aa, has := g.kv["general.architecture"].(string); has && arch != "" && aa != arch {
			fmt.eprintfln("error: --lora %s is for architecture '%s', the model is '%s'", sp.path, aa, arch)
			return nil
		}
		if av, has := g.kv["adapter.lora.alpha"]; has {
			#partial switch x in av {
			case f64: ad.alpha = f32(x)
			case u64: ad.alpha = f32(x)
			case i64: ad.alpha = f32(x)
			}
		}
		ad.name = sp.path
		append(&s.adapters, ad)
		adp := &s.adapters[len(s.adapters) - 1]
		for name, &ta in adp.gguf.tensors {
			if !strings.has_suffix(name, ".lora_a") do continue
			base := name[:len(name) - 7]
			tb, has := &adp.gguf.tensors[strings.concatenate({base, ".lora_b"}, context.temp_allocator)]
			if !has {fmt.eprintfln("error: --lora %s: %s has no .lora_b", sp.path, name); return nil}
			if (ta.type != .F16 && ta.type != .F32) || (tb.type != .F16 && tb.type != .F32) {
				fmt.eprintfln("error: --lora %s: %s must be F16 or F32 (reconvert with tools/convert_lora_gguf.py)", sp.path, base)
				return nil
			}
			r := u32(ta.dims[1])
			if u32(tb.dims[0]) != r || r == 0 || r > LORA_RMAX || ta.n_dims != 2 || tb.n_dims != 2 {
				fmt.eprintfln("error: --lora %s: %s has bad ranks (A %v, B %v; r <= %d)", sp.path, base, ta.dims, tb.dims, LORA_RMAX)
				return nil
			}
			alpha := ad.alpha > 0 ? ad.alpha : f32(r)
			p := LoraPair{
				base = strings.clone(base), adapter = ai, a_data = ta.data, b_data = tb.data,
				a_f16 = ta.type == .F16, b_f16 = tb.type == .F16,
				r = r, K = u32(ta.dims[0]), N = u32(tb.dims[1]), scale = alpha / f32(r) * sp.scale,
			}
			lora_add_pair(s, p)
			adp.n_pairs += 1
		}
		fmt.eprintfln("lora: %s  scale %.3g  alpha %.4g  %d tensor pairs", sp.path, sp.scale, ad.alpha, adp.n_pairs)
	}
	return s
}

lora_add_pair :: proc(s: ^LoraSet, p: LoraPair) {
	append(&s.pairs, p)
	idx := len(s.pairs) - 1
	arr := s.by_base[p.base]
	append(&arr, idx)
	s.by_base[p.base] = arr
	s.r_max = max(s.r_max, p.r)
}

// Pairs of every adapter for a GGUF base tensor name (marked used: lora_upload copies only those).
lora_find :: proc(s: ^LoraSet, base: string) -> []^LoraPair {
	if s == nil do return nil
	idx, ok := s.by_base[base]
	if !ok do return nil
	out := make([]^LoraPair, len(idx), context.temp_allocator)
	for i, k in idx {
		out[k] = &s.pairs[i]
		s.pairs[i].used = true
	}
	return out
}

lora_pair_bytes :: proc(p: ^LoraPair) -> int {return align_up(len(p.a_data), 256) + align_up(len(p.b_data), 256)}

// Upload every pair a model attached to; creates the job table and the pipeline.  `tbl_jobs`: capacity of the job table.
lora_upload :: proc(s: ^LoraSet, ctx: ^VkCtx, tbl_jobs: u32, pf_jobs: u32 = 0) {
	s.ctx = ctx
	total := 0
	for &p in s.pairs do if p.used do total += lora_pair_bytes(&p)
	s.buf = buffer_create(ctx, max(total, 256), .Device, bda = true)
	s.addr = buffer_address(ctx, s.buf)
	up: Uploader
	uploader_init(ctx, &up, 32 << 20)
	off := 0
	for &p in s.pairs {
		if !p.used do continue
		p.a_off, p.b_off = u64(off), u64(off + align_up(len(p.a_data), 256))
		off += lora_pair_bytes(&p)
		for part in 0 ..< 2 {
			data := part == 0 ? p.a_data : p.b_data
			o := int(part == 0 ? p.a_off : p.b_off)
			for c := 0; c < len(data); c += 24 << 20 {
				n := min(24 << 20, len(data) - c)
				dst := uploader_alloc(ctx, &up, &s.buf, o + c, n)
				copy(dst, data[c:c + n])
			}
		}
		p.flags = (p.a_f16 ? 1 : 0) | (p.b_f16 ? 2 : 0)
		if p.b_f16 && p.r % 8 == 0 && (s.addr + p.b_off) % 16 == 0 do p.flags |= 8
		if p.adapter < len(s.adapters) do s.adapters[p.adapter].applied += 1
	}
	for ad in s.adapters {
		found := false
		for &l in lora_loaded do if l.path == ad.spec.path && l.scale == ad.spec.scale {l.applied += ad.applied; found = true}
		if !found do append(&lora_loaded, LoraInfo{path = strings.clone(ad.spec.path), scale = ad.spec.scale, alpha = ad.alpha, pairs = ad.n_pairs, applied = ad.applied})
	}
	uploader_destroy(ctx, &up)
	s.tbl_cap = tbl_jobs + pf_jobs
	s.pf_base = tbl_jobs
	s.tbl = buffer_create(ctx, int(s.tbl_cap) * LORA_JOB_BYTES, .Device_Host, bda = true)
	s.tbl_addr = buffer_address(ctx, s.tbl)
	s.pipe = pipeline_create(ctx, "lora_apply", SPV_LORA_APPLY)
	if len(s.adapters) > 0 do fmt.eprintfln("lora: %.1f MiB of adapter weights on the GPU (%d tensor pairs applied)", f64(total) / (1 << 20), lora_n_used(s))
}

lora_n_used :: proc(s: ^LoraSet) -> int {
	n := 0
	for p in s.pairs do if p.used {n += 1}
	return n
}

// Unused pairs (a base tensor the model has no matching projection for) per adapter: shown at load.
lora_report_unused :: proc(s: ^LoraSet, note: string = "") {
	for &ad, ai in s.adapters {
		n := 0
		first := ""
		for p in s.pairs {
			if p.adapter == ai && !p.used {
				n += 1
				if first == "" do first = p.base
			}
		}
		if n > 0 do fmt.eprintfln("lora: %s: %d of %d tensor pairs have no matching projection in this model%s (e.g. %s)", ad.name, n, ad.n_pairs, note, first)
	}
}

lora_set_scratch :: proc(s: ^LoraSet, off, cap: u32) {
	s.tmp_off, s.tmp_cap = off, cap
}

lora_destroy :: proc(s: ^LoraSet) {
	if s == nil do return
	if s.ctx != nil {
		buffer_destroy(s.ctx, &s.buf)
		buffer_destroy(s.ctx, &s.tbl)
	}
	for &ad in s.adapters do if ad.owned do gguf_close(&ad.gguf)
	for _, v in s.by_base do delete(v)
	delete(s.by_base)
	delete(s.pairs)
	delete(s.adapters)
	free(s)
}

// Command buffers that are re-recorded for every call (qwen4exp prefill) take their jobs from the prefill region of the table.
lora_pf_begin :: proc(s: ^LoraSet) {
	if s == nil do return
	s.pf_mode = true
	s.pf_used = s.pf_base
}
lora_pf_end :: proc(s: ^LoraSet) {
	if s == nil do return
	s.pf_mode = false
}

// Reset the job-table cursor.  Only for callers that re-record their command buffers every step (the table entries of a
// recorded command buffer must stay valid for as long as it is replayed).
lora_tbl_reset :: proc(s: ^LoraSet) {s.tbl_used = 0}

// Apply `jobs` for M tokens.  Needs a barrier before it (inputs and the base projection's output ready) and leaves one
// after it.  Jobs that write overlapping y ranges run in successive rounds.
lora_record :: proc(s: ^LoraSet, cb: vk.CommandBuffer, jobs_in: []LoraJob, M: u32) {
	if s == nil || len(jobs_in) == 0 do return
	for c0 := 0; c0 < len(jobs_in); c0 += LORA_MAX_JOBS {
		jobs := jobs_in[c0:min(c0 + LORA_MAX_JOBS, len(jobs_in))]
		// rounds: a job joins the first round where no earlier job overlaps its y columns
		round := make([]int, len(jobs), context.temp_allocator)
		n_rounds := 0
		for j, i in jobs {
			rd := 0
			for {
				clash := false
				for k in 0 ..< i {
					if round[k] != rd do continue
					o := jobs[k]
					if o.y_stride != j.y_stride || (j.y_off < o.y_off + o.pair.N && o.y_off < j.y_off + j.pair.N) {clash = true; break}
				}
				if !clash do break
				rd += 1
			}
			round[i] = rd
			n_rounds = max(n_rounds, rd + 1)
		}
		order := make([dynamic]int, 0, len(jobs), context.temp_allocator)
		round_start := make([]u32, n_rounds + 1, context.temp_allocator)
		for rd in 0 ..< n_rounds {
			round_start[rd] = u32(len(order))
			for i in 0 ..< len(jobs) do if round[i] == rd do append(&order, i)
		}
		round_start[n_rounds] = u32(len(order))
		need := u32(len(order))
		cur := s.pf_mode ? &s.pf_used : &s.tbl_used
		cap := s.pf_mode ? s.tbl_cap : (s.pf_base > 0 ? s.pf_base : s.tbl_cap)
		if s.ring && cur^ + need > cap do cur^ = 0
		if cur^ + need > cap do fmt.panicf("lora: job table full (%d jobs); raise the table size", cap)
		base_job := cur^
		cur^ += need
		tmp_cur := s.tmp_off
		r_max, n_max: u32
		tbl := ([^]u32)(s.tbl.mapped)
		for oi in 0 ..< len(order) {
			j := jobs[order[oi]]
			p := j.pair
			assert(p.used)
			if tmp_cur + M * p.r > s.tmp_off + s.tmp_cap do fmt.panicf("lora: scratch too small (M=%d r=%d)", M, p.r)
			e := tbl[(base_job + u32(oi)) * (LORA_JOB_BYTES / 4):]
			a := s.addr + p.a_off
			b := s.addr + p.b_off
			mult := j.mult == 0 ? f32(1) : j.mult
			xf := p.flags | (j.x_f16 ? 4 : 0)
			vals := [16]u32{u32(a), u32(a >> 32), u32(b), u32(b >> 32), p.r, p.K, p.N, j.x_off, j.x_stride, j.y_off, j.y_stride, tmp_cur, xf, f32w(p.scale * mult), j.has_mul ? j.mul_off : 0xFFFFFFFF, j.mul_cs}
			copy(e[:16], vals[:])
			tmp_cur += M * p.r
			r_max = max(r_max, p.r)
			n_max = max(n_max, p.N)
		}
		tiles := (M + LORA_TT - 1) / LORA_TT
		ta := s.tbl_addr + u64(base_job) * LORA_JOB_BYTES
		push := [11]u32{u32(ta), u32(ta >> 32), need, M, 0, 0, 0, 0, 0, 0, 0}
		cmd_dispatch(cb, s.ctx, s.pipe, r_max, tiles, need, push[:])
		cmd_barrier(cb)
		for rd in 0 ..< n_rounds {
			ra := s.tbl_addr + u64(base_job + round_start[rd]) * LORA_JOB_BYTES
			nj := round_start[rd + 1] - round_start[rd]
			push = {u32(ra), u32(ra >> 32), nj, M, 1, 0, 0, 0, 0, 0, 0}
			cmd_dispatch(cb, s.ctx, s.pipe, (n_max + 63) / 64, tiles, nj, push[:])
			cmd_barrier(cb)
		}
		s.n_jobs_recorded += u64(need)
		s.n_dispatch += u64(1 + n_rounds)
	}
}

// dst[t, i] = silu(src[t, i]) * src[t, n + i] for M tokens (dst offset / stride in elements of the dst type) (an unfused SwiGLU after LoRA deltas landed in gate | up).
lora_record_swiglu :: proc(s: ^LoraSet, cb: vk.CommandBuffer, src, src_stride, n, dst, dst_stride: u32, dst_f16: bool, M: u32) {
	push := [11]u32{0, 0, 0, M, 2, src, src_stride, n, dst, dst_stride, dst_f16 ? 1 : 0}
	cmd_dispatch(cb, s.ctx, s.pipe, (n + 63) / 64, M, 1, push[:])
	cmd_barrier(cb)
}

// act[dst + t * stride] = sigmoid(act[src + t * stride]) (a gate stored as sigmoid(logit) after a delta landed in the logit).
lora_record_sigmoid :: proc(s: ^LoraSet, cb: vk.CommandBuffer, src, dst, stride, M: u32) {
	push := [11]u32{0, 0, 0, M, 4, src, dst, stride, 0, 0, 0}
	cmd_dispatch(cb, s.ctx, s.pipe, 1, M, 1, push[:])
	cmd_barrier(cb)
}

// act[y + t * stride + i] = silu(.) for i < n (a pre-activation that took a LoRA delta).
lora_record_silu :: proc(s: ^LoraSet, cb: vk.CommandBuffer, y, stride, n, M: u32) {
	push := [11]u32{0, 0, 0, M, 3, y, stride, n, 0, 0, 0}
	cmd_dispatch(cb, s.ctx, s.pipe, (n + 63) / 64, M, 1, push[:])
	cmd_barrier(cb)
}

// ------------------------------------------------------------------------------------------------ gojo lora-test
// GPU lora_apply.comp vs a CPU f64 reference on synthetic adapters.

@(private = "file")
lt_rand :: proc(st: ^u64) -> f32 {
	st^ = st^ * 6364136223846793005 + 1442695040888963407
	return f32(i32(st^ >> 33) - (1 << 30)) / f32(1 << 30)
}

@(private = "file")
LtCase :: struct {
	name: string,
	M, r, K, N: u32,
	a_f16, b_f16, x_f16: bool,
	slice_off, n_cols: u32, // y buffer has n_cols columns; the delta lands at [slice_off, slice_off + N)
	x_stride_extra, y_gap: u32,
	n_adapters: int,
	silu_n: u32,
}

@(private = "file")
lt_to_bytes :: proc(v: []f32, f16_: bool) -> []u8 {
	if f16_ {
		out := make([]f16, len(v))
		for x, i in v do out[i] = f16(x)
		return slice_bytes_f16(out)
	}
	out := make([]f32, len(v))
	copy(out, v)
	return slice_bytes_f32(out)
}

@(private = "file")
slice_bytes_f16 :: proc(v: []f16) -> []u8 {return ([^]u8)(raw_data(v))[:len(v) * 2]}
@(private = "file")
slice_bytes_f32 :: proc(v: []f32) -> []u8 {return ([^]u8)(raw_data(v))[:len(v) * 4]}

// the values the GPU sees (after F16 rounding)
@(private = "file")
lt_round :: proc(v: []f32, f16_: bool) -> []f32 {
	out := make([]f32, len(v))
	for x, i in v do out[i] = f16_ ? f32(f16(x)) : x
	return out
}

@(private = "file")
lt_run_case :: proc(ctx: ^VkCtx, c: LtCase, seed: u64) -> (rel: f64, maxabs: f64, untouched_ok: bool) {
	tc0 := time.now()
	st := seed
	M, r, K, N := c.M, c.r, c.K, c.N
	xs := K + c.x_stride_extra
	ys := c.n_cols + c.y_gap
	// activations layout [f32 units]: x | y | tmp
	x_off := u32(0)
	x_f32_units := c.x_f16 ? (M * xs + 1) / 2 : M * xs
	y_off := (x_f32_units + 63) &~ 63
	tmp_off := (y_off + M * ys + 63) &~ 63
	total := tmp_off + M * r * LORA_MAX_JOBS + 64
	acts := buffer_create(ctx, int(total) * 4, .Host)
	defer buffer_destroy(ctx, &acts)
	dummy := buffer_create(ctx, 256, .Host)
	defer buffer_destroy(ctx, &dummy)
	vk_bind_buffers(ctx, {&dummy, &acts, &dummy, &dummy, &dummy})
	af := ([^]f32)(acts.mapped)
	ah := ([^]f16)(acts.mapped)

	x := make([]f32, int(M * K))
	defer delete(x)
	for &v in x do v = lt_rand(&st)
	for t in 0 ..< M do for k in 0 ..< K {
		v := x[t * K + k]
		if c.x_f16 {
			ah[x_off * 2 + t * xs + k] = f16(v)
			x[t * K + k] = f32(f16(v))
		} else do af[x_off + t * xs + k] = v
	}
	y0 := make([]f64, int(M * ys))
	defer delete(y0)
	for i in 0 ..< int(M * ys) {
		v := lt_rand(&st)
		af[y_off + u32(i)] = v
		y0[i] = f64(v)
	}
	set := new(LoraSet)
	defer free(set)
	ref := make([]f64, int(M * ys))
	defer delete(ref)
	copy(ref, y0)
	jobs: [dynamic]LoraJob
	defer delete(jobs)
	t_gen: time.Duration
	for ai in 0 ..< c.n_adapters {
		A := make([]f32, int(r * K))
		B := make([]f32, int(N * r))
		defer delete(A)
		defer delete(B)
		for &v in A do v = lt_rand(&st) * 0.1
		for &v in B do v = lt_rand(&st) * 0.1
		scale := 0.5 + 0.25 * f32(ai)
		lora_add_pair(set, LoraPair{
			base = fmt.aprintf("t%d", ai), adapter = 1 << 20, a_data = lt_to_bytes(A, c.a_f16), b_data = lt_to_bytes(B, c.b_f16),
			a_f16 = c.a_f16, b_f16 = c.b_f16, r = r, K = K, N = N, scale = scale, used = true,
		})
		t_gen = time.since(tc0)
		Ar, Br := lt_round(A, c.a_f16), lt_round(B, c.b_f16)
		defer delete(Ar)
		defer delete(Br)
		tmpv := make([]f64, int(r))
		defer delete(tmpv)
		for t in 0 ..< M {
			for j in 0 ..< r {
				tj: f64
				for k in 0 ..< K do tj += f64(Ar[j * K + k]) * f64(x[t * K + k])
				tmpv[j] = tj
			}
			for n in 0 ..< N {
				s: f64
				for j in 0 ..< r do s += tmpv[j] * f64(Br[n * r + j])
				ref[t * ys + c.slice_off + n] += f64(scale) * s
			}
		}
	}
	for &p, i in set.pairs {
		append(&jobs, LoraJob{pair = &p, x_off = x_off, x_stride = xs, y_off = y_off + c.slice_off, y_stride = ys, x_f16 = c.x_f16})
		_ = i
	}
	t_ref := time.since(tc0)
	_ = t_gen
	lora_upload(set, ctx, 256)
	defer lora_destroy_test(set)
	t_up := time.since(tc0)
	lora_set_scratch(set, tmp_off, M * r * LORA_MAX_JOBS)
	cb := cmd_alloc(ctx)
	cmd_begin(ctx, cb, true)
	lora_record(set, cb, jobs[:], M)
	if c.silu_n > 0 do lora_record_silu(set, cb, y_off + c.slice_off, ys, c.silu_n, M)
	cmd_end(cb)
	tg := time.now()
	submit_wait(ctx, cb)
	if os.get_env("GOJO_LT_TIMING", context.temp_allocator) != "" do fmt.eprintfln("    gen %.1f ms ref %.1f ms, upload done %.1f ms, gpu %.2f ms, total %.2f ms", time.duration_milliseconds(t_gen), time.duration_milliseconds(t_ref), time.duration_milliseconds(t_up), time.duration_milliseconds(time.since(tg)), time.duration_milliseconds(time.since(tc0)))
	if c.silu_n > 0 {
		for t in 0 ..< M do for n in 0 ..< c.silu_n {
			v := ref[t * ys + c.slice_off + n]
			ref[t * ys + c.slice_off + n] = v / (1 + math.exp(-v))
		}
	}
	untouched_ok = true
	num, den: f64
	for t in 0 ..< M do for n in 0 ..< ys {
		got := f64(af[y_off + t * ys + n])
		in_slice := n >= c.slice_off && n < c.slice_off + N
		want := ref[t * ys + n]
		if !in_slice && got != y0[t * ys + n] do untouched_ok = false
		if in_slice {
			d := got - want
			num += d * d
			den += want * want
			maxabs = max(maxabs, abs(d))
		}
	}
	rel = den > 0 ? math.sqrt(num / den) : math.sqrt(num)
	return
}

@(private = "file")
lora_destroy_test :: proc(s: ^LoraSet) {
	buffer_destroy(s.ctx, &s.buf)
	buffer_destroy(s.ctx, &s.tbl)
	for p in s.pairs {
		delete(p.a_data)
		delete(p.b_data)
	}
	delete(s.by_base)
	delete(s.pairs)
}

cmd_lora_test :: proc(ctx: ^VkCtx) {
	fmt.printfln("lora-test on %s", ctx.device_name)
	fails := 0
	n_cases := 0
	seed := u64(12345)
	check_case :: proc(ctx: ^VkCtx, c: LtCase, seed: u64, fails, n_cases: ^int) {
		rel, mx, ok := lt_run_case(ctx, c, seed)
		pass := rel < 1e-5 && ok
		n_cases^ += 1
		if !pass do fails^ += 1
		fmt.printfln("  %-5s M=%-3d r=%-3d K=%-5d N=%-5d A=%s B=%s x=%s slice=%d/%d xpad=%d ypad=%d adapters=%d%s | relRMS %.2e maxabs %.2e%s",
			pass ? "PASS" : "FAIL", c.M, c.r, c.K, c.N, c.a_f16 ? "f16" : "f32", c.b_f16 ? "f16" : "f32", c.x_f16 ? "f16" : "f32",
			c.slice_off, c.n_cols, c.x_stride_extra, c.y_gap, c.n_adapters, c.silu_n > 0 ? " +silu" : "", rel, mx, ok ? "" : "  (columns outside the slice changed!)")
	}
	for M in ([]u32{1, 5, 64}) do for r in ([]u32{16, 64}) do for f16_ in ([]bool{true, false}) {
		check_case(ctx, LtCase{M = M, r = r, K = 2048, N = 4096, a_f16 = f16_, b_f16 = f16_, n_cols = 4096, n_adapters = 1}, seed, &fails, &n_cases)
		seed += 1
	}
	// fused-slice offsets (qkvz-like: the delta lands inside a wider buffer, other columns stay bit-identical)
	for M in ([]u32{1, 5, 64}) {
		check_case(ctx, LtCase{M = M, r = 64, K = 2048, N = 4096, a_f16 = true, b_f16 = true, n_cols = 12288, slice_off = 8192, n_adapters = 1}, seed, &fails, &n_cases)
		check_case(ctx, LtCase{M = M, r = 16, K = 2048, N = 512, a_f16 = false, b_f16 = true, n_cols = 9216, slice_off = 8192 + 100, y_gap = 7, n_adapters = 1}, seed, &fails, &n_cases)
		seed += 1
	}
	// f16 activations (qwen4exp prefill), strided rows, N not a multiple of 64, tiny N (shared-expert gate: N = 1)
	check_case(ctx, LtCase{M = 64, r = 64, K = 2048, N = 4096, a_f16 = true, b_f16 = true, x_f16 = true, n_cols = 4096, x_stride_extra = 8, n_adapters = 1}, seed, &fails, &n_cases)
	check_case(ctx, LtCase{M = 5, r = 64, K = 8192, N = 260, a_f16 = true, b_f16 = true, x_f16 = true, n_cols = 260, n_adapters = 1}, seed, &fails, &n_cases)
	check_case(ctx, LtCase{M = 5, r = 64, K = 2048, N = 1, a_f16 = true, b_f16 = true, n_cols = 257, slice_off = 256, n_adapters = 1}, seed, &fails, &n_cases)
	check_case(ctx, LtCase{M = 1, r = 24, K = 1000, N = 333, a_f16 = true, b_f16 = true, n_cols = 333, n_adapters = 1}, seed, &fails, &n_cases) // r % 8 == 0 but K, N odd
	check_case(ctx, LtCase{M = 3, r = 20, K = 512, N = 333, a_f16 = true, b_f16 = true, n_cols = 333, n_adapters = 1}, seed, &fails, &n_cases) // r % 8 != 0: scalar path
	// two adapters on the same projection (run in successive rounds), silu epilogue
	check_case(ctx, LtCase{M = 5, r = 64, K = 2048, N = 4096, a_f16 = true, b_f16 = true, n_cols = 4096, n_adapters = 2}, seed, &fails, &n_cases)
	check_case(ctx, LtCase{M = 5, r = 64, K = 8192, N = 260, a_f16 = true, b_f16 = true, n_cols = 260, n_adapters = 1, silu_n = 256}, seed, &fails, &n_cases)

	// swiglu op
	{
		M, n := u32(5), u32(512)
		buf := buffer_create(ctx, int(M * n * 2 + M * n) * 4 + 4096, .Host)
		defer buffer_destroy(ctx, &buf)
		dummy := buffer_create(ctx, 256, .Host)
		defer buffer_destroy(ctx, &dummy)
		vk_bind_buffers(ctx, {&dummy, &buf, &dummy, &dummy, &dummy})
		f := ([^]f32)(buf.mapped)
		st := seed
		for i in 0 ..< int(M * n * 2) do f[i] = lt_rand(&st) * 3
		for dst_f16 in ([]bool{false, true}) {
			s := LoraSet{ctx = ctx}
			s.pipe = pipeline_create(ctx, "lora_apply", SPV_LORA_APPLY)
			cb := cmd_alloc(ctx)
			cmd_begin(ctx, cb, true)
			lora_record_swiglu(&s, cb, 0, 2 * n, n, dst_f16 ? M * n * 4 : M * n * 2, n, dst_f16, M)
			cmd_end(cb)
			submit_wait(ctx, cb)
			num, den: f64
			for t in 0 ..< M do for i in 0 ..< n {
				g, u := f64(f[t * 2 * n + i]), f64(f[t * 2 * n + n + i])
				want := g / (1 + math.exp(-g)) * u
				got: f64 = dst_f16 ? f64(([^]f16)(f)[M * n * 4 + t * n + i]) : f64(f[M * n * 2 + t * n + i])
				num += (got - want) * (got - want)
				den += want * want
			}
			rel := math.sqrt(num / den)
			pass := rel < (dst_f16 ? 2e-3 : 1e-6)
			n_cases += 1
			if !pass do fails += 1
			fmt.printfln("  %-5s swiglu M=%d n=%d dst=%s | relRMS %.2e", pass ? "PASS" : "FAIL", M, n, dst_f16 ? "f16" : "f32", rel)
		}
	}
	// decode-sized microbenchmark: the cost of one LoRA group (2 dispatches + 2 barriers)
	{
		for M in ([]u32{1, 8}) {
			K, N, r := u32(2048), u32(8192), u32(64)
			total := M * K + M * N + M * r * LORA_MAX_JOBS + 4096
			acts := buffer_create(ctx, int(total) * 4, .Host)
			dummy := buffer_create(ctx, 256, .Host)
			vk_bind_buffers(ctx, {&dummy, &acts, &dummy, &dummy, &dummy})
			set := new(LoraSet)
			A := make([]f32, int(r * K))
			B := make([]f32, int(N * r))
			st := seed
			for &v in A do v = lt_rand(&st) * 0.1
			for &v in B do v = lt_rand(&st) * 0.1
			lora_add_pair(set, LoraPair{base = "b", adapter = 1 << 20, a_data = lt_to_bytes(A, true), b_data = lt_to_bytes(B, true), a_f16 = true, b_f16 = true, r = r, K = K, N = N, scale = 1, used = true})
			delete(A)
			delete(B)
			iters :: 200
			lora_upload(set, ctx, iters * 2)
			lora_set_scratch(set, M * K + M * N, M * r * LORA_MAX_JOBS)
			cb := cmd_alloc(ctx)
			cmd_begin(ctx, cb, true)
			for _ in 0 ..< iters {
				j := LoraJob{pair = &set.pairs[0], x_off = 0, x_stride = K, y_off = M * K, y_stride = N}
				lora_record(set, cb, {j}, M)
			}
			cmd_end(cb)
			submit_wait(ctx, cb) // warm up
			t0 := time.now()
			submit_wait(ctx, cb)
			dt := f64(time.duration_nanoseconds(time.since(t0)))
			fmt.printfln("  bench M=%d r=%d K=%d N=%d: %.1f us per LoRA group (stage 1 + stage 2 + barriers), %.0f GB/s of adapter weights",
				M, r, K, N, dt / iters / 1e3, f64(r * K * 2 + N * r * 2) * iters / dt)
			lora_destroy_test(set)
			free(set)
			buffer_destroy(ctx, &acts)
			buffer_destroy(ctx, &dummy)
		}
	}
	fmt.printfln("lora-test: %d / %d cases passed", n_cases - fails, n_cases)
	if fails > 0 do os.exit(1)
}
