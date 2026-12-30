package gojo_core

// Seismic-lite: per-GPU auto-tuner for the --generic matmul kernel (shaders/generic_mv.comp).
//
// The kernel has three specialization constants (WG_X, ROWS_PER_WG, SPLIT_K).  For every unique
// (w_type, N, K, M_bucket) of a model the tuner benchmarks a compact candidate grid with Vulkan timestamps on the
// model's own weight tensors (BDA), rejects any config whose output differs from the reference (64, 1, 1) by
// max_abs_err >= 1e-3, and keeps the fastest.  Winners persist in
//   $XDG_CACHE_HOME/gojo/tune/<gpu_key>.json   (fallback $HOME/.cache/gojo/tune/<gpu_key>.json)
// so later runs only instantiate the winning pipelines.  `gojo tune-test` is the stand-alone benchmark / parity check.

import "core:encoding/json"
import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strings"
import "core:time"
import vk "vendor:vulkan"

SPV_GEN_MV_REF      :: #load("../../build/shaders/generic_mv_ref.spv")      // FORCE_REF oracle: per-element dequant_elem path for every type
SPV_GEN_MV_FAST     :: #load("../../build/shaders/generic_mv_fast.spv")     // -DNO_IQ: omits IQ2/IQ3 grid LUTs (~1000x faster RADV pipeline compile)
SPV_GEN_MV_REF_FAST :: #load("../../build/shaders/generic_mv_ref_fast.spv") // -DFORCE_REF -DNO_IQ: fast oracle for non-IQ types

GEN_TUNE_VER :: "gmv2" // bump when generic_mv.comp or the cache schema changes
GEN_TUNE_TOL :: 1e-3
GEN_TUNE_WARMUP :: 2
GEN_TUNE_ITERS :: 8
GEN_TUNE_SAMPLES :: 3
GEN_TUNE_M_PREFILL :: 8  // M used to benchmark the prefill bucket (M_bucket 1)
GEN_TUNE_MARGIN :: 0.97 // a candidate must beat the reference by 3% to be chosen (keeps noise out of the cache)
GEN_TUNE_SPLIT_MAX :: 4

GenTuneCfg :: struct {
	wg_x, rows, split_k: u32,
	spec_ty:             u32, // 0 = dynamic w_type (push constant); else GGML type + 1 baked in as spec constant W_TYPE
}
GEN_TUNE_REF :: GenTuneCfg{wg_x = 64, rows = 1, split_k = 1} // the un-specialized pipeline

GenTuneKey :: struct {
	w_type, n, k, mb: u32,
}

GenTuneReq :: struct {
	tune, no_tune, refresh: bool,
}
gen_tune_verbose: bool // GOJO_TUNE_VERBOSE=1
gen_tune_req: GenTuneReq // set by main from --tune / --no-tune / --tune-refresh

GenTuneEntry :: struct {
	t, n, k, mb:      u32,
	wg, rows, sk:     u32,
	sp:               bool, // true: the winner bakes W_TYPE; false: the dynamic reference pipeline
	us, base_us:      f64,
}

GenTuneFile :: struct {
	version:  string,
	gpu_key:  string,
	device:   string,
	entries:  [dynamic]GenTuneEntry,
}

GenTune :: struct {
	active:    bool, // some tuned config (or tuning itself) is in use
	cfgs:      map[GenTuneKey]GenTuneCfg,
	pipes:     map[GenTuneCfg]Pipeline,
	split_off: u32, // f32 offset in the model's `acts` of the split-K partial-sum region
	split_cap: u32, // floats available there (SPLIT_K * max N)
	path:      string,
	file:      GenTuneFile,
}

GenTuneResult :: struct {
	cfg:                    GenTuneCfg,
	base_us, best_us:       f64,
	max_err, mean_err:      f64, // best vs reference config
	ref_orc_err:            f64, // reference config vs oracle (when an oracle pipeline is given)
	best_orc_err:           f64,
	n_cand, n_rejected:     int,
	ok:                     bool,
}

// ---------------------------------------------------------------- GGML row sizes

gen_block_info :: proc(ty: u32) -> (blk_elems, blk_bytes: int, ok: bool) {
	#partial switch GGML_Type(ty) {
	case .F32: return 1, 4, true
	case .F16, .BF16: return 1, 2, true
	case .Q4_0, .IQ4_NL: return 32, 18, true
	case .Q8_0: return 32, 34, true
	case .Q2_K: return 256, 84, true
	case .Q3_K: return 256, 110, true
	case .Q4_K: return 256, 144, true
	case .Q5_K: return 256, 176, true
	case .Q6_K: return 256, 210, true
	case .IQ2_XXS: return 256, 66, true
	case .IQ2_XS: return 256, 74, true
	case .IQ3_XXS: return 256, 98, true
	case .IQ2_S: return 256, 82, true
	case .IQ3_S: return 256, 110, true
	case .IQ4_XS: return 256, 136, true
	case: return 0, 0, false
	}
}

gen_row_bytes :: proc(ty: u32, K: u32) -> int {
	be, bb, ok := gen_block_info(ty)
	if !ok do return 0
	return int(K) / be * bb
}

// ---------------------------------------------------------------- dispatch (shared by GenModel.gen_mv and the tuner)

gen_mv_record :: proc(ctx: ^VkCtx, cb: vk.CommandBuffer, p: Pipeline, cfg: GenTuneCfg, addr: u64, ty, N, K, x_off, y_off, M, mode: u32, scale: f32, bias_off: u32, split_off: u32) {
	push := [13]u32{u32(addr), u32(addr >> 32), ty, N, K, x_off, y_off, mode, 0, 0, f32w(scale), bias_off, split_off}
	if mode == 1 {
		cmd_dispatch(cb, ctx, p, 1, M, 1, push[:])
		return
	}
	gx := min((N + cfg.rows - 1) / cfg.rows, 65535)
	if cfg.split_k > 1 {
		cmd_dispatch(cb, ctx, p, gx, M, cfg.split_k, push[:])
		cmd_barrier(cb)
		push[7] = mode == 2 ? 4 : 3
		cmd_dispatch(cb, ctx, p, min((N + cfg.wg_x - 1) / cfg.wg_x, 65535), M, 1, push[:])
		return
	}
	cmd_dispatch(cb, ctx, p, gx, M, 1, push[:])
}

gen_tune_is_iq :: proc(ty: u32) -> bool {
	return ty == u32(GGML_Type.IQ3_S) || ty == u32(GGML_Type.IQ2_XXS) || ty == u32(GGML_Type.IQ2_XS) || ty == u32(GGML_Type.IQ2_S) || ty == u32(GGML_Type.IQ3_XXS)
}

gen_tune_pipe :: proc(ctx: ^VkCtx, pipes: ^map[GenTuneCfg]Pipeline, cfg: GenTuneCfg) -> Pipeline {
	if p, ok := pipes[cfg]; ok do return p
	spec := [4]u32{cfg.wg_x, cfg.rows, cfg.split_k, cfg.spec_ty == 0 ? 0xFFFFFFFF : cfg.spec_ty - 1}
	spv := (cfg.spec_ty != 0 && !gen_tune_is_iq(cfg.spec_ty - 1)) ? SPV_GEN_MV_FAST : SPV_GEN_MV
	p := pipeline_create(ctx, "generic_mv_t", spv, spec[:])
	pipes[cfg] = p
	return p
}

// ---------------------------------------------------------------- candidate grid

gen_tune_cands :: proc(ctx: ^VkCtx, ty, N, K, mb: u32) -> [dynamic]GenTuneCfg {
	out := make([dynamic]GenTuneCfg, context.temp_allocator)
	for wg in ([?]u32{64, 128, 256}) {
		if wg < ctx.subgroup_size || wg / max(ctx.subgroup_size, 1) > 16 do continue // s_red holds 16 subgroups
		for rows in ([?]u32{1, 2, 4, 8}) {
			if rows > N || wg / 64 > rows do continue // each 64-thread lane group owns whole rows
			for sk in ([?]u32{1, 2, 4}) {
				if sk > 1 && (mb != 0 || K < 1024) do continue
				append(&out, GenTuneCfg{wg, rows, sk, ty + 1})
			}
		}
	}
	return out
}

// ---------------------------------------------------------------- cache file

gen_tune_gpu_key :: proc(ctx: ^VkCtx) -> string {
	p := ctx.props
	return fmt.aprintf("%04x-%04x-%08x-sg%d-%s", p.vendorID, p.deviceID, p.driverVersion, ctx.subgroup_size, GEN_TUNE_VER)
}

gen_tune_cache_path :: proc(ctx: ^VkCtx) -> (path: string, ok: bool) {
	base := os.get_env("XDG_CACHE_HOME", context.temp_allocator)
	if base == "" {
		home := os.get_env("HOME", context.temp_allocator)
		if home == "" do return "", false
		base = fmt.tprintf("%s/.cache", home)
	}
	key := gen_tune_gpu_key(ctx)
	defer delete(key)
	return fmt.aprintf("%s/gojo/tune/%s.json", base, key), true
}

gen_tune_file_load :: proc(path: string) -> (f: GenTuneFile, ok: bool) {
	data, err := os.read_entire_file_from_path(path, context.temp_allocator)
	if err != nil do return
	if json.unmarshal(data, &f) != nil do return {}, false
	return f, true
}

gen_tune_file_save :: proc(path: string, f: ^GenTuneFile) -> bool {
	dir := path[:strings.last_index_byte(path, '/')]
	_ = os.make_directory_all(dir)
	data, merr := json.marshal(f^, {pretty = true, use_spaces = true, spaces = 1}, context.temp_allocator)
	if merr != nil do return false
	tmp := fmt.tprintf("%s.tmp", path)
	if os.write_entire_file(tmp, data) != nil do return false
	return os.rename(tmp, path) == nil
}

// Load cache for this GPU into t.cfgs.  Returns the number of entries.
gen_tune_cache_open :: proc(ctx: ^VkCtx, t: ^GenTune, refresh: bool) -> int {
	path, pok := gen_tune_cache_path(ctx)
	if !pok do return 0
	t.path = path
	key := gen_tune_gpu_key(ctx)
	defer delete(key)
	t.file = {version = GEN_TUNE_VER, gpu_key = strings.clone(key), device = strings.clone(ctx.device_name)}
	if refresh || !os.exists(path) do return 0
	f, ok := gen_tune_file_load(path)
	if !ok || f.version != GEN_TUNE_VER || f.gpu_key != key {
		fmt.eprintfln("tune: ignoring stale/unreadable cache %s", path)
		return 0
	}
	for e in f.entries {
		t.cfgs[GenTuneKey{e.t, e.n, e.k, e.mb}] = GenTuneCfg{e.wg, e.rows, e.sk, e.sp ? e.t + 1 : 0}
		append(&t.file.entries, e)
	}
	return len(t.file.entries)
}

gen_tune_cache_put :: proc(t: ^GenTune, key: GenTuneKey, r: GenTuneResult) {
	t.cfgs[key] = r.cfg
	e := GenTuneEntry{key.w_type, key.n, key.k, key.mb, r.cfg.wg_x, r.cfg.rows, r.cfg.split_k, r.cfg.spec_ty != 0, r.best_us, r.base_us}
	for &x in t.file.entries {
		if x.t == e.t && x.n == e.n && x.k == e.k && x.mb == e.mb {x = e; return}
	}
	append(&t.file.entries, e)
}

// ---------------------------------------------------------------- benchmark of one unit

@(private = "file")
Bench :: struct {
	ctx:        ^VkCtx,
	cb:         vk.CommandBuffer,
	acts, stage, dummy: Buffer,
	ty, N, K, M, mb: u32,
	x_off, y_ref, y_c, sp_off: u32,
	addrs:      []u64,
}

@(private = "file")
bench_record :: proc(b: ^Bench, p: Pipeline, cfg: GenTuneCfg, n: int, y_off: u32) {
	for i in 0 ..< n {
		gen_mv_record(b.ctx, b.cb, p, cfg, b.addrs[i % len(b.addrs)], b.ty, b.N, b.K, b.x_off, y_off, b.M, 0, 1, 0xFFFFFFFF, b.sp_off)
		cmd_barrier(b.cb)
	}
}

// one run writing y_off, read back to `out` (len M * N)
@(private = "file")
bench_run :: proc(b: ^Bench, p: Pipeline, cfg: GenTuneCfg, y_off: u32, out: []f32) {
	cmd_begin(b.ctx, b.cb, true)
	vk.CmdFillBuffer(b.cb, b.acts.buf, vk.DeviceSize(y_off) * 4, vk.DeviceSize(b.M * b.N) * 4, 0xFFFFFFFF) // NaN pattern: unwritten rows fail parity
	cmd_barrier(b.cb)
	bench_record(b, p, cfg, 1, y_off)
	region := vk.BufferCopy{srcOffset = vk.DeviceSize(y_off) * 4, dstOffset = 0, size = vk.DeviceSize(b.M * b.N) * 4}
	vk.CmdCopyBuffer(b.cb, b.acts.buf, b.stage.buf, 1, &region)
	cmd_end(b.cb)
	submit_wait(b.ctx, b.cb)
	copy(out, slice.reinterpret([]f32, b.stage.mapped[:int(b.M * b.N) * 4]))
}

// min over GEN_TUNE_SAMPLES of the per-iteration GPU time (us) of up to GEN_TUNE_ITERS back-to-back runs.
// The warm-up (GEN_TUNE_WARMUP runs) also gives a first estimate: a config slower than 2x `cutoff` stops there, and
// slow kernels use fewer iterations so one submit stays well under the fence timeout.
@(private = "file")
bench_time :: proc(b: ^Bench, p: Pipeline, cfg: GenTuneCfg, cutoff: f64 = max(f64)) -> f64 {
	read :: proc(b: ^Bench, n: int) -> f64 {
		ts: [2]u64
		res := vk.GetQueryPoolResults(b.ctx.device, b.ctx.query_pool, 0, 2, size_of(ts), &ts[0], 8, {._64, .WAIT})
		assert(res == .SUCCESS)
		return f64(ts[1] - ts[0]) * b.ctx.timestamp_ns / 1e3 / f64(n)
	}
	rec :: proc(b: ^Bench, p: Pipeline, cfg: GenTuneCfg, n: int) {
		cmd_begin(b.ctx, b.cb, true)
		vk.CmdResetQueryPool(b.cb, b.ctx.query_pool, 0, 2)
		vk.CmdWriteTimestamp(b.cb, {.TOP_OF_PIPE}, b.ctx.query_pool, 0)
		bench_record(b, p, cfg, n, b.y_c)
		vk.CmdWriteTimestamp(b.cb, {.BOTTOM_OF_PIPE}, b.ctx.query_pool, 1)
		cmd_end(b.cb)
		submit_wait(b.ctx, b.cb)
	}
	rec(b, p, cfg, GEN_TUNE_WARMUP)
	warm := read(b, GEN_TUNE_WARMUP)
	if warm > 2 * cutoff do return warm
	iters := clamp(int(300000 / max(warm, 1)), 1, GEN_TUNE_ITERS)
	best := max(f64)
	for _ in 0 ..< GEN_TUNE_SAMPLES {
		rec(b, p, cfg, iters)
		best = min(best, read(b, iters))
	}
	return best
}

@(private = "file")
xorshift :: proc(s: ^u64) -> u32 {
	s^ ~= s^ << 13
	s^ ~= s^ >> 7
	s^ ~= s^ << 17
	return u32(s^ >> 16)
}

// Benchmark every valid candidate for (ty, N, K, mb) on the weight tensors at BDA `addrs` (rotated across iterations).
// NOTE: rebinds the global descriptor set to scratch buffers; callers that own a model must re-bind afterwards.
gen_tune_unit :: proc(ctx: ^VkCtx, ty, N, K, mb: u32, addrs: []u64, pipes: ^map[GenTuneCfg]Pipeline, oracle: ^Pipeline = nil) -> (res: GenTuneResult) {
	b := Bench{ctx = ctx, ty = ty, N = N, K = K, mb = mb, M = mb == 0 ? 1 : GEN_TUNE_M_PREFILL, addrs = addrs}
	xn := int(b.M * K)
	yn := int(b.M * N)
	b.x_off = 0
	b.y_ref = u32(align_up(xn, 64))
	b.y_c = b.y_ref + u32(align_up(yn, 64))
	b.sp_off = b.y_c + u32(align_up(yn, 64))
	sp_n := mb == 0 ? int(GEN_TUNE_SPLIT_MAX * N) : 0
	b.acts = buffer_create(ctx, (int(b.sp_off) + sp_n) * 4, .Device)
	b.stage = buffer_create(ctx, max(xn, yn) * 4, .Host)
	b.dummy = buffer_create(ctx, 256, .Device)
	b.cb = cmd_alloc(ctx)
	defer {
		vk.FreeCommandBuffers(ctx.device, ctx.cmd_pool, 1, &b.cb)
		buffer_destroy(ctx, &b.acts); buffer_destroy(ctx, &b.stage); buffer_destroy(ctx, &b.dummy)
	}
	vk_bind_buffers(ctx, {&b.dummy, &b.acts, &b.dummy, &b.dummy, &b.dummy})

	// X ~ U(-1, 1)
	xs := slice.reinterpret([]f32, b.stage.mapped[:xn * 4])
	seed := u64(0x9E3779B97F4A7C15) ~ u64(N) * 0x100000001B3 ~ u64(K)
	for i in 0 ..< xn do xs[i] = f32(xorshift(&seed)) / 4294967296.0 * 2 - 1
	cmd_begin(ctx, b.cb, true)
	xr := vk.BufferCopy{srcOffset = 0, dstOffset = 0, size = vk.DeviceSize(xn * 4)}
	vk.CmdCopyBuffer(b.cb, b.stage.buf, b.acts.buf, 1, &xr)
	cmd_end(b.cb)
	submit_wait(ctx, b.cb)

	ref_y := make([]f32, yn, context.temp_allocator)
	cur_y := make([]f32, yn, context.temp_allocator)
	orc_y := make([]f32, yn, context.temp_allocator)
	ref_cfg := GenTuneCfg{64, 1, 1, ty + 1}
	p_ref := gen_tune_pipe(ctx, pipes, ref_cfg)
	if gen_tune_verbose do fmt.eprintfln("tune: unit t=%d N=%d K=%d mb=%d: reference run", ty, N, K, mb)
	bench_run(&b, p_ref, ref_cfg, b.y_ref, ref_y)
	if gen_tune_verbose do fmt.eprintln("tune: reference done")
	have_orc := oracle != nil
	if have_orc {
		bench_run(&b, oracle^, GEN_TUNE_REF, b.y_c, orc_y)
		for i in 0 ..< yn do res.ref_orc_err = max(res.ref_orc_err, f64(abs(ref_y[i] - orc_y[i])))
		if !(res.ref_orc_err == res.ref_orc_err) do res.ref_orc_err = math.INF_F64
	}
	for v in ref_y do if v != v || abs(v) == math.INF_F32 {
		fmt.eprintfln("tune: reference output of t=%d %dx%d contains NaN/Inf; not tuning", ty, N, K)
		res.cfg = ref_cfg
		return
	}

	res.base_us = min(bench_time(&b, p_ref, ref_cfg), bench_time(&b, p_ref, ref_cfg)) // twice: the first also ramps the GPU clocks
	res.best_us = res.base_us
	res.cfg = ref_cfg
	res.ok = true
	cands := gen_tune_cands(ctx, ty, N, K, mb)
	for cfg in cands {
		if cfg == ref_cfg do continue
		res.n_cand += 1
		if gen_tune_verbose do fmt.eprintfln("tune: cand %v mb=%d N=%d K=%d", cfg, mb, N, K)
		p := gen_tune_pipe(ctx, pipes, cfg)
		bench_run(&b, p, cfg, b.y_c, cur_y)
		mx, sum: f64
		for i in 0 ..< yn {
			e := f64(abs(cur_y[i] - ref_y[i]))
			if !(e == e) do e = math.INF_F64 // NaN
			mx = max(mx, e)
			sum += e
		}
		if mx >= GEN_TUNE_TOL {
			res.n_rejected += 1
			continue
		}
		us := bench_time(&b, p, cfg, res.best_us)
		if us < res.best_us * GEN_TUNE_MARGIN {
			res.best_us = us
			res.cfg = cfg
			res.max_err, res.mean_err = mx, sum / f64(yn)
		}
	}
	if have_orc {
		p := gen_tune_pipe(ctx, pipes, res.cfg)
		bench_run(&b, p, res.cfg, b.y_c, cur_y)
		for i in 0 ..< yn do res.best_orc_err = max(res.best_orc_err, f64(abs(cur_y[i] - orc_y[i])))
	}
	return
}

// ---------------------------------------------------------------- GenModel integration

@(private = "file")
tune_add_mat :: proc(m: ^GenModel, keys: ^map[GenTuneKey][dynamic]u64, W: GenMat) {
	if W.N == 0 || W.host_w != nil || W.mt12 != 0 || W.type == .GPTQ_4 || W.type == .NANOQUANT do return
	if _, _, ok := gen_block_info(u32(W.type)); !ok do return
	for mb in 0 ..< u32(2) {
		k := GenTuneKey{u32(W.type), W.N, W.K, mb}
		if k not_in keys do keys[k] = make([dynamic]u64, context.temp_allocator)
		arr := &keys[k]
		a := m.w_bda + W.byte_off
		if len(arr) < 16 && !slice.contains(arr[:], a) do append(arr, a)
	}
}

gen_tune_collect :: proc(m: ^GenModel) -> map[GenTuneKey][dynamic]u64 {
	keys := make(map[GenTuneKey][dynamic]u64, context.temp_allocator)
	for &L in m.layers {
		if !L.on_gpu do continue
		for W in ([?]GenMat{L.wq, L.wk, L.wv, L.wgate, L.wo, L.in_proj, L.out_proj, L.ffn_gate, L.ffn_up, L.ffn_down}) do tune_add_mat(m, &keys, W)
	}
	tune_add_mat(m, &keys, m.output)
	return keys
}

// Called before the activation layout: decides the tuning mode, opens the cache and returns the f32 count of the
// split-K partial region that `acts` must reserve (0 = none).
gen_tune_prepare :: proc(m: ^GenModel) -> u32 {
	t := &m.tune
	if gen_tune_req.no_tune || m.use_gemm || m.gemm_eq || m.mat_hook != nil || m.dory != nil do return 0
	env := os.get_env("GOJO_TUNE", context.temp_allocator)
	want := gen_tune_req.tune || gen_tune_req.refresh || env == "1"
	cached := gen_tune_cache_open(m.ctx, t, gen_tune_req.refresh)
	if cached == 0 && !want do return 0
	t.active = true
	max_n: u32
	for &L in m.layers {
		if !L.on_gpu do continue
		for W in ([?]GenMat{L.wq, L.wk, L.wv, L.wgate, L.wo, L.in_proj, L.out_proj, L.ffn_gate, L.ffn_up, L.ffn_down}) do max_n = max(max_n, W.N)
	}
	max_n = max(max_n, m.output.N)
	t.split_cap = GEN_TUNE_SPLIT_MAX * max_n
	return t.split_cap
}

// After weights are resident and `p_mv` exists: tune missing units (when requested) and instantiate the winning pipelines.
gen_tune_init :: proc(m: ^GenModel, rebind: [NUM_BINDINGS]^Buffer) {
	t := &m.tune
	if !t.active do return
	ctx := m.ctx
	env := os.get_env("GOJO_TUNE", context.temp_allocator)
	want := gen_tune_req.tune || gen_tune_req.refresh || env == "1"
	t.pipes[GEN_TUNE_REF] = m.p_mv
	keys := gen_tune_collect(m)
	if want {
		units := make([dynamic]GenTuneKey, context.temp_allocator)
		for k in keys do if k not_in t.cfgs do append(&units, k)
		slice.sort_by(units[:], proc(a, b: GenTuneKey) -> bool {
			if a.w_type != b.w_type do return a.w_type < b.w_type
			if a.n != b.n do return a.n < b.n
			if a.k != b.k do return a.k < b.k
			return a.mb < b.mb
		})
		if len(units) > 0 do fmt.eprintfln("tune: benchmarking %d unit(s) on %s (cache %s)", len(units), ctx.device_name, t.path)
		t0 := time.now()
		for k in units {
			r := gen_tune_unit(ctx, k.w_type, k.n, k.k, k.mb, keys[k][:], &t.pipes)
			gen_tune_cache_put(t, k, r)
			fmt.eprintfln("tune: %-8v N=%-6d K=%-6d %s -> wg=%d rows=%d splitk=%d  %.1f -> %.1f us (%.2fx, %d/%d rejected)",
				GGML_Type(k.w_type), k.n, k.k, k.mb == 0 ? "decode " : "prefill", r.cfg.wg_x, r.cfg.rows, r.cfg.split_k,
				r.base_us, r.best_us, r.base_us / max(r.best_us, 1e-9), r.n_rejected, r.n_cand)
		}
		if len(units) > 0 {
			vk_bind_buffers(ctx, rebind)
			if t.path != "" && gen_tune_file_save(t.path, &t.file) {
				fmt.eprintfln("tune: saved %d entries to %s (%.1f s)", len(t.file.entries), t.path, time.duration_seconds(time.since(t0)))
			} else do fmt.eprintln("tune: warning: could not write cache file")
		}
	}
	// instantiate only the winners the model actually uses
	for k in keys {
		cfg, ok := t.cfgs[k]
		if !ok || cfg == GEN_TUNE_REF do continue
		gen_tune_pipe(ctx, &t.pipes, cfg)
	}
}

// Pipeline + config gen_mv must use for this matmul.
gen_tune_select :: proc(m: ^GenModel, W: GenMat, M: u32) -> (Pipeline, GenTuneCfg) {
	if m.tune.active {
		if cfg, ok := m.tune.cfgs[GenTuneKey{u32(W.type), W.N, W.K, M > 1 ? 1 : 0}]; ok {
			if p, pok := m.tune.pipes[cfg]; pok && (cfg.split_k == 1 || (M == 1 && cfg.split_k * W.N <= m.tune.split_cap)) do return p, cfg
		}
	}
	return m.p_mv, GEN_TUNE_REF
}

gen_tune_destroy :: proc(m: ^GenModel) {
	t := &m.tune
	// pipelines are left to device teardown: destroying specialization-constant pipelines here corrupts the heap at exit on the NVIDIA driver
	delete(t.pipes)
	delete(t.cfgs)
	delete(t.file.entries)
	t^ = {}
}

// ---------------------------------------------------------------- `gojo tune-test`

@(private = "file")
fill_blob :: proc(blob: []u8, ty: GGML_Type, seed: ^u64) {
	// random payload, then finite f16 scale fields
	for i := 0; i + 8 <= len(blob); i += 8 {
		v := u64(xorshift(seed)) | (u64(xorshift(seed)) << 32)
		(^u64)(&blob[i])^ = v
	}
	for i := len(blob) &~ 7; i < len(blob); i += 1 do blob[i] = u8(xorshift(seed))
	_, bb, _ := gen_block_info(u32(ty))
	rnd :: proc(seed: ^u64, lo, hi: f32) -> f32 {return lo + (hi - lo) * (f32(xorshift(seed)) / 4294967296.0)}
	put_h :: proc(b: []u8, off: int, seed: ^u64, lo, hi: f32) {
		(^u16)(&b[off])^ = transmute(u16)f16(rnd(seed, lo, hi))
	}
	scales :: proc(blob: []u8, bb: int, seed: ^u64, offs: []int, lo, hi: f32) {
		for o := 0; o < len(blob); o += bb do for off in offs do put_h(blob, o + off, seed, lo, hi)
	}
	#partial switch ty {
	case .F32:
		for i := 0; i + 4 <= len(blob); i += 4 do (^f32)(&blob[i])^ = rnd(seed, -0.1, 0.1)
	case .F16:
		for i := 0; i + 2 <= len(blob); i += 2 do put_h(blob, i, seed, -0.1, 0.1)
	case .BF16:
		for i := 0; i + 2 <= len(blob); i += 2 do (^u16)(&blob[i])^ = u16(transmute(u32)rnd(seed, -0.1, 0.1) >> 16)
	case .Q4_0, .IQ4_NL: scales(blob, bb, seed, {0}, 0.002, 0.02)
	case .Q8_0: scales(blob, bb, seed, {0}, 0.0005, 0.005)
	case .Q4_K, .Q5_K: scales(blob, bb, seed, {0, 2}, 0.0002, 0.002)
	case .Q6_K: scales(blob, bb, seed, {208}, 0.0002, 0.002)
	case .Q2_K: scales(blob, bb, seed, {80, 82}, 0.0002, 0.002)
	case .Q3_K: scales(blob, bb, seed, {108}, 0.0002, 0.002)
	case .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S, .IQ4_XS: scales(blob, bb, seed, {0}, 0.0002, 0.002)
	}
}

// Uploads `copies` random weight tensors (N rows x K) and returns their BDAs.
@(private = "file")
make_weights :: proc(ctx: ^VkCtx, ty: GGML_Type, N, K: u32, copies_max: int, seed: ^u64) -> (wb: Buffer, addrs: []u64, wbytes: int) {
	wbytes = gen_row_bytes(u32(ty), K) * int(N)
	blob := make([]u8, wbytes)
	defer delete(blob)
	fill_blob(blob, ty, seed)
	copies := clamp((256 << 20) / wbytes, 1, copies_max)
	stride := align_up(wbytes, 256)
	wb = buffer_create(ctx, stride * copies, .Device, bda = true)
	up: Uploader
	uploader_init(ctx, &up, 64 << 20)
	for c in 0 ..< copies {
		for off := 0; off < wbytes; {
			n := min(wbytes - off, 32 << 20)
			copy(uploader_alloc(ctx, &up, &wb, c * stride + off, n), blob[off:off + n])
			off += n
		}
	}
	uploader_destroy(ctx, &up)
	base := buffer_address(ctx, wb)
	addrs = make([]u64, copies, context.temp_allocator)
	for c in 0 ..< copies do addrs[c] = base + u64(c * stride)
	return
}

// Correctness sweep over all 17 GGML types: reference + stress configs vs the per-element oracle (generic_mv_ref).
@(private = "file")
all_types_sweep :: proc(ctx: ^VkCtx, pipes: ^map[GenTuneCfg]Pipeline, oracle: ^Pipeline, seed: ^u64) -> (fails: int) {
	types := [?]GGML_Type{.F32, .F16, .BF16, .Q4_0, .Q8_0, .Q2_K, .Q3_K, .Q4_K, .Q5_K, .Q6_K, .IQ4_NL, .IQ4_XS, .IQ3_S, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS}
	cfgs := [?]GenTuneCfg{{64, 1, 1, 1}, {64, 8, 1, 1}, {128, 2, 1, 1}, {256, 4, 1, 1}, {128, 4, 2, 1}, {256, 8, 4, 1}} // spec_ty 1 = "bake this type" (patched per type below)
	fmt.println("--- all-types sweep: N=70, K=512 (F32/F16/BF16 also K=1002: tail), max_abs_err vs per-element oracle ---")
	for ty in types {
		Ks := [2]u32{512, 1002}
		nk := ty == .F32 || ty == .F16 || ty == .BF16 ? 2 : 1
		for ki in 0 ..< nk {
			K := Ks[ki]
			wb, addrs, _ := make_weights(ctx, ty, 70, K, 1, seed)
			line := fmt.tprintf("%-8v K=%-5d", ty, K)
			ok := true
			for mb in 0 ..< u32(2) {
				for cfg_in in cfgs {
					cfg := cfg_in
					if cfg.spec_ty != 0 do cfg.spec_ty = u32(ty) + 1
					if mb == 1 && cfg.split_k > 1 do continue
					r := gen_tune_check(ctx, u32(ty), 70, K, mb, addrs, pipes, oracle, cfg)
					e := max(r.best_orc_err, r.ref_orc_err)
					good := e < GEN_TUNE_TOL
					ok &&= good
					if !good do line = fmt.tprintf("%s  M%d(%d,%d,%d)=%.1e", line, mb == 0 ? 1 : GEN_TUNE_M_PREFILL, cfg.wg_x, cfg.rows, cfg.split_k, e)
				}
			}
			fmt.printfln("%s %s", line, ok ? "OK" : "FAIL")
			if !ok do fails += 1
			buffer_destroy(ctx, &wb)
		}
	}
	return
}

cmd_tune_test :: proc(ctx: ^VkCtx) {
	gen_tune_verbose = os.get_env("GOJO_TUNE_VERBOSE", context.temp_allocator) != ""
	fmt.printfln("tune-test on %s (subgroup %d), tolerance max_abs_err < %.0e vs (64,1,1); cache v%s", ctx.device_name, ctx.subgroup_size, GEN_TUNE_TOL, GEN_TUNE_VER)
	t: GenTune
	t0 := time.now()
	nc := gen_tune_cache_open(ctx, &t, gen_tune_req.refresh)
	load_ms := time.duration_milliseconds(time.since(t0))
	fmt.printfln("cache: %s (%d entries loaded in %.2f ms)", t.path, nc, load_ms)

	pipes := make(map[GenTuneCfg]Pipeline)
	pipes[GEN_TUNE_REF] = pipeline_create(ctx, "generic_mv", SPV_GEN_MV) // un-specialized, exactly what GenModel.p_mv / the other backends use
	oracle_fast := pipeline_create(ctx, "generic_mv_ref_fast", SPV_GEN_MV_REF_FAST)
	oracle_iq := pipeline_create(ctx, "generic_mv_ref", SPV_GEN_MV_REF)
	oracle := oracle_fast
	types := [?]GGML_Type{.Q4_0, .Q4_K, .Q6_K, .Q8_0, .F16}
	shapes := [?][2]u32{{4096, 4096}, {11008, 4096}, {4096, 11008}, {512, 4096}, {32000, 4096}} // N x K
	fails := 0
	hits, misses := 0, 0
	if os.get_env("GOJO_TUNE_SWEEP_ONLY", context.temp_allocator) != "" { // dev: correctness sweep only
		sd := u64(0xD1B54A32D192ED03)
		if all_types_sweep(ctx, &pipes, &oracle_iq, &sd) > 0 do os.exit(1)
		return
	}
	sum_dec, sum_pre: f64
	n_dec, n_pre: int
	seed := u64(0xD1B54A32D192ED03)
	tune_us_total: f64
	ucount: int
	fmt.println("type    N      K      M   cfg(wg,rows,sk)  base_us  tuned_us  speedup  base_GB/s  tuned_GB/s  max_err   mean_err  vs-oracle   cache")
	for ty in types {
		for sh in shapes {
			N, K := sh[0], sh[1]
			wb, addrs, wbytes := make_weights(ctx, ty, N, K, 8, &seed)
			for mb in 0 ..< u32(2) {
				key := GenTuneKey{u32(ty), N, K, mb}
				cached_cfg, hit := t.cfgs[key]
				r: GenTuneResult
				t1 := time.now()
				if hit {
					hits += 1
					// re-measure baseline and the cached winner (parity vs reference + oracle) without a grid search
					r = gen_tune_check(ctx, u32(ty), N, K, mb, addrs, &pipes, &oracle, cached_cfg)
				} else {
					misses += 1
					r = gen_tune_unit(ctx, u32(ty), N, K, mb, addrs, &pipes, &oracle)
					gen_tune_cache_put(&t, key, r)
					tune_us_total += time.duration_microseconds(time.since(t1))
				}
				ucount += 1
				M := mb == 0 ? 1 : GEN_TUNE_M_PREFILL
				gbs :: proc(bytes: int, us: f64) -> f64 {return f64(bytes) / us / 1e3}
				orc := max(r.ref_orc_err, r.best_orc_err)
				pass := r.ok && r.max_err < GEN_TUNE_TOL && orc < GEN_TUNE_TOL
				if !pass do fails += 1
				sp := r.base_us / max(r.best_us, 1e-9)
				if mb == 0 {sum_dec += sp; n_dec += 1} else {sum_pre += sp; n_pre += 1}
				fmt.printfln("%-7v %-6d %-6d %-3d (%3d,%d,%d)        %8.1f %8.1f  %6.2fx  %9.1f  %9.1f  %.1e  %.1e  %.1e   %s %s",
					ty, N, K, M, r.cfg.wg_x, r.cfg.rows, r.cfg.split_k, r.base_us, r.best_us, sp, gbs(wbytes, r.base_us), gbs(wbytes, r.best_us),
					r.max_err, r.mean_err, orc, hit ? "hit " : "miss", pass ? "OK" : "FAIL")
			}
			buffer_destroy(ctx, &wb)
		}
	}
	fails += all_types_sweep(ctx, &pipes, &oracle_iq, &seed)
	// save + reload timing
	if len(t.file.entries) > 0 && t.path != "" {
		t2 := time.now()
		saved := misses > 0 ? gen_tune_file_save(t.path, &t.file) : true
		save_ms := time.duration_milliseconds(time.since(t2))
		t3 := time.now()
		t2cfg: GenTune
		n2 := gen_tune_cache_open(ctx, &t2cfg, false)
		reload_ms := time.duration_milliseconds(time.since(t3))
		fmt.printfln("cache: %d entries, save %.2f ms (%v%s), reload %.2f ms (%d entries)", len(t.file.entries), save_ms, saved, misses > 0 ? "" : ", skipped: no new entries", reload_ms, n2)
		if n2 != len(t.file.entries) {
			fmt.println("tune-test: FAIL cache round trip entry count mismatch")
			fails += 1
		}
	}
	fmt.printfln("cache hits %d, misses (tuned now, %.1f s) %d", hits, tune_us_total / 1e6, misses)
	fmt.printfln("mean speedup: decode %.2fx (%d units), prefill %.2fx (%d units)", sum_dec / max(f64(n_dec), 1), n_dec, sum_pre / max(f64(n_pre), 1), n_pre)
	if fails > 0 {
		fmt.printfln("tune-test: %d unit(s) FAILED", fails)
		os.exit(1)
	}
	fmt.println("tune-test: all units OK")
}

// Cache-hit path of tune-test: time baseline and `cfg`, verify cfg against the reference and the oracle.
@(private = "file")
gen_tune_check :: proc(ctx: ^VkCtx, ty, N, K, mb: u32, addrs: []u64, pipes: ^map[GenTuneCfg]Pipeline, oracle: ^Pipeline, cfg: GenTuneCfg) -> (res: GenTuneResult) {
	b := Bench{ctx = ctx, ty = ty, N = N, K = K, mb = mb, M = mb == 0 ? 1 : GEN_TUNE_M_PREFILL, addrs = addrs}
	xn := int(b.M * K)
	yn := int(b.M * N)
	b.y_ref = u32(align_up(xn, 64))
	b.y_c = b.y_ref + u32(align_up(yn, 64))
	b.sp_off = b.y_c + u32(align_up(yn, 64))
	sp_n := mb == 0 ? int(GEN_TUNE_SPLIT_MAX * N) : 0
	b.acts = buffer_create(ctx, (int(b.sp_off) + sp_n) * 4, .Device)
	b.stage = buffer_create(ctx, max(xn, yn) * 4, .Host)
	b.dummy = buffer_create(ctx, 256, .Device)
	b.cb = cmd_alloc(ctx)
	defer {
		vk.FreeCommandBuffers(ctx.device, ctx.cmd_pool, 1, &b.cb)
		buffer_destroy(ctx, &b.acts); buffer_destroy(ctx, &b.stage); buffer_destroy(ctx, &b.dummy)
	}
	vk_bind_buffers(ctx, {&b.dummy, &b.acts, &b.dummy, &b.dummy, &b.dummy})
	xs := slice.reinterpret([]f32, b.stage.mapped[:xn * 4])
	seed := u64(0x9E3779B97F4A7C15) ~ u64(N) * 0x100000001B3 ~ u64(K)
	for i in 0 ..< xn do xs[i] = f32(xorshift(&seed)) / 4294967296.0 * 2 - 1
	cmd_begin(ctx, b.cb, true)
	xr := vk.BufferCopy{srcOffset = 0, dstOffset = 0, size = vk.DeviceSize(xn * 4)}
	vk.CmdCopyBuffer(b.cb, b.stage.buf, b.acts.buf, 1, &xr)
	cmd_end(b.cb)
	submit_wait(ctx, b.cb)

	ref_y := make([]f32, yn, context.temp_allocator)
	cur_y := make([]f32, yn, context.temp_allocator)
	orc_y := make([]f32, yn, context.temp_allocator)
	ref_cfg := GenTuneCfg{64, 1, 1, ty + 1}
	p_ref := gen_tune_pipe(ctx, pipes, ref_cfg)
	p_c := gen_tune_pipe(ctx, pipes, cfg)
	bench_run(&b, p_ref, ref_cfg, b.y_ref, ref_y)
	bench_run(&b, oracle^, GEN_TUNE_REF, b.y_c, orc_y)
	bench_run(&b, p_c, cfg, b.y_c, cur_y)
	mx, sum: f64
	for i in 0 ..< yn {
		e := f64(abs(cur_y[i] - ref_y[i]))
		if !(e == e) do e = math.INF_F64
		mx = max(mx, e); sum += e
		eo := f64(abs(ref_y[i] - orc_y[i]))
		if !(eo == eo) do eo = math.INF_F64
		res.ref_orc_err = max(res.ref_orc_err, eo)
		ec := f64(abs(cur_y[i] - orc_y[i]))
		if !(ec == ec) do ec = math.INF_F64
		res.best_orc_err = max(res.best_orc_err, ec)
	}
	res.cfg = cfg
	res.max_err, res.mean_err = mx, sum / f64(yn)
	res.base_us = bench_time(&b, p_ref, ref_cfg)
	res.best_us = bench_time(&b, p_c, cfg)
	res.ok = true
	return
}
