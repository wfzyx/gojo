package gojo

import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:time"
import "base:intrinsics"
import vk "vendor:vulkan"

Args :: struct {
	cmd:      string,
	model:    string,
	file:     string,
	n_prompt: int,
	n_gen:    int,
	reps:     int,
	n_ctx:    int,
	ubatch:   int,
	chunks:   int,
	tokens:   string,
	device:   int,
	decode_prefill: bool,
}

usage :: proc() {
	fmt.eprintln(`gojo - LFM3 inference engine (Odin + Vulkan)
usage:
  gojo bench -m model.gguf [-p 512] [-n 128] [-r 5] [-c ctx]
  gojo kld   -m model.gguf -f base.kld [--chunks N]
  gojo gen   -m model.gguf --tokens 1,2,3 [-n 32]
  gojo mem   -m model.gguf [-c ctx]      (print memory plan, then idle 3s for external measurement)`)
}

parse_args :: proc() -> (a: Args, ok: bool) {
	args := os.args
	if len(args) < 2 do return
	a.cmd = args[1]
	a.n_prompt = 512
	a.n_gen = 128
	a.reps = 5
	a.n_ctx = 0
	a.ubatch = 512
	a.chunks = -1
	a.device = -1
	for i := 2; i < len(args); i += 1 {
		k := args[i]
		v := i + 1 < len(args) ? args[i + 1] : ""
		switch k {
		case "-m": a.model = v; i += 1
		case "-f": a.file = v; i += 1
		case "-p": a.n_prompt = atoi(v); i += 1
		case "-n": a.n_gen = atoi(v); i += 1
		case "-r": a.reps = atoi(v); i += 1
		case "-c": a.n_ctx = atoi(v); i += 1
		case "-ub": a.ubatch = atoi(v); i += 1
		case "--chunks": a.chunks = atoi(v); i += 1
		case "--tokens": a.tokens = v; i += 1
		case "--device": a.device = atoi(v); i += 1
		case "--decode-prefill": a.decode_prefill = true
		case: fmt.eprintln("unknown arg", k); return
		}
	}
	ok = a.model != ""
	return
}

main :: proc() {
	a, ok := parse_args()
	if !ok {usage(); os.exit(1)}
	ctx: VkCtx
	vk_init(&ctx, a.device)
	fmt.eprintfln("device: %s (subgroup %d, coopmat %v)", ctx.device_name, ctx.subgroup_size, ctx.coopmat)
	switch a.cmd {
	case "bench": cmd_bench(&ctx, a)
	case "kld":   cmd_kld(&ctx, a)
	case "gen":   cmd_gen(&ctx, a)
	case "mem":   cmd_mem(&ctx, a)
	case "dbg":   cmd_dbg(&ctx, a)
	case "logits": cmd_logits(&ctx, a)
	case "bw":
		m: Model
		if !model_load(&m, &ctx, a.model, 512, 512) do return
		spv := #load("../build/shaders/bwtest.spv")
		p := pipeline_create(&ctx, "bw", spv, nil, 32)
		n4 := u32(m.weights.size / 16)
		for grid in ([]u32{46, 92, 184, 368, 736, 1472}) {
			cb := m.work_cb
			cmd_begin(&ctx, cb, true)
			vk.CmdResetQueryPool(cb, ctx.query_pool, 0, 2)
			vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, ctx.query_pool, 0)
			for _ in 0 ..< 10 {
				push := [2]u32{n4, m.act.scratch}
				cmd_dispatch(cb, &ctx, p, grid, 1, 1, push[:])
			}
			vk.CmdWriteTimestamp(cb, {.BOTTOM_OF_PIPE}, ctx.query_pool, 1)
			cmd_end(cb)
			submit_wait(&ctx, cb)
			ts: [2]u64
			vk.GetQueryPoolResults(ctx.device, ctx.query_pool, 0, 2, 16, &ts[0], 8, {._64, .WAIT})
			dt := f64(ts[1] - ts[0]) * ctx.timestamp_ns * 1e-9
			fmt.printfln("grid %5d: %.1f GB/s", grid, 10 * f64(m.weights.size) / dt / 1e9)
		}
	case "profp":
		if g := os.get_env("GOJO_ACC16", context.temp_allocator); g != "" do MM_ACC16 = u32(atoi(g))
		if g := os.get_env("GOJO_PROMO", context.temp_allocator); g != "" do ACC16_PROMO = u32(atoi(g))
		if g := os.get_env("GOJO_SMALLN", context.temp_allocator); g != "" do SMALL_BM_N = u32(atoi(g))
		if g := os.get_env("GOJO_CM2", context.temp_allocator); g != "" {
			f := strings.split(g, ",", context.temp_allocator)
			CM2_NT = u32(atoi(f[0])); CM2_BM = u32(atoi(f[1])); CM2_BN = u32(atoi(f[2])); CM2_UNROLL = u32(atoi(f[3]))
		}
		m: Model
		if !model_load(&m, &ctx, a.model, u32(a.n_ctx > 0 ? a.n_ctx : 4096), u32(a.ubatch)) do return
		toks := make([]i32, a.n_prompt)
		for &t in toks do t = 1000
		model_prefill(&m, toks, false)
		model_reset(&m)
		prof.enabled = true
		model_prefill(&m, toks, false)
		prof_report(&m)
	case "prof":
		prof.enabled = true
		if g := os.get_env("GOJO_GRID", context.temp_allocator); g != "" do MV_GRID = u32(atoi(g))
		if g := os.get_env("GOJO_RS", context.temp_allocator); g != "" do RPW_SWIGLU = u32(atoi(g))
		if g := os.get_env("GOJO_RD", context.temp_allocator); g != "" do RPW_DOWN = u32(atoi(g))
		m: Model
		if !model_load(&m, &ctx, a.model, u32(a.n_ctx > 0 ? a.n_ctx : 4096), u32(a.ubatch)) do return
		for i in 0 ..< max(a.n_prompt, 1) do model_decode(&m, 1)
		prof_report(&m)
	case: usage(); os.exit(1)
	}
}

// Process `toks` starting at the model's current position. If all_logits, returns logits for every token.
prefill :: proc(m: ^Model, toks: []i32, all_logits: bool, decode_prefill: bool) -> []f32 {
	if decode_prefill {
		out: [dynamic]f32
		for t in toks {
			l := model_decode(m, t)
			if all_logits do append(&out, ..l)
		}
		if all_logits do return out[:]
		return ([^]f32)(m.io.mapped)[:N_VOCAB]
	}
	return model_prefill(m, toks, all_logits)
}

cmd_gen :: proc(ctx: ^VkCtx, a: Args) {
	m: Model
	n_ctx := a.n_ctx > 0 ? a.n_ctx : 4096
	if !model_load(&m, ctx, a.model, u32(n_ctx), u32(a.ubatch)) do return
	toks: [dynamic]i32
	for s in strings.split(a.tokens, ",") do append(&toks, i32(atoi(s)))
	logits := prefill(&m, toks[:], false, a.decode_prefill)
	out: [dynamic]i32
	for _ in 0 ..< a.n_gen {
		best := i32(slice.max_index(logits))
		append(&out, best)
		logits = model_decode(&m, best)
	}
	fmt.println(out[:])
}

cmd_bench :: proc(ctx: ^VkCtx, a: Args) {
	m: Model
	n_ctx := a.n_ctx > 0 ? a.n_ctx : a.n_prompt + a.n_gen
	if !model_load(&m, ctx, a.model, u32(n_ctx), u32(a.ubatch)) do return
	toks := make([]i32, a.n_prompt)
	for &t in toks do t = i32(rand.int_max(N_VOCAB))
	// warmup
	model_reset(&m)
	if a.n_prompt > 0 do prefill(&m, toks, false, a.decode_prefill)
	if a.n_gen > 0 do model_decode(&m, 1)
	pp: [dynamic]f64
	tg: [dynamic]f64
	for _ in 0 ..< a.reps {
		if a.n_prompt > 0 {
			model_reset(&m)
			t0 := time.tick_now()
			prefill(&m, toks, false, a.decode_prefill)
			dt := time.duration_seconds(time.tick_since(t0))
			append(&pp, f64(a.n_prompt) / dt)
		}
		if a.n_gen > 0 {
			model_reset(&m)
			t0 := time.tick_now()
			tok: i32 = 1
			for _ in 0 ..< a.n_gen {
				l := model_decode(&m, tok)
				tok = i32(rand.int_max(N_VOCAB)) // llama-bench feeds random tokens; logits are on host
				_ = l
			}
			dt := time.duration_seconds(time.tick_since(t0))
			append(&tg, f64(a.n_gen) / dt)
		}
	}
	report :: proc(name: string, v: []f64) {
		if len(v) == 0 do return
		mean := 0.0
		for x in v do mean += x
		mean /= f64(len(v))
		sd := 0.0
		for x in v do sd += (x - mean) * (x - mean)
		sd = len(v) > 1 ? math.sqrt(sd / f64(len(v) - 1)) : 0
		fmt.printfln("| gojo lfm3 Q4_0 | %14s | %10.2f ± %.2f t/s |", name, mean, sd)
	}
	report(fmt.tprintf("pp%d", a.n_prompt), pp[:])
	report(fmt.tprintf("tg%d", a.n_gen), tg[:])
	fmt.printfln("device memory allocated: %.1f MiB (weights %.1f, act %.1f, kv %.1f)", f64(ctx.allocated) / (1 << 20), f64(m.weights.size) / (1 << 20), f64(m.acts.size) / (1 << 20), f64(m.kvbuf.size) / (1 << 20))
}

cmd_mem :: proc(ctx: ^VkCtx, a: Args) {
	m: Model
	n_ctx := a.n_ctx > 0 ? a.n_ctx : 4096
	if !model_load(&m, ctx, a.model, u32(n_ctx), u32(a.ubatch)) do return
	toks := make([]i32, min(a.n_prompt, n_ctx - 1))
	for &t in toks do t = 1
	prefill(&m, toks, false, false)
	model_decode(&m, 1)
	fmt.printfln("device memory allocated: %.1f MiB (weights %.1f, act %.1f, kv %.1f, params %.1f)", f64(ctx.allocated) / (1 << 20), f64(m.weights.size) / (1 << 20), f64(m.acts.size) / (1 << 20), f64(m.kvbuf.size) / (1 << 20), f64(m.params.size) / (1 << 20))
	fmt.println("READY")
	time.sleep(3 * time.Second)
}

// ---------------------------------------------------------------- KL divergence vs llama.cpp base file

KLD_Stats :: struct {
	sum_kld, sum_kld2:            f64,
	sum_nll, sum_nll2:            f64,
	sum_nll_base, sum_nll_base2:  f64,
	sum_nll_nll_base:             f64,
	sum_p_diff, sum_p_diff2:      f64,
	max_p_diff:                   f32,
	n_same_top:                   int,
	count:                        int,
	klds:                         [dynamic]f32,
}

kld_token :: proc(logits: []f32, base: []u16, tok: int, st: ^KLD_Stats) {
	n_vocab := len(logits)
	max_logit := logits[0]
	imax := 0
	for i in 1 ..< n_vocab {
		if logits[i] > max_logit {max_logit = logits[i]; imax = i}
	}
	sum_exp := 0.0
	for i in 0 ..< n_vocab do sum_exp += f64(math.exp(logits[i] - max_logit))
	log_sum_exp := f32(math.ln(sum_exp))
	hdr := ([^]f32)(raw_data(base))
	scale := hdr[0]
	min_log_prob := hdr[1]
	bp := base[4:]
	nll := max_logit + log_sum_exp - logits[tok]
	st.sum_nll += f64(nll); st.sum_nll2 += f64(nll * nll)
	nll_base := -(scale * f32(bp[tok]) + min_log_prob)
	st.sum_nll_base += f64(nll_base); st.sum_nll_base2 += f64(nll_base * nll_base)
	st.sum_nll_nll_base += f64(nll * nll_base)
	mlse := max_logit + log_sum_exp
	sum := 0.0
	imax_base := -1
	p_log_base_max: f32 = 0
	for i in 0 ..< n_vocab {
		p_log_base := scale * f32(bp[i]) + min_log_prob
		if i == 0 || p_log_base > p_log_base_max {p_log_base_max = p_log_base; imax_base = i}
		if p_log_base > -16 {
			p_base := math.exp(p_log_base)
			sum += f64(p_base * (p_log_base - logits[i] + mlse))
		}
	}
	st.sum_kld += sum; st.sum_kld2 += sum * sum
	append(&st.klds, f32(sum))
	st.count += 1
	if imax == imax_base do st.n_same_top += 1
	p_diff := math.exp(-nll) - math.exp(-nll_base)
	st.sum_p_diff += f64(p_diff); st.sum_p_diff2 += f64(p_diff * p_diff)
	st.max_p_diff = max(st.max_p_diff, abs(p_diff))
}

cmd_kld :: proc(ctx: ^VkCtx, a: Args) {
	data, err := os.read_entire_file_from_path(a.file, context.allocator)
	if err != nil {fmt.eprintln("cannot read", a.file); return}
	if string(data[:8]) != "_logits_" {fmt.eprintln("not a logits file"); return}
	n_ctx := int((cast(^u32)&data[8])^)
	n_vocab := int((cast(^i32)&data[12])^)
	n_chunk := int((cast(^i32)&data[16])^)
	assert(n_vocab == N_VOCAB)
	tokens := ([^]i32)(&data[20])[:n_chunk * n_ctx]
	lp := ([^]u16)(&data[20 + n_chunk * n_ctx * 4])
	nv := 2 * ((n_vocab + 1) / 2) + 4
	first := n_ctx / 2
	per_chunk := (n_ctx - 1 - first) * nv
	if a.chunks >= 0 do n_chunk = min(n_chunk, a.chunks)
	m: Model
	m.all_logits = true
	if !model_load(&m, ctx, a.model, u32(n_ctx), u32(min(a.ubatch, n_ctx))) do return
	st: KLD_Stats
	t0 := time.tick_now()
	for c in 0 ..< n_chunk {
		model_reset(&m)
		toks := tokens[c * n_ctx:][:n_ctx]
		logits := prefill(&m, toks, true, a.decode_prefill)
		for i in first ..< n_ctx - 1 {
			kld_token(logits[i * N_VOCAB:][:N_VOCAB], lp[c * per_chunk + (i - first) * nv:][:nv], int(toks[i + 1]), &st)
			if os.get_env("GOJO_KLD_POS", context.temp_allocator) != "" do fmt.eprintfln("pos %d kld %.6f", i, st.klds[len(st.klds) - 1])
		}
		if c % 10 == 0 || c == n_chunk - 1 {
			fmt.eprintfln("chunk %d/%d  mean KLD %.6f  same top %.2f%%", c + 1, n_chunk, st.sum_kld / f64(st.count), 100 * f64(st.n_same_top) / f64(st.count))
		}
	}
	dt := time.duration_seconds(time.tick_since(t0))
	N := f64(st.count)
	mean_kld := st.sum_kld / N
	sd_kld := math.sqrt(max(st.sum_kld2 / N - mean_kld * mean_kld, 0) / (N - 1))
	ppl := math.exp(st.sum_nll / N)
	ppl_base := math.exp(st.sum_nll_base / N)
	slice.sort(st.klds[:])
	q :: proc(v: []f32, p: f64) -> f32 {return v[min(int(p * f64(len(v) - 1) + 0.5), len(v) - 1)]}
	rms_dp := math.sqrt(st.sum_p_diff2 / N)
	fmt.printfln("====== gojo KL divergence vs %s ======", a.file)
	fmt.printfln("chunks: %d  tokens scored: %d  time: %.1fs", n_chunk, st.count, dt)
	fmt.printfln("PPL(gojo)        : %.4f", ppl)
	fmt.printfln("PPL(base)        : %.4f", ppl_base)
	fmt.printfln("ln(PPL ratio)    : %.6f", st.sum_nll / N - st.sum_nll_base / N)
	fmt.printfln("Mean    KLD      : %.6f ± %.6f", mean_kld, sd_kld)
	fmt.printfln("Maximum KLD      : %.6f", st.klds[len(st.klds) - 1])
	fmt.printfln("99.9%%   KLD      : %.6f", q(st.klds[:], 0.999))
	fmt.printfln("99.0%%   KLD      : %.6f", q(st.klds[:], 0.99))
	fmt.printfln("Median  KLD      : %.6f", q(st.klds[:], 0.5))
	fmt.printfln("RMS Δp           : %.4f %%", 100 * rms_dp)
	fmt.printfln("Max Δp           : %.4f %%", 100 * f64(st.max_p_diff))
	fmt.printfln("Same top p       : %.3f %%", 100 * f64(st.n_same_top) / N)
}

atoi :: proc(s: string) -> int {
	v, _ := strconv.parse_int(s)
	return v
}

cmd_dbg :: proc(ctx: ^VkCtx, a: Args) {
	m: Model
	m.debug = true
	if !model_load(&m, ctx, a.model, 512, u32(a.ubatch)) do return
	toks: [dynamic]i32
	for s in strings.split(a.tokens, ",") do append(&toks, i32(atoi(s)))
	dumps := make([][24][N_EMBD]f32, len(toks))
	for t, i in toks {
		model_decode(&m, t)
		mem_copy(&dumps[i], m.dbg.mapped, size_of(dumps[i]))
	}
	for l in 0 ..< 24 {
		fmt.printfln("l_out-%d", l)
		for i in 0 ..< len(toks) {
			d := &dumps[i][l]
			sum: f64 = 0
			for v in d do sum += f64(v)
			fmt.printfln("   [%10.4f %10.4f %10.4f ... %10.4f %10.4f %10.4f ] sum=%f", d[0], d[1], d[2], d[N_EMBD-3], d[N_EMBD-2], d[N_EMBD-1], sum)
		}
	}
}

mem_copy :: proc(dst: rawptr, src: rawptr, n: int) {
	intrinsics.mem_copy(dst, src, n)
}

// write raw f32 logits [T, vocab] for the given tokens to -f
cmd_logits :: proc(ctx: ^VkCtx, a: Args) {
	m: Model
	m.all_logits = true
	if !model_load(&m, ctx, a.model, 4096, u32(a.ubatch)) do return
	toks: [dynamic]i32
	for s in strings.split(a.tokens, ",") do append(&toks, i32(atoi(s)))
	logits := prefill(&m, toks[:], true, a.decode_prefill)
	_ = os.write_entire_file(a.file, slice.to_bytes(logits))
}
