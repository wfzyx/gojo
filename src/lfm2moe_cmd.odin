package gojo

// Commands for the MoE (expert offload) model.

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strings"
import "core:time"
import vk "vendor:vulkan"

MOE_BOS :: 124894 // <|startoftext|>

// MoE prefill ubatch: 2048 unless -ub is given (each ubatch stages the non-resident experts once, so bigger
// ubatches amortize PCIe: pp2048 1370 -> 2455 t/s on the laptop for 19 fewer cache slots)
moe_ubatch :: proc(a: Args) -> u32 {return a.ubatch_set ? u32(a.ubatch) : 2048}

@(private = "file")
read_tokens :: proc(a: Args) -> []i32 {
	src := a.tokens
	if src == "" && a.file != "" {
		data, err := os.read_entire_file_from_path(a.file, context.allocator)
		if err != nil {fmt.eprintln("cannot read", a.file); return nil}
		src = strings.trim_space(string(data))
	}
	toks: [dynamic]i32
	for s in strings.split(src, ",") do if len(strings.trim_space(s)) > 0 do append(&toks, i32(atoi(strings.trim_space(s))))
	return toks[:]
}

// Greedy generation from a token prompt (prompt fed through the decode path), with timing and cache statistics.
cmd_moe_gen :: proc(ctx: ^VkCtx, a: Args) {
	m: MoeModel
	if os.get_env("GOJO_PROF", context.temp_allocator) != "" do prof.enabled = true
	n_ctx := a.n_ctx > 0 ? a.n_ctx : 4096
	if !moe_load(&m, ctx, a.model, u32(n_ctx), a.cache_mib, a.threads, moe_ubatch(a)) do return
	defer moe_destroy(&m)
	prompt := read_tokens(a)
	if len(prompt) == 0 do prompt = []i32{1}
	reps := max(a.reps, 1)
	for rep in 0 ..< reps {
		moe_reset(&m)
		m.hits, m.lookups = 0, 0
		moe_cpu_stats_reset()
		t0 := time.tick_now()
		logits := moe_prefill(&m, prompt)
		if prof.enabled {
			if os.get_env("GOJO_PROF_PF", context.temp_allocator) != "" do moe_prof_report(&m)
			moe_rerecord_decode(&m) // the prefill recording took over the timestamp queries
		}
		tp := time.duration_seconds(time.tick_since(t0))
		out: [dynamic]i32
		defer delete(out)
		t1 := time.tick_now()
		for _ in 0 ..< a.n_gen {
			best := i32(slice.max_index(logits))
			append(&out, best)
			logits = moe_decode(&m, best)
		}
		tg := time.duration_seconds(time.tick_since(t1))
		if prof.enabled do moe_prof_report(&m)
		fmt.eprintfln("rep %d: prompt %d tok %.1f t/s | gen %d tok %.2f t/s", rep, len(prompt), f64(len(prompt)) / tp, a.n_gen, f64(a.n_gen) / tg)
		moe_stats_print(&m)
		if rep == reps - 1 do fmt.println(out[:])
	}
	if path := os.get_env("GOJO_MOE_PROFILE_OUT", context.temp_allocator); path != "" {
		_ = os.write_entire_file(path, slice.to_bytes(m.counts))
		fmt.eprintln("routing profile written to", path)
	}
}

// KL divergence against a llama-perplexity --kl-divergence-base file, scoring the second half of each chunk.
cmd_moe_kld :: proc(ctx: ^VkCtx, a: Args) {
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
	m: MoeModel
	if !moe_load(&m, ctx, a.model, u32(n_ctx), a.cache_mib, a.threads, moe_ubatch(a)) do return
	defer moe_destroy(&m)
	batched := os.get_env("GOJO_KLD_DECODE", context.temp_allocator) == ""
	st: KLD_Stats
	t0 := time.tick_now()
	for c in 0 ..< n_chunk {
		moe_reset(&m)
		toks := tokens[c * n_ctx:][:n_ctx]
		// llama-perplexity evaluates every chunk with its first token replaced by BOS (when the vocab adds BOS; the
		// file's first token is then BOS); the base file keeps the original tokens
		if tokens[0] == MOE_BOS do toks[0] = MOE_BOS
		if batched {
			all := moe_prefill(&m, toks[:n_ctx - 1], true)
			for i in first ..< n_ctx - 1 do kld_token(all[i * N_VOCAB:][:N_VOCAB], lp[c * per_chunk + (i - first) * nv:][:nv], int(toks[i + 1]), &st)
			delete(all)
		} else {
			for i in 0 ..< n_ctx - 1 {
				logits := moe_decode(&m, toks[i])
				if i >= first do kld_token(logits, lp[c * per_chunk + (i - first) * nv:][:nv], int(toks[i + 1]), &st)
			}
		}
		fmt.eprintfln("chunk %d/%d  mean KLD %.6f  same top %.2f%%", c + 1, n_chunk, st.sum_kld / f64(st.count), 100 * f64(st.n_same_top) / f64(st.count))
	}
	dt := time.duration_seconds(time.tick_since(t0))
	N := f64(st.count)
	mean_kld := st.sum_kld / N
	sd_kld := math.sqrt(max(st.sum_kld2 / N - mean_kld * mean_kld, 0) / (N - 1))
	slice.sort(st.klds[:])
	q :: proc(v: []f32, p: f64) -> f32 {return v[min(int(p * f64(len(v) - 1) + 0.5), len(v) - 1)]}
	fmt.printfln("====== gojo-moe KL divergence vs %s ======", a.file)
	fmt.printfln("chunks: %d  tokens scored: %d  time: %.1fs", n_chunk, st.count, dt)
	fmt.printfln("PPL(gojo)        : %.4f", math.exp(st.sum_nll / N))
	fmt.printfln("PPL(base)        : %.4f", math.exp(st.sum_nll_base / N))
	fmt.printfln("Mean    KLD      : %.6f ± %.6f", mean_kld, sd_kld)
	fmt.printfln("99.0%%   KLD      : %.6f", q(st.klds[:], 0.99))
	fmt.printfln("Median  KLD      : %.6f", q(st.klds[:], 0.5))
	fmt.printfln("Same top p       : %.3f %%", 100 * f64(st.n_same_top) / N)
	moe_stats_print(&m)
	if path := os.get_env("GOJO_MOE_PROFILE_OUT", context.temp_allocator); path != "" {
		_ = os.write_entire_file(path, slice.to_bytes(m.counts))
		fmt.eprintln("routing profile written to", path)
	}
}

// GPU time per dispatch kind for the last decode step (combine includes the wait for the CPU's experts)
moe_prof_report :: proc(m: ^MoeModel) {
	n := prof.n
	ts := make([]u64, n, context.temp_allocator)
	vk.GetQueryPoolResults(m.ctx.device, m.ctx.query_pool, 0, n, int(n) * 8, raw_data(ts), 8, {._64, .WAIT})
	totals: map[string]f64
	counts: map[string]int
	defer delete(totals)
	defer delete(counts)
	for i in 1 ..< n {
		dt := f64(ts[i] - ts[i - 1]) * m.ctx.timestamp_ns / 1000.0
		totals[prof.names[i]] += dt
		counts[prof.names[i]] += 1
	}
	total := f64(ts[n - 1] - ts[0]) * m.ctx.timestamp_ns / 1000.0
	fmt.eprintfln("GPU time, last step: %.1f us over %d dispatches", total, n - 1)
	keys := make([dynamic]string, context.temp_allocator)
	for k in totals do append(&keys, k)
	slice.sort(keys[:])
	for k in keys do fmt.eprintfln("  %-14s %8.1f us  (%d)", k, totals[k], counts[k])
}
