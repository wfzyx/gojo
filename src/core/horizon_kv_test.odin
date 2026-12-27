package gojo_core

// `gojo hkv-test [-m model.gguf] [--horizon-kv-dir DIR]`

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:slice"
import "core:strings"
import "core:time"

@(private = "file")
Rng :: struct {s: u64}

@(private = "file")
rng_u :: proc(r: ^Rng) -> f32 {
	r.s = r.s * 6364136223846793005 + 1442695040888963407
	return f32((r.s >> 40) & 0xFFFFFF) / f32(0x1000000)
}

@(private = "file")
rng_n :: proc(r: ^Rng) -> f32 { // ~N(0,1): sum of 12 uniforms
	a: f32
	for _ in 0 ..< 12 do a += rng_u(r)
	return a - 6
}

@(private = "file")
rng_i :: proc(r: ^Rng, n: int) -> int {return min(int(rng_u(r) * f32(n)), n - 1)}

HKV_T_N_KV :: 8
HKV_T_HD :: 64

@(private = "file")
Needle :: struct {block, row: int, q: []f32}

// Synthetic haystack of T tokens (N(0,1) keys). Only the cold span [n_sink, T - n_recent) is appended to the stores;
// `F` needles (key = c * query, i.e. dot = c * |q|^2 ~ 64c vs noise sigma ~ 8) sit in distinct cold blocks.
@(private = "file")
hkv_build :: proc(T: int, c: f32, F: int, cfg: HkvCfg, stores: []^HkvStore, seed: u64) -> (needles: []Needle, n_cold: int) {
	rng := Rng{s = seed}
	n_kv, hd := HKV_T_N_KV, HKV_T_HD
	row := n_kv * hd
	n_cold = (T - cfg.n_sink - cfg.n_recent) / HKV_B
	needles = make([]Needle, F)
	used := make(map[int]bool, allocator = context.temp_allocator)
	for f in 0 ..< F {
		b := rng_i(&rng, n_cold)
		for used[b] do b = rng_i(&rng, n_cold)
		used[b] = true
		q := make([]f32, n_kv * hd)
		for i in 0 ..< len(q) do q[i] = rng_n(&rng)
		needles[f] = {block = b, row = rng_i(&rng, HKV_B), q = q}
	}
	kb := make([]f16, HKV_B * row)
	vb := make([]f16, HKV_B * row)
	defer {delete(kb); delete(vb)}
	for b in 0 ..< n_cold {
		for i in 0 ..< HKV_B * row {kb[i] = f16(rng_n(&rng)); vb[i] = f16(rng_n(&rng))}
		for nd in needles do if nd.block == b {
			for h in 0 ..< n_kv do for d in 0 ..< hd do kb[nd.row * row + h * hd + d] = f16(c * nd.q[h * hd + d])
		}
		for s in stores do hkv_store_append(s, kb, vb)
	}
	return
}

@(private = "file")
hkv_is_hit :: proc(sel: []int, b: int) -> bool {
	for x in sel do if x == b do return true
	return false
}

cmd_hkv_test :: proc(ctx: ^VkCtx, a: Args) {
	ok := true
	fmt.println("== hkv-test: HorizonKV (opt-in constant-VRAM DC-Box tiered KV)")
	cfg := hkv_make_cfg(1024, 16, "")
	fmt.printfln("  budget %d = %d sink + %d recalled cold + %d recent | B=%d | KV row = %d kv-heads x hd %d", cfg.budget, cfg.n_sink, cfg.n_recall, cfg.n_recent, HKV_B, HKV_T_N_KV, HKV_T_HD)
	dir := a.horizon_kv_dir != "" ? a.horizon_kv_dir : "/tmp/gojo-hkv-test"
	row := HKV_T_N_KV * HKV_T_HD
	nsel := cfg.n_recall / HKV_B
	n_layers_assumed := 16 // for the "ms per refresh" model-level estimate (LFM3-1.7B has 6 attention layers; Qwen-class 4B has 36)

	for T in ([]int{16384, 65536}) {
		fmt.printfln("-- T = %d tokens", T)
		full_b := 2 * T * row * 2
		bud_b := 2 * cfg.budget * row * 2
		fmt.printfln("  GPU KV per layer: full %.2f MiB -> HorizonKV %.2f MiB (%.0fx smaller, constant in T)", f64(full_b) / (1 << 20), f64(bud_b) / (1 << 20), f64(full_b) / f64(bud_b))
		if full_b / bud_b != T / cfg.budget {fmt.println("  FAIL: VRAM ratio"); ok = false}

		for c in ([]f32{4.0, 2.0, 1.0}) {
			ram, nvme: HkvStore
			hkv_store_init(&ram, HKV_T_N_KV, HKV_T_HD, "", "ram")
			if !hkv_store_init(&nvme, HKV_T_N_KV, HKV_T_HD, dir, fmt.tprintf("t%d_c%d", T, int(c * 10))) {ok = false; continue}
			t0 := time.tick_now()
			needles, n_cold := hkv_build(T, c, 8, cfg, {&ram, &nvme}, 0x9E3779B97F4A7C15 ~ u64(T))
			hkv_store_sync(&nvme)
			build_s := time.duration_seconds(time.tick_since(t0))
			tmp: [dynamic]int
			hits := [3]int{}
			total := 0
			for nd in needles {
				for h in 0 ..< HKV_T_N_KV {
					for mode in 0 ..< 3 {
						hkv_select(&ram, nd.q, HKV_T_N_KV, h, nsel, &tmp, mode)
						if hkv_is_hit(tmp[:], nd.block) do hits[mode] += 1
					}
					total += 1
				}
			}
			// naive rotating eviction keeps only sinks + the recent window: a cold needle is never in it
			naive := 0
			for nd in needles {
				pos := cfg.n_sink + nd.block * HKV_B + nd.row
				if pos < cfg.n_sink || pos >= T - cfg.n_recent do naive += 1
			}
			pct :: proc(h, t: int) -> f64 {return 100 * f64(h) / f64(t)}
			fmt.printfln("  needle strength c=%.1f (dot ~ %.0f vs noise sigma ~ 8): %d cold blocks, store built in %.1fs", c, 64 * c, n_cold, build_s)
			fmt.printfln("    recall of 8 needles x %d kv-heads into %d recall blocks: UB u Midpoint %.1f%% | UB only %.1f%% | Midpoint only %.1f%% | naive rotating eviction %.1f%%",
				HKV_T_N_KV, nsel, pct(hits[0], total), pct(hits[1], total), pct(hits[2], total), pct(naive, len(needles)))
			if c == 4.0 && (hits[0] != total || naive != 0) {fmt.println("    FAIL: expected 100% DC-Box recall and 0% naive"); ok = false}

			if c == 4.0 {
				// cold tier: Host RAM vs NVMe bit-exact roundtrip + refresh latency
				exact := true
				max_err_rel: f32
				kr := make([]f16, HKV_B * row); vr := make([]f16, HKV_B * row)
				kn := make([]f16, HKV_B * row); vn := make([]f16, HKV_B * row)
				defer {delete(kr); delete(vr); delete(kn); delete(vn)}
				rng := Rng{s = 77}
				n_chk := min(n_cold, 256)
				for i in 0 ..< n_chk {
					b := i < len(needles) ? needles[i].block : rng_i(&rng, n_cold)
					for h in 0 ..< HKV_T_N_KV {
						hkv_store_fetch(&ram, b, h, kr, vr, 0)
						hkv_store_fetch(&nvme, b, h, kn, vn, 0)
						if mem.compare_ptrs(raw_data(vr), raw_data(vn), len(vr) * 2) != 0 do exact = false
						if mem.compare_ptrs(raw_data(kr), raw_data(kn), len(kr) * 2) != 0 do exact = false
						// quantization error of needle rows (K dequant vs original c*q): <= scale/2
						if i < len(needles) && b == needles[i].block {
							nd := needles[i]
							sc := ram.sk[b * HKV_T_N_KV + h]
							for d in 0 ..< HKV_T_HD {
								orig := f32(f16(c * nd.q[h * HKV_T_HD + d]))
								got := f32(kr[nd.row * row + h * HKV_T_HD + d])
								max_err_rel = max(max_err_rel, abs(orig - got) / max(sc, 1e-9))
							}
						}
					}
				}
				fmt.printfln("    cold tier roundtrip (%d blocks x %d heads): Host RAM == NVMe(%s) bit-exact: %v | max needle K dequant err %.3f x scale (<= 0.5 + f16 output rounding)", n_chk, HKV_T_N_KV, dir, exact, max_err_rel)
				if !exact || max_err_rel > 0.56 {fmt.println("    FAIL: roundtrip"); ok = false}
				fmt.printfln("    cold tier size: %.1f MiB (int8 K+V, %d blocks) | DC-Box index %.2f MiB | NVMe file %.1f MiB",
					f64(len(ram.ram)) / (1 << 20), n_cold, f64(len(ram.bmin) + len(ram.bmax) + 4 * len(ram.bscale) + 4 * len(ram.sk) + 4 * len(ram.sv)) / (1 << 20), f64(nvme.n_blocks * nvme.stride) / (1 << 20))

				// refresh latency for one layer: select (all kv heads) + fetch/dequant 28 blocks per head (+ NVMe pread)
				REPS :: 5
				for st, name in ([]^HkvStore{&ram, &nvme}) {
					st.io_read_ns = 0; st.n_reads = 0
					t1 := time.tick_now()
					for _ in 0 ..< REPS {
						dk := make([]f16, nsel * HKV_B * row, context.temp_allocator)
						dv := make([]f16, nsel * HKV_B * row, context.temp_allocator)
						sel := make([][]int, HKV_T_N_KV, context.temp_allocator)
						for h in 0 ..< HKV_T_N_KV {
							hkv_select(st, needles[0].q, HKV_T_N_KV, h, nsel, &tmp)
							sel[h] = slice.clone(tmp[:], context.temp_allocator)
						}
						hkv_store_load_rows(st, sel, dk, dv)
					}
					ms := time.duration_milliseconds(time.tick_since(t1)) / REPS
					io_ms := f64(st.io_read_ns) / 1e6 / REPS
					fmt.printfln("    refresh latency (1 layer, %d heads, %d recalled blocks/head): %s %.2f ms/refresh (cold-read I/O %.2f ms) -> ~%.1f ms per refresh for %d layers, amortized over %d steps = %.2f ms/step",
						HKV_T_N_KV, nsel, name == 0 ? "Host RAM" : "NVMe   ", ms, io_ms, ms * f64(n_layers_assumed), n_layers_assumed, cfg.refresh, ms * f64(n_layers_assumed) / f64(cfg.refresh))
				}
			}
			delete(tmp)
			for nd in needles do delete(nd.q)
			delete(needles)
			hkv_store_destroy(&ram)
			hkv_store_destroy(&nvme)
		}
	}
	if a.model != "" do ok = hkv_model_smoke(ctx, a) && ok
	fmt.println(ok ? "hkv-test: ALL PASS" : "hkv-test: FAILED")
	if !ok do os.exit(1)
}

@(private = "file")
hkv_gen :: proc(m: ^GenModel, prompt: []i32, n_gen: int) -> (toks: [dynamic]i32, first_logits: []f32, pf_s, dec_tps: f64) {
	generic_reset(m)
	t0 := time.tick_now()
	lg: []f32
	for off := 0; off < len(prompt); off += int(m.ubatch) {
		lg = generic_forward(m, prompt[off:min(off + int(m.ubatch), len(prompt))], false)
	}
	pf_s = time.duration_seconds(time.tick_since(t0))
	first_logits = slice.clone(lg)
	tok := i32(gen_argmax(lg))
	append(&toks, tok)
	t1 := time.tick_now()
	for len(toks) < n_gen {
		tk := [1]i32{tok}
		tok = i32(gen_argmax(generic_forward(m, tk[:], false)))
		append(&toks, tok)
	}
	dt := time.duration_seconds(time.tick_since(t1))
	dec_tps = dt > 0 ? f64(n_gen - 1) / dt : 0
	return
}

@(private = "file")
hkv_model_smoke :: proc(ctx: ^VkCtx, a: Args) -> bool {
	fmt.printfln("== hkv-test: real-model smoke (--generic --horizon-kv): %s", a.model)
	tok: Tokenizer
	if !tokenizer_load(&tok, a.model) do return false
	ok := true
	gen_tune_req.no_tune = true
	saved := hkv_req
	defer hkv_req = saved

	build_prompt :: proc(tok: ^Tokenizer, n_rooms, target: int) -> [dynamic]i32 {
		sb := strings.builder_make(context.temp_allocator)
		strings.write_string(&sb, "Hotel room code log.\n")
		for i in 1 ..= n_rooms do fmt.sbprintf(&sb, "Room %d code: %d.\n", i, 1000 + (i * 7919) % 9000)
		fmt.sbprintf(&sb, "\nQuestion: what is the code of room %d?\nAnswer: Room %d code:", target, target)
		return tok_encode(tok, strings.to_string(sb))
	}
	code_of :: proc(i: int) -> string {return fmt.tprintf("%d", 1000 + (i * 7919) % 9000)}

	n_gen := 24
	// (a) exact regime: context <= n_sink + n_recent -> no eviction -> must match full KV bit-for-bit
	{
		p_small := build_prompt(&tok, 12, 7)
		defer delete(p_small)
		budget := 512
		fmt.printfln("  [exact regime] %d prompt tokens, budget %d (no eviction yet)", len(p_small), budget)
		hkv_req = {}
		mf: GenModel
		if !generic_load(&mf, ctx, a.model, 2048, 64, a.gpu_layers, a.threads) do return false
		ft, fl, _, _ := hkv_gen(&mf, p_small[:], n_gen)
		generic_destroy(&mf)
		hkv_req = {enabled = true, budget = budget, refresh = 16, dir = a.horizon_kv_dir}
		mh: GenModel
		if !generic_load(&mh, ctx, a.model, 2048, 64, a.gpu_layers, a.threads) do return false
		if mh.hkv == nil {fmt.println("    FAIL: HorizonKV did not activate"); generic_destroy(&mh); return false}
		ht, hl, _, _ := hkv_gen(&mh, p_small[:], n_gen)
		generic_destroy(&mh)
		max_d: f32
		for i in 0 ..< len(fl) do max_d = max(max_d, abs(fl[i] - hl[i]))
		same := slice.equal(ft[:], ht[:])
		fmt.printfln("    tokens identical to full KV: %v | max |logit diff| of first step: %g", same, max_d)
		if !same {fmt.println("    FAIL: exact regime diverged"); ok = false}
	}

	// (b) bounded VRAM independent of -c
	{
		hkv_req = {enabled = true, budget = 256, refresh = 16, dir = a.horizon_kv_dir}
		sizes: [2]int
		for c, i in ([]u32{4096, 16384}) {
			mh: GenModel
			if !generic_load(&mh, ctx, a.model, c, 64, a.gpu_layers, a.threads) do return false
			sizes[i] = mh.kvbuf.size
			if mh.hkv == nil {fmt.println("    FAIL: HorizonKV did not activate"); generic_destroy(&mh); return false}
			fmt.printfln("  [bounded VRAM] -c %d: GPU KV buffer %.2f MiB (full-KV would be %.2f MiB)", c, f64(mh.kvbuf.size) / (1 << 20), f64(mh.hkv.full_bytes) / (1 << 20))
			generic_destroy(&mh)
		}
		if sizes[0] != sizes[1] {fmt.println("    FAIL: GPU KV changed with -c"); ok = false}
		else do fmt.printfln("    constant: %d bytes at -c 4096 and -c 16384", sizes[0])
	}

	// (c) evicting regime: the planted fact lives in the cold tier and must be recalled by DC-Box pruning
	{
		n_rooms := 140
		target := 7
		p_long := build_prompt(&tok, n_rooms, target)
		defer delete(p_long)
		hkv_req = {}
		mf: GenModel
		if !generic_load(&mf, ctx, a.model, 4096, 256, a.gpu_layers, a.threads) do return false
		ft, _, fpf, ftps := hkv_gen(&mf, p_long[:], n_gen)
		generic_destroy(&mf)
		text :: proc(tok: ^Tokenizer, ts: []i32) -> string {
			sb := strings.builder_make(context.temp_allocator)
			for t in ts do strings.write_string(&sb, tok_decode_piece(tok, t))
			return strings.to_string(sb)
		}
		ftxt := text(&tok, ft[:])
		fmt.printfln("  [evicting regime] %d prompt tokens, answer is room %d = %s", len(p_long), target, code_of(target))
		fmt.printfln("    full KV                (prefill %.2fs, decode %.1f t/s): %q  contains code: %v", fpf, ftps, ftxt, strings.contains(ftxt, code_of(target)))
		budgets := []int{256, 512, a.horizon_kv_budget}
		for budget, bi in budgets {
			if bi > 0 && budget <= budgets[bi - 1] do continue
			hkv_req = {enabled = true, budget = budget, refresh = a.horizon_kv_refresh > 0 ? a.horizon_kv_refresh : 16, dir = a.horizon_kv_dir}
			mh: GenModel
			if !generic_load(&mh, ctx, a.model, 4096, 256, a.gpu_layers, a.threads) do return false
			if mh.hkv == nil {fmt.println("    FAIL: HorizonKV did not activate"); generic_destroy(&mh); return false}
			ht, _, hpf, htps := hkv_gen(&mh, p_long[:], n_gen)
			hs := mh.hkv
			n_agree := 0
			for i in 0 ..< min(len(ft), len(ht)) {
				if ft[i] != ht[i] do break
				n_agree += 1
			}
			htxt := text(&tok, ht[:])
			fmt.printfln("    HorizonKV budget %-5d (prefill %.2fs, decode %.1f t/s): %q  contains code: %v", budget, hpf, htps, htxt, strings.contains(htxt, code_of(target)))
			fmt.printfln("      %d cold blocks/layer, %d evictions (%.2f ms avg), %d refreshes (%.2f ms avg, %d recall slot-blocks uploaded) | greedy agreement with full KV: %d/%d",
				hs.cold_blocks, hs.n_evict, f64(hs.evict_ns) / 1e6 / f64(max(hs.n_evict, 1)), hs.n_refresh, f64(hs.refresh_ns) / 1e6 / f64(max(hs.n_refresh, 1)), hs.n_uploaded, n_agree, n_gen)
			if len(strings.trim_space(htxt)) == 0 {fmt.println("    FAIL: empty generation"); ok = false}
			generic_destroy(&mh)
		}
	}
	return ok
}
