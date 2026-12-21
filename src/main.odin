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
	draft:    int, // qx-gen: MTP draft tokens per step (0: plain decode)
	reps:     int,
	n_ctx:    int,
	ubatch:   int,
	ubatch_set: bool,
	chunks:   int,
	tokens:   string,
	device:   int,
	decode_prefill: bool,
	sidecar:  string,
	chunk:    int,
	cache_mib:   int,
	threads:     int,
	generic:     bool,   // force generic reference kernel driver
	gpu_layers:  int,    // generic dense layer-split (-ngl / --gpu-layers, -1 = auto-fit VRAM)
	draft_model: string, // DFlash / DFlash 2 / DSpark draft GGUF (-md / --draft-model)
	draft_p_min: f32,    // DSpark confidence truncation threshold (default 0.5)
}

usage :: proc() {
	fmt.eprintln(`gojo - Vulkan LLM & MoE inference engine (Odin + Vulkan)
usage:
  gojo gen        -m model.gguf [-f prompt.ids | --tokens 1,2,3] [-n 128] [-r 1] [--draft N] [-md draft.gguf] [--generic] [-ngl N]
  gojo kld        -m model.gguf -f base.kld [--chunks N] [--generic] [-ngl N]
  gojo bench      -m model.gguf [-p 512] [-n 128] [-r 5] [-c ctx]
  gojo mem        -m model.gguf [-c ctx]
  gojo fw-test    (verify freeweights orthogonal subspace projection kernel on GPU)
  gojo draft-test (verify N-gram lookup + DFlash / DFlash 2 / DSpark kernels on GPU)

Architectures are auto-dispatched from GGUF general.architecture:
  qwen4exp, lfm2moe, lfm3 -> specialized fast kernels
  any other (or --generic) -> generic reference kernels (raw GGUF, exact math)`)
}

parse_args :: proc() -> (a: Args, ok: bool) {
	args := os.args
	if len(args) < 2 do return
	a.cmd = args[1]
	a.n_prompt = 512
	a.n_gen = 128
	a.reps = 5
	a.n_ctx = 0
	a.ubatch = 1024 // prefill batch: +3% over 512 at 4k context, +46 MiB activations
	a.chunks = -1
	a.device = -1
	a.cache_mib = -1
	a.threads = 0 // MoE / CPU workers: 0 = one per physical core
	a.gpu_layers = -1
	a.draft_p_min = 0.5
	for i := 2; i < len(args); i += 1 {
		k := args[i]
		v := i + 1 < len(args) ? args[i + 1] : ""
		switch k {
		case "-m": a.model = v; i += 1
		case "-f": a.file = v; i += 1
		case "-p": a.n_prompt = atoi(v); i += 1
		case "-n": a.n_gen = atoi(v); i += 1
		case "--draft": a.draft = atoi(v); i += 1
		case "-r": a.reps = atoi(v); i += 1
		case "-c": a.n_ctx = atoi(v); i += 1
		case "-ub": a.ubatch = atoi(v); a.ubatch_set = true; i += 1
		case "--chunks": a.chunks = atoi(v); i += 1
		case "--tokens": a.tokens = v; i += 1
		case "--device": a.device = atoi(v); i += 1
		case "--decode-prefill": a.decode_prefill = true
		case "--sidecar": a.sidecar = v; i += 1
		case "--chunk": a.chunk = atoi(v); i += 1
		case "--cache-mib": a.cache_mib = atoi(v); i += 1
		case "--threads": a.threads = atoi(v); i += 1
		case "--generic": a.generic = true
		case "-ngl", "--gpu-layers": a.gpu_layers = atoi(v); i += 1
		case "-md", "--draft-model": a.draft_model = v; i += 1
		case "--draft-p-min":
			if f, fok := strconv.parse_f32(v); fok do a.draft_p_min = f
			i += 1
		case: fmt.eprintln("unknown arg", k); return
		}
	}
	ok = a.model != "" || a.cmd == "fw-test" || a.cmd == "draft-test" || a.cmd == "pcieprobe" || a.cmd == "mbprobe"
	return
}

gguf_peek_arch :: proc(path: string) -> (arch: string, is_q4_0: bool) {
	g, ok := gguf_open(path)
	if !ok do return "", false
	defer gguf_close(&g)
	if v, has := g.kv["general.architecture"]; has {
		if s, is_s := v.(string); is_s do arch = strings.clone(s, context.temp_allocator)
	}
	if t, has := g.tensors["blk.0.ffn_down.weight"]; has {
		is_q4_0 = t.type == .Q4_0
	}
	return arch, is_q4_0
}

main :: proc() {
	a, ok := parse_args()
	if !ok {usage(); os.exit(1)}
	ctx: VkCtx
	vk_init(&ctx, a.device)
	fmt.eprintfln("device: %s (subgroup %d, coopmat %v)", ctx.device_name, ctx.subgroup_size, ctx.coopmat)
	switch a.cmd {
	case "bench": cmd_bench(&ctx, a)
	case "kld":
		arch, is_q4_0 := gguf_peek_arch(a.model)
		if a.generic {
			cmd_generic_kld(&ctx, a)
		} else {
			switch arch {
			case "qwen4exp": cmd_qx_kld(&ctx, a)
			case "lfm2moe":  cmd_moe_kld(&ctx, a)
			case "lfm3":
				if is_q4_0 do cmd_kld(&ctx, a)
				else do cmd_generic_kld(&ctx, a)
			case: cmd_generic_kld(&ctx, a)
			}
		}
	case "gen":
		arch, is_q4_0 := gguf_peek_arch(a.model)
		if a.generic {
			cmd_generic_gen(&ctx, a)
		} else {
			switch arch {
			case "qwen4exp": cmd_qx_gen(&ctx, a)
			case "lfm2moe":  cmd_moe_gen(&ctx, a)
			case "lfm3":
				if is_q4_0 do cmd_gen(&ctx, a)
				else do cmd_generic_gen(&ctx, a)
			case: cmd_generic_gen(&ctx, a)
			}
		}
	case "fw-test":    cmd_fw_test(&ctx)
	case "draft-test": cmd_draft_test(&ctx)
	case "mem":   cmd_mem(&ctx, a)
	case "dbg":   cmd_dbg(&ctx, a)
	case "logits": cmd_logits(&ctx, a)
	case "gendata": cmd_gendata(&ctx, a)
	case "spectest": cmd_spectest(&ctx, a)
	case "specgen": cmd_specgen(&ctx, a)
	case "featdump": cmd_featdump(&ctx, a)
	case "mbprobe":
		// debug: can a running shader see host writes to the io buffer?
		kind := os.get_env("GOJO_WC", context.temp_allocator) != "" ? Mem_Kind.Host_WC : (os.get_env("GOJO_BAR", context.temp_allocator) != "" ? Mem_Kind.Device_Host_Mb : Mem_Kind.Host_Mb)
		io := buffer_create(&ctx, 4096, kind)
		dummy := buffer_create(&ctx, 4096, .Device)
		vk_bind_buffers(&ctx, {&dummy, &dummy, &dummy, &io, &io})
		spv := #load("../build/shaders/mbprobe.spv")
		spv2 := #load("../build/shaders/mbprobe2.spv")
		for mode in 0 ..< 3 {
			p := mode < 2 ? pipeline_create(&ctx, "mbprobe", spv, {u32(mode)}) : pipeline_create(&ctx, "mbprobe2", spv2)
			words := ([^]u32)(io.mapped)
			words[0], words[1] = 0, 0xFFFFFFFF
			if os.get_env("GOJO_PRE", context.temp_allocator) != "" do words[0] = 1
			cb := cmd_alloc(&ctx)
			cmd_begin(&ctx, cb, true)
			cmd_dispatch(cb, &ctx, p, 1, 1, 1, nil)
			cmd_end(cb)
			cbv := cb
			si := vk.SubmitInfo{sType = .SUBMIT_INFO, commandBufferCount = 1, pCommandBuffers = &cbv}
			vk.QueueSubmit(ctx.queue, 1, &si, ctx.fence)
			time.sleep(50 * time.Millisecond)
			intrinsics.atomic_store(&words[0], 1)
			t0 := time.tick_now()
			vk.WaitForFences(ctx.device, 1, &ctx.fence, true, 30_000_000_000)
			vk.ResetFences(ctx.device, 1, &ctx.fence)
			fmt.printfln("mode %d: polls %d, finished %.1f ms after the host write", mode, words[1], time.duration_milliseconds(time.tick_since(t0)))
		}
	case "pcieprobe": cmd_pcieprobe(&ctx)
	case "ovh":
		// dispatch-overhead experiment: the decode's weight-streaming phases, as separate dispatches vs one persistent kernel
		m: Model
		if !model_load(&m, &ctx, a.model, 512, 512) do return
		Q4 :: proc(n, k: int) -> int {return n * k / 32 * 18}
		sizes: [dynamic]int
		for il in 0 ..< 24 {
			if m.layers[il].is_attn {
				append(&sizes, Q4(QKVG_N, 2048), 65536, 16384, Q4(2048, 2048))
			} else {
				append(&sizes, Q4(3 * 2048, 2048), Q4(2048, 2048))
			}
			append(&sizes, Q4(2 * N_FF, 2048), Q4(2048, N_FF))
		}
		append(&sizes, 128000 * 2048 / 256 * 210)
		total4 := int(m.weights.size / 16)
		tbl: [dynamic]u32
		o, sum := 0, 0
		for b in sizes {
			n := b / 16
			if o + n > total4 do o = 0
			append(&tbl, u32(o), u32(n))
			o += n
			sum += b
		}
		p0 := pipeline_create(&ctx, "ovh0", #load("../build/shaders/ovh.spv"), {0}, 24)
		p1 := pipeline_create(&ctx, "ovh1", #load("../build/shaders/ovh.spv"), {1}, 24)
		tbl_off := m.act.scratch + 64
		sync_ix := tbl_off + u32(len(tbl)) + 16
		fmt.printfln("%d phases, %.1f MB, bandwidth floor at 440 GB/s: %.0f us", len(sizes), f64(sum) / 1e6, f64(sum) / 440e3)
		for grid in ([]u32{46, 92, 184}) {
			for mode in 0 ..< 2 {
				best: f64 = 1e9
				for _ in 0 ..< 5 {
					cb := m.work_cb
					cmd_begin(&ctx, cb, true)
					vk.CmdUpdateBuffer(cb, m.acts.buf, vk.DeviceSize(tbl_off) * 4, vk.DeviceSize(len(tbl) * 4), raw_data(tbl))
					vk.CmdFillBuffer(cb, m.acts.buf, vk.DeviceSize(sync_ix) * 4, 4, 0)
					cmd_barrier(cb)
					fb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.SHADER_READ, .SHADER_WRITE}}
					vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &fb, 0, nil, 0, nil)
					vk.CmdResetQueryPool(cb, ctx.query_pool, 0, 2)
					vk.CmdWriteTimestamp(cb, {.TOP_OF_PIPE}, ctx.query_pool, 0)
					if mode == 0 {
						for i in 0 ..< len(sizes) {
							push := [6]u32{tbl[2 * i], tbl[2 * i + 1], 0, 0, 0, m.act.scratch}
							cmd_dispatch(cb, &ctx, p0, grid, 1, 1, push[:])
							cmd_barrier(cb)
						}
					} else {
						push := [6]u32{0, 0, tbl_off, u32(len(sizes)), sync_ix, m.act.scratch}
						cmd_dispatch(cb, &ctx, p1, grid, 1, 1, push[:])
					}
					vk.CmdWriteTimestamp(cb, {.BOTTOM_OF_PIPE}, ctx.query_pool, 1)
					cmd_end(cb)
					submit_wait(&ctx, cb)
					ts: [2]u64
					vk.GetQueryPoolResults(ctx.device, ctx.query_pool, 0, 2, 16, &ts[0], 8, {._64, .WAIT})
					best = min(best, f64(ts[1] - ts[0]) * ctx.timestamp_ns * 1e-3)
				}
				fmt.printfln("grid %3d %s: %.0f us", grid, mode == 0 ? "separate dispatches" : "persistent + grid sync", best)
			}
		}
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
	case "cmprobe":
		// debug: print the cooperative-matrix fragment layout (which element of A / B each lane holds)
		m: Model
		if !model_load(&m, &ctx, a.model, 512, 512) do return
		pp := pipeline_create(&ctx, "cmprobe", #load("../build/shaders/cmprobe.spv"), nil, 32)
		cb := m.work_cb
		cmd_begin(&ctx, cb, true)
		push := [1]u32{m.act.scratch}
		cmd_dispatch(cb, &ctx, pp, 1, 1, 1, push[:])
		cmd_barrier(cb)
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(m.act.scratch * 4), dstOffset = 0, size = 2048 * 4}
		vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
		hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
		cmd_end(cb)
		submit_wait(&ctx, cb)
		r := ([^]f32)(m.io.mapped)
		n := int(r[32 * 16])
		fmt.printfln("A length %d", n)
		for l in 0 ..< 32 {
			fmt.printf("A lane %2d:", l)
			for i in 0 ..< n do fmt.printf(" (%d,%d)", int(r[l * 16 + i]) / 16, int(r[l * 16 + i]) % 16)
			fmt.printf("   B:")
			for i in 0 ..< 4 do fmt.printf(" (k%d,n%d)", int(r[1024 + l * 16 + i]) / 8, int(r[1024 + l * 16 + i]) % 8)
			fmt.println()
		}
	case "profv":
		// profile one verify pass of -p tokens (1..8) after a short context
		m: Model
		m.spec = true
		if !model_load(&m, &ctx, a.model, 4096, 512) do return
		toks := make([]i32, 64)
		for &t in toks do t = 1000
		model_prefill(&m, toks, false)
		vt := make([]i32, max(a.n_prompt, 1))
		am := make([]i32, len(vt))
		for &t in vt do t = 1000
		model_verify(&m, vt, am)
		prof.enabled = true
		model_verify(&m, vt, am)
		prof_report(&m)
	case "profp":
		if g := os.get_env("GOJO_ACC16", context.temp_allocator); g != "" do MM_ACC16 = u32(atoi(g))
		if g := os.get_env("GOJO_PROMO", context.temp_allocator); g != "" do ACC16_PROMO = u32(atoi(g))
		if g := os.get_env("GOJO_SMALLN", context.temp_allocator); g != "" do SMALL_BM_N = u32(atoi(g))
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

// Sidecar training data: greedy LFM3 continuations of corpus prompts, with the final normed hidden state of every
// position.  in: int32 token ids (a.file).  out: GOJO_OUT, per sample int32[P+G] tokens then f16[P+G][2048] hidden.
cmd_gendata :: proc(ctx: ^VkCtx, a: Args) {
	data, err := os.read_entire_file_from_path(a.file, context.allocator)
	if err != nil {fmt.eprintln("cannot read", a.file); return}
	ids := slice.reinterpret([]i32, data)
	P := a.n_prompt > 0 ? a.n_prompt : 64
	G := a.n_gen
	ns := a.chunks > 0 ? a.chunks : 100
	seed := 0
	if g := os.get_env("GOJO_SEED", context.temp_allocator); g != "" do seed = atoi(g)
	outp := os.get_env("GOJO_OUT", context.temp_allocator)
	f, ferr := os.open(outp, {.Write, .Create, .Append}, {.Read_User, .Write_User})
	if ferr != nil {fmt.eprintln("cannot open", outp); return}
	defer os.close(f)
	m: Model
	m.all_logits = true
	if !model_load(&m, ctx, a.model, u32(P + G + 64), u32(a.ubatch)) do return
	stride := (len(ids) - P) / ns
	seq := make([]i32, P + G)
	// GOJO_PROMPTS=1: the file holds fixed-length prompts (P tokens each), used in order.
	// GOJO_PROMPTS=2: variable-length prompts [len, tokens...]; each record still totals P+G tokens.
	pmode := os.get_env("GOJO_PROMPTS", context.temp_allocator)
	if pmode == "1" do ns = min(ns, len(ids) / P)
	vpos := 0
	for s in 0 ..< ns {
		P := P
		if pmode == "2" {
			if vpos >= len(ids) do break
			plen := int(ids[vpos])
			copy(seq, ids[vpos + 1:][:plen])
			vpos += 1 + plen
			P = plen
		} else {
			start := pmode == "1" ? s * P : s * stride + (seed * 7919) % max(stride - P, 1)
			copy(seq, ids[start:][:P])
		}
		G := len(seq) - P
		model_reset(&m)
		logits := model_prefill(&m, seq[:P], false)
		for i in 0 ..< G {
			best := i32(slice.max_index(logits))
			seq[P + i] = best
			if i + 1 < G do logits = model_decode(&m, best)
		}
		model_reset(&m)
		m.dump_hidden = true
		hid := model_prefill(&m, seq, true)
		m.dump_hidden = false
		os.write(f, slice.to_bytes(seq))
		os.write(f, slice.to_bytes(hid))
		if s % 50 == 0 do fmt.eprintf("sample %d/%d\n", s, ns)
	}
}

// Spec-decode exactness test with an oracle drafter: drafts = the reference greedy continuation with random
// corruptions. The chunk-verified output must equal plain one-token-at-a-time greedy decoding exactly.
spec_run :: proc(m: ^Model, prompt: []i32, G: int, C: int, ref: []i32, corrupt: f32) -> (out: [dynamic]i32, cycles: int) {
	model_reset(m)
	logits := model_prefill(m, prompt, false)
	last := i32(slice.max_index(logits))
	append(&out, last)
	toks: [MMV_T]i32
	am: [MMV_T]i32
	for len(out) < G {
		nd := min(C, G - len(out))
		toks[0] = last
		for i in 0 ..< nd {
			k := len(out) + i
			toks[1 + i] = k < len(ref) ? ref[k] : 0
			if rand.float32() < corrupt do toks[1 + i] = i32(rand.int_max(N_VOCAB))
		}
		model_verify(m, toks[:1 + nd], am[:1 + nd])
		n := 0
		for n < nd && toks[1 + n] == am[n] do n += 1
		model_commit(m, u32(n + 1))
		for i in 0 ..< n do append(&out, toks[1 + i])
		append(&out, am[n])
		last = am[n]
		cycles += 1
	}
	resize(&out, G)
	return
}

cmd_spectest :: proc(ctx: ^VkCtx, a: Args) {
	m: Model
	m.spec = true
	m.all_logits = true
	if !model_load(&m, ctx, a.model, 4096, u32(a.ubatch)) do return
	prompt: [dynamic]i32
	for s in strings.split(a.tokens, ",") do append(&prompt, i32(atoi(s)))
	G := a.n_gen
	ref, rc := spec_run(&m, prompt[:], G, 0, nil, 0)
	fmt.printfln("reference: %d tokens in %d single-token verify cycles", len(ref), rc)
	for corrupt in ([]f32{0.0, 0.2, 0.5, 1.0}) {
		out, cyc := spec_run(&m, prompt[:], G, MMV_T - 1, ref[:], corrupt)
		same := 0
		for i in 0 ..< G do if out[i] == ref[i] do same += 1; else do break

		fmt.printfln("corrupt %.1f: %d cycles (%.2f tok/cycle), identical prefix %d/%d", corrupt, cyc, f32(G) / f32(cyc), same, G)
	}
	// verify cost by chunk size (wall clock incl. submit + commit)
	for n in 1 ..= MMV_T {
		toks: [MMV_T]i32; am: [MMV_T]i32
		t0 := time.now()
		R :: 20
		for _ in 0 ..< R {
			model_verify(&m, toks[:n], am[:n])
			m.pos -= 0
		}
		fmt.printf("verify n=%d: %.2f ms  ", n, time.duration_milliseconds(time.since(t0)) / R)
	}
	fmt.println()
	// plain decode path for comparison (different kernels: may diverge at near-ties)
	model_reset(&m)
	logits := model_prefill(&m, prompt[:], false)
	dec: [dynamic]i32
	for len(dec) < G {
		b := i32(slice.max_index(logits)); append(&dec, b)
		logits = model_decode(&m, b)
	}
	same := 0
	for i in 0 ..< G do if dec[i] == ref[i] do same += 1; else do break
	fmt.printfln("decode path agrees with verify path for the first %d/%d tokens", same, G)
}

// Greedy generation with PHOTON sidecar (--sidecar), DSpark/DFlash (-md), or Adaptive (both): exactness vs plain + throughput.
DEBUG_GAP := true
cmd_specgen :: proc(ctx: ^VkCtx, a: Args) {
	m: Model
	m.spec = true
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : 4096)
	use_lookup := os.get_env("GOJO_NOLOOKUP", context.temp_allocator) == ""
	if a.sidecar != "" {
		sc, ok := sidecar_open(a.sidecar)
		if !ok do return
		m.sc = sc
		sc.use_lookup = use_lookup
		sc.adaptive = os.get_env("GOJO_NOADAPT", context.temp_allocator) == ""
	}
	bd: BlockDrafter
	if a.draft_model != "" {
		if !dflash_load(&bd, ctx, a.draft_model, n_ctx, a.draft_p_min) do return
		m.bd = &bd
	}
	if m.sc == nil && m.bd == nil {
		fmt.eprintln("specgen requires --sidecar <path.photon> and/or -md <draft.gguf>")
		return
	}
	if os.get_env("GOJO_NOSPIN", context.temp_allocator) != "" do SPIN_WAIT = false
	if g := os.get_env("GOJO_CYCLETS", context.temp_allocator); g != "" {CYCLE_TS = true; CYCLE_TS_C = u32(atoi(g))}
	if !model_load(&m, ctx, a.model, n_ctx, u32(a.ubatch)) do return
	prompt: [dynamic]i32
	for s in strings.split(a.tokens, ",") do append(&prompt, i32(atoi(s)))
	G := a.n_gen
	C := u32(a.chunk > 0 ? a.chunk : MMV_T - 1)
	// plain greedy reference (single-token decode path)
	model_reset(&m)
	if m.bd != nil do dflash_reset(m.bd)
	vk_bind_buffers(ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})
	logits := model_prefill(&m, prompt[:], false)
	ref: [dynamic]i32
	gap: [dynamic]f32
	t0 := time.now()
	for len(ref) < G {
		b := i32(slice.max_index(logits)); append(&ref, b)
		if len(ref) == 1 do t0 = time.now()
		if DEBUG_GAP {
			s2: f32 = -1e30
			for v, j in logits do if i32(j) != b && v > s2 do s2 = v
			append(&gap, logits[b] - s2)
		}
		if len(ref) < G do logits = model_decode(&m, b)
	}
	t_ref := time.duration_seconds(time.since(t0))

	if m.bd != nil {
		lfm3_dspark_generate(&m, prompt[:], 16, C, use_lookup) // warm-up
		out, cyc, t_spec, st := lfm3_dspark_generate(&m, prompt[:], G, C, use_lookup)
		same := 0
		for i in 0 ..< G do if out[i] == ref[i] do same += 1; else do break
		if DEBUG_GAP && same < G {
			mg: f32 = 1e30
			for g in gap[:same] do mg = min(mg, g)
			fmt.printfln("first mismatch at %d: plain %d vs spec %d, plain top1-top2 gap there %.4f (smallest gap before it %.4f)", same, ref[same], out[same], gap[same], mg)
		}
		tag := m.sc != nil ? "adaptive (DSpark+PHOTON)" : "dspark"
		fmt.printfln("plain decode : %d tokens in %.3fs = %.1f t/s", G - 1, t_ref, f64(G - 1) / t_ref)
		fmt.printfln("%-12s : %d tokens in %.3fs = %.1f t/s, %d cycles, %.2f tokens/cycle (draft %.2fms/cyc, verify %.2fms/cyc)",
			tag, G - 1, t_spec, f64(G - 1) / t_spec, cyc, f64(G) / f64(cyc),
			st.n_dspark > 0 ? st.draft_s * 1e3 / f64(st.n_dspark) : 0,
			cyc > 0 ? st.verify_s * 1e3 / f64(cyc) : 0)
		fmt.printfln("identical to plain greedy for the first %d/%d tokens (cycles: dspark %d [acc %d], photon %d [acc %d], lookup %d [acc %d], single %d)",
			same, G, st.n_dspark, st.acc_dspark, st.n_photon, st.acc_photon, st.n_lookup, st.acc_lookup, st.n_single)
		return
	}

	spec_generate(&m, prompt[:], 16, C) // warm-up
	out, cyc, t_spec := spec_generate(&m, prompt[:], G, C)
	same := 0
	for i in 0 ..< G do if out[i] == ref[i] do same += 1; else do break
	if DEBUG_GAP && same < G {
		mg: f32 = 1e30
		for g in gap[:same] do mg = min(mg, g)
		fmt.printfln("first mismatch at %d: plain %d vs spec %d, plain top1-top2 gap there %.4f (smallest gap before it %.4f)", same, ref[same], out[same], gap[same], mg)
	}
	// timed like llama.cpp's "eval time": the G-1 tokens after the first one
	fmt.printfln("plain decode : %d tokens in %.3fs = %.1f t/s", G - 1, t_ref, f64(G - 1) / t_ref)
	fmt.printfln("sidecar C=%d : %d tokens in %.3fs = %.1f t/s, %d cycles, %.2f tokens/cycle", C, G - 1, t_spec, f64(G - 1) / t_spec, cyc, f64(G) / f64(cyc))
	fmt.printfln("identical to plain greedy for the first %d/%d tokens (cycles: %d drafted, %d prompt-lookup, %d single; tokens from accepted sidecar drafts %d, from lookup %d)", same, G, m.sc.n_draft, m.sc.n_lookup, m.sc.n_single, m.sc.acc_draft, m.sc.acc_lookup)
}

// Multi-depth drafter features for existing gendata records: per record f16 [3][L][2048] -> GOJO_OUT
cmd_featdump :: proc(ctx: ^VkCtx, a: Args) {
	L := 256
	data, err := os.open(a.file)
	if err != nil {fmt.eprintln("cannot open", a.file); return}
	defer os.close(data)
	outp := os.get_env("GOJO_OUT", context.temp_allocator)
	f, ferr := os.open(outp, {.Write, .Create, .Trunc}, {.Read_User, .Write_User})
	if ferr != nil {fmt.eprintln("cannot open", outp); return}
	defer os.close(f)
	m: Model
	m.feat_on = true
	m.all_logits = true
	if !model_load(&m, ctx, a.model, u32(L + 64), u32(L)) do return
	rec := L * 4 + L * N_EMBD * 2
	toks := make([]i32, L)
	buf := make([]u8, rec)
	Mr := (m.ubatch + 127) / 128 * 128
	for r := 0; ; r += 1 {
		nread, rerr := os.read(data, buf)
		if rerr != nil || nread < rec do break
		copy(slice.to_bytes(toks), buf[:L * 4])
		model_reset(&m)
		model_prefill(&m, toks, false)
		cb := m.work_cb
		cmd_begin(ctx, cb, true)
		for fi in 0 ..< 3 {
			region := vk.BufferCopy{srcOffset = vk.DeviceSize(m.act.feat + u32(fi) * Mr * N_EMBD) * 2, dstOffset = vk.DeviceSize(fi * L * N_EMBD * 2), size = vk.DeviceSize(L * N_EMBD * 2)}
			vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
		}
		hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
		cmd_end(cb)
		submit_wait(ctx, cb)
		os.write(f, m.io.mapped[:3 * L * N_EMBD * 2])
		if r % 250 == 0 do fmt.eprintf("record %d\n", r)
	}
}
