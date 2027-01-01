package gojo_models

// InfiX-V1-preview backend (GGUF arch "infix-v1" / alias "infix_v1"): 42-layer hybrid GQA (12 full + 30 SWA-512 layers with
// per-layer head counts / head widths / partial NeoX RoPE / learnable attention sinks), plain RMSNorm, 1 dense + 41 MoE layers
// (288 experts, top-13, sigmoid routing with selection-only bias, 1 shared expert, SwiGLU clamp).
//
// The backend drives a core.GenModel configured for the repacked core.gemm kernels (use_gemm: every GGUF quant type incl. MXFP4 /
// Q4_K / Q6_K / Q8_0 / IQ* / F16 / BF16 goes through gemm_mat) and adds what generation needs on top:
//   * per-layer attention geometry, sinks, SwiGLU clamp    -> src/core/generic.odin, shaders/generic_attn.comp (V2), generic_ops.comp
//   * routed MoE: experts in VRAM when they fit, else zero-copy mmap'd GGUF experts evaluated by the CPU worker pool
//   * multi-token verify (T rows, all logits) + exact rollback (pure attention: rewinding `pos` is exact)
//   * DFlash 2 taps (pre-layer residual of target_layer_ids) feeding the shared MuseDFlash2 drafter (-md / --draft-model)
//   * always-on FreeWeights projection (freeweights_init / pack / pipeline / apply run inside core.generic_*)
//   * GOJO_SPEC_CHECK=T,keep,keep,...: multi-token verify logits vs T=1 decode (must be mean KL 0.000000)

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strings"
import "core:time"
import vk "vendor:vulkan"
import core "../core"

INFIX_DEFAULT_MASK_TOKEN :: 128799 // dflash/config.json mask_token_id

InfixModel :: struct {
	gen:     ^core.GenModel,
	ctx:     ^core.VkCtx,
	n_ctx:   u32,
	ubatch:  u32,
	n_vocab: u32,
	n_embd:  u32,
}

infix_load :: proc(m: ^InfixModel, ctx: ^core.VkCtx, path: string, n_ctx, ubatch: u32, gpu_layers: int, threads: int) -> bool {
	gm := new(core.GenModel)
	gm.use_gemm = true
	gm.ubatch_cap = 256
	if !core.generic_load(gm, ctx, path, n_ctx, min(ubatch, 256), gpu_layers, threads) {free(gm); return false}
	if !core.gen_is_infix(gm.arch) {
		fmt.eprintfln("infix-v1: '%s' is not an infix-v1 GGUF (arch %s)", path, gm.arch)
		core.generic_destroy(gm)
		free(gm)
		return false
	}
	m.gen, m.ctx, m.n_ctx, m.ubatch = gm, ctx, n_ctx, gm.ubatch
	m.n_vocab, m.n_embd = gm.n_vocab, gm.n_embd
	return true
}

infix_destroy :: proc(m: ^InfixModel) {
	core.generic_destroy(m.gen)
	free(m.gen)
}

infix_reset :: proc(m: ^InfixModel) {core.generic_reset(m.gen)}

// One forward step of 1 .. ubatch tokens at the current position. Host logits (valid until the next call).
infix_step :: proc(m: ^InfixModel, toks: []i32, all_logits: bool) -> []f32 {
	return core.generic_forward(m.gen, toks, all_logits)
}

infix_prefill_logits :: proc(m: ^InfixModel, toks: []i32) -> (logits: []f32) {
	for off := 0; off < len(toks); off += int(m.ubatch) {
		logits = infix_step(m, toks[off:min(off + int(m.ubatch), len(toks))], false)
	}
	return
}

infix_decode_logits :: proc(m: ^InfixModel, tok: i32) -> []f32 {
	tk := [1]i32{tok}
	return infix_step(m, tk[:], false)
}

// Exact KV rollback (pure attention): later writes overwrite the rejected rows before they are read.
infix_rollback :: proc(m: ^InfixModel, new_pos: u32) {m.gen.pos = new_pos}

infix_verify_eval :: proc(ctx: ^core.VkCtx, a: core.Args, prompt, ref_toks: []i32, ref_logits: []f32, V: int) -> (res: core.VerifyResult) {
	n_gen := len(ref_toks)
	n_ctx := a.n_ctx > 0 ? a.n_ctx : max(len(prompt) + n_gen + 16, 512)
	m: InfixModel
	if !infix_load(&m, ctx, a.model, u32(n_ctx), u32(a.ubatch), a.gpu_layers, a.threads) do return
	defer infix_destroy(&m)
	logits := infix_prefill_logits(&m, prompt)
	sum_kld, max_kld: f64
	same_top := 0
	k0, st0 := core.kl_divergence_logits(ref_logits[:V], logits[:V])
	sum_kld += k0; max_kld = max(max_kld, k0)
	if st0 do same_top += 1
	t0 := time.tick_now()
	for step in 1 ..< n_gen {
		logits = infix_decode_logits(&m, ref_toks[step - 1])
		ks, sts := core.kl_divergence_logits(ref_logits[step * V:(step + 1) * V], logits[:V])
		sum_kld += ks; max_kld = max(max_kld, ks)
		if sts do same_top += 1
	}
	dt := time.duration_seconds(time.tick_since(t0))
	res.mean_kld = sum_kld / f64(n_gen)
	res.max_kld = max_kld
	res.same_top_pct = 100.0 * f64(same_top) / f64(n_gen)
	res.tps = n_gen > 1 && dt > 0 ? f64(n_gen - 1) / dt : 0
	res.ok = true
	return
}

// GOJO_SPEC_CHECK=T,keep,keep,...: teacher-forced greedy sequence decoded with T = 1 steps vs T-token verify steps that keep
// 1..T rows each (rollback of the rest). Prints mean / worst KL and argmax agreement; exact backends print mean KL 0.000000.
infix_spec_check :: proc(m: ^InfixModel, prompt: []i32, spec_env: string) -> (mean_kl: f64, same, rows: int) {
	nv := int(m.n_vocab)
	seq := make([dynamic]i32, context.temp_allocator)
	ref := make([dynamic]f32, context.temp_allocator)
	infix_reset(m)
	l := infix_prefill_logits(m, prompt)
	for len(seq) < 48 {
		x := i32(slice.max_index(l))
		append(&seq, x)
		l = infix_decode_logits(m, x)
		append(&ref, ..l)
	}
	infix_reset(m)
	_ = infix_prefill_logits(m, prompt)
	got := make([]f32, len(seq) * nv, context.temp_allocator)
	parts := strings.split(spec_env, ",", context.temp_allocator)
	TS := min(core.atoi(parts[0]), int(m.ubatch))
	keep := make([dynamic]int, context.temp_allocator)
	for x in parts[1:] do append(&keep, core.atoi(x))
	if len(keep) == 0 do append(&keep, TS)
	i, k := 0, 0
	for i < len(seq) {
		T := min(TS, len(seq) - i)
		pos0 := m.gen.pos
		L := infix_step(m, seq[i:][:T], true)
		n := min(keep[k % len(keep)], T)
		k += 1
		copy(got[i * nv:], L[:n * nv])
		infix_rollback(m, pos0 + u32(n))
		i += n
	}
	sum_kl, worst := 0.0, 0.0
	for r in 0 ..< len(seq) {
		a, b := ref[r * nv:][:nv], got[r * nv:][:nv]
		if slice.max_index(a) == slice.max_index(b) do same += 1
		kl, _ := core.kl_divergence_logits(a, b)
		sum_kl += kl
		worst = max(worst, kl)
	}
	rows = len(seq)
	mean_kl = sum_kl / f64(rows)
	fmt.eprintfln("spec check: %d rows, same argmax %d, mean KL %.6f, worst %.6f", rows, same, mean_kl, worst)
	return
}

infix_df2_target :: proc(m: ^InfixModel) -> DF2Target {
	g := m.gen
	t := DF2Target{tap_buf = g.tap_buf.buf, tok_embd = g.tok_embd, output = g.output, p_mv = g.p_mv, gemm = &g.gemm, n_vocab = g.n_vocab}
	t.tok_embd.byte_off += g.w_bda // GenMat offsets are relative to the weights buffer; the drafter kernels take absolute addresses
	t.output.byte_off += g.w_bda
	return t
}

infix_dflash2_load :: proc(df: ^Qwen35DFlash2, m: ^InfixModel, path: string, p_min: f32) -> bool {
	if !muse_dflash2_load(df, m.ctx, path, m.n_ctx, m.n_vocab, p_min) do return false
	if "tokenizer.ggml.mask_token_id" not_in df.gguf.kv do df.mask_token_id = INFIX_DEFAULT_MASK_TOKEN
	if "dflash.rope.freq_base" not_in df.gguf.kv do df.rope_base = m.gen.rope_base
	if df.n_embd != m.n_embd || int(df.fc.K) != len(df.target_layers) * int(m.n_embd) {
		fmt.eprintln("dflash2: drafter / target hidden size mismatch")
		muse_dflash2_destroy(df)
		return false
	}
	if int(df.block_size) > int(m.ubatch) {
		fmt.eprintln("dflash2: drafter block_size exceeds the target ubatch")
		muse_dflash2_destroy(df)
		return false
	}
	return true
}

// Greedy speculative decode: draft a block (DFlash 2) -> ONE multi-token verify forward of [tok, drafts...] -> accept the matching
// prefix, roll the KV position back to the accepted rows, inject their taps into the drafter next cycle.
infix_dflash2_generate :: proc(m: ^InfixModel, a: core.Args, prompt: []i32) {
	df: Qwen35DFlash2
	if !infix_dflash2_load(&df, m, a.draft_model, a.draft_p_min) do return
	defer muse_dflash2_destroy(&df)
	if !core.generic_enable_taps(m.gen, df.target_layers[:]) do return
	tgt := infix_df2_target(m)

	t0 := time.tick_now()
	tok: i32 = 0
	for off := 0; off < len(prompt); off += int(m.ubatch) {
		end := min(off + int(m.ubatch), len(prompt))
		tok = i32(slice.max_index(infix_step(m, prompt[off:end], false)))
		qwen35_dflash2_inject(&df, &tgt, end - off)
	}
	pf_ms := time.duration_milliseconds(time.tick_since(t0))

	out_toks: [dynamic]i32
	defer delete(out_toks)
	append(&out_toks, tok)
	draft_buf := make([]i32, df.block_size)
	verify_buf := make([]i32, df.block_size)
	defer delete(draft_buf)
	defer delete(verify_buf)
	nv := int(m.n_vocab)

	// GOJO_DF2_ORACLE=1 (self-test): the drafter's proposals are replaced by the true greedy continuation with a wrong token
	// injected every 3rd cycle, so full / partial / zero acceptance and the rollback path all run with a random-weight drafter.
	oracle: []i32
	oracle_buf: [dynamic]i32
	defer delete(oracle_buf)
	if os.get_env("GOJO_DF2_ORACLE", context.temp_allocator) != "" {
		tmp := &oracle_buf
		infix_reset(m)
		lg := infix_prefill_logits(m, prompt)
		for len(tmp^) < a.n_gen + int(df.block_size) {
			x := i32(slice.max_index(lg))
			append(tmp, x)
			lg = infix_decode_logits(m, x)
		}
		oracle = tmp[:]
		infix_reset(m)
		for off := 0; off < len(prompt); off += int(m.ubatch) {
			end := min(off + int(m.ubatch), len(prompt))
			_ = infix_step(m, prompt[off:end], false)
		}
	}

	t1 := time.tick_now()
	n_cycles, tot_prop, tot_acc, pending_inj := 0, 0, 0, 0
	for len(out_toks) < a.n_gen {
		free_all(context.temp_allocator)
		k := qwen35_dflash2_inject_and_draft(&df, &tgt, pending_inj, tok, draft_buf[:])
		if oracle != nil {
			k = int(df.block_size) - 1
			for i in 0 ..< k do draft_buf[i] = oracle[len(out_toks) + i]
			if n_cycles % 3 == 2 do draft_buf[(n_cycles / 3) % k] += 1
		}
		rem := a.n_gen - len(out_toks)
		if a.draft > 0 && k > a.draft do k = a.draft
		if k > rem - 1 do k = max(rem - 1, 0)
		verify_buf[0] = tok
		for i in 0 ..< k do verify_buf[1 + i] = draft_buf[i]
		pos_before := m.gen.pos
		L := infix_step(m, verify_buf[:1 + k], true)
		n_matched := 0
		next_tok: i32 = 0
		for i in 0 ..< k {
			p := i32(slice.max_index(L[i * nv:][:nv]))
			if p != draft_buf[i] {next_tok = p; break}
			n_matched += 1
		}
		if n_matched == k do next_tok = i32(slice.max_index(L[k * nv:][:nv]))
		infix_rollback(m, pos_before + u32(1 + n_matched))
		pending_inj = 1 + n_matched
		for i in 0 ..< n_matched do append(&out_toks, draft_buf[i])
		if len(out_toks) < a.n_gen {
			tok = next_tok
			append(&out_toks, tok)
		}
		n_cycles += 1
		tot_prop += k
		tot_acc += n_matched
	}
	gen_ms := time.duration_milliseconds(time.tick_since(t1))
	n_gen := max(len(out_toks) - 1, 1)
	fmt.eprintfln("infix-v1+dflash2: prefill %d tok in %.1f ms | gen %d tok in %.1f ms (%.2f t/s) | %.2f tok/cyc (%d/%d acc)",
		len(prompt), pf_ms, len(out_toks), gen_ms, f64(n_gen) * 1000.0 / max(gen_ms, 0.001),
		f64(n_gen) / f64(max(n_cycles, 1)), tot_acc, tot_prop)
	for id, i in out_toks {
		if i > 0 do fmt.print(",")
		fmt.print(id)
	}
	fmt.println()
}

cmd_infix_v1_gen :: proc(ctx: ^core.VkCtx, a: core.Args) {
	prompt := core.generic_parse_prompt(a)
	defer delete(prompt)
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : max(len(prompt) + a.n_gen + 64, 512))
	m: InfixModel
	if !infix_load(&m, ctx, a.model, n_ctx, u32(a.ubatch), a.gpu_layers, a.threads) do return
	defer infix_destroy(&m)
	if spec := os.get_env("GOJO_SPEC_CHECK", context.temp_allocator); spec != "" {
		infix_spec_check(&m, prompt[:], spec)
		return
	}
	if a.draft_model != "" {
		infix_dflash2_generate(&m, a, prompt[:])
		return
	}
	t0 := time.tick_now()
	logits := infix_prefill_logits(&m, prompt[:])
	pf_ms := time.duration_milliseconds(time.tick_since(t0))
	out := make([]i32, a.n_gen)
	defer delete(out)
	t1 := time.tick_now()
	for i in 0 ..< a.n_gen {
		out[i] = i32(slice.max_index(logits))
		if i + 1 < a.n_gen do logits = infix_decode_logits(&m, out[i])
	}
	gen_ms := time.duration_milliseconds(time.tick_since(t1))
	fmt.eprintfln("infix-v1: prefill %d tok in %.1f ms | gen %d tok in %.1f ms (%.2f t/s)",
		len(prompt), pf_ms, a.n_gen, gen_ms, f64(max(a.n_gen - 1, 1)) * 1000.0 / max(gen_ms, 0.001))
	for t, i in out {
		if i > 0 do fmt.print(",")
		fmt.print(t)
	}
	fmt.println()
}

// KLD against a llama.cpp / PyTorch base file. Prefill batches by default; GOJO_KLD_DECODE=1 runs token-by-token (autoregressive).
cmd_infix_v1_kld :: proc(ctx: ^core.VkCtx, a: core.Args) {
	if a.file == "" {fmt.eprintln("infix-v1 kld: need -f base.kld"); return}
	data, err := os.read_entire_file_from_path(a.file, context.allocator)
	if err != nil {fmt.eprintln("cannot read", a.file); return}
	defer delete(data)
	if string(data[:8]) != "_logits_" {fmt.eprintln("not a logits file"); return}
	n_ctx := int((cast(^u32)&data[8])^)
	n_vocab := int((cast(^i32)&data[12])^)
	n_chunk := int((cast(^i32)&data[16])^)
	tokens := ([^]i32)(&data[20])[:n_chunk * n_ctx]
	lp := ([^]u16)(&data[20 + n_chunk * n_ctx * 4])
	nv := 2 * ((n_vocab + 1) / 2) + 4
	first := n_ctx / 2
	per_chunk := (n_ctx - 1 - first) * nv
	if a.chunks >= 0 do n_chunk = min(n_chunk, a.chunks)
	decode := os.get_env("GOJO_KLD_DECODE", context.temp_allocator) != ""

	m: InfixModel
	if !infix_load(&m, ctx, a.model, u32(n_ctx), u32(min(a.ubatch, n_ctx)), a.gpu_layers, a.threads) do return
	defer infix_destroy(&m)
	assert(int(m.n_vocab) == n_vocab)
	step_max := decode ? 1 : int(m.ubatch)
	st: core.KLD_Stats
	t0 := time.tick_now()
	for ch in 0 ..< n_chunk {
		infix_reset(&m)
		ctoks := tokens[ch * n_ctx:(ch + 1) * n_ctx]
		for p0 := 0; p0 < n_ctx - 1; p0 += step_max {
			p1 := min(p0 + step_max, n_ctx - 1)
			logits := infix_step(&m, ctoks[p0:p1], true)
			for t in p0 ..< p1 {
				if t < first do continue
				base := lp[ch * per_chunk + (t - first) * nv:][:nv]
				core.kld_token(logits[(t - p0) * n_vocab:(t - p0 + 1) * n_vocab], base, int(ctoks[t + 1]), &st)
			}
		}
		fmt.eprintfln("chunk %d/%d  mean KLD %.6f  same top %.2f%%", ch + 1, n_chunk, st.sum_kld / f64(st.count), 100.0 * f64(st.n_same_top) / f64(st.count))
	}
	mean := st.sum_kld / f64(st.count)
	sd := math.sqrt(max(st.sum_kld2 / f64(st.count) - mean * mean, 0.0) / max(f64(st.count) - 1, 1))
	fmt.printfln("infix-v1 KLD (%d chunks, %d pos, %.1fs%s): %.6f ± %.6f | same top %.2f%% | PPL %.4f (base %.4f)",
		n_chunk, st.count, time.duration_seconds(time.tick_since(t0)), decode ? ", decode" : "",
		mean, sd, 100.0 * f64(st.n_same_top) / f64(st.count),
		math.exp(st.sum_nll / f64(st.count)), math.exp(st.sum_nll_base / f64(st.count)))
}

cmd_infix_v1_serve :: proc(ctx: ^core.VkCtx, a: core.Args) {
	tok: core.Tokenizer
	if !core.tokenizer_load(&tok, a.model) do return
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : 4096)
	m: InfixModel
	if !infix_load(&m, ctx, a.model, n_ctx, u32(a.ubatch), a.gpu_layers, a.threads) do return
	be := core.ServeBackend{
		userdata = &m,
		reset    = proc(u: rawptr) {infix_reset((^InfixModel)(u))},
		prefill  = proc(u: rawptr, toks: []i32) -> i32 {return i32(slice.max_index(infix_prefill_logits((^InfixModel)(u), toks)))},
		decode   = proc(u: rawptr, id: i32) -> i32 {return i32(slice.max_index(infix_decode_logits((^InfixModel)(u), id)))},
		prefill_logits = proc(u: rawptr, toks: []i32) -> []f32 {return infix_prefill_logits((^InfixModel)(u), toks)},
		decode_logits  = proc(u: rawptr, id: i32) -> []f32 {return infix_decode_logits((^InfixModel)(u), id)},
		rewind   = proc(u: rawptr, new_pos: int) -> bool {return core.generic_rewind((^InfixModel)(u).gen, new_pos)},
		n_embd   = int(m.n_embd),
	}
	core.serve_run(&tok, be, a.model, a.host, a.port, int(n_ctx), a.alias)
}
