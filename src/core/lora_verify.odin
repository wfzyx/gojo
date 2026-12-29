package gojo_core

// gojo lora-verify -m BASE.gguf --lora ADAPTER.gguf[:SCALE] [--merged MERGED.gguf] [--tokens 1,2,3 | -f prompt.ids]
//
// End-to-end check of --lora on the --generic backend, in one process (each model loads, runs, and is destroyed in turn):
//   1. base logits                       (no adapter)
//   2. adapter at scale 0                -> must equal base BIT-EXACTLY (0 differing logits)
//   3. adapter at its scale              -> compared with the CPU-merged GGUF (W + scale * alpha / r * B A, F32 tensors,
//                                           tools/lora_test_tool.py merge); relRMS must be < 1e-3
// The logits cover prefill (M > 1, every row), single-token decode (M = 1) and a speculative-verify-sized chunk (M = 5).

import "core:fmt"
import "core:math"
import "core:os"

@(private = "file")
lv_run :: proc(ctx: ^VkCtx, a: Args, path: string, specs: []LoraSpec, prompt: []i32) -> (logits: []f32, V: int, ok: bool) {
	clear(&lora_req)
	for s in specs do append(&lora_req, s)
	defer clear(&lora_req)
	m: GenModel
	n_ctx := u32(max(len(prompt) + 64, 256))
	if !gen_load_any(&m, ctx, path, n_ctx, u32(a.ubatch), a.gpu_layers, a.threads) do return
	defer generic_destroy(&m)
	V = int(m.n_vocab)
	all := make([dynamic]f32)
	// prefill: every row's logits (M > 1)
	out := generic_forward(&m, prompt, true)
	append(&all, ..out[:len(prompt) * V])
	// decode: M = 1
	for i in 0 ..< 4 {
		tk := [1]i32{i32((int(prompt[i % len(prompt)]) * 7 + 3 + i) % V)}
		out = generic_forward(&m, tk[:], false)
		append(&all, ..out[:V])
	}
	// verify-sized chunk: M = 5, every row
	chunk := [5]i32{}
	for i in 0 ..< 5 do chunk[i] = i32((int(prompt[(i + 1) % len(prompt)]) * 13 + 5 + i) % V)
	out = generic_forward(&m, chunk[:], true)
	append(&all, ..out[:5 * V])
	return all[:], V, true
}

@(private = "file")
lv_cmp :: proc(x, y: []f32) -> (rel: f64, maxabs: f64, ndiff: int) {
	num, den: f64
	for i in 0 ..< len(x) {
		d := f64(x[i]) - f64(y[i])
		if x[i] != y[i] do ndiff += 1
		num += d * d
		den += f64(y[i]) * f64(y[i])
		maxabs = max(maxabs, abs(d))
	}
	return math.sqrt(num / max(den, 1e-30)), maxabs, ndiff
}

cmd_lora_verify :: proc(ctx: ^VkCtx, a: Args) {
	if len(lora_req) == 0 {fmt.eprintln("lora-verify: pass --lora ADAPTER.gguf[:SCALE]"); os.exit(2)}
	specs := make([]LoraSpec, len(lora_req))
	copy(specs, lora_req[:])
	prompt: []i32
	if a.tokens != "" || a.file != "" {
		pd := generic_parse_prompt(a)
		prompt = pd[:]
	} else {
		prompt = make([]i32, 24)
		for i in 0 ..< len(prompt) do prompt[i] = i32(1000 + 37 * i)
	}
	fmt.printfln("lora-verify on %s: %d prompt tokens, model %s", ctx.device_name, len(prompt), a.model)
	fails := 0

	base, V, ok := lv_run(ctx, a, a.model, nil, prompt)
	if !ok {fmt.eprintln("lora-verify: base model failed to load"); os.exit(1)}
	n_rows := len(base) / V
	fmt.printfln("  base: %d logit rows x %d vocab", n_rows, V)

	zero := make([]LoraSpec, len(specs))
	for s, i in specs do zero[i] = LoraSpec{path = s.path, scale = 0}
	l0, _, ok0 := lv_run(ctx, a, a.model, zero, prompt)
	if !ok0 {os.exit(1)}
	_, mx0, nd0 := lv_cmp(l0, base)
	pass0 := nd0 == 0
	if !pass0 do fails += 1
	fmt.printfln("  %-5s scale=0 vs base: %d of %d logits differ, max|diff| %.3g (bit-exact required)", pass0 ? "PASS" : "FAIL", nd0, len(base), mx0)

	l1, _, ok1 := lv_run(ctx, a, a.model, specs, prompt)
	if !ok1 {os.exit(1)}
	rel_b, mxb, ndb := lv_cmp(l1, base)
	if ndb == 0 {
		// an adapter whose delta is exactly zero (zero B matrices): the output must not move at all
		fmt.printfln("  PASS  zero-delta adapter: LoRA run == base, %d of %d logits differ (bit-exact required)", ndb, len(base))
	} else {
		eff := rel_b > 1e-3
		if !eff do fails += 1
		fmt.printfln("  %-5s adapter effect: LoRA vs base relRMS %.3e, max|diff| %.3g (must be > 1e-3, else the test proves nothing)", eff ? "PASS" : "FAIL", rel_b, mxb)
	}
	if a.merged != "" {
		lm, _, okm := lv_run(ctx, a, a.merged, nil, prompt)
		if !okm {os.exit(1)}
		rel, mx, _ := lv_cmp(l1, lm)
		pass := rel < 1e-3
		if !pass do fails += 1
		same_top := 0
		for r in 0 ..< n_rows {
			if gen_argmax(l1[r * V:(r + 1) * V]) == gen_argmax(lm[r * V:(r + 1) * V]) do same_top += 1
		}
		fmt.printfln("  %-5s runtime LoRA vs CPU-merged weights: relRMS %.3e (< 1e-3), max|diff| %.3g, top-1 agrees on %d / %d rows", pass ? "PASS" : "FAIL", rel, mx, same_top, n_rows)
	}
	fmt.printfln("lora-verify: %s", fails == 0 ? "PASS" : "FAIL")
	if fails > 0 do os.exit(1)
}
