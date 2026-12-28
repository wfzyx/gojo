package gojo_core

// `gojo generic-gpu-test [--device N] [--devices A,B]`: deterministic GPU-vs-CPU parity self-test for the `--generic` GPU routed MoE and
// GPU MLA paths.  It writes small synthetic GGUFs (MoE with MXFP4 / K-quant / Q8_0 / F32 experts, MLA with and without q_lora, MLA + MoE),
// runs the same prompt through GOJO_GEN_CPU_MOE=1 GOJO_GEN_CPU_MLA=1 (the CPU reference) and through the GPU paths, and compares the logits of
// every forward call (prefill M = 7, four M = 1 decode steps, one M = 24 chunk that takes the tiled MXFP4 kernel).  With --devices A,B it also
// runs the layer-split pipeline (each stage uploads only its own layers' experts / MLA) against the CPU reference.
// Exits 1 on a parity failure or when a case did not actually run on the GPU.

import "core:fmt"
import "core:math"
import "core:os"
import "core:time"

GGT_KV_U32 :: 4
GGT_KV_F32 :: 6
GGT_KV_BOOL :: 7
GGT_KV_STR :: 8

@(private = "file")
Ggt_Rng :: struct {s: u64}

@(private = "file")
ggt_u32 :: proc(r: ^Ggt_Rng) -> u32 {
	r.s ~= r.s << 13
	r.s ~= r.s >> 7
	r.s ~= r.s << 17
	return u32(r.s >> 16)
}

@(private = "file")
ggt_f :: proc(r: ^Ggt_Rng) -> f32 { // uniform [-1, 1)
	return f32(ggt_u32(r) & 0xFFFFFF) / f32(0x800000) - 1.0
}

@(private = "file")
Ggt_Tensor :: struct {
	name: string,
	dims: [3]u64,
	nd:   u32,
	ty:   GGML_Type,
	data: []u8,
}

@(private = "file")
Ggt_File :: struct {
	kv:      [dynamic]u8,
	n_kv:    u64,
	tensors: [dynamic]Ggt_Tensor,
}

@(private = "file")
put :: proc(b: ^[dynamic]u8, v: $T) {
	x := v
	append(b, ..([^]u8)(&x)[:size_of(T)])
}

@(private = "file")
put_str :: proc(b: ^[dynamic]u8, s: string) {
	put(b, u64(len(s)))
	append(b, ..transmute([]u8)s)
}

@(private = "file")
kv_u32 :: proc(f: ^Ggt_File, k: string, v: u32) {put_str(&f.kv, k); put(&f.kv, u32(GGT_KV_U32)); put(&f.kv, v); f.n_kv += 1}
@(private = "file")
kv_f32 :: proc(f: ^Ggt_File, k: string, v: f32) {put_str(&f.kv, k); put(&f.kv, u32(GGT_KV_F32)); put(&f.kv, v); f.n_kv += 1}
@(private = "file")
kv_bool :: proc(f: ^Ggt_File, k: string, v: bool) {put_str(&f.kv, k); put(&f.kv, u32(GGT_KV_BOOL)); put(&f.kv, u8(v ? 1 : 0)); f.n_kv += 1}
@(private = "file")
kv_str :: proc(f: ^Ggt_File, k: string, v: string) {put_str(&f.kv, k); put(&f.kv, u32(GGT_KV_STR)); put_str(&f.kv, v); f.n_kv += 1}

@(private = "file")
ggt_write :: proc(f: ^Ggt_File, path: string) -> bool {
	out: [dynamic]u8
	defer delete(out)
	append(&out, 'G', 'G', 'U', 'F')
	put(&out, u32(3))
	put(&out, u64(len(f.tensors)))
	put(&out, f.n_kv)
	append(&out, ..f.kv[:])
	offs := make([]u64, len(f.tensors))
	defer delete(offs)
	cur: u64 = 0
	for t, i in f.tensors {
		offs[i] = cur
		cur = (cur + u64(len(t.data)) + 31) &~ 31
	}
	for t, i in f.tensors {
		put_str(&out, t.name)
		put(&out, t.nd)
		for d in 0 ..< int(t.nd) do put(&out, t.dims[d])
		put(&out, u32(t.ty))
		put(&out, offs[i])
	}
	for len(out) % 32 != 0 do append(&out, 0)
	base := len(out)
	for t, i in f.tensors {
		for len(out) < base + int(offs[i]) do append(&out, 0)
		append(&out, ..t.data)
	}
	return os.write_entire_file(path, out[:]) == nil
}

// Random tensor payload: n_elems elements of type ty, values small enough that every matvec stays O(1).
@(private = "file")
ggt_data :: proc(r: ^Ggt_Rng, ty: GGML_Type, n: int, amp: f32) -> []u8 {
	be, bb := ggml_block_size(ty)
	nb := n / be
	d := make([]u8, nb * bb)
	rnd_bytes :: proc(r: ^Ggt_Rng, b: []u8) {for i in 0 ..< len(b) do b[i] = u8(ggt_u32(r))}
	set_f16 :: proc(b: []u8, off: int, v: f32) {h := f16(v); (^u16)(&b[off])^ = transmute(u16)h}
	#partial switch ty {
	case .F32:
		for i in 0 ..< n do (^f32)(&d[i * 4])^ = ggt_f(r) * amp
	case .F16:
		for i in 0 ..< n do set_f16(d, i * 2, ggt_f(r) * amp)
	case .Q4_0:
		for b in 0 ..< nb {blk := d[b * bb:][:bb]; rnd_bytes(r, blk); set_f16(blk, 0, amp * 0.04)}
	case .Q8_0:
		for b in 0 ..< nb {blk := d[b * bb:][:bb]; rnd_bytes(r, blk); set_f16(blk, 0, amp * 0.002)}
	case .Q4_K:
		for b in 0 ..< nb {blk := d[b * bb:][:bb]; rnd_bytes(r, blk); set_f16(blk, 0, amp * 0.001); set_f16(blk, 2, amp * 0.0005)}
	case .Q6_K:
		for b in 0 ..< nb {blk := d[b * bb:][:bb]; rnd_bytes(r, blk); set_f16(blk, 208, amp * 0.0002)}
	case .MXFP4:
		for b in 0 ..< nb {blk := d[b * bb:][:bb]; rnd_bytes(r, blk); blk[0] = u8(119 + ggt_u32(r) % 4)} // 2^(e-128) = 2^-9 .. 2^-6
	case:
		fmt.panicf("generic-gpu-test: no generator for %v", ty)
	}
	return d
}

@(private = "file")
add_t :: proc(f: ^Ggt_File, r: ^Ggt_Rng, name: string, ty: GGML_Type, amp: f32, dims: ..u64) {
	n: u64 = 1
	t := Ggt_Tensor{name = name, ty = ty, nd = u32(len(dims))}
	for d, i in dims {t.dims[i] = d; n *= d}
	t.data = ggt_data(r, ty, int(n), amp)
	append(&f.tensors, t)
}

@(private = "file")
add_norm :: proc(f: ^Ggt_File, r: ^Ggt_Rng, name: string, n: u64) {
	t := Ggt_Tensor{name = name, ty = .F32, nd = 1}
	t.dims[0] = n
	t.data = make([]u8, n * 4)
	for i in 0 ..< int(n) do (^f32)(&t.data[i * 4])^ = 1.0 + 0.2 * ggt_f(r)
	append(&f.tensors, t)
}

@(private = "file")
Ggt_Case :: struct {
	name:      string,
	mla:       bool,
	q_lora:    bool,
	moe:       bool,       // layer 1 FFN is a routed MoE (layer 0 stays dense)
	e_gate, e_up, e_down: GGML_Type,
	mla_ty:    GGML_Type,  // MLA projection type
	sigmoid:   bool,
	bias:      bool,       // exp_probs_b.bias selection bias
	norm_w:    bool,
	w_scale:   f32,
	shexp:     GGML_Type,  // .F32 => F32 shared expert with sigmoid gate, .MXFP4 => MXFP4 shared expert without gate, .COUNT-like 0 => none
	has_shexp: bool,
	tol:       f32,        // relRMS bound vs the CPU reference
}

GGT_MLA_AMP :: 0.05
GGT_V :: 96
GGT_D :: 256
GGT_NH :: 4
GGT_NE :: 8
GGT_NU :: 2
GGT_NFF :: 256
GGT_QKN :: 32
GGT_QKR :: 16
GGT_VHD :: 32
GGT_QL :: 64
GGT_KVL :: 64

@(private = "file")
ggt_build :: proc(c: Ggt_Case, path: string, seed: u64) -> bool {
	r := Ggt_Rng{s = seed * 0x9E3779B97F4A7C15 + 12345}
	f: Ggt_File
	arch := c.mla ? "deepseek2" : "gojotest"
	ak :: proc(arch, k: string) -> string {return fmt.tprintf("%s.%s", arch, k)}
	kv_str(&f, "general.architecture", arch)
	kv_u32(&f, ak(arch, "embedding_length"), GGT_D)
	kv_u32(&f, ak(arch, "block_count"), 2)
	kv_u32(&f, ak(arch, "attention.head_count"), GGT_NH)
	kv_u32(&f, ak(arch, "attention.head_count_kv"), c.mla ? GGT_NH : 2)
	kv_u32(&f, ak(arch, "feed_forward_length"), GGT_NFF)
	kv_u32(&f, ak(arch, "attention.key_length"), 64)
	kv_f32(&f, ak(arch, "attention.layer_norm_rms_epsilon"), 1e-5)
	kv_f32(&f, ak(arch, "rope.freq_base"), 10000.0)
	if c.mla {
		kv_u32(&f, ak(arch, "attention.q_lora_rank"), c.q_lora ? GGT_QL : 0)
		kv_u32(&f, ak(arch, "attention.kv_lora_rank"), GGT_KVL)
		kv_u32(&f, ak(arch, "attention.key_length_mla"), GGT_QKN + GGT_QKR)
		kv_u32(&f, ak(arch, "attention.value_length_mla"), GGT_VHD)
		kv_u32(&f, ak(arch, "rope.dimension_count"), GGT_QKR)
	}
	if c.moe {
		kv_u32(&f, ak(arch, "expert_count"), GGT_NE)
		kv_u32(&f, ak(arch, "expert_used_count"), GGT_NU)
		kv_u32(&f, ak(arch, "expert_feed_forward_length"), GGT_NFF)
		kv_u32(&f, ak(arch, "expert_shared_feed_forward_length"), 128)
		kv_u32(&f, ak(arch, "expert_gating_func"), c.sigmoid ? 2 : 1)
		kv_bool(&f, ak(arch, "expert_weights_norm"), c.norm_w)
		kv_f32(&f, ak(arch, "expert_weights_scale"), c.w_scale)
	}
	add_t(&f, &r, "token_embd.weight", .F32, 1.0, GGT_D, GGT_V)
	add_norm(&f, &r, "output_norm.weight", GGT_D)
	add_t(&f, &r, "output.weight", .F32, 0.2, GGT_D, GGT_V)
	for il in 0 ..< 2 {
		tn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}
		add_norm(&f, &r, tn(il, "attn_norm.weight"), GGT_D)
		add_norm(&f, &r, tn(il, "ffn_norm.weight"), GGT_D)
		if c.mla {
			q_hd := u64(GGT_QKN + GGT_QKR)
			if c.q_lora {
				add_t(&f, &r, tn(il, "attn_q_a.weight"), c.mla_ty, GGT_MLA_AMP, GGT_D, GGT_QL)
				add_norm(&f, &r, tn(il, "attn_q_a_norm.weight"), GGT_QL)
				add_t(&f, &r, tn(il, "attn_q_b.weight"), c.mla_ty, GGT_MLA_AMP, GGT_QL, GGT_NH * q_hd)
			} else {
				add_t(&f, &r, tn(il, "attn_q.weight"), c.mla_ty, GGT_MLA_AMP, GGT_D, GGT_NH * q_hd)
			}
			add_t(&f, &r, tn(il, "attn_kv_a_mqa.weight"), c.mla_ty, GGT_MLA_AMP, GGT_D, GGT_KVL + GGT_QKR)
			add_norm(&f, &r, tn(il, "attn_kv_a_norm.weight"), GGT_KVL)
			add_t(&f, &r, tn(il, "attn_kv_b.weight"), c.mla_ty, GGT_MLA_AMP, GGT_KVL, GGT_NH * (GGT_QKN + GGT_VHD))
			add_t(&f, &r, tn(il, "attn_output.weight"), c.mla_ty, GGT_MLA_AMP, GGT_NH * GGT_VHD, GGT_D)
		} else {
			add_t(&f, &r, tn(il, "attn_q.weight"), .F32, 0.3, GGT_D, GGT_NH * 64)
			add_t(&f, &r, tn(il, "attn_k.weight"), .F32, 0.3, GGT_D, 2 * 64)
			add_t(&f, &r, tn(il, "attn_v.weight"), .F32, 0.3, GGT_D, 2 * 64)
			add_t(&f, &r, tn(il, "attn_output.weight"), .F32, 0.3, GGT_NH * 64, GGT_D)
		}
		if c.moe && il == 1 {
			add_t(&f, &r, tn(il, "ffn_gate_inp.weight"), .F32, 0.6, GGT_D, GGT_NE)
			if c.bias {
				add_t(&f, &r, tn(il, "exp_probs_b.bias"), .F32, 0.05, GGT_NE)
			}
			add_t(&f, &r, tn(il, "ffn_gate_exps.weight"), c.e_gate, 0.5, GGT_D, GGT_NFF, GGT_NE)
			add_t(&f, &r, tn(il, "ffn_up_exps.weight"), c.e_up, 0.5, GGT_D, GGT_NFF, GGT_NE)
			add_t(&f, &r, tn(il, "ffn_down_exps.weight"), c.e_down, 0.5, GGT_NFF, GGT_D, GGT_NE)
			if c.has_shexp {
				add_t(&f, &r, tn(il, "ffn_gate_shexp.weight"), c.shexp, 0.5, GGT_D, 128)
				add_t(&f, &r, tn(il, "ffn_up_shexp.weight"), c.shexp, 0.5, GGT_D, 128)
				add_t(&f, &r, tn(il, "ffn_down_shexp.weight"), c.shexp, 0.5, 128, GGT_D)
				if c.shexp == .F32 do add_t(&f, &r, tn(il, "ffn_gate_inp_shexp.weight"), .F32, 0.5, GGT_D, 1)
			}
		} else {
			add_t(&f, &r, tn(il, "ffn_gate.weight"), .F32, 0.3, GGT_D, GGT_NFF)
			add_t(&f, &r, tn(il, "ffn_up.weight"), .F32, 0.3, GGT_D, GGT_NFF)
			add_t(&f, &r, tn(il, "ffn_down.weight"), .F32, 0.3, GGT_NFF, GGT_D)
		}
	}
	ok := ggt_write(&f, path)
	for t in f.tensors do delete(t.data)
	delete(f.tensors)
	delete(f.kv)
	return ok
}

// Run the fixed forward sequence and return all logits (every call, all rows).
@(private = "file")
ggt_run :: proc(m: ^GenModel) -> []f32 {
	out: [dynamic]f32
	calls := [?]int{7, 1, 1, 1, 1, 24}
	tok_i := 0
	for n in calls {
		toks := make([]i32, n, context.temp_allocator)
		for i in 0 ..< n {toks[i] = i32((tok_i * 37 + 11) % GGT_V); tok_i += 1}
		lg := generic_forward(m, toks, true)
		append(&out, ..lg[:n * GGT_V])
	}
	return out[:]
}

@(private = "file")
ggt_cmp :: proc(a, ref: []f32) -> (rel, maxerr, maxref: f64) {
	num, den: f64
	for i in 0 ..< len(ref) {
		d := f64(a[i]) - f64(ref[i])
		num += d * d
		den += f64(ref[i]) * f64(ref[i])
		maxerr = max(maxerr, abs(d))
		maxref = max(maxref, abs(f64(ref[i])))
	}
	return math.sqrt(num / max(den, 1e-30)), maxerr, maxref
}

@(private = "file")
ggt_load :: proc(m: ^GenModel, ctx: ^VkCtx, path: string, pp: bool) -> bool {
	if pp do return generic_load_pp(m, gen_pp_devs[:], path, 128, 64, -1, 0)
	return generic_load(m, ctx, path, 128, 64, -1, 0)
}

cmd_generic_gpu_test :: proc(ctx: ^VkCtx) {
	if gen_env_on("GOJO_GGT_BENCH") {cmd_generic_gpu_bench(ctx); return}
	cases := [?]Ggt_Case{
		{name = "moe mxfp4 experts + mxfp4 shared (softmax, norm)", moe = true, e_gate = .MXFP4, e_up = .MXFP4, e_down = .MXFP4, norm_w = true, w_scale = 1.0, has_shexp = true, shexp = .MXFP4, tol = 3e-2},
		{name = "moe q4_k/q6_k experts + f32 gated shared (sigmoid, bias, scale)", moe = true, e_gate = .Q4_K, e_up = .Q4_K, e_down = .Q6_K, sigmoid = true, bias = true, w_scale = 2.5, has_shexp = true, shexp = .F32, tol = 1e-4},
		{name = "moe q8_0/q4_0 experts (softmax, no norm)", moe = true, e_gate = .Q8_0, e_up = .Q4_0, e_down = .Q4_0, w_scale = 1.0, tol = 1e-4},
		{name = "mla f32 + q_lora", mla = true, q_lora = true, mla_ty = .F32, tol = 5e-5},
		{name = "mla mxfp4 + q_lora + mxfp4 moe", mla = true, q_lora = true, mla_ty = .MXFP4, moe = true, e_gate = .MXFP4, e_up = .MXFP4, e_down = .MXFP4, norm_w = true, w_scale = 1.0, tol = 5e-2},
		{name = "mla q8_0 (no q_lora) + q4_k moe", mla = true, mla_ty = .Q8_0, moe = true, e_gate = .Q4_K, e_up = .Q4_K, e_down = .Q4_K, sigmoid = true, w_scale = 1.0, norm_w = true, tol = 5e-5},
	}
	pp := len(gen_pp_devs) > 1
	fmt.printfln("generic-gpu-test on %s (subgroup %d, dp4a %v)%s", ctx.device_name, ctx.subgroup_size, .DP4A in ctx.caps, pp ? fmt.tprintf(" + layer-split over %d devices", len(gen_pp_devs)) : "")
	fails := 0
	for c, ci in cases {
		path := fmt.tprintf("/tmp/gojo_ggt_%d_%d.gguf", os.get_pid(), ci)
		if !ggt_build(c, path, u64(ci + 1)) {fmt.eprintfln("generic-gpu-test: cannot write %s", path); os.exit(1)}
		defer os.remove(path)

		// CPU reference
		os.set_env("GOJO_GEN_CPU_MOE", "1")
		os.set_env("GOJO_GEN_CPU_MLA", "1")
		ref_m: GenModel
		if !ggt_load(&ref_m, ctx, path, false) {fmt.eprintln("generic-gpu-test: CPU reference load failed"); os.exit(1)}
		if ref_m.gpu_moe || ref_m.gpu_mla {fmt.eprintfln("FAIL %s: CPU override still planned GPU layers", c.name); fails += 1}
		ref := ggt_run(&ref_m)
		generic_destroy(&ref_m)
		os.unset_env("GOJO_GEN_CPU_MOE")
		os.unset_env("GOJO_GEN_CPU_MLA")

		for variant in 0 ..< (pp ? 2 : 1) {
			use_pp := variant == 1
			g: GenModel
			if !ggt_load(&g, ctx, path, use_pp) {fmt.eprintln("generic-gpu-test: GPU load failed"); os.exit(1)}
			stages := use_pp ? g.pp.st : []^GenModel{&g}
			gpu_moe, gpu_mla := false, false
			for st in stages {gpu_moe ||= st.gpu_moe; gpu_mla ||= st.gpu_mla}
			out := ggt_run(&g)
			rel, maxerr, maxref := ggt_cmp(out, ref)
			if gen_env_on("GOJO_GGT_VERBOSE") {
				off := 0
				for n in ([?]int{7, 1, 1, 1, 1, 24}) {
					r2, e2, _ := ggt_cmp(out[off * GGT_V:(off + n) * GGT_V], ref[off * GGT_V:(off + n) * GGT_V])
					fmt.printfln("    call M=%-2d relRMS=%.3e max|err|=%.3e", n, r2, e2)
					off += n
				}
			}
			ok := rel < f64(c.tol) && (gpu_moe == c.moe) && (gpu_mla == c.mla) && !math.is_nan(rel)
			if !ok do fails += 1
			fmt.printfln("%s %-62s %-12s gpu_moe=%v gpu_mla=%v relRMS=%.3e max|err|=%.3e (max|ref|=%.2f, tol %.0e)",
				ok ? "PASS" : "FAIL", c.name, use_pp ? "layer-split" : "single", gpu_moe, gpu_mla, rel, maxerr, maxref, c.tol)
			generic_destroy(&g)
		}
		delete(ref)
	}
	if fails > 0 {
		fmt.eprintfln("generic-gpu-test: %d FAILED", fails)
		os.exit(1)
	}
	fmt.println("generic-gpu-test: all cases passed")
}

// ---------------------------------------------------------------------------------------------------------------------
// GOJO_GGT_BENCH=1 gojo generic-gpu-test: before / after timing on a DeepSeek-V2-Lite-shaped synthetic MoE + MLA model
// (n_embd 2048, 16 heads, MLA kv_lora 512 / nope 128 / rope 64 / v 128, 64 experts top-6 + shared experts of 2 x 1408, 4 layers).
// "before" = GOJO_GEN_CPU_MOE=1 GOJO_GEN_CPU_MLA=1 (CPU round trip per layer), "after" = the GPU paths.
// ---------------------------------------------------------------------------------------------------------------------

@(private = "file")
ggt_build_big :: proc(path: string, mx: bool) -> bool {
	r := Ggt_Rng{s = 0xB16B00B5}
	f: Ggt_File
	arch := "deepseek2"
	ak :: proc(arch, k: string) -> string {return fmt.tprintf("%s.%s", arch, k)}
	D, NH, NE, NU, NFF, NFFS, V :: u64(2048), u64(16), u64(64), 6, u64(1408), u64(2816), u64(4096)
	QKN, QKR, VHD, KVL :: u64(128), u64(64), u64(128), u64(512)
	NL := 4 // GOJO_GGT_BENCH_LAYERS overrides (a small value fits GPUs that are shared with other jobs)
	if v := os.get_env("GOJO_GGT_BENCH_LAYERS", context.temp_allocator); v != "" {
		n := 0
		for ch in v do if ch >= '0' && ch <= '9' {n = n * 10 + int(ch - '0')}
		if n >= 2 do NL = n
	}
	kv_str(&f, "general.architecture", arch)
	kv_u32(&f, ak(arch, "embedding_length"), u32(D))
	kv_u32(&f, ak(arch, "block_count"), u32(NL))
	kv_u32(&f, ak(arch, "attention.head_count"), u32(NH))
	kv_u32(&f, ak(arch, "attention.head_count_kv"), u32(NH))
	kv_u32(&f, ak(arch, "feed_forward_length"), 5632)
	kv_f32(&f, ak(arch, "attention.layer_norm_rms_epsilon"), 1e-6)
	kv_f32(&f, ak(arch, "rope.freq_base"), 10000.0)
	kv_u32(&f, ak(arch, "attention.q_lora_rank"), 0)
	kv_u32(&f, ak(arch, "attention.kv_lora_rank"), u32(KVL))
	kv_u32(&f, ak(arch, "attention.key_length_mla"), u32(QKN + QKR))
	kv_u32(&f, ak(arch, "attention.value_length_mla"), u32(VHD))
	kv_u32(&f, ak(arch, "rope.dimension_count"), u32(QKR))
	kv_u32(&f, ak(arch, "expert_count"), u32(NE))
	kv_u32(&f, ak(arch, "expert_used_count"), NU)
	kv_u32(&f, ak(arch, "expert_feed_forward_length"), u32(NFF))
	kv_u32(&f, ak(arch, "expert_shared_feed_forward_length"), u32(NFFS))
	kv_bool(&f, ak(arch, "expert_weights_norm"), false)
	add_t(&f, &r, "token_embd.weight", .F32, 1.0, D, V)
	add_norm(&f, &r, "output_norm.weight", D)
	add_t(&f, &r, "output.weight", .F32, 0.05, D, V)
	mt: GGML_Type = mx ? .MXFP4 : .Q8_0
	et_gu: GGML_Type = mx ? .MXFP4 : .Q4_K
	et_d: GGML_Type = mx ? .MXFP4 : .Q4_0
	for il in 0 ..< NL {
		tn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}
		add_norm(&f, &r, tn(il, "attn_norm.weight"), D)
		add_norm(&f, &r, tn(il, "ffn_norm.weight"), D)
		add_t(&f, &r, tn(il, "attn_q.weight"), mt, 0.05, D, NH * (QKN + QKR))
		add_t(&f, &r, tn(il, "attn_kv_a_mqa.weight"), mt, 0.05, D, KVL + QKR)
		add_norm(&f, &r, tn(il, "attn_kv_a_norm.weight"), KVL)
		add_t(&f, &r, tn(il, "attn_kv_b.weight"), mt, 0.05, KVL, NH * (QKN + VHD))
		add_t(&f, &r, tn(il, "attn_output.weight"), mt, 0.05, NH * VHD, D)
		if il == 0 {
			add_t(&f, &r, tn(il, "ffn_gate.weight"), .Q8_0, 0.05, D, 5632)
			add_t(&f, &r, tn(il, "ffn_up.weight"), .Q8_0, 0.05, D, 5632)
			add_t(&f, &r, tn(il, "ffn_down.weight"), .Q8_0, 0.05, 5632, D)
		} else {
			add_t(&f, &r, tn(il, "ffn_gate_inp.weight"), .F32, 0.3, D, NE)
			add_t(&f, &r, tn(il, "ffn_gate_exps.weight"), et_gu, 0.05, D, NFF, NE)
			add_t(&f, &r, tn(il, "ffn_up_exps.weight"), et_gu, 0.05, D, NFF, NE)
			add_t(&f, &r, tn(il, "ffn_down_exps.weight"), et_d, 0.05, NFF, D, NE)
			add_t(&f, &r, tn(il, "ffn_gate_shexp.weight"), et_gu, 0.05, D, NFFS)
			add_t(&f, &r, tn(il, "ffn_up_shexp.weight"), et_gu, 0.05, D, NFFS)
			add_t(&f, &r, tn(il, "ffn_down_shexp.weight"), et_d, 0.05, NFFS, D)
		}
	}
	ok := ggt_write(&f, path)
	for t in f.tensors do delete(t.data)
	delete(f.tensors)
	delete(f.kv)
	return ok
}

@(private = "file")
ggt_time :: proc(ctx: ^VkCtx, path: string, cpu: bool) -> (prefill_ms, decode_ms: f64, logits: []f32) {
	if cpu {os.set_env("GOJO_GEN_CPU_MOE", "1"); os.set_env("GOJO_GEN_CPU_MLA", "1")}
	m: GenModel
	if !generic_load(&m, ctx, path, 512, 64, -1, 0) {fmt.eprintln("bench: load failed"); os.exit(1)}
	os.unset_env("GOJO_GEN_CPU_MOE")
	os.unset_env("GOJO_GEN_CPU_MLA")
	toks := make([]i32, 64, context.temp_allocator)
	for i in 0 ..< 64 do toks[i] = i32((i * 37 + 11) % 4096)
	_ = generic_forward(&m, toks[:8], false) // warm-up (pipeline compile, page-in)
	generic_reset(&m)
	t0 := time.now()
	lg := generic_forward(&m, toks, false)
	prefill_ms = time.duration_milliseconds(time.since(t0))
	cp := make([]f32, len(lg))
	copy(cp, lg)
	N :: 16
	t0 = time.now()
	for i in 0 ..< N {
		one := [1]i32{i32((i * 53 + 7) % 4096)}
		lg2 := generic_forward(&m, one[:], false)
		if i == N - 1 do copy(cp, lg2) // compare the last decode step
	}
	decode_ms = time.duration_milliseconds(time.since(t0)) / N
	generic_destroy(&m)
	return prefill_ms, decode_ms, cp
}

cmd_generic_gpu_bench :: proc(ctx: ^VkCtx) {
	for mx in ([?]bool{false, true}) {
		path := fmt.tprintf("/tmp/gojo_ggt_bench_%d.gguf", os.get_pid())
		if !ggt_build_big(path, mx) {fmt.eprintln("bench: cannot write", path); os.exit(1)}
		defer os.remove(path)
		fmt.printfln("--- %s  (%s)", mx ? "MXFP4 experts / MLA / shared (DP4A)" : "Q4_K gate+up, Q4_0 down experts; Q8_0 MLA", ctx.device_name)
		p_cpu, d_cpu, l_cpu := ggt_time(ctx, path, true)
		p_gpu, d_gpu, l_gpu := ggt_time(ctx, path, false)
		rel, maxerr, _ := ggt_cmp(l_gpu, l_cpu)
		fmt.printfln("    CPU MoE+MLA : prefill M=64 %8.1f ms | decode %8.2f ms/token (%.2f t/s)", p_cpu, d_cpu, 1000.0 / d_cpu)
		fmt.printfln("    GPU MoE+MLA : prefill M=64 %8.1f ms | decode %8.2f ms/token (%.2f t/s)", p_gpu, d_gpu, 1000.0 / d_gpu)
		fmt.printfln("    speedup     : prefill %.1fx | decode %.1fx | final-logits relRMS=%.3e max|err|=%.3e", p_cpu / p_gpu, d_cpu / d_gpu, rel, maxerr)
	}
}
