package gojo

import "core:fmt"
import "core:os"
import "core:strconv"
import "core:strings"
import core "core"
import models "models"
import mm_audio "mm/audio"
import mm_vision "mm/vision"

usage :: proc() {
	fmt.eprintln(`gojo - Vulkan LLM & MoE inference engine (Odin + Vulkan)
usage:
  gojo serve       -m model.gguf [--host 127.0.0.1] [--port 8080] [-c ctx] [--generic] [--mmproj mm.gguf] [--disable-freehands] [-ngl N]
  gojo doctor      -m model.gguf [-c ctx] [-md draft.gguf] [--generic] [--disable-freehands] [--device N] [-ngl N]  (alias --doctor; spawns serve + E2E smoke test)
  gojo doctor      --url http://127.0.0.1:9090 [-m model_id]  (test a running server such as llama-swap)
  gojo gen         -m model.gguf [-f prompt.ids | --tokens 1,2,3] [-n 128] [-r 1] [--draft N] [-md draft.gguf] [--generic] [--disable-freehands] [--gemm auto|portable|name] [-ngl N]
  gojo verify-arch -m model.gguf [--tokens 1,2,3 | -f prompt.ids] [-n 32] [--max-kld 0.005] [--min-speedup 1.0]
  gojo kld         -m model.gguf -f base.kld [--chunks N] [--generic] [--pulsar] [--disable-pulsar] [-ngl N]
  gojo specgen     -m target.gguf -md draft.gguf [--prompt TEXT | --prompt-file F [--chat] | --tokens 1,2,3] [-n 256]
  gojo bench       -m model.gguf [-p 512] [-n 128] [-r 5] [-c ctx]
  gojo mem         -m model.gguf [-c ctx]
  gojo fw-extract  -m model.gguf [--pos pos.txt --neg neg.txt] [-o out.decensor.gguf] [--layer-min N] [--layer-max N] [--scale 1.0]
                   [--pos-only | --full-proj] [--chat] [--max-pairs N] [--generic]  (write a freeweights direction map; no --pos/--neg = built-in security/RE preset; native on nemochonk, else generic backend)
  gojo fw-test      (verify freeweights orthogonal subspace projection kernel on GPU)
  gojo draft-test   (verify N-gram lookup + DFlash / DFlash 2 / DSpark kernels on GPU)
  gojo generic-gpu-test [--device N] [--devices A,B]  (GPU MoE / GPU MLA / MXFP4 DP4A parity vs the CPU reference on synthetic GGUFs)
  gojo lora-test    [--device N]  (runtime LoRA kernel lora_apply.comp vs a CPU f64 reference: M = 1 / 5 / 64, r = 16 / 64, F16 / F32, fused slices)
  gojo lora-verify  -m base.gguf --lora adapter.gguf [--merged merged.gguf]  (--generic: scale-0 bit-exact vs base, LoRA vs CPU-merged weights; tools/lora_test_tool.py)
  gojo generic-test (verify bidirectional/diffusion attn, MLA, and Gated DeltaNet primitives)
  gojo quant-test   (GPTQ INT4 + NanoQuant kernels: GPU vs CPU exactness and GB/s microbenchmarks)
  gojo tune-test    (Seismic-lite: generic_mv tuned-config parity + speedup benchmark; fills the per-GPU tune cache)
  gojo batch-test  [-m model.gguf]  (shared-prefix multi-agent attention parity + speedup; with -m: B=8 batched decode == 8 independent decodes, tok/s, --kv-cache-dir save/reload)
  gojo hkv-test    [-m model.gguf] [--horizon-kv-dir DIR]  (HorizonKV: needle recall via DC-Box vs naive eviction at 16K/64K, constant-VRAM, RAM/NVMe cold roundtrip; with -m: real-model smoke)
  gojo pulsar-test  (Pulsar MT12 lossless audit + GPU mv/mm parity; set GOJO_PULSAR_MODEL / GOJO_PULSAR_MODEL_Q4_0 for real tensors)

Architectures are auto-dispatched from GGUF general.architecture:
  qwen4exp, lfm2moe, lfm3, muse-glimmer, qwen35, infix-v1 (alias infix_v1) -> specialized fast kernels (src/models/)
  any other (or --generic) -> generic reference kernels (src/core/generic.odin)
  --generic also runs GPTQ_4 (10200) and NANOQUANT (10201) tensors from tools/convert_gptq.py / tools/convert_nanoquant.py
  Unsupported architectures (and lfm3 without Q4_0 weights) require an explicit --generic.
  infix-v1 env: GOJO_MXFP4_EXACT=1 (f32-activation MXFP4 MoE, bit-closer to PyTorch), GOJO_EXPERT_CACHE_SLOTS=N (hot-expert VRAM cache
  slots per MoE layer), GOJO_GEN_NO_ECACHE=1 (disable it), GOJO_DF2_ORACLE=1 (DFlash2 self-test), GOJO_SERVE_DEBUG_PROMPT=1 (print rendered chat prompt).

Options:
  --devices LIST       --generic gen/serve/kld: multi-GPU layer-split (pipeline parallel) over physical devices "0,1,.." or "all"
                       (discrete GPUs). Duplicates ("0,0") make independent logical devices on one GPU (handoff / parity test)
  --tensor-split W     --generic layer-split weights "w0,w1,.." per device (default: proportional to each device's VRAM)
  --lora FILE[:SCALE]  gen / serve (qwen4exp and --generic): apply a GGUF LoRA adapter at run time on top of any base quantisation
                       (repeatable, default scale 1.0; convert HF PEFT adapters with tools/convert_lora_gguf.py). No flag, no overhead
  --kv-cache-dir DIR   serve: disk-backed prompt KV cache (alias --slot-save-path): snapshots of prompts >= 64 tokens are saved
                       and the longest matching prefix is reloaded so only the suffix is prefilled (generic backend)
  --logit-bias SPEC    serve: server-default token biases, ID:VAL,ID:VAL (llama.cpp ID-VAL / ID+VAL also accepted); a request
                       "logit_bias" (even {}) overrides it. OFF by default (exact llama.cpp parity)
  --no-overthink       serve: ON by default = --think-bias -4.0 (unless set) + --think-loop-break
  --allow-overthink    serve: disable default --no-overthink (alias --overthink) for raw unbiased thinking
  --think-bias VAL     serve: logit bias on hesitation tokens inside the thinking block (default -4.0; 0 to disable)
  --think-bias-words L serve: comma-separated words overriding Actually,Wait,Hmm,Maybe,Perhaps,Alternatively,reconsider,rethink,revisit
  --think-budget N     serve: OPT-IN max thinking tokens per request (0 = unlimited); then the think block is closed cleanly
  --think-loop-break   serve: detect repeating token loops in thinking and close cleanly (ON by default via --no-overthink)
  --parallel N         serve: agent slots 1..16 for shared-prefix batched decode (default 1; alias -np)
  --horizon-kv         OPT-IN (--generic): constant-VRAM tiered KV cache; GPU holds only --horizon-kv-budget tokens per full-attn layer,
                       older B=16 blocks go to int8 cold storage and are recalled by DC-Box (UB + Midpoint) pruning.
                       Approximate attention: default (off) stays exact full-KV
  --horizon-kv-budget N  active GPU KV tokens per full-attn layer (default 1024 = 64 sink + 448 recalled + 512 recent)
  --horizon-kv-refresh N decode steps between cold-block recall refreshes (default 16)
  --horizon-kv-dir DIR   spill cold int8 blocks to DIR (page-aligned pread/pwrite + POSIX_FADV_DONTNEED); default Host RAM
  --tune / --no-tune / --tune-refresh  --generic matmul auto-tuner: benchmark + cache configs on load (or GOJO_TUNE=1);
                       a cached config set for this GPU is used automatically unless --no-tune
  --disable-freehands  disable orthogonal subspace projection on all backends
                       (alias --disable-freeweights; env GOJO_DISABLE_FREEHANDS=1 / GOJO_DISABLE_FREEWEIGHTS=1)
  --eq-max-bits N      Magnitude Elastic (EQ1..EQ8) GGUFs: load every tensor with at most N bitplanes (1..8) by dropping the
                       trailing planes at load (exact, nested trellis); an EQ4 file runs as EQ3 / EQ2 / EQ1 with --eq-max-bits 3 / 2 / 1
  --eq-vram-fit        Elastic GGUFs: when weights + KV + activations exceed free VRAM, step the tensors with the most planes
                       down one bitplane at a time (largest first) until the model fits, instead of spilling layers to RAM
  --disable-pulsar     disable Pulsar MT12 lossless weight compression (default ON for Q4_0 projections on the
                       core.gemm path; env GOJO_DISABLE_PULSAR=1).  --pulsar additionally packs Q4_K projections.`)
}

parse_args :: proc() -> (a: core.Args, ok: bool) {
	args := os.args
	if len(args) < 2 do return
	a.cmd = args[1]
	start := 2
	if strings.has_prefix(args[1], "-") {a.cmd = "serve"; start = 1}
	a.n_prompt = 512
	a.n_gen = a.cmd == "verify-arch" ? 32 : 128
	a.reps = 5
	a.n_ctx = 0
	a.ubatch = 1024 // prefill batch: +3% over 512 at 4k context, +46 MiB activations
	a.chunks = -1
	a.device = -1
	a.cache_mib = -1
	a.threads = 0 // MoE / CPU workers: 0 = one per physical core
	a.gpu_layers = -1
	a.draft_p_min = 0.5
	a.max_kld = 0.005
	a.min_speedup = 1.0
	a.port = 8080
	a.parallel = 1
	a.horizon_kv_budget = 1024
	a.horizon_kv_refresh = 16
	a.host = "127.0.0.1"
	a.fw_scale = 1.0
	a.fw_layer_min = -1
	a.fw_layer_max = -1
	a.no_overthink = true
	for i := start; i < len(args); i += 1 {
		k := args[i]
		v := i + 1 < len(args) ? args[i + 1] : ""
		switch k {
		case "-m", "--model": a.model = v; i += 1
		case "--doctor": a.cmd = "doctor"
		case "--url": a.doctor_url = v; i += 1
		case "--alias": a.alias = v; i += 1
		case "--mmproj", "-mmproj": a.mmproj = v; i += 1
		case "--ctx-size": a.n_ctx = core.atoi(v); i += 1
		case "--n-gpu-layers": a.gpu_layers = core.atoi(v); i += 1
		case "--ubatch-size": a.ubatch = core.atoi(v); a.ubatch_set = true; i += 1
		case "--jinja", "--flash-attn", "--metrics", "--no-warmup", "-cmoe", "--cont-batching", "--mlock", "--no-mmap", "--embeddings":
		case "--fit", "-b", "--batch-size", "-fa", "-ctk", "-ctv", "--cache-type-k", "--cache-type-v", "-lm", "--moe-cache-mib", "--log-format", "--threads-batch", "-t", "--chat-template":
			i += 1
		case "--kv-cache-dir", "--slot-save-path": a.kv_cache_dir = v; i += 1
		case "--logit-bias": a.logit_bias = v; i += 1
		case "--no-overthink": a.no_overthink = true
		case "--allow-overthink", "--overthink": a.no_overthink = false
		case "--think-bias":
			if f, fok := strconv.parse_f32(v); fok {a.think_bias = f; a.think_bias_set = true}
			i += 1
		case "--think-bias-words": a.think_bias_words = v; i += 1
		case "--think-budget": a.think_budget = max(core.atoi(v), 0); i += 1
		case "--think-loop-break": a.think_loop_break = true
		case "--parallel", "-np": a.parallel = clamp(core.atoi(v), 1, 16); i += 1
		case "--horizon-kv": a.horizon_kv = true
		case "--horizon-kv-budget": a.horizon_kv_budget = core.atoi(v); i += 1
		case "--horizon-kv-refresh": a.horizon_kv_refresh = core.atoi(v); i += 1
		case "--horizon-kv-dir": a.horizon_kv_dir = v; i += 1
		case "-f": a.file = v; i += 1
		case "-p": a.n_prompt = core.atoi(v); i += 1
		case "-n": a.n_gen = core.atoi(v); i += 1
		case "--draft": a.draft = core.atoi(v); i += 1
		case "-r": a.reps = core.atoi(v); i += 1
		case "-c": a.n_ctx = core.atoi(v); i += 1
		case "-ub": a.ubatch = core.atoi(v); a.ubatch_set = true; i += 1
		case "--chunks": a.chunks = core.atoi(v); i += 1
		case "--tokens": a.tokens = v; i += 1
		case "--prompt": a.prompt = v; i += 1
		case "--prompt-file": a.prompt_file = v; i += 1
		case "--chat": a.chat = true
		case "--no-tree": a.no_tree = true
		case "--device": a.device = core.atoi(v); i += 1
		case "--devices": a.devices = v; i += 1
		case "--lora": append(&a.lora, v); i += 1
		case "--merged": a.merged = v; i += 1
		case "--tensor-split", "-ts": a.tensor_split = v; i += 1
		case "--decode-prefill": a.decode_prefill = true
		case "--chunk": a.chunk = core.atoi(v); i += 1
		case "--cache-mib": a.cache_mib = core.atoi(v); i += 1
		case "--threads": a.threads = core.atoi(v); i += 1
		case "--generic": a.generic = true
		case "--pulsar": a.pulsar = true
		case "--disable-pulsar": a.disable_pulsar = true
		case "--disable-freehands", "--disable-freeweights": a.disable_freehands = true
		case "-ngl", "--gpu-layers": a.gpu_layers = core.atoi(v); i += 1
		case "-md", "--draft-model": a.draft_model = v; i += 1
		case "--draft-vocab": a.draft_vocab = v; i += 1
		case "--draft-p-min":
			if f, fok := strconv.parse_f32(v); fok {a.draft_p_min = f; a.draft_p_min_set = true}
			i += 1
		case "--max-kld":
			if f, fok := strconv.parse_f64(v); fok do a.max_kld = f
			i += 1
		case "--min-speedup":
			if f, fok := strconv.parse_f64(v); fok do a.min_speedup = f
			i += 1
		case "--port": a.port = core.atoi(v); i += 1
		case "--host": a.host = v; i += 1
		case "--gemm": a.gemm = v; i += 1
		case "--pos": a.fw_pos = v; i += 1
		case "--neg": a.fw_neg = v; i += 1
		case "-o", "--output": a.fw_out = v; i += 1
		case "--scale":
			if f, fok := strconv.parse_f32(v); fok do a.fw_scale = f
			i += 1
		case "--pos-only": a.fw_full_proj = false
		case "--full-proj": a.fw_full_proj = true
		case "--layer-min": a.fw_layer_min = core.atoi(v); i += 1
		case "--layer-max": a.fw_layer_max = core.atoi(v); i += 1
		case "--max-pairs": a.fw_max_pairs = core.atoi(v); i += 1
		case "--eq-max-bits":
			a.eq_max_bits = core.atoi(v)
			if a.eq_max_bits < 1 || a.eq_max_bits > 8 {fmt.eprintln("error: --eq-max-bits takes 1..8"); return}
			i += 1
		case "--eq-vram-fit": a.eq_vram_fit = true
		case "--tune": a.tune = true
		case "--no-tune": a.no_tune = true
		case "--tune-refresh": a.tune_refresh = true
		case: fmt.eprintln("unknown arg", k); return
		}
	}
	ok = a.model != "" || (a.cmd == "doctor" && a.doctor_url != "") || a.cmd == "fw-test" || a.cmd == "draft-test" || a.cmd == "generic-test" || a.cmd == "generic-gpu-test" || a.cmd == "lora-test" || a.cmd == "pulsar-test" || a.cmd == "quant-test" || a.cmd == "tune-test" || a.cmd == "batch-test" || a.cmd == "hkv-test" || a.cmd == "pcieprobe" || a.cmd == "cmprobe"
	return
}

// Loads the vision/audio encoders present in the mmproj GGUF (clip.has_*_encoder) and exposes them as ServeMM.
@(private = "file")
MM_State :: struct {
	vision: mm_vision.Lfm3VisionModel,
	audio:  mm_audio.Lfm3AudioModel,
}

@(private = "file")
mm_state: MM_State

load_serve_mm :: proc(path: string) -> (mm: core.ServeMM, ok: bool) {
	g, gok := core.gguf_open(path)
	if !gok {fmt.eprintln("error: cannot open --mmproj", path); return}
	flag :: proc(g: ^core.GGUF_File, k: string) -> bool {
		if v, has := g.kv[k]; has { if b, is_b := v.(bool); is_b do return b }
		return false
	}
	want_v := flag(&g, "clip.has_vision_encoder")
	want_a := flag(&g, "clip.has_audio_encoder")
	core.gguf_close(&g)
	if want_v {
		if m, vok := mm_vision.lfm3_vision_load(path); vok {mm_state.vision = m; mm.has_vision = true}
		else do fmt.eprintln("warning: vision encoder failed to load")
	}
	if want_a {
		if m, aok := mm_audio.lfm3_audio_load(path); aok {mm_state.audio = m; mm.has_audio = true}
		else do fmt.eprintln("warning: audio encoder failed to load")
	}
	if !mm.has_vision && !mm.has_audio {fmt.eprintln("error: --mmproj has no usable encoder"); return}
	mm.userdata = &mm_state
	mm.encode_image = proc(ud: rawptr, img: []u8) -> ([]f32, int, bool) {
		st := (^MM_State)(ud)
		emb, segs, eok := mm_vision.lfm3_vision_encode_bytes(&st.vision, img)
		if !eok do return nil, 0, false
		n := 0
		for sg in segs do if sg.is_image do n += sg.emb_len
		mm_vision.vision_segments_destroy(segs)
		return emb, n, true
	}
	mm.encode_audio = proc(ud: rawptr, wav: []u8) -> ([]f32, int, bool) {
		st := (^MM_State)(ud)
		return mm_audio.lfm3_audio_encode_wav(&st.audio, wav)
	}
	fmt.eprintfln("mmproj: vision=%v audio=%v", mm.has_vision, mm.has_audio)
	return mm, true
}

gguf_peek_arch :: proc(path: string) -> (arch: string, is_q4_0: bool) {
	g, ok := core.gguf_open(path)
	if !ok do return "", false
	defer core.gguf_close(&g)
	if v, has := g.kv["general.architecture"]; has {
		if s, is_s := v.(string); is_s do arch = strings.clone(s, context.temp_allocator)
	}
	if t, has := g.tensors["blk.0.ffn_down.weight"]; has {
		is_q4_0 = t.type == .Q4_0
	}
	return arch, is_q4_0
}

require_generic_or_exit :: proc(arch, reason: string) {
	fmt.eprintfln("error: no specialized backend for '%s'%s; pass --generic to explicitly opt into the slower reference backend", arch, reason)
	os.exit(1)
}

cmd_verify_arch :: proc(ctx: ^core.VkCtx, a: core.Args) {
	arch, _ := gguf_peek_arch(a.model)
	prompt := core.generic_parse_prompt(a)
	defer delete(prompt)
	n_gen := max(a.n_gen, 2)

	fmt.eprintfln("verify-arch [%s]: running --generic reference (%d prompt + %d decode tokens)...", arch, len(prompt), n_gen)
	ref_toks, ref_logits, gen_tps, V, ok := core.generic_verify_ref(ctx, a, prompt[:], n_gen)
	if !ok {fmt.eprintln("verify-arch: --generic reference failed"); os.exit(1)}
	defer delete(ref_toks)
	defer delete(ref_logits)

	fmt.eprintfln("verify-arch [%s]: running specialized backend...", arch)
	res: core.VerifyResult
	switch arch {
	case "lfm3":
		res = models.lfm3_verify_eval(ctx, a, prompt[:], ref_toks, ref_logits, V)
	case "lfm2moe":
		res = models.lfm2moe_verify_eval(ctx, a, prompt[:], ref_toks, ref_logits, V)
	case "qwen4exp":
		res = models.qwen4exp_verify_eval(ctx, a, prompt[:], ref_toks, ref_logits, V)
	case "muse-glimmer":
		res = models.muse_verify_eval(ctx, a, prompt[:], ref_toks, ref_logits, V)
	case "qwen35":
		res = models.qwen35_verify_eval(ctx, a, prompt[:], ref_toks, ref_logits, V)
	case "infix-v1", "infix_v1":
		res = models.infix_verify_eval(ctx, a, prompt[:], ref_toks, ref_logits, V)
	case:
		fmt.eprintfln("verify-arch: no specialized backend registered for '%s'", arch)
		os.exit(1)
	}
	if !res.ok {fmt.eprintln("verify-arch: specialized backend failed"); os.exit(1)}

	speedup := gen_tps > 0 ? res.tps / gen_tps : 0
	pass_kld := res.mean_kld <= a.max_kld
	pass_spd := speedup >= a.min_speedup
	status := (pass_kld && pass_spd) ? "PASS" : "FAIL"
	fmt.printfln("verify-arch [%s]: %s | mean_kld=%.6f (max=%.6f, limit=%.6f) | same_top=%.2f%% | generic=%.1f t/s -> spec=%.1f t/s (%.2fx, min=%.2fx)",
		arch, status, res.mean_kld, res.max_kld, a.max_kld, res.same_top_pct, gen_tps, res.tps, speedup, a.min_speedup)
	if !(pass_kld && pass_spd) do os.exit(1)
}

main :: proc() {
	for arg in os.args[1:] {
		if arg == "--version" || arg == "-v" {
			fmt.println("gojo version 0.1.0 (vulkan)")
			os.exit(0)
		}
	}
	a, ok := parse_args()
	if !ok {usage(); os.exit(1)}
	core.freeweights_disabled = a.disable_freehands
	core.pulsar_disabled = a.disable_pulsar
	core.pulsar_force_q4k = a.pulsar
	core.serve_kv_cache_dir = a.kv_cache_dir
	core.serve_parallel = a.parallel
	core.serve_opts = {
		logit_bias = a.logit_bias, think_bias = a.think_bias, think_words = a.think_bias_words,
		think_budget = a.think_budget, loop_break = a.think_loop_break || a.no_overthink,
	}
	if a.no_overthink && !a.think_bias_set do core.serve_opts.think_bias = -4.0
	core.hkv_req = {enabled = a.horizon_kv, budget = a.horizon_kv_budget, refresh = a.horizon_kv_refresh, dir = a.horizon_kv_dir}
	for l in a.lora do append(&core.lora_req, core.lora_parse_spec(l))
	core.eq_policy = {max_bits = a.eq_max_bits, vram_fit = a.eq_vram_fit}
	core.gen_tune_req = {tune = a.tune, no_tune = a.no_tune, refresh = a.tune_refresh}
	if a.cmd == "doctor" do os.exit(core.cmd_doctor(a)) // before vk_init: the parent never touches Vulkan
	ctx: core.VkCtx
	dev_ids: [dynamic]int
	if a.devices != "" {
		if a.devices == "all" {
			core.vk_init(&ctx, a.device)
			for id in core.vk_discrete_devices(&ctx) do append(&dev_ids, id)
		} else {
			for tok in strings.split(a.devices, ",", context.temp_allocator) {
				id, iok := strconv.parse_int(strings.trim_space(tok))
				if !iok || id < 0 {fmt.eprintfln("error: bad --devices entry '%s'", tok); os.exit(2)}
				append(&dev_ids, id)
			}
			core.vk_init(&ctx, dev_ids[0])
		}
		if len(dev_ids) > 1 {
			if a.cmd != "generic-gpu-test" && (!a.generic || (a.cmd != "gen" && a.cmd != "serve" && a.cmd != "kld")) {
				fmt.eprintln("error: --devices with more than one device needs --generic and the gen / serve / kld command"); os.exit(2)
			}
			core.gen_pp_devs = make([dynamic]^core.VkCtx)
			append(&core.gen_pp_devs, &ctx)
			for id in dev_ids[1:] {
				c := new(core.VkCtx)
				core.vk_init(c, id, &ctx)
				append(&core.gen_pp_devs, c)
			}
			if a.tensor_split != "" {
				for tok in strings.split(a.tensor_split, ",", context.temp_allocator) {
					w, wok := strconv.parse_f32(strings.trim_space(tok))
					if !wok || w <= 0 {fmt.eprintfln("error: bad --tensor-split entry '%s'", tok); os.exit(2)}
					append(&core.gen_tensor_split, w)
				}
				if len(core.gen_tensor_split) != len(dev_ids) {fmt.eprintfln("error: --tensor-split needs %d weights", len(dev_ids)); os.exit(2)}
			}
		}
	} else {
		core.vk_init(&ctx, a.device)
	}
	if a.gemm != "" do ctx.gemm_mode = a.gemm
	fmt.eprintfln("device: %s (subgroup %d, coopmat %v)", ctx.device_name, ctx.subgroup_size, ctx.coopmat)
	switch a.cmd {
	case "bench": models.cmd_bench(&ctx, a)
	case "verify-arch": cmd_verify_arch(&ctx, a)
	case "serve":
		arch, _ := gguf_peek_arch(a.model)
		if a.generic {
			mm: core.ServeMM
			if a.mmproj != "" {
				mmok: bool
				mm, mmok = load_serve_mm(a.mmproj)
				if !mmok do os.exit(1)
			}
			core.cmd_generic_serve(&ctx, a, mm)
		} else {
			if a.mmproj != "" do fmt.eprintln("note: --mmproj is only supported with --generic; ignoring")
			switch arch {
			case "qwen4exp":     models.cmd_qx_serve(&ctx, a)
			case "lfm2moe":      models.cmd_moe_serve(&ctx, a)
			case "muse-glimmer": models.cmd_muse_serve(&ctx, a)
			case "qwen35":       models.cmd_qwen35_serve(&ctx, a)
			case "lfm3":          models.cmd_lfm3_serve(&ctx, a)
			case "dory2":         models.cmd_dory2_serve(&ctx, a)
			case "inkling2_loop", "inkling2": models.cmd_inkling2_serve(&ctx, a)
			case "nemochonk":    models.cmd_nemochonk_serve(&ctx, a)
			case "hy_v4_flash":  models.cmd_hy_v4_flash_serve(&ctx, a)
			case "infix-v1", "infix_v1": models.cmd_infix_v1_serve(&ctx, a)
			case: require_generic_or_exit(arch, "")
			}
		}
	case "kld":
		arch, _ := gguf_peek_arch(a.model)
		if a.generic {
			core.cmd_generic_kld(&ctx, a)
		} else {
			switch arch {
			case "qwen4exp":     models.cmd_qx_kld(&ctx, a)
			case "lfm2moe":      models.cmd_moe_kld(&ctx, a)
			case "muse-glimmer": models.cmd_muse_kld(&ctx, a)
			case "qwen35":       models.cmd_qwen35_kld(&ctx, a)
			case "lfm3":          models.cmd_kld(&ctx, a)
			case "dory2":         models.cmd_dory2_kld(&ctx, a)
			case "nemochonk":    models.cmd_nemochonk_kld(&ctx, a)
			case "hy_v4_flash":  models.cmd_hy_v4_flash_kld(&ctx, a)
			case "infix-v1", "infix_v1": models.cmd_infix_v1_kld(&ctx, a)
			case: require_generic_or_exit(arch, "")
			}
		}
	case "gen":
		arch, _ := gguf_peek_arch(a.model)
		if a.generic {
			core.cmd_generic_gen(&ctx, a)
		} else {
			switch arch {
			case "qwen4exp":     models.cmd_qx_gen(&ctx, a)
			case "lfm2moe":      models.cmd_moe_gen(&ctx, a)
			case "muse-glimmer": models.cmd_muse_gen(&ctx, a)
			case "qwen35":       models.cmd_qwen35_gen(&ctx, a)
			case "lfm3":          models.cmd_gen(&ctx, a)
			case "dory2":         models.cmd_dory2_gen(&ctx, a)
			case "inkling2_loop", "inkling2": models.cmd_inkling2_gen(&ctx, a)
			case "nemochonk":    models.cmd_nemochonk_gen(&ctx, a)
			case "hy_v4_flash":  models.cmd_hy_v4_flash_gen(&ctx, a)
			case "infix-v1", "infix_v1": models.cmd_infix_v1_gen(&ctx, a)
			case: require_generic_or_exit(arch, "")
			}
		}
	case "fw-test":      core.cmd_fw_test(&ctx)
	case "fw-extract":
		arch, _ := gguf_peek_arch(a.model)
		if arch == "nemochonk" && !a.generic {
			models.cmd_nemochonk_fw_extract(&ctx, a)
		} else {
			core.cmd_fw_extract(&ctx, a)
		}
	case "draft-test":   core.cmd_draft_test(&ctx)
	case "generic-test": core.cmd_generic_test(&ctx)
	case "generic-gpu-test": core.cmd_generic_gpu_test(&ctx)
	case "lora-test":    core.cmd_lora_test(&ctx)
	case "lora-verify":  core.cmd_lora_verify(&ctx, a)
	case "pulsar-test":  core.cmd_pulsar_test(&ctx)
	case "quant-test":   core.cmd_quant_test(&ctx)
	case "tune-test":    core.cmd_tune_test(&ctx)
	case "batch-test":   core.cmd_batch_test(&ctx, a)
	case "hkv-test":     core.cmd_hkv_test(&ctx, a)
	case "pcieprobe":  core.cmd_pcieprobe(&ctx)
	case "cmprobe":    models.cmd_cmprobe(&ctx)
	case "mem":        models.cmd_mem(&ctx, a)
	case "dbg":        models.cmd_dbg(&ctx, a)
	case "logits":     models.cmd_logits(&ctx, a)
	case "spectest":   models.cmd_spectest(&ctx, a)
	case "specgen":    models.cmd_specgen(&ctx, a)
	case: usage(); os.exit(1)
	}
}
