package gojo

import "core:fmt"
import "core:os"
import "core:strconv"
import "core:strings"
import core "core"
import models "models"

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
  qwen4exp, lfm2moe, lfm3 -> specialized fast kernels (src/models/)
  any other (or --generic) -> generic reference kernels (src/core/generic.odin)`)
}

parse_args :: proc() -> (a: core.Args, ok: bool) {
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
		case "-p": a.n_prompt = core.atoi(v); i += 1
		case "-n": a.n_gen = core.atoi(v); i += 1
		case "--draft": a.draft = core.atoi(v); i += 1
		case "-r": a.reps = core.atoi(v); i += 1
		case "-c": a.n_ctx = core.atoi(v); i += 1
		case "-ub": a.ubatch = core.atoi(v); a.ubatch_set = true; i += 1
		case "--chunks": a.chunks = core.atoi(v); i += 1
		case "--tokens": a.tokens = v; i += 1
		case "--device": a.device = core.atoi(v); i += 1
		case "--decode-prefill": a.decode_prefill = true
		case "--chunk": a.chunk = core.atoi(v); i += 1
		case "--cache-mib": a.cache_mib = core.atoi(v); i += 1
		case "--threads": a.threads = core.atoi(v); i += 1
		case "--generic": a.generic = true
		case "-ngl", "--gpu-layers": a.gpu_layers = core.atoi(v); i += 1
		case "-md", "--draft-model": a.draft_model = v; i += 1
		case "--draft-p-min":
			if f, fok := strconv.parse_f32(v); fok do a.draft_p_min = f
			i += 1
		case: fmt.eprintln("unknown arg", k); return
		}
	}
	ok = a.model != "" || a.cmd == "fw-test" || a.cmd == "draft-test" || a.cmd == "pcieprobe"
	return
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

main :: proc() {
	a, ok := parse_args()
	if !ok {usage(); os.exit(1)}
	ctx: core.VkCtx
	core.vk_init(&ctx, a.device)
	fmt.eprintfln("device: %s (subgroup %d, coopmat %v)", ctx.device_name, ctx.subgroup_size, ctx.coopmat)
	switch a.cmd {
	case "bench": models.cmd_bench(&ctx, a)
	case "kld":
		arch, is_q4_0 := gguf_peek_arch(a.model)
		if a.generic {
			core.cmd_generic_kld(&ctx, a)
		} else {
			switch arch {
			case "qwen4exp": models.cmd_qx_kld(&ctx, a)
			case "lfm2moe":  models.cmd_moe_kld(&ctx, a)
			case "lfm3":
				if is_q4_0 do models.cmd_kld(&ctx, a)
				else do core.cmd_generic_kld(&ctx, a)
			case: core.cmd_generic_kld(&ctx, a)
			}
		}
	case "gen":
		arch, is_q4_0 := gguf_peek_arch(a.model)
		if a.generic {
			core.cmd_generic_gen(&ctx, a)
		} else {
			switch arch {
			case "qwen4exp": models.cmd_qx_gen(&ctx, a)
			case "lfm2moe":  models.cmd_moe_gen(&ctx, a)
			case "lfm3":
				if is_q4_0 do models.cmd_gen(&ctx, a)
				else do core.cmd_generic_gen(&ctx, a)
			case: core.cmd_generic_gen(&ctx, a)
			}
		}
	case "fw-test":    core.cmd_fw_test(&ctx)
	case "draft-test": core.cmd_draft_test(&ctx)
	case "pcieprobe":  core.cmd_pcieprobe(&ctx)
	case "mem":        models.cmd_mem(&ctx, a)
	case "dbg":        models.cmd_dbg(&ctx, a)
	case "logits":     models.cmd_logits(&ctx, a)
	case "spectest":   models.cmd_spectest(&ctx, a)
	case "specgen":    models.cmd_specgen(&ctx, a)
	case: usage(); os.exit(1)
	}
}
