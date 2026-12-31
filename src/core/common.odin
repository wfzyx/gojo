package gojo_core

import "base:intrinsics"
import "core:fmt"
import "core:math"
import "core:slice"
import "core:strconv"

Args :: struct {
	cmd:            string,
	model:          string,
	file:           string,
	n_prompt:       int,
	n_gen:          int,
	draft:          int, // MTP / N-gram draft tokens per step (0: plain decode)
	reps:           int,
	n_ctx:          int,
	ubatch:         int,
	ubatch_set:     bool,
	alias:          string,
	chunks:         int,
	tokens:         string,
	prompt:         string, // specgen: text prompt (--prompt) or file (--prompt-file) encoded with the model's tokenizer
	prompt_file:    string,
	no_tree:        bool,   // specgen: DFlash 2 linear-chain verify instead of the 15-node draft tree (--no-tree)
	chat:           bool,   // specgen: wrap the prompt in the model's chat template (--chat)
	device:         int,
	merged:         string, // lora-verify: CPU-merged GGUF (tools/lora_test_tool.py merge) to compare against
	lora:           [dynamic]string, // --lora FILE[:SCALE] (repeatable): runtime GGUF LoRA adapters (src/core/lora.odin)
	devices:        string, // --generic multi-GPU layer-split: "0,1,.." (duplicates allowed) or "all"
	tensor_split:   string, // --generic layer-split weights "w0,w1,.." (default: proportional to each device's VRAM)
	decode_prefill: bool,
	chunk:          int,
	cache_mib:      int,
	threads:        int,
	generic:        bool,   // force generic reference kernel driver (required when no specialized backend exists)
	disable_freehands: bool, // disable orthogonal subspace projection (--disable-freehands / --disable-freeweights)
	gpu_layers:     int,    // generic dense layer-split (-ngl / --gpu-layers, -1 = auto-fit VRAM)
	draft_model:    string, // DFlash / DFlash 2 / DSpark draft GGUF (-md / --draft-model)
	draft_p_min:    f32,    // DSpark confidence truncation threshold (default 0.5)
	draft_p_min_set: bool,  // --draft-p-min given (qwen4exp DFlash 2 has its own default)
	draft_vocab:    string, // DFlash 2: file of sorted i32 token ids the drafter proposes from (--draft-vocab)
	max_kld:        f64,    // verify-arch: max allowed mean KLD vs --generic (default 0.005)
	min_speedup:    f64,    // verify-arch: min allowed speedup vs --generic (default 1.0)
	port:           int,    // serve: HTTP port (default 8080)
	host:           string, // serve: bind address (default 127.0.0.1)
	mmproj:         string, // serve: multimodal projector GGUF (--mmproj)
	pulsar:         bool,   // --pulsar: also MT12-pack Q4_K projections (Q4_0 is packed by default)
	disable_pulsar: bool,   // --disable-pulsar / GOJO_DISABLE_PULSAR=1: never use Pulsar MT12
	eq_max_bits:    int,    // --eq-max-bits N: load every Elastic (EQ1..EQ8) tensor with at most N bitplanes (0 = off)
	eq_vram_fit:    bool,   // --eq-vram-fit: step Elastic tensors down by bitplanes at load until the model fits free VRAM
	tune:           bool,   // --generic: benchmark + cache per-GPU matmul configs on load (also GOJO_TUNE=1)
	no_tune:        bool,   // --no-tune: ignore the tuning cache
	tune_refresh:   bool,   // --tune-refresh: discard the cache for this GPU and re-tune
	gemm:           string, // GEMM backend override: auto (default), portable, or explicit kernel name
	kv_cache_dir:   string, // serve: directory of disk-backed prompt-KV snapshots (--kv-cache-dir / --slot-save-path)
	logit_bias:       string, // serve: --logit-bias SPEC (ID:VAL,... or ID-VAL / ID+VAL); opt-in, default off
	no_overthink:     bool,   // serve: ON by default (--think-bias -4 + --think-loop-break); disable with --allow-overthink
	think_bias:       f32,    // serve: --think-bias VAL (applied only inside the thinking block)
	think_bias_set:   bool,
	think_bias_words: string, // serve: --think-bias-words LIST
	think_budget:     int,    // serve: --think-budget N (0 = unlimited)
	think_loop_break: bool,   // serve: --think-loop-break
	horizon_kv:     bool,   // --horizon-kv: opt-in constant-VRAM tiered KV cache (--generic only; approximate attention)
	horizon_kv_budget:  int, // --horizon-kv-budget: active GPU KV tokens per full-attention layer (default 1024)
	horizon_kv_refresh: int, // --horizon-kv-refresh: decode steps between cold DC-Box refreshes (default 16)
	horizon_kv_dir: string, // --horizon-kv-dir: NVMe spill directory for cold int8 blocks (empty = Host RAM)
	fw_pos:         string, // fw-extract: newline-separated "positive" prompt file (--pos)
	fw_neg:         string, // fw-extract: newline-separated "negative" prompt file (--neg)
	fw_out:         string, // fw-extract: output .decensor.gguf (-o)
	fw_scale:       f32,    // fw-extract: scale stored in the file (--scale, default 1.0)
	fw_full_proj:   bool,   // fw-extract: store pos_only=false (--full-proj)
	fw_layer_min:   int,    // fw-extract: first layer (--layer-min, -1 = 0)
	fw_layer_max:   int,    // fw-extract: last layer, inclusive (--layer-max, -1 = n_layer-1)
	fw_max_pairs:   int,    // fw-extract: use at most N prompts per file (--max-pairs, 0 = all)
	doctor_url:     string, // doctor: test an already-running server instead of spawning one (--url)
	parallel:       int,    // serve: concurrent agent slots 1..16 (--parallel / -np), default 1
}

atoi :: proc(s: string) -> int {
	v, _ := strconv.parse_int(s)
	return v
}

f32w :: proc(f: f32) -> u32 {return transmute(u32)f}

align_up :: proc(x, a: int) -> int {return (x + a - 1) / a * a}

mem_copy :: proc(dst: rawptr, src: rawptr, n: int) {
	intrinsics.mem_copy(dst, src, n)
}

// ---------------------------------------------------------------- Repacked Q4_0 / Q6_K weight helpers

Q4Mat :: struct {
	qs_off: u32, // uvec4 units
	d_off:  u32, // f16 units
	N, K:   u32,
	fq_off, fd_off: u32, // optional copy in tensor-core A-fragment order (lfm3 spec verify, mmv_tcf); 0 = none
}

Q6Mat :: struct {
	ql_off, qh_off, sc_off: u32, // u32 word units
	d_off:                  u32, // f16 units
	N, K:                   u32,
}

Packer :: struct {
	ctx: ^VkCtx,
	dst: ^Buffer, // device buffer the packed weights are uploaded to
	up:  Uploader,
	off: int, // bytes
}

pk_alloc :: proc(p: ^Packer, size: int) -> int {
	o := align_up(p.off, 256)
	p.off = o + size
	return o
}

pk_f32 :: proc(p: ^Packer, t: ^GGUF_Tensor, dry: bool) -> u32 {
	assert(t.type == .F32)
	o := pk_alloc(p, len(t.data))
	if !dry {
		dst := uploader_alloc(p.ctx, &p.up, p.dst, o, len(t.data))
		copy(dst, t.data)
	}
	return u32(o / 4)
}

// Concatenate Q4_0 tensors along the row (N) dimension and repack.
pk_q4 :: proc(p: ^Packer, ts: []^GGUF_Tensor, dry: bool) -> Q4Mat {
	K := int(ts[0].dims[0])
	N := 0
	for t in ts {
		assert(t.type == .Q4_0, fmt.tprintf("%s is %v, expected Q4_0", t.name, t.type))
		assert(int(t.dims[0]) == K)
		N += int(t.dims[1])
	}
	nb := K / 32
	qs_o := pk_alloc(p, N * nb * 16)
	d_o := pk_alloc(p, N * nb * 2)
	if !dry {
		row := 0
		for t in ts {
			rows := int(t.dims[1])
			CH :: 1024
			for r0 := 0; r0 < rows; r0 += CH {
				nr := min(CH, rows - r0)
				uploader_reserve(p.ctx, &p.up, p.dst, nr * nb * 18 + 32)
				qs := uploader_alloc(p.ctx, &p.up, p.dst, qs_o + (row + r0) * nb * 16, nr * nb * 16)
				ds := uploader_alloc(p.ctx, &p.up, p.dst, d_o + (row + r0) * nb * 2, nr * nb * 2)
				for r in 0 ..< nr {
					for b in 0 ..< nb {
						src := t.data[((r0 + r) * nb + b) * 18:]
						copy(ds[(r * nb + b) * 2:][:2], src[0:2])
						copy(qs[(r * nb + b) * 16:][:16], src[2:18])
					}
				}
			}
			row += rows
		}
	}
	return {qs_off = u32(qs_o / 16), d_off = u32(d_o / 2), N = u32(N), K = u32(K)}
}

pk_q6 :: proc(p: ^Packer, t: ^GGUF_Tensor, dry: bool) -> Q6Mat {
	assert(t.type == .Q6_K)
	K := int(t.dims[0])
	N := int(t.dims[1])
	nsb := K / 256
	ql_o := pk_alloc(p, N * K / 2)
	qh_o := pk_alloc(p, N * K / 4)
	sc_o := pk_alloc(p, N * K / 16)
	d_o := pk_alloc(p, N * nsb * 2)
	if !dry {
		CH :: 4096
		for r0 := 0; r0 < N; r0 += CH {
			nr := min(CH, N - r0)
			uploader_reserve(p.ctx, &p.up, p.dst, nr * (K / 2 + K / 4 + K / 16 + nsb * 2) + 64)
			ql := uploader_alloc(p.ctx, &p.up, p.dst, ql_o + r0 * K / 2, nr * K / 2)
			qh := uploader_alloc(p.ctx, &p.up, p.dst, qh_o + r0 * K / 4, nr * K / 4)
			sc := uploader_alloc(p.ctx, &p.up, p.dst, sc_o + r0 * K / 16, nr * K / 16)
			ds := uploader_alloc(p.ctx, &p.up, p.dst, d_o + r0 * nsb * 2, nr * nsb * 2)
			for r in 0 ..< nr {
				for s in 0 ..< nsb {
					src := t.data[((r0 + r) * nsb + s) * 210:]
					bi := r * nsb + s
					copy(ql[bi * 128:][:128], src[0:128])
					copy(qh[bi * 64:][:64], src[128:192])
					copy(sc[bi * 16:][:16], src[192:208])
					copy(ds[bi * 2:][:2], src[208:210])
				}
			}
		}
	}
	return {ql_off = u32(ql_o / 4), qh_off = u32(qh_o / 4), sc_off = u32(sc_o / 4), d_off = u32(d_o / 2), N = u32(N), K = u32(K)}
}

// ---------------------------------------------------------------- KL divergence vs llama.cpp base file

KLD_Stats :: struct {
	sum_kld, sum_kld2:           f64,
	sum_nll, sum_nll2:           f64,
	sum_nll_base, sum_nll_base2: f64,
	sum_nll_nll_base:            f64,
	sum_p_diff, sum_p_diff2:     f64,
	max_p_diff:                  f32,
	n_same_top:                  int,
	count:                       int,
	klds:                        [dynamic]f32,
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

VerifyResult :: struct {
	mean_kld, max_kld, same_top_pct, tps: f64,
	ok:                                   bool,
}

// Direct KL divergence KL(P || Q) between two f32 logit vectors (P = reference/--generic, Q = candidate).
kl_divergence_logits :: proc(p_logits, q_logits: []f32) -> (kld: f64, same_top: bool) {
	n := len(p_logits)
	assert(len(q_logits) == n && n > 0)
	mp, mq := p_logits[0], q_logits[0]
	ip, iq := 0, 0
	for i in 1 ..< n {
		if p_logits[i] > mp {mp = p_logits[i]; ip = i}
		if q_logits[i] > mq {mq = q_logits[i]; iq = i}
	}
	sp, sq: f64 = 0, 0
	for i in 0 ..< n {
		sp += math.exp(f64(p_logits[i] - mp))
		sq += math.exp(f64(q_logits[i] - mq))
	}
	lp := f64(mp) + math.ln(sp)
	lq := f64(mq) + math.ln(sq)
	kl: f64 = 0
	for i in 0 ..< n {
		log_p := f64(p_logits[i]) - lp
		if log_p > -20.0 {
			p := math.exp(log_p)
			log_q := f64(q_logits[i]) - lq
			kl += p * (log_p - log_q)
		}
	}
	return max(kl, 0.0), ip == iq
}
