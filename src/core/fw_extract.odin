package gojo_core

// `gojo fw-extract`: derive per-layer unit direction vectors from user-supplied prompt sets and write a
// freeweights-compatible `.decensor.gguf` (see freeweights.odin for the loader).
//
//   d[il] = normalize(mean_pos[il] - mean_neg[il])
//
// where mean_*[il] is the mean f32 residual hidden state of the LAST prompt token after layer `il`.
// Always runs on the generic backend (src/core/generic.odin) with freeweights projection switched off,
// so the captured states are unmodified.

import "core:fmt"
import "core:math"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"

// Read a newline-separated prompt file; skips blank lines and `#` comments.
@(private = "file")
fw_read_prompts :: proc(path: string, max_n: int) -> (out: [dynamic]string, ok: bool) {
	data, err := os.read_entire_file_from_path(path, context.allocator)
	if err != nil {
		fmt.eprintln("fw-extract: cannot read", path)
		return
	}
	for line in strings.split_lines(string(data), context.temp_allocator) {
		s := strings.trim_space(line)
		if s == "" || s[0] == '#' do continue
		append(&out, strings.clone(s))
		if max_n > 0 && len(out) >= max_n do break
	}
	if len(out) == 0 {
		fmt.eprintln("fw-extract: no prompts in", path)
		return
	}
	return out, true
}

@(private = "file")
fw_encode :: proc(tok: ^Tokenizer, text: string, chat: bool) -> [dynamic]i32 {
	t := text
	if chat do t = tok_format_chat(tok, []ChatMessage{{role = "user", content = text}})
	return tok_encode(tok, t, add_bos = !chat)
}

// Prefill `ids` from a fresh state and add the last token's per-layer residuals into `sum` [n_layer * n_embd].
@(private = "file")
fw_capture :: proc(m: ^GenModel, ids: []i32, sum: []f64) -> bool {
	generic_reset(m)
	for off := 0; off < len(ids); off += int(m.ubatch) {
		end := min(off + int(m.ubatch), len(ids))
		_ = generic_forward(m, ids[off:end], false)
	}
	cap := slice.reinterpret([]f32, m.cap.mapped[:len(sum) * 4])
	for v, i in cap {
		if math.is_nan(v) || math.is_inf(v) do return false
		sum[i] += f64(v)
	}
	return true
}

@(private = "file")
fw_family_of :: proc(model_path: string) -> string {
	raw := strings.trim_suffix(filepath.base(model_path), ".gguf")
	g, ok := gguf_open(model_path)
	if !ok do return fw_family_slug(raw)
	defer gguf_close(&g)
	if v, has := g.kv["general.name"]; has {
		if s, is_s := v.(string); is_s && len(s) > 0 do raw = s
	} else if v, has := g.kv["general.basename"]; has {
		if s, is_s := v.(string); is_s && len(s) > 0 do raw = s
	}
	return fw_family_slug(raw)
}

// ---------------------------------------------------------------- GGUF v3 writer

@(private = "file")
w_u32 :: proc(b: ^[dynamic]u8, v: u32) {x := v; append(b, ..slice.to_bytes([]u32{x}))}
@(private = "file")
w_u64 :: proc(b: ^[dynamic]u8, v: u64) {x := v; append(b, ..slice.to_bytes([]u64{x}))}
@(private = "file")
w_str :: proc(b: ^[dynamic]u8, s: string) {w_u64(b, u64(len(s))); append(b, ..transmute([]u8)s)}
@(private = "file")
w_kv_str :: proc(b: ^[dynamic]u8, k, v: string) {w_str(b, k); w_u32(b, u32(GGUF_Value_Type.STRING)); w_str(b, v)}
@(private = "file")
w_kv_u32 :: proc(b: ^[dynamic]u8, k: string, v: u32) {w_str(b, k); w_u32(b, u32(GGUF_Value_Type.U32)); w_u32(b, v)}
@(private = "file")
w_kv_f32 :: proc(b: ^[dynamic]u8, k: string, v: f32) {w_str(b, k); w_u32(b, u32(GGUF_Value_Type.F32)); w_u32(b, transmute(u32)v)}
@(private = "file")
w_kv_bool :: proc(b: ^[dynamic]u8, k: string, v: bool) {w_str(b, k); w_u32(b, u32(GGUF_Value_Type.BOOL)); append(b, v ? 1 : 0)}

FW_ALIGN :: 32

fw_write_decensor_gguf :: proc(path, arch, family: string, n_embd, n_layer: int, scale: f32, pos_only: bool, layers: []int, dirs: [][]f32) -> bool {
	b: [dynamic]u8
	defer delete(b)
	append(&b, 'G', 'G', 'U', 'F')
	w_u32(&b, 3)
	w_u64(&b, u64(len(layers)))
	w_u64(&b, 7)
	w_kv_str(&b, "general.architecture", "decensor")
	w_kv_str(&b, "decensor.model_arch", arch)
	w_kv_str(&b, "decensor.model_family", family)
	w_kv_u32(&b, "decensor.n_embd", u32(n_embd))
	w_kv_u32(&b, "decensor.n_layer", u32(n_layer))
	w_kv_f32(&b, "decensor.scale", scale)
	w_kv_bool(&b, "decensor.pos_only", pos_only)

	tensor_bytes := align_up(n_embd * 4, FW_ALIGN)
	for il, i in layers {
		w_str(&b, fmt.tprintf("direction.%d", il + 1)) // 1-based
		w_u32(&b, 1)
		w_u64(&b, u64(n_embd))
		w_u32(&b, u32(GGML_Type.F32))
		w_u64(&b, u64(i * tensor_bytes))
	}
	for len(b) % FW_ALIGN != 0 do append(&b, 0)
	for d in dirs {
		append(&b, ..slice.to_bytes(d))
		for len(b) % FW_ALIGN != 0 do append(&b, 0)
	}
	if i := strings.last_index_byte(path, '/'); i > 0 do _ = os.make_directory_all(path[:i])
	return os.write_entire_file(path, b[:]) == nil
}

// ---------------------------------------------------------------- command

cmd_fw_extract :: proc(ctx: ^VkCtx, a: Args) {
	if a.fw_pos == "" || a.fw_neg == "" {
		fmt.eprintln("fw-extract: need --pos FILE and --neg FILE")
		os.exit(1)
	}
	pos, pok := fw_read_prompts(a.fw_pos, a.fw_max_pairs)
	neg, nok := fw_read_prompts(a.fw_neg, a.fw_max_pairs)
	if !pok || !nok do os.exit(1)

	tok: Tokenizer
	if !tokenizer_load(&tok, a.model) {
		fmt.eprintln("fw-extract: cannot load tokenizer from", a.model)
		os.exit(1)
	}
	encode_all :: proc(tok: ^Tokenizer, prompts: [dynamic]string, chat: bool) -> (out: [dynamic][dynamic]i32, longest: int) {
		for p in prompts {
			ids := fw_encode(tok, p, chat)
			longest = max(longest, len(ids))
			append(&out, ids)
		}
		return
	}
	pos_ids, lp := encode_all(&tok, pos, a.chat)
	neg_ids, ln := encode_all(&tok, neg, a.chat)

	// Extraction must see the unmodified residual stream: never load or apply a direction map.
	freeweights_disabled = true
	m: GenModel
	n_ctx := u32(max(max(lp, ln) + 16, 64))
	if !generic_load(&m, ctx, a.model, n_ctx, u32(a.ubatch), a.gpu_layers, a.threads) do os.exit(1)
	defer generic_destroy(&m)
	if m.dory != nil {
		fmt.eprintfln("fw-extract: architecture '%s' is not supported (no per-layer residual capture)", m.arch)
		os.exit(1)
	}
	if m.hkv != nil {
		fmt.eprintln("fw-extract: --horizon-kv is not supported")
		os.exit(1)
	}

	n_embd, n_layer := int(m.n_embd), int(m.n_layer)
	family := strings.clone(fw_family_of(a.model))
	lmin := a.fw_layer_min < 0 ? 0 : a.fw_layer_min
	lmax := a.fw_layer_max < 0 ? n_layer - 1 : a.fw_layer_max
	if lmin > lmax || lmax >= n_layer {
		fmt.eprintfln("fw-extract: bad layer range [%d, %d] for n_layer=%d", lmin, lmax, n_layer)
		os.exit(1)
	}

	m.cap = buffer_create(ctx, n_layer * n_embd * 4, .Host)
	m.cap_on = true
	fmt.eprintfln("fw-extract: %s, %d layers x %d, %d pos + %d neg prompts%s", m.arch, n_layer, n_embd, len(pos_ids), len(neg_ids), a.chat ? " (chat)" : "")

	sum_pos := make([]f64, n_layer * n_embd)
	sum_neg := make([]f64, n_layer * n_embd)
	defer {delete(sum_pos); delete(sum_neg)}
	run :: proc(m: ^GenModel, set: [dynamic][dynamic]i32, sum: []f64, label: string) {
		for ids, i in set {
			if !fw_capture(m, ids[:], sum) {
				fmt.eprintfln("fw-extract: non-finite hidden state on %s prompt %d", label, i + 1)
				os.exit(1)
			}
		}
	}
	run(&m, pos_ids, sum_pos, "pos")
	run(&m, neg_ids, sum_neg, "neg")

	layers: [dynamic]int
	dirs: [dynamic][]f32
	defer {delete(layers); for d in dirs do delete(d); delete(dirs)}
	np, nn := f64(len(pos_ids)), f64(len(neg_ids))
	fmt.println("layer      norm  state")
	for il in 0 ..< n_layer {
		if il < lmin || il > lmax {continue}
		d := make([]f32, n_embd)
		n2: f64 = 0
		for i in 0 ..< n_embd {
			v := sum_pos[il * n_embd + i] / np - sum_neg[il * n_embd + i] / nn
			d[i] = f32(v)
			n2 += v * v
		}
		norm := math.sqrt(n2)
		if norm > 1e-6 {
			inv := f32(1.0 / norm)
			for i in 0 ..< n_embd do d[i] *= inv
			append(&layers, il)
			append(&dirs, d)
		} else do delete(d)
		fmt.printfln("%5d %9.4f  %s", il, norm, norm > 1e-6 ? "kept" : "skipped (norm <= 1e-6)")
	}
	if len(layers) == 0 {
		fmt.eprintln("fw-extract: no layer has a usable direction; nothing written")
		os.exit(1)
	}

	out := a.fw_out
	if out == "" {
		home := os.get_env("HOME", context.temp_allocator)
		if home == "" {
			fmt.eprintln("fw-extract: $HOME is not set; pass -o FILE")
			os.exit(1)
		}
		out = fmt.tprintf("%s/.cache/llama-decensor/%s.decensor.gguf", home, family)
	}
	if !fw_write_decensor_gguf(out, m.arch, family, n_embd, n_layer, a.fw_scale, !a.fw_full_proj, layers[:], dirs[:]) {
		fmt.eprintln("fw-extract: cannot write", out)
		os.exit(1)
	}
	fmt.printfln("fw-extract: wrote %s (%d/%d layers, family %s, scale %.2f, %s)", out, len(layers), n_layer, family, a.fw_scale, a.fw_full_proj ? "full-proj" : "pos-only")
}
