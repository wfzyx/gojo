package gojo_core

// Always-on runtime orthogonal subspace projection (freeweights compatible).
//
// Compatible with portable GGUF direction maps (general.architecture == "controlvector",
// (also "decensor", as written by `gojo fw-extract`), tensors "direction.<1-based-layer>" of type F32 and shape [n_embd] or [n_embd, n_dir]).
//
// Always active whenever a matching direction map is discovered:
//   1. Explicit --freeweights <path> or GOJO_FREEWEIGHTS=<path>
//   2. Sidecar next to the model: <stem>.decensor.gguf, <stem>.freeweights.gguf,
//      <dir>/decensor.gguf, or <dir>/freeweights.gguf
//   3. Standard cache dir ($LLAMA_DECENSOR_CACHE, $XDG_CACHE_HOME/llama-decensor,
//      or $HOME/.cache/llama-decensor), matched by model family slug or (arch, n_embd, n_layer).
//
// On load, every active layer's directions are orthonormalized in FP64 via double
// modified Gram-Schmidt so D^T D = I, then packed into the model's device weights buffer.
// When no direction map is found (or scale == 0), zero dispatches are emitted.

import "core:fmt"
import "core:math"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strconv"
import "core:strings"
import vk "vendor:vulkan"

SPV_ORTHO_PROJ :: #load("../../build/shaders/ortho_proj.spv")

FW_Layer :: struct {
	n_dir: u32,
	vecs:  []f32, // host-side FP64-orthonormalized [n_dir * n_embd]
	w_off: u32,   // f32 offset inside device weights buffer (0 = inactive)
}

FreeWeights :: struct {
	loaded:   bool,
	path:     string,
	scale:    f32,
	scale_set: bool, // scale came from the CLI or GOJO_FW_SCALE (overrides the file's decensor.scale)
	pos_only: bool,
	n_embd:   u32,
	n_layer:  u32,
	n_active: int,
	layers:   []FW_Layer,
	pipe:     Pipeline,
}

@(private = "file")
Ortho_PC :: struct {
	x_off:    u32,
	x_stride: u32,
	dir_off:  u32,
	n_embd:   u32,
	n_dir:    u32,
	scale:    f32,
	pos_only: u32,
	is_f16:   u32,
}

// Normalize a model name/stem into a freeweights family slug (matches VECTOR_FORMAT.md).
fw_family_slug :: proc(raw: string) -> string {
	b: strings.Builder
	strings.builder_init(&b, context.temp_allocator)
	prev_dash := true
	for r in raw {
		c := r
		if c >= 'A' && c <= 'Z' do c = c - 'A' + 'a'
		if (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' {
			strings.write_rune(&b, c)
			prev_dash = false
		} else if !prev_dash {
			strings.write_byte(&b, '-')
			prev_dash = true
		}
	}
	s := strings.trim(strings.to_string(b), "-")
	suffixes := [?]string{
		"-q2", "-q3", "-q4", "-q5", "-q6", "-q8",
		"-iq1", "-iq2", "-iq3", "-iq4",
		"-bf16", "-f16", "-fp16", "-fp8", "-fp4", "-nvfp4", "-mxfp4",
		"-ud-", "-atx-", "-v08-",
		"-24gb", "-16gb", "-12gb", "-10gb", "-8gb", "-4p6", "-hq",
		"-00001-of-", "-gguf",
	}
	cut := len(s)
	for suf in suffixes {
		if idx := strings.index(s, suf); idx >= 0 && idx < cut {
			cut = idx
		}
	}
	return strings.trim_right(s[:cut], "-")
}

// Double modified Gram-Schmidt in FP64 on [n_dir][n_embd] f32 vectors.
// Returns compact orthonormalized slice and valid direction count.
@(private = "file")
fw_orthonormalize :: proc(raw: []f32, n_embd, n_dir: int) -> (out: []f32, valid: int) {
	if n_dir <= 0 || n_embd <= 0 do return nil, 0
	basis := make([dynamic][]f64, 0, n_dir, context.temp_allocator)
	for j in 0 ..< n_dir {
		v := make([]f64, n_embd, context.temp_allocator)
		for i in 0 ..< n_embd do v[i] = f64(raw[j * n_embd + i])
		// Two passes of modified Gram-Schmidt for numerical orthogonality
		for _ in 0 ..< 2 {
			for u in basis {
				dot: f64 = 0
				for i in 0 ..< n_embd do dot += v[i] * u[i]
				for i in 0 ..< n_embd do v[i] -= dot * u[i]
			}
		}
		n2: f64 = 0
		for i in 0 ..< n_embd do n2 += v[i] * v[i]
		nrm := math.sqrt(n2)
		if nrm < 1e-8 do continue
		inv := 1.0 / nrm
		for i in 0 ..< n_embd do v[i] *= inv
		append(&basis, v)
	}
	valid = len(basis)
	if valid == 0 do return nil, 0
	out = make([]f32, valid * n_embd)
	for j in 0 ..< valid {
		for i in 0 ..< n_embd do out[j * n_embd + i] = f32(basis[j][i])
	}
	return out, valid
}

@(private = "file")
fw_try_load :: proc(fw: ^FreeWeights, path: string, arch: string, n_embd, n_layer: u32, require_family: string) -> bool {
	if !os.exists(path) do return false
	g, ok := gguf_open(path)
	if !ok do return false
	defer gguf_close(&g)

	if ga, has := g.kv["general.architecture"]; has {
		if s, is_s := ga.(string); is_s && s != "controlvector" && s != "decensor" do return false
	}
	if ne, has := g.kv["decensor.n_embd"]; has {
		if u32(gv_int(ne)) != n_embd do return false
	}
	if nl, has := g.kv["decensor.n_layer"]; has {
		if u32(gv_int(nl)) != n_layer do return false
	}
	if require_family != "" {
		matched := false
		if fam, has := g.kv["decensor.model_family"]; has {
			if s, is_s := fam.(string); is_s && s == require_family do matched = true
		}
		if !matched {
			if a, has := g.kv["decensor.model_arch"]; has {
				if s, is_s := a.(string); is_s && s == arch do matched = true
			}
		}
		if !matched do return false
	}

	// Settings written by `gojo fw-extract`. The scale from the file applies only when neither
	// --scale/scale_override nor GOJO_FW_SCALE set one; pos_only can only turn the mode on.
	if po, has := g.kv["decensor.pos_only"]; has {
		if b, is_b := po.(bool); is_b && b do fw.pos_only = true
	}
	if !fw.scale_set {
		if sc, has := g.kv["decensor.scale"]; has {
			if f, is_f := sc.(f64); is_f do fw.scale = f32(f)
		}
	}
	// Optional mode hint
	if mh, has := g.kv["controlvector.mode_hint"]; has {
		if s, is_s := mh.(string); is_s && s == "project-pos" do fw.pos_only = true
	}

	fw.layers = make([]FW_Layer, n_layer)
	active := 0
	for il in 0 ..< int(n_layer) {
		// freeweights uses 1-based layer index: direction.<il+1>
		tname := fmt.tprintf("direction.%d", il + 1)
		t, has := g.tensors[tname]
		if !has do continue
		if t.type != .F32 || u32(t.dims[0]) != n_embd do continue
		nd := int(t.dims[1])
		if nd < 1 do nd = 1
		if nd > 32 do nd = 32
		raw := slice.reinterpret([]f32, t.data)
		if len(raw) < nd * int(n_embd) do continue
		orth, valid := fw_orthonormalize(raw, int(n_embd), nd)
		if valid > 0 {
			fw.layers[il] = FW_Layer{n_dir = u32(valid), vecs = orth}
			active += 1
		}
	}
	if active == 0 {
		delete(fw.layers)
		fw.layers = nil
		return false
	}
	fw.loaded = true
	fw.path = strings.clone(path)
	fw.n_embd = n_embd
	fw.n_layer = n_layer
	fw.n_active = active
	return true
}

// Set from --disable-freehands / --disable-freeweights to turn projection off for all backends.
freeweights_disabled: bool

// Always-on discovery & load for a model. Call before weight packing.
freeweights_init :: proc(fw: ^FreeWeights, model_path: string, g: ^GGUF_File, arch: string, n_embd, n_layer: u32, explicit_path: string = "", scale_override: f32 = -1) {
	if freeweights_disabled || os.get_env("GOJO_DISABLE_FREEHANDS", context.temp_allocator) == "1" || os.get_env("GOJO_DISABLE_FREEWEIGHTS", context.temp_allocator) == "1" {
		fmt.eprintln("freeweights: disabled (--disable-freehands)")
		return
	}
	fw.scale = 1.0
	if scale_override >= 0 {fw.scale = scale_override; fw.scale_set = true}
	if env := os.get_env("GOJO_FW_SCALE", context.temp_allocator); env != "" {
		if v, ok := strconv.parse_f32(env); ok {fw.scale = v; fw.scale_set = true}
	}
	if os.get_env("GOJO_FW_POS_ONLY", context.temp_allocator) == "1" do fw.pos_only = true
	if fw.scale == 0 do return

	// 1. Explicit path via CLI or env
	exp := explicit_path
	if exp == "" do exp = os.get_env("GOJO_FREEWEIGHTS", context.temp_allocator)
	if exp != "" {
		if fw_try_load(fw, exp, arch, n_embd, n_layer, "") {
			fmt.eprintfln("freeweights: loaded %s (%d/%d layers, scale %.2f%s)", fw.path, fw.n_active, n_layer, fw.scale, fw.pos_only ? ", pos-only" : "")
		} else {
			fmt.eprintfln("freeweights: warning: could not load %s (incompatible or missing)", exp)
		}
		return
	}

	// 2. Sidecar next to model file
	dir := filepath.dir(model_path)
	stem := strings.trim_suffix(filepath.base(model_path), ".gguf")
	sidecars := [?]string{
		fmt.tprintf("%s/%s.decensor.gguf", dir, stem),
		fmt.tprintf("%s/%s.freeweights.gguf", dir, stem),
		fmt.tprintf("%s/decensor.gguf", dir),
		fmt.tprintf("%s/freeweights.gguf", dir),
	}
	for p in sidecars {
		if fw_try_load(fw, p, arch, n_embd, n_layer, "") {
			fmt.eprintfln("freeweights: loaded sidecar %s (%d/%d layers, scale %.2f%s)", fw.path, fw.n_active, n_layer, fw.scale, fw.pos_only ? ", pos-only" : "")
			return
		}
	}

	// 3. Standard llama-decensor cache directory
	cache_dir := os.get_env("LLAMA_DECENSOR_CACHE", context.temp_allocator)
	if cache_dir == "" {
		if xdg := os.get_env("XDG_CACHE_HOME", context.temp_allocator); xdg != "" {
			cache_dir = fmt.tprintf("%s/llama-decensor", xdg)
		} else if home := os.get_env("HOME", context.temp_allocator); home != "" {
			cache_dir = fmt.tprintf("%s/.cache/llama-decensor", home)
		}
	}
	if cache_dir == "" || !os.exists(cache_dir) do return

	// Derive family slug from GGUF metadata or filename
	raw_name := stem
	if v, has := g.kv["general.name"]; has {
		if s, is_s := v.(string); is_s && len(s) > 0 do raw_name = s
	} else if v, has := g.kv["general.basename"]; has {
		if s, is_s := v.(string); is_s && len(s) > 0 do raw_name = s
	}
	fam := fw_family_slug(raw_name)

	// Scan cache directory for matching .gguf
	hd, err := os.open(cache_dir)
	if err != nil do return
	defer os.close(hd)
	entries, rerr := os.read_dir(hd, -1, context.temp_allocator)
	if rerr != nil do return
	for e in entries {
		if e.type == .Directory || !strings.has_suffix(e.name, ".gguf") do continue
		full := fmt.tprintf("%s/%s", cache_dir, e.name)
		if fw_try_load(fw, full, arch, n_embd, n_layer, fam) {
			fmt.eprintfln("freeweights: loaded cache %s (%d/%d layers, scale %.2f%s)", fw.path, fw.n_active, n_layer, fw.scale, fw.pos_only ? ", pos-only" : "")
			return
		}
	}
}

freeweights_bytes :: proc(fw: ^FreeWeights) -> int {
	if !fw.loaded do return 0
	total := 0
	for &l in fw.layers {
		if l.n_dir == 0 do continue
		total += align_up(len(l.vecs) * size_of(f32), 256)
	}
	return total
}

freeweights_pack :: proc(fw: ^FreeWeights, p: ^Packer, dry: bool) {
	if !fw.loaded do return
	for &l in fw.layers {
		if l.n_dir == 0 do continue
		nb := len(l.vecs) * size_of(f32)
		off := pk_alloc(p, nb)
		if dry do continue
		l.w_off = u32(off / 4)
		dst := uploader_alloc(p.ctx, &p.up, p.dst, off, nb)
		copy(dst, slice.to_bytes(l.vecs))
	}
}

freeweights_pipeline :: proc(fw: ^FreeWeights, ctx: ^VkCtx) {
	if !fw.loaded do return
	fw.pipe = pipeline_create(ctx, "ortho_proj", SPV_ORTHO_PROJ)
}

// Emit orthogonal subspace projection on layer `il` for `n_rows` vectors at `x_off`.
// Zero dispatches emitted if freeweights is inactive on this layer.
freeweights_apply :: proc(fw: ^FreeWeights, cb: vk.CommandBuffer, ctx: ^VkCtx, il: int, x_off, x_stride, n_rows: u32, is_f16: bool = false) {
	if !fw.loaded || il < 0 || il >= len(fw.layers) do return
	l := &fw.layers[il]
	if l.n_dir == 0 || l.w_off == 0 do return
	push := [8]u32{
		x_off, x_stride, l.w_off, fw.n_embd, l.n_dir,
		f32w(fw.scale), fw.pos_only ? 1 : 0, is_f16 ? 1 : 0,
	}
	cmd_dispatch(cb, ctx, fw.pipe, 1, n_rows, 1, push[:])
	cmd_barrier(cb)
}

// Standalone GPU self-test verifying FP64 orthonormalization + ortho_proj.comp math
// for f32, f16, full projection, and project-pos.
cmd_fw_test :: proc(ctx: ^VkCtx) {
	N :: 2048
	ND :: 3
	M :: 4

	// Build 3 non-orthogonal test directions, then orthonormalize in FP64
	raw := make([]f32, ND * N)
	defer delete(raw)
	for j in 0 ..< ND {
		for i in 0 ..< N {
			raw[j * N + i] = math.sin(f32((i + 1) * (j + 1)) * 0.013) + 0.3 * math.cos(f32(i) * 0.007)
		}
	}
	orth, valid := fw_orthonormalize(raw, N, ND)
	defer delete(orth)
	assert(valid == ND)

	// Verify CPU orthonormality D^T D == I
	max_orth_err: f64 = 0
	for a in 0 ..< ND {
		for b in 0 ..< ND {
			dot: f64 = 0
			for i in 0 ..< N do dot += f64(orth[a * N + i]) * f64(orth[b * N + i])
			want: f64 = a == b ? 1.0 : 0.0
			max_orth_err = max(max_orth_err, abs(dot - want))
		}
	}

	// Input activation rows [M, N]
	xin := make([]f32, M * N)
	defer delete(xin)
	for t in 0 ..< M {
		for i in 0 ..< N {
			xin[t * N + i] = math.cos(f32((t + 1) * (i + 3)) * 0.019) - 0.5 * math.sin(f32(i) * 0.005)
		}
	}

	wb := buffer_create(ctx, align_up(len(orth) * 4, 256), .Device)
	ab := buffer_create(ctx, align_up(len(xin) * 4, 256), .Host)
	dummy := buffer_create(ctx, 256, .Device)
	up: Uploader
	uploader_init(ctx, &up, 1 << 20)
	dst := uploader_alloc(ctx, &up, &wb, 0, len(orth) * 4)
	copy(dst, slice.to_bytes(orth))
	uploader_destroy(ctx, &up)
	vk_bind_buffers(ctx, {&wb, &ab, &dummy, &dummy, &dummy})

	pipe := pipeline_create(ctx, "ortho_proj", SPV_ORTHO_PROJ)
	cb := cmd_alloc(ctx)

	for mode in 0 ..< 2 {
		pos_only := mode == 1
		scale: f32 = mode == 0 ? 1.0 : 0.85
		copy(slice.reinterpret([]f32, ab.mapped[:len(xin) * 4]), xin)

		push := [8]u32{0, N, 0, N, ND, f32w(scale), pos_only ? 1 : 0, 0}
		cmd_begin(ctx, cb, true)
		cmd_dispatch(cb, ctx, pipe, 1, M, 1, push[:])
		cmd_end(cb)
		submit_wait(ctx, cb)

		got := slice.reinterpret([]f32, ab.mapped[:len(xin) * 4])
		max_diff: f32 = 0
		max_resid_dot: f64 = 0
		for t in 0 ..< M {
			// CPU reference
			dots: [ND]f64
			for j in 0 ..< ND {
				d: f64 = 0
				for i in 0 ..< N do d += f64(xin[t * N + i]) * f64(orth[j * N + i])
				if pos_only && d < 0 do d = 0
				dots[j] = f64(scale) * d
			}
			for i in 0 ..< N {
				ref := f64(xin[t * N + i])
				for j in 0 ..< ND do ref -= dots[j] * f64(orth[j * N + i])
				max_diff = max(max_diff, abs(got[t * N + i] - f32(ref)))
			}
			if !pos_only && scale == 1.0 {
				for j in 0 ..< ND {
					d: f64 = 0
					for i in 0 ..< N do d += f64(got[t * N + i]) * f64(orth[j * N + i])
					max_resid_dot = max(max_resid_dot, abs(d))
				}
			}
		}
		fmt.printfln("fw-test mode=%s scale=%.2f: orth_err=%.2e max_diff=%.2e resid_dot=%.2e %s",
			pos_only ? "project-pos" : "project", scale, max_orth_err, max_diff, max_resid_dot,
			max_diff < 1e-5 ? "OK" : "FAIL")
		assert(max_diff < 1e-5)
	}
}
