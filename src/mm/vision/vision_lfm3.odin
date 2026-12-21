package mm_vision

// LFM3-VL ("lfm3vl") vision encoder + projector for mmproj-LFM3-Omni-2B-*.gguf.
//
// Pipeline (mirrors modeling_lfm3_vl.py / image_processing_lfm3_vl.py of the
// LFM3-Omni reference, and the `clip.*` GGUF metadata):
//
//   bytes --stbi--> RGB8 --smart_resize(factor 32, min/max pixels)--> PIL/torchvision-style
//   bicubic (antialiased) resize --> (x/255-mean)/std --> 16x16 patches in 2x2 merge-block
//   order --> patch embed (conv weight .0 + .1, the two temporal slices see the same frame)
//   --> RMSNorm --> 14 hybrid layers (gated depthwise-conv2d | GQA attention w/ axial 2D RoPE,
//   each followed by a SwiGLU FFN, pre-norm residual) --> LayerNorm --> 4 consecutive tokens
//   (= one 2x2 merge block) concatenated --> Linear(4096,4096)+GELU+Linear(4096,2048).
//
// Prompt format (the HF Lfm3OmniProcessor / chat template, NOT tile markers: the
// `<|img_row_R_col_C|>`/`<|img_thumbnail|>` tokens exist in the vocab but the reference
// processors never emit them):
//     <|vision_start|> <|image|> x N <|vision_end|>
// where the N `<|image|>` placeholder positions are replaced by the N returned embedding rows.
//
// Weights stay quantized in the GGUF mmap and are dequantized row-tile by row-tile inside the
// matmul (so the whole thing needs ~no extra memory beyond activations).

import "base:intrinsics"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:simd"
import "core:slice"
import "core:time"
import "core:thread"
import stbi "vendor:stb/image"

import core "../../core"

VISION_START_TOKEN :: "<|vision_start|>"
VISION_END_TOKEN :: "<|vision_end|>"
IMAGE_TOKEN :: "<|image|>"

// One piece of the prompt in order. Text segments point at static strings (never freed);
// image segments reference rows [emb_off, emb_off+emb_len) of the embeds buffer
// (rows of `projection_dim` = 2048 floats, i.e. f32 offset = emb_off * 2048).
VisionSegment :: struct {
	is_image: bool,
	text:     string,
	emb_off:  int,
	emb_len:  int,
}

Qweight :: struct {
	data:      []u8,
	type:      core.GGML_Type,
	in_dim:    int,
	out_dim:   int,
	row_bytes: int,
}

Lfm3VisionLayer :: struct {
	is_attn:      bool,
	ln1, ln2:     []f32,
	// conv layers
	conv_in:      Qweight, // [H -> 3H]  (B, C, x)
	conv_out:     Qweight, // [H -> H]
	conv_spatial: []f32, // transposed to [9][H] (ky*3+kx major) for vectorised depthwise conv
	// attention layers
	wq, wk, wv:   Qweight,
	wo:           Qweight,
	q_norm:       []f32,
	k_norm:       []f32,
	// FFN (SwiGLU)
	ffn_gate:     Qweight,
	ffn_up:       Qweight,
	ffn_down:     Qweight,
}

Lfm3VisionModel :: struct {
	gguf:         core.GGUF_File,
	hidden:       int,
	ffn_dim:      int,
	n_layers:     int,
	n_heads:      int,
	n_kv_heads:   int,
	head_dim:     int,
	patch:        int,
	merge:        int,
	proj_dim:     int,
	eps:          f32,
	proj_eps:     f32,
	rope_theta:   f64,
	min_pixels:   int,
	max_pixels:   int,
	mean, std:    [3]f32,
	patch_w:      []f32, // [hidden][3*patch*patch], temporal slices summed
	embed_norm:   []f32,
	layers:       []Lfm3VisionLayer,
	in_norm_w:    []f32,
	in_norm_b:    []f32,
	mm0:          Qweight,
	mm0_b:        []f32,
	mm2:          Qweight,
	mm2_b:        []f32,
	loaded:       bool,
}

// ───────────────────────────── parallel helpers ─────────────────────────────

Par_Job :: struct {
	n, chunk:   int,
	next:       int,
	ctx:        rawptr,
	fn:         proc(ctx: rawptr, job: ^Par_Job),
	range_fn:   proc(ctx: rawptr, lo, hi: int),
}

@(private = "file")
n_threads_cached := 0

@(private = "file")
n_threads :: proc() -> int {
	if n_threads_cached == 0 {
		n := os.get_processor_core_count()
		n_threads_cached = clamp(n, 1, 32)
	}
	return n_threads_cached
}

@(private = "file")
par_next :: proc(job: ^Par_Job) -> (lo, hi: int, ok: bool) {
	i := intrinsics.atomic_add(&job.next, 1)
	lo = i * job.chunk
	if lo >= job.n do return 0, 0, false
	return lo, min(lo + job.chunk, job.n), true
}

@(private = "file")
par_thread_proc :: proc(t: ^thread.Thread) {
	job := cast(^Par_Job)t.data
	job.fn(job.ctx, job)
}

@(private = "file")
parallel_for :: proc(n, chunk: int, ctx: rawptr, fn: proc(ctx: rawptr, job: ^Par_Job), range_fn: proc(ctx: rawptr, lo, hi: int) = nil) {
	if n <= 0 do return
	job := Par_Job{n = n, chunk = chunk, ctx = ctx, fn = fn, range_fn = range_fn}
	nchunks := (n + chunk - 1) / chunk
	nthr := min(n_threads(), nchunks)
	if nthr <= 1 {
		fn(ctx, &job)
		return
	}
	threads: [32]^thread.Thread
	for i in 0 ..< nthr - 1 {
		t := thread.create(par_thread_proc)
		t.data = &job
		thread.start(t)
		threads[i] = t
	}
	fn(ctx, &job)
	for i in 0 ..< nthr - 1 {
		thread.join(threads[i])
		thread.destroy(threads[i])
	}
}

@(private = "file")
range_worker :: proc(ctx: rawptr, job: ^Par_Job) {
	for {
		lo, hi, ok := par_next(job)
		if !ok do break
		job.range_fn(ctx, lo, hi)
	}
}

@(private = "file")
parallel_range :: proc(n, chunk: int, ctx: rawptr, fn: proc(ctx: rawptr, lo, hi: int)) {
	parallel_for(n, chunk, ctx, range_worker, fn)
}

// ───────────────────────────── dequantization ─────────────────────────────

@(private = "file")
rd_f16 :: #force_inline proc "contextless" (p: []u8, off: int) -> f32 {
	return f32(intrinsics.unaligned_load((^f16)(&p[off])))
}

@(private = "file")
scale_min_k4 :: #force_inline proc "contextless" (j: int, q: []u8) -> (d, m: u8) {
	if j < 4 {
		return q[j] & 63, q[j + 4] & 63
	}
	return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)
}

// Dequantizes `len(dst)` consecutive elements (must be a whole number of blocks).
dequant_row :: proc(type: core.GGML_Type, src: []u8, dst: []f32) #no_bounds_check {
	n := len(dst)
	#partial switch type {
	case .F32:
		for i in 0 ..< n do dst[i] = intrinsics.unaligned_load((^f32)(&src[i * 4]))
	case .F16:
		for i in 0 ..< n do dst[i] = rd_f16(src, i * 2)
	case .BF16:
		for i in 0 ..< n {
			b := intrinsics.unaligned_load((^u16)(&src[i * 2]))
			dst[i] = transmute(f32)(u32(b) << 16)
		}
	case .Q8_0:
		for b in 0 ..< n / 32 {
			o := b * 34
			d := rd_f16(src, o)
			for j in 0 ..< 32 do dst[b * 32 + j] = d * f32(i8(src[o + 2 + j]))
		}
	case .Q4_0:
		for b in 0 ..< n / 32 {
			o := b * 18
			d := rd_f16(src, o)
			for j in 0 ..< 16 {
				q := src[o + 2 + j]
				dst[b * 32 + j] = d * f32(int(q & 0xF) - 8)
				dst[b * 32 + j + 16] = d * f32(int(q >> 4) - 8)
			}
		}
	case .Q4_K:
		for b in 0 ..< n / 256 {
			o := b * 144
			d := rd_f16(src, o)
			dmin := rd_f16(src, o + 2)
			scales := src[o + 4:o + 16]
			qs := src[o + 16:o + 144]
			y := dst[b * 256:b * 256 + 256]
			is := 0
			for j in 0 ..< 4 {
				sc1, m1 := scale_min_k4(is, scales)
				sc2, m2 := scale_min_k4(is + 1, scales)
				d1 := d * f32(sc1)
				mm1 := dmin * f32(m1)
				d2 := d * f32(sc2)
				mm2 := dmin * f32(m2)
				q := qs[j * 32:j * 32 + 32]
				for l in 0 ..< 32 {
					y[j * 64 + l] = d1 * f32(q[l] & 0xF) - mm1
					y[j * 64 + 32 + l] = d2 * f32(q[l] >> 4) - mm2
				}
				is += 2
			}
		}
	case .Q5_K:
		for b in 0 ..< n / 256 {
			o := b * 176
			d := rd_f16(src, o)
			dmin := rd_f16(src, o + 2)
			scales := src[o + 4:o + 16]
			qh := src[o + 16:o + 48]
			qs := src[o + 48:o + 176]
			y := dst[b * 256:b * 256 + 256]
			is := 0
			u1, u2: u8 = 1, 2
			for j in 0 ..< 4 {
				sc1, m1 := scale_min_k4(is, scales)
				sc2, m2 := scale_min_k4(is + 1, scales)
				d1 := d * f32(sc1)
				mm1 := dmin * f32(m1)
				d2 := d * f32(sc2)
				mm2 := dmin * f32(m2)
				q := qs[j * 32:j * 32 + 32]
				for l in 0 ..< 32 {
					h1: u8 = 16 if (qh[l] & u1) != 0 else 0
					h2: u8 = 16 if (qh[l] & u2) != 0 else 0
					y[j * 64 + l] = d1 * f32((q[l] & 0xF) + h1) - mm1
					y[j * 64 + 32 + l] = d2 * f32((q[l] >> 4) + h2) - mm2
				}
				is += 2
				u1 <<= 2
				u2 <<= 2
			}
		}
	case .Q6_K:
		for b in 0 ..< n / 256 {
			o := b * 210
			d := rd_f16(src, o + 208)
			y := dst[b * 256:b * 256 + 256]
			for half in 0 ..< 2 {
				ql := src[o + half * 64:o + half * 64 + 64]
				qh := src[o + 128 + half * 32:o + 128 + half * 32 + 32]
				sc := src[o + 192 + half * 8:o + 192 + half * 8 + 8]
				for l in 0 ..< 32 {
					is := l / 16
					q1 := int((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32
					q2 := int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32
					q3 := int((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32
					q4 := int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32
					y[half * 128 + l] = d * f32(i8(sc[is])) * f32(q1)
					y[half * 128 + l + 32] = d * f32(i8(sc[is + 2])) * f32(q2)
					y[half * 128 + l + 64] = d * f32(i8(sc[is + 4])) * f32(q3)
					y[half * 128 + l + 96] = d * f32(i8(sc[is + 6])) * f32(q4)
				}
			}
		}
	case:
		fmt.panicf("lfm3 vision: unsupported tensor type %v", type)
	}
}

@(private = "file")
type_supported :: proc(t: core.GGML_Type) -> bool {
	#partial switch t {
	case .F32, .F16, .BF16, .Q8_0, .Q4_0, .Q4_K, .Q5_K, .Q6_K:
		return true
	}
	return false
}

// ───────────────────────────── numeric kernels ─────────────────────────────

@(private = "file")
dot :: #force_inline proc "contextless" (a, b: [^]f32, n: int) -> f32 #no_bounds_check {
	V :: #simd[8]f32
	acc0, acc1, acc2, acc3: V
	i := 0
	for ; i + 32 <= n; i += 32 {
		acc0 += intrinsics.unaligned_load((^V)(&a[i])) * intrinsics.unaligned_load((^V)(&b[i]))
		acc1 += intrinsics.unaligned_load((^V)(&a[i + 8])) * intrinsics.unaligned_load((^V)(&b[i + 8]))
		acc2 += intrinsics.unaligned_load((^V)(&a[i + 16])) * intrinsics.unaligned_load((^V)(&b[i + 16]))
		acc3 += intrinsics.unaligned_load((^V)(&a[i + 24])) * intrinsics.unaligned_load((^V)(&b[i + 24]))
	}
	for ; i + 8 <= n; i += 8 {
		acc0 += intrinsics.unaligned_load((^V)(&a[i])) * intrinsics.unaligned_load((^V)(&b[i]))
	}
	s := simd.reduce_add_ordered((acc0 + acc1) + (acc2 + acc3))
	for ; i < n; i += 1 do s += a[i] * b[i]
	return s
}

@(private = "file")
V8 :: #simd[8]f32

@(private = "file")
fma8 :: #force_inline proc "contextless" (a, b, c: V8) -> V8 {
	when intrinsics.has_target_feature("fma") {
		return simd.fma(a, b, c)
	} else {
		return a * b + c
	}
}

@(private = "file")
ld8 :: #force_inline proc "contextless" (p: [^]f32) -> V8 {
	return intrinsics.unaligned_load((^V8)(p))
}

// 4 weight rows x 2 tokens register-blocked dot products (n % 8 == 0): out[r*2+t]
@(private = "file")
dot4x2 :: #force_inline proc "contextless" (w0, w1, w2, w3, x0, x1: [^]f32, n: int) -> (res: [8]f32) #no_bounds_check {
	a00, a01, a10, a11, a20, a21, a30, a31: V8
	for i := 0; i < n; i += 8 {
		xa := ld8(x0[i:])
		xb := ld8(x1[i:])
		w := ld8(w0[i:])
		a00 = fma8(w, xa, a00)
		a01 = fma8(w, xb, a01)
		w = ld8(w1[i:])
		a10 = fma8(w, xa, a10)
		a11 = fma8(w, xb, a11)
		w = ld8(w2[i:])
		a20 = fma8(w, xa, a20)
		a21 = fma8(w, xb, a21)
		w = ld8(w3[i:])
		a30 = fma8(w, xa, a30)
		a31 = fma8(w, xb, a31)
	}
	res[0] = simd.reduce_add_ordered(a00)
	res[1] = simd.reduce_add_ordered(a01)
	res[2] = simd.reduce_add_ordered(a10)
	res[3] = simd.reduce_add_ordered(a11)
	res[4] = simd.reduce_add_ordered(a20)
	res[5] = simd.reduce_add_ordered(a21)
	res[6] = simd.reduce_add_ordered(a30)
	res[7] = simd.reduce_add_ordered(a31)
	return
}

LIN_TILE :: 32

@(private = "file")
Linear_Ctx :: struct {
	w:     ^Qweight,
	x:     []f32,
	out:   []f32,
	bias:  []f32,
	n_tok: int,
}

@(private = "file")
linear_worker :: proc(ctxp: rawptr, job: ^Par_Job) #no_bounds_check {
	c := (^Linear_Ctx)(ctxp)
	I := c.w.in_dim
	O := c.w.out_dim
	rb := c.w.row_bytes
	buf := make([]f32, LIN_TILE * I)
	defer delete(buf)
	for {
		lo, hi, ok := par_next(job)
		if !ok do break
		cnt := hi - lo
		for r in 0 ..< cnt {
			dequant_row(c.w.type, c.w.data[(lo + r) * rb:(lo + r + 1) * rb], buf[r * I:(r + 1) * I])
		}
		bias := c.bias
		t := 0
		for ; t + 2 <= c.n_tok; t += 2 {
			x0 := raw_data(c.x[t * I:])
			x1 := raw_data(c.x[(t + 1) * I:])
			r := 0
			for ; r + 4 <= cnt; r += 4 {
				res := dot4x2(raw_data(buf[r * I:]), raw_data(buf[(r + 1) * I:]), raw_data(buf[(r + 2) * I:]), raw_data(buf[(r + 3) * I:]), x0, x1, I)
				for k in 0 ..< 4 {
					b: f32 = 0
					if bias != nil do b = bias[lo + r + k]
					c.out[t * O + lo + r + k] = res[k * 2] + b
					c.out[(t + 1) * O + lo + r + k] = res[k * 2 + 1] + b
				}
			}
			for ; r < cnt; r += 1 {
				b: f32 = 0
				if bias != nil do b = bias[lo + r]
				c.out[t * O + lo + r] = dot(raw_data(buf[r * I:]), x0, I) + b
				c.out[(t + 1) * O + lo + r] = dot(raw_data(buf[r * I:]), x1, I) + b
			}
		}
		for ; t < c.n_tok; t += 1 {
			xr := raw_data(c.x[t * I:])
			for r in 0 ..< cnt {
				v := dot(raw_data(buf[r * I:]), xr, I)
				if bias != nil do v += bias[lo + r]
				c.out[t * O + lo + r] = v
			}
		}
	}
}

// out[n_tok][out_dim] = x[n_tok][in_dim] @ W^T (+ bias)
@(private = "file")
linear :: proc(w: ^Qweight, x: []f32, n_tok: int, out: []f32, bias: []f32 = nil) {
	c := Linear_Ctx{w = w, x = x, out = out, bias = bias, n_tok = n_tok}
	parallel_for(w.out_dim, LIN_TILE, &c, linear_worker)
}

@(private = "file")
Rms_Ctx :: struct {
	x, out, w: []f32,
	dim:       int,
	eps:       f32,
}

@(private = "file")
rms_range :: proc(ctxp: rawptr, lo, hi: int) #no_bounds_check {
	c := (^Rms_Ctx)(ctxp)
	d := c.dim
	for t in lo ..< hi {
		xr := c.x[t * d:(t + 1) * d]
		ss: f32 = 0
		for v in xr do ss += v * v
		r := 1.0 / math.sqrt(ss / f32(d) + c.eps)
		o := c.out[t * d:(t + 1) * d]
		for i in 0 ..< d do o[i] = c.w[i] * (xr[i] * r)
	}
}

@(private = "file")
rmsnorm_rows :: proc(x, out, w: []f32, n, dim: int, eps: f32) {
	c := Rms_Ctx{x, out, w, dim, eps}
	parallel_range(n, 16, &c, rms_range)
}

@(private = "file")
Ln_Ctx :: struct {
	x, out, w, b: []f32,
	dim:          int,
	eps:          f32,
}

@(private = "file")
ln_range :: proc(ctxp: rawptr, lo, hi: int) #no_bounds_check {
	c := (^Ln_Ctx)(ctxp)
	d := c.dim
	for t in lo ..< hi {
		xr := c.x[t * d:(t + 1) * d]
		mean: f32 = 0
		for v in xr do mean += v
		mean /= f32(d)
		vr: f32 = 0
		for v in xr do vr += (v - mean) * (v - mean)
		vr /= f32(d)
		r := 1.0 / math.sqrt(vr + c.eps)
		o := c.out[t * d:(t + 1) * d]
		for i in 0 ..< d do o[i] = (xr[i] - mean) * r * c.w[i] + c.b[i]
	}
}

@(private = "file")
layernorm_rows :: proc(x, out, w, b: []f32, n, dim: int, eps: f32) {
	c := Ln_Ctx{x, out, w, b, dim, eps}
	parallel_range(n, 16, &c, ln_range)
}

@(private = "file")
Ew_Ctx :: struct {
	a, b, out: []f32,
}

@(private = "file")
add_range :: proc(ctxp: rawptr, lo, hi: int) #no_bounds_check {
	c := (^Ew_Ctx)(ctxp)
	for i in lo ..< hi do c.out[i] += c.a[i]
}

@(private = "file")
swiglu_range :: proc(ctxp: rawptr, lo, hi: int) #no_bounds_check {
	c := (^Ew_Ctx)(ctxp)
	for i in lo ..< hi {
		g := c.a[i]
		c.out[i] = g / (1 + math.exp(-g)) * c.b[i]
	}
}

@(private = "file")
gelu_range :: proc(ctxp: rawptr, lo, hi: int) #no_bounds_check {
	c := (^Ew_Ctx)(ctxp)
	for i in lo ..< hi {
		x := c.a[i]
		c.out[i] = 0.5 * x * (1 + math.erf(x * 0.70710678118654752440))
	}
}

// ───────────────────────────── layer ops ─────────────────────────────

@(private = "file")
Conv_Ctx :: struct {
	proj:    []f32, // [N][3H]: B | C | x
	gated:   []f32, // [N][H]
	out:     []f32, // [N][H]
	w:       []f32, // [9][H]
	hidden:  int,
	wb:      int, // grid width in 2x2 merge blocks
	grid_h:  int,
}

@(private = "file")
gate_range :: proc(ctxp: rawptr, lo, hi: int) #no_bounds_check {
	c := (^Conv_Ctx)(ctxp)
	H := c.hidden
	for t in lo ..< hi {
		p := c.proj[t * 3 * H:]
		g := c.gated[t * H:]
		for i in 0 ..< H do g[i] = p[i] * p[2 * H + i]
	}
}

// sequence index of the patch at raster position (y, x); sequence order is merge-block major
@(private = "file")
seq_index :: #force_inline proc "contextless" (y, x, wb: int) -> int {
	return (((y >> 1) * wb + (x >> 1)) * 2 + (y & 1)) * 2 + (x & 1)
}

@(private = "file")
dwconv_range :: proc(ctxp: rawptr, lo, hi: int) #no_bounds_check {
	c := (^Conv_Ctx)(ctxp)
	H := c.hidden
	wb := c.wb
	gw := wb * 2
	for s in lo ..< hi {
		blk := s >> 2
		by := blk / wb
		bx := blk % wb
		y := by * 2 + ((s >> 1) & 1)
		x := bx * 2 + (s & 1)
		o := c.out[s * H:(s + 1) * H]
		cc := c.proj[s * 3 * H + H:s * 3 * H + 2 * H] // C branch
		for i in 0 ..< H do o[i] = 0
		for ky in 0 ..< 3 {
			yy := y + ky - 1
			if yy < 0 || yy >= c.grid_h do continue
			for kx in 0 ..< 3 {
				xx := x + kx - 1
				if xx < 0 || xx >= gw do continue
				g := c.gated[seq_index(yy, xx, wb) * H:]
				w := c.w[(ky * 3 + kx) * H:]
				for i in 0 ..< H do o[i] += w[i] * g[i]
			}
		}
		for i in 0 ..< H do o[i] *= cc[i]
	}
}

@(private = "file")
Attn_Ctx :: struct {
	q, k, v, out: []f32,
	n:            int,
	n_heads:      int,
	n_kv:         int,
	hd:           int,
	scale:        f32,
}

@(private = "file")
attn_worker :: proc(ctxp: rawptr, job: ^Par_Job) #no_bounds_check {
	c := (^Attn_Ctx)(ctxp)
	n := c.n
	hd := c.hd
	qdim := c.n_heads * hd
	kvdim := c.n_kv * hd
	rep := c.n_heads / c.n_kv
	scores := make([]f32, n)
	defer delete(scores)
	for {
		lo, hi, ok := par_next(job)
		if !ok do break
		for idx in lo ..< hi {
			h := idx / n
			t := idx % n
			kvh := h / rep
			qv := raw_data(c.q[t * qdim + h * hd:])
			kbase := raw_data(c.k[kvh * hd:])
			mx := min(f32)
			j := 0
			if hd == 64 {
				// 4 keys per pass share the q loads
				q0, q1, q2, q3, q4, q5, q6, q7 := ld8(qv), ld8(qv[8:]), ld8(qv[16:]), ld8(qv[24:]), ld8(qv[32:]), ld8(qv[40:]), ld8(qv[48:]), ld8(qv[56:])
				for ; j + 4 <= n; j += 4 {
					k0 := kbase[j * kvdim:]
					k1 := kbase[(j + 1) * kvdim:]
					k2 := kbase[(j + 2) * kvdim:]
					k3 := kbase[(j + 3) * kvdim:]
					a0 := ld8(k0) * q0
					a1 := ld8(k1) * q0
					a2 := ld8(k2) * q0
					a3 := ld8(k3) * q0
					a0 = fma8(ld8(k0[8:]), q1, a0); a1 = fma8(ld8(k1[8:]), q1, a1); a2 = fma8(ld8(k2[8:]), q1, a2); a3 = fma8(ld8(k3[8:]), q1, a3)
					a0 = fma8(ld8(k0[16:]), q2, a0); a1 = fma8(ld8(k1[16:]), q2, a1); a2 = fma8(ld8(k2[16:]), q2, a2); a3 = fma8(ld8(k3[16:]), q2, a3)
					a0 = fma8(ld8(k0[24:]), q3, a0); a1 = fma8(ld8(k1[24:]), q3, a1); a2 = fma8(ld8(k2[24:]), q3, a2); a3 = fma8(ld8(k3[24:]), q3, a3)
					a0 = fma8(ld8(k0[32:]), q4, a0); a1 = fma8(ld8(k1[32:]), q4, a1); a2 = fma8(ld8(k2[32:]), q4, a2); a3 = fma8(ld8(k3[32:]), q4, a3)
					a0 = fma8(ld8(k0[40:]), q5, a0); a1 = fma8(ld8(k1[40:]), q5, a1); a2 = fma8(ld8(k2[40:]), q5, a2); a3 = fma8(ld8(k3[40:]), q5, a3)
					a0 = fma8(ld8(k0[48:]), q6, a0); a1 = fma8(ld8(k1[48:]), q6, a1); a2 = fma8(ld8(k2[48:]), q6, a2); a3 = fma8(ld8(k3[48:]), q6, a3)
					a0 = fma8(ld8(k0[56:]), q7, a0); a1 = fma8(ld8(k1[56:]), q7, a1); a2 = fma8(ld8(k2[56:]), q7, a2); a3 = fma8(ld8(k3[56:]), q7, a3)
					s0 := simd.reduce_add_ordered(a0) * c.scale
					s1 := simd.reduce_add_ordered(a1) * c.scale
					s2 := simd.reduce_add_ordered(a2) * c.scale
					s3 := simd.reduce_add_ordered(a3) * c.scale
					scores[j] = s0
					scores[j + 1] = s1
					scores[j + 2] = s2
					scores[j + 3] = s3
					mx = max(mx, s0, s1, s2, s3)
				}
			}
			for ; j < n; j += 1 {
				s := dot(qv, kbase[j * kvdim:], hd) * c.scale
				scores[j] = s
				if s > mx do mx = s
			}
			sum: f32 = 0
			for j in 0 ..< n {
				e := math.exp(scores[j] - mx)
				scores[j] = e
				sum += e
			}
			inv := 1.0 / sum
			o := c.out[t * qdim + h * hd:t * qdim + (h + 1) * hd]
			vbase := raw_data(c.v[kvh * hd:])
			if hd == 64 {
				// output row lives in 8 registers while streaming over V
				o0, o1, o2, o3, o4, o5, o6, o7: V8
				for j in 0 ..< n {
					p := V8(scores[j] * inv)
					vj := vbase[j * kvdim:]
					o0 = fma8(ld8(vj), p, o0)
					o1 = fma8(ld8(vj[8:]), p, o1)
					o2 = fma8(ld8(vj[16:]), p, o2)
					o3 = fma8(ld8(vj[24:]), p, o3)
					o4 = fma8(ld8(vj[32:]), p, o4)
					o5 = fma8(ld8(vj[40:]), p, o5)
					o6 = fma8(ld8(vj[48:]), p, o6)
					o7 = fma8(ld8(vj[56:]), p, o7)
				}
				op := raw_data(o)
				intrinsics.unaligned_store((^V8)(op), o0)
				intrinsics.unaligned_store((^V8)(op[8:]), o1)
				intrinsics.unaligned_store((^V8)(op[16:]), o2)
				intrinsics.unaligned_store((^V8)(op[24:]), o3)
				intrinsics.unaligned_store((^V8)(op[32:]), o4)
				intrinsics.unaligned_store((^V8)(op[40:]), o5)
				intrinsics.unaligned_store((^V8)(op[48:]), o6)
				intrinsics.unaligned_store((^V8)(op[56:]), o7)
			} else {
				for i in 0 ..< hd do o[i] = 0
				for j in 0 ..< n {
					p := scores[j] * inv
					for i in 0 ..< hd do o[i] += p * vbase[j * kvdim + i]
				}
			}
		}
	}
}

// per-head RMSNorm (+ axial 2D RoPE) applied in place on [N][heads*hd]
@(private = "file")
Qkn_Ctx :: struct {
	x:      []f32,
	w:      []f32,
	cs, sn: []f32, // [N][32]
	heads:  int,
	hd:     int,
	eps:    f32,
}

@(private = "file")
qk_norm_rope_range :: proc(ctxp: rawptr, lo, hi: int) #no_bounds_check {
	c := (^Qkn_Ctx)(ctxp)
	hd := c.hd
	half := hd / 2
	tmp: [128]f32
	for t in lo ..< hi {
		cs := c.cs[t * half:(t + 1) * half]
		sn := c.sn[t * half:(t + 1) * half]
		for h in 0 ..< c.heads {
			v := c.x[(t * c.heads + h) * hd:(t * c.heads + h + 1) * hd]
			ss: f32 = 0
			for i in 0 ..< hd do ss += v[i] * v[i]
			r := 1.0 / math.sqrt(ss / f32(hd) + c.eps)
			for i in 0 ..< hd do tmp[i] = c.w[i] * (v[i] * r)
			// rotate_half: out[d] = x[d]*cos - x[d+half]*sin ; out[d+half] = x[d+half]*cos + x[d]*sin
			for d in 0 ..< half {
				v[d] = tmp[d] * cs[d] - tmp[d + half] * sn[d]
				v[d + half] = tmp[d + half] * cs[d] + tmp[d] * sn[d]
			}
		}
	}
}

// ───────────────────────────── model loading ─────────────────────────────

@(private = "file")
kv_int :: proc(g: ^core.GGUF_File, key: string, def: int) -> int {
	v, ok := g.kv[key]
	if !ok do return def
	#partial switch x in v {
	case u64: return int(x)
	case i64: return int(x)
	}
	return def
}

@(private = "file")
kv_float :: proc(g: ^core.GGUF_File, key: string, def: f64) -> f64 {
	v, ok := g.kv[key]
	if !ok do return def
	#partial switch x in v {
	case f64: return x
	case u64: return f64(x)
	case i64: return f64(x)
	}
	return def
}

@(private = "file")
find_tensor :: proc(g: ^core.GGUF_File, name: string) -> (t: ^core.GGUF_Tensor, ok: bool) {
	t, ok = &g.tensors[name]
	return
}

@(private = "file")
load_f32 :: proc(g: ^core.GGUF_File, name: string, expect_elems: int) -> (out: []f32, ok: bool) {
	t := find_tensor(g, name) or_return
	if !type_supported(t.type) do return
	n := int(t.dims[0] * t.dims[1] * t.dims[2] * t.dims[3])
	if n != expect_elems {
		fmt.eprintfln("lfm3 vision: tensor %s has %d elems, expected %d", name, n, expect_elems)
		return
	}
	out = make([]f32, n)
	dequant_row(t.type, t.data, out)
	return out, true
}

@(private = "file")
load_qweight :: proc(g: ^core.GGUF_File, name: string, in_dim, out_dim: int) -> (w: Qweight, ok: bool) {
	t := find_tensor(g, name) or_return
	if !type_supported(t.type) {
		fmt.eprintfln("lfm3 vision: tensor %s has unsupported type %v", name, t.type)
		return
	}
	if int(t.dims[0]) != in_dim || int(t.dims[1]) != out_dim {
		fmt.eprintfln("lfm3 vision: tensor %s dims [%d,%d], expected [%d,%d]", name, t.dims[0], t.dims[1], in_dim, out_dim)
		return
	}
	be, bb := core.ggml_block_size(t.type)
	if in_dim % be != 0 do return
	w = Qweight{data = t.data, type = t.type, in_dim = in_dim, out_dim = out_dim, row_bytes = in_dim / be * bb}
	return w, true
}

lfm3_vision_load :: proc(mmproj_path: string) -> (m: Lfm3VisionModel, ok: bool) {
	g, gok := core.gguf_open(mmproj_path)
	if !gok do return
	m.gguf = g
	defer if !ok do lfm3_vision_destroy(&m)
	gg := &m.gguf

	if pt, has := gg.kv["clip.vision.projector_type"]; !has {
		fmt.eprintln("lfm3 vision: no clip.vision.projector_type")
		return
	} else if s, is_s := pt.(string); !is_s || s != "lfm3vl" {
		fmt.eprintfln("lfm3 vision: projector type %v != lfm3vl", pt)
		return
	}

	m.hidden = kv_int(gg, "clip.vision.embedding_length", 1024)
	m.ffn_dim = kv_int(gg, "clip.vision.feed_forward_length", 2560)
	m.n_layers = kv_int(gg, "clip.vision.block_count", 14)
	m.n_heads = kv_int(gg, "clip.vision.attention.head_count", 16)
	m.n_kv_heads = kv_int(gg, "clip.vision.attention.head_count_kv", 8)
	m.head_dim = m.hidden / m.n_heads
	m.patch = kv_int(gg, "clip.vision.patch_size", 16)
	m.merge = kv_int(gg, "clip.vision.spatial_merge_size", 2)
	m.proj_dim = kv_int(gg, "clip.vision.projection_dim", 2048)
	m.eps = f32(kv_float(gg, "clip.vision.attention.layer_norm_epsilon", 1e-5))
	m.proj_eps = 1e-6 // projector_layer_norm_eps in the HF config
	m.rope_theta = 1000000.0 // vision rope_parameters.rope_theta (not stored in the GGUF)
	m.min_pixels = kv_int(gg, "clip.vision.image_min_pixels", 65536)
	m.max_pixels = kv_int(gg, "clip.vision.image_max_pixels", 2097152)
	m.mean = {0.5, 0.5, 0.5}
	m.std = {0.5, 0.5, 0.5}
	if arr, has := gg.kv["clip.vision.image_mean"]; has {
		if a, is_a := arr.([]core.GGUF_Value); is_a && len(a) == 3 {
			for i in 0 ..< 3 do if f, is_f := a[i].(f64); is_f do m.mean[i] = f32(f)
		}
	}
	if arr, has := gg.kv["clip.vision.image_std"]; has {
		if a, is_a := arr.([]core.GGUF_Value); is_a && len(a) == 3 {
			for i in 0 ..< 3 do if f, is_f := a[i].(f64); is_f do m.std[i] = f32(f)
		}
	}
	if m.merge != 2 || m.patch != 16 || m.head_dim != 64 || m.head_dim > 128 || m.n_heads % m.n_kv_heads != 0 {
		fmt.eprintln("lfm3 vision: unsupported geometry")
		return
	}
	H := m.hidden
	F := m.ffn_dim
	P := m.patch

	// patch embedding: two F16 conv kernels [16,16,3,H] = the two temporal slices; for a still
	// image both slices see the same pixels so they collapse to a single summed weight.
	pe_n := H * 3 * P * P
	w0 := load_f32(gg, "v.patch_embd.weight", pe_n) or_return
	w1 := load_f32(gg, "v.patch_embd.weight.1", pe_n) or_return
	for i in 0 ..< pe_n do w0[i] += w1[i]
	delete(w1)
	m.patch_w = w0
	m.embed_norm = load_f32(gg, "v.embedding_norm.weight", H) or_return

	m.layers = make([]Lfm3VisionLayer, m.n_layers)
	kvd := m.n_kv_heads * m.head_dim
	for li in 0 ..< m.n_layers {
		L := &m.layers[li]
		pre := fmt.tprintf("v.blk.%d.", li)
		nm :: proc(pre, s: string) -> string {return fmt.tprintf("%s%s", pre, s)}
		L.ln1 = load_f32(gg, nm(pre, "ln1.weight"), H) or_return
		L.ln2 = load_f32(gg, nm(pre, "ln2.weight"), H) or_return
		L.ffn_gate = load_qweight(gg, nm(pre, "ffn_gate.weight"), H, F) or_return
		L.ffn_up = load_qweight(gg, nm(pre, "ffn_up.weight"), H, F) or_return
		L.ffn_down = load_qweight(gg, nm(pre, "ffn_down.weight"), F, H) or_return
		if _, has := find_tensor(gg, nm(pre, "attn_q.weight")); has {
			L.is_attn = true
			L.wq = load_qweight(gg, nm(pre, "attn_q.weight"), H, H) or_return
			L.wk = load_qweight(gg, nm(pre, "attn_k.weight"), H, kvd) or_return
			L.wv = load_qweight(gg, nm(pre, "attn_v.weight"), H, kvd) or_return
			L.wo = load_qweight(gg, nm(pre, "attn_out.weight"), H, H) or_return
			L.q_norm = load_f32(gg, nm(pre, "attn_q_norm.weight"), m.head_dim) or_return
			L.k_norm = load_f32(gg, nm(pre, "attn_k_norm.weight"), m.head_dim) or_return
		} else {
			L.conv_in = load_qweight(gg, nm(pre, "conv2d_in_proj.weight"), H, 3 * H) or_return
			L.conv_out = load_qweight(gg, nm(pre, "conv2d_out_proj.weight"), H, H) or_return
			sp := load_f32(gg, nm(pre, "conv2d_spatial.weight"), H * 9) or_return
			// GGUF [kw=3,kh=3,1,C] -> flat c*9 + ky*3 + kx ; transpose to [k][c]
			L.conv_spatial = make([]f32, H * 9)
			for c in 0 ..< H do for k in 0 ..< 9 do L.conv_spatial[k * H + c] = sp[c * 9 + k]
			delete(sp)
		}
	}
	m.in_norm_w = load_f32(gg, "mm.input_norm.weight", H) or_return
	m.in_norm_b = load_f32(gg, "mm.input_norm.bias", H) or_return
	m4 := H * m.merge * m.merge
	m.mm0 = load_qweight(gg, "mm.0.weight", m4, m4) or_return
	m.mm0_b = load_f32(gg, "mm.0.bias", m4) or_return
	m.mm2 = load_qweight(gg, "mm.2.weight", m4, m.proj_dim) or_return
	m.mm2_b = load_f32(gg, "mm.2.bias", m.proj_dim) or_return
	m.loaded = true
	return m, true
}

@(private = "file")
free_gguf_value :: proc(v: core.GGUF_Value) {
	if a, ok := v.([]core.GGUF_Value); ok {
		for e in a do free_gguf_value(e)
		delete(a)
	}
}

lfm3_vision_destroy :: proc(m: ^Lfm3VisionModel) {
	delete(m.patch_w)
	delete(m.embed_norm)
	for &L in m.layers {
		delete(L.ln1)
		delete(L.ln2)
		delete(L.conv_spatial)
		delete(L.q_norm)
		delete(L.k_norm)
	}
	delete(m.layers)
	delete(m.in_norm_w)
	delete(m.in_norm_b)
	delete(m.mm0_b)
	delete(m.mm2_b)
	if m.gguf.mapping != nil {
		for _, v in m.gguf.kv do free_gguf_value(v)
		delete(m.gguf.kv)
		delete(m.gguf.tensors)
		core.gguf_close(&m.gguf)
	}
	m^ = {}
}

vision_segments_destroy :: proc(segs: []VisionSegment) {
	// text segments point at static strings; only the slice itself is owned
	delete(segs)
}

// ───────────────────────────── preprocessing ─────────────────────────────

// Python's round(): half to even
@(private = "file")
py_round :: proc(x: f64) -> int {
	f := math.floor(x)
	d := x - f
	if d > 0.5 do return int(f) + 1
	if d < 0.5 do return int(f)
	return int(f) if int(f) % 2 == 0 else int(f) + 1
}

// image_processing_lfm3_vl.smart_resize
lfm3_smart_resize :: proc(height, width, factor, min_pixels, max_pixels: int) -> (h_bar, w_bar: int, ok: bool) {
	if height <= 0 || width <= 0 do return
	if f64(max(height, width)) / f64(min(height, width)) > 200 do return
	h_bar = py_round(f64(height) / f64(factor)) * factor
	w_bar = py_round(f64(width) / f64(factor)) * factor
	if h_bar * w_bar > max_pixels {
		beta := math.sqrt(f64(height * width) / f64(max_pixels))
		h_bar = max(factor, int(math.floor(f64(height) / beta / f64(factor))) * factor)
		w_bar = max(factor, int(math.floor(f64(width) / beta / f64(factor))) * factor)
	} else if h_bar * w_bar < min_pixels {
		beta := math.sqrt(f64(min_pixels) / f64(height * width))
		h_bar = int(math.ceil(f64(height) * beta / f64(factor))) * factor
		w_bar = int(math.ceil(f64(width) * beta / f64(factor))) * factor
	}
	return h_bar, w_bar, true
}

@(private = "file")
Taps :: struct {
	start:  []int,
	count:  []int,
	w:      []f32, // [out][maxk]
	maxk:   int,
}

@(private = "file")
bicubic_filter :: proc(x: f64) -> f64 {
	a := -0.5
	x := abs(x)
	if x < 1.0 do return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
	if x < 2.0 do return (((x - 5.0) * x + 8.0) * x - 4.0) * a
	return 0
}

// PIL / torchvision (antialias=True) separable bicubic coefficients
@(private = "file")
make_taps :: proc(in_size, out_size: int) -> Taps {
	scale := f64(in_size) / f64(out_size)
	fscale := max(scale, 1.0)
	support := 2.0 * fscale
	maxk := int(math.ceil(support)) * 2 + 1
	t := Taps {
		start = make([]int, out_size),
		count = make([]int, out_size),
		w     = make([]f32, out_size * maxk),
		maxk  = maxk,
	}
	tmp := make([]f64, maxk)
	defer delete(tmp)
	for i in 0 ..< out_size {
		center := (f64(i) + 0.5) * scale
		xmin := max(int(center - support + 0.5), 0)
		xmax := min(int(center + support + 0.5), in_size)
		n := xmax - xmin
		sum := 0.0
		for j in 0 ..< n {
			v := bicubic_filter((f64(j + xmin) - center + 0.5) / fscale)
			tmp[j] = v
			sum += v
		}
		for j in 0 ..< n do t.w[i * maxk + j] = f32(tmp[j] / sum)
		t.start[i] = xmin
		t.count[i] = n
	}
	return t
}

@(private = "file")
taps_destroy :: proc(t: ^Taps) {
	delete(t.start)
	delete(t.count)
	delete(t.w)
}

@(private = "file")
to_u8 :: #force_inline proc "contextless" (v: f32) -> u8 {
	r := v + 0.5
	if r < 0 do return 0
	if r > 255 do return 255
	return u8(r)
}

// RGB8 interleaved bicubic resize; horizontal pass then vertical pass, 8-bit intermediate (as PIL / torchvision uint8).
resize_bicubic_rgb :: proc(src: []u8, sw, sh, dw, dh: int) -> []u8 {
	if sw == dw && sh == dh {
		return slice.clone(src)
	}
	tx := make_taps(sw, dw)
	ty := make_taps(sh, dh)
	defer taps_destroy(&tx)
	defer taps_destroy(&ty)
	mid := make([]u8, dw * sh * 3)
	defer delete(mid)
	for y in 0 ..< sh {
		for x in 0 ..< dw {
			s0, s1, s2: f32
			st := tx.start[x]
			for k in 0 ..< tx.count[x] {
				w := tx.w[x * tx.maxk + k]
				p := (y * sw + st + k) * 3
				s0 += w * f32(src[p])
				s1 += w * f32(src[p + 1])
				s2 += w * f32(src[p + 2])
			}
			o := (y * dw + x) * 3
			mid[o] = to_u8(s0)
			mid[o + 1] = to_u8(s1)
			mid[o + 2] = to_u8(s2)
		}
	}
	out := make([]u8, dw * dh * 3)
	for y in 0 ..< dh {
		st := ty.start[y]
		for x in 0 ..< dw {
			s0, s1, s2: f32
			for k in 0 ..< ty.count[y] {
				w := ty.w[y * ty.maxk + k]
				p := ((st + k) * dw + x) * 3
				s0 += w * f32(mid[p])
				s1 += w * f32(mid[p + 1])
				s2 += w * f32(mid[p + 2])
			}
			o := (y * dw + x) * 3
			out[o] = to_u8(s0)
			out[o + 1] = to_u8(s1)
			out[o + 2] = to_u8(s2)
		}
	}
	return out
}

// Resize + normalize + patchify. Returns [grid_h*grid_w][3*patch*patch] in merge-block order,
// each patch flattened as (channel, y, x).
lfm3_vision_preprocess :: proc(m: ^Lfm3VisionModel, rgb: []u8, w, h: int) -> (patches: []f32, grid_h, grid_w: int, ok: bool) {
	P := m.patch
	factor := P * m.merge
	nh, nw := lfm3_smart_resize(h, w, factor, m.min_pixels, m.max_pixels) or_return
	img := resize_bicubic_rgb(rgb, w, h, nw, nh)
	defer delete(img)
	grid_h = nh / P
	grid_w = nw / P
	wb := grid_w / m.merge
	n := grid_h * grid_w
	pd := 3 * P * P
	patches = make([]f32, n * pd)
	rescale := f32(0.00392156862745098)
	for s in 0 ..< n {
		blk := s / 4
		py := (blk / wb) * 2 + ((s >> 1) & 1)
		px := (blk % wb) * 2 + (s & 1)
		dst := patches[s * pd:(s + 1) * pd]
		for c in 0 ..< 3 {
			for y in 0 ..< P {
				row := ((py * P + y) * nw + px * P) * 3 + c
				for x in 0 ..< P {
					v := f32(img[row + x * 3]) * rescale
					dst[c * P * P + y * P + x] = (v - m.mean[c]) / m.std[c]
				}
			}
		}
	}
	return patches, grid_h, grid_w, true
}

// ───────────────────────────── encoder ─────────────────────────────

// set GOJO_VISION_PROF=1 to print a per-stage timing breakdown to stderr
@(private = "file")
prof_lap :: proc(on: bool, sw: ^time.Stopwatch, acc: ^f64) {
	if !on do return
	time.stopwatch_stop(sw)
	acc^ += time.duration_seconds(time.stopwatch_duration(sw^))
	time.stopwatch_reset(sw)
	time.stopwatch_start(sw)
}

// Runs the vision tower + projector on a decoded RGB8 image (w*h*3 bytes).
// Returns [n_tokens][proj_dim] embeddings (caller frees with `delete`).
lfm3_vision_encode_rgb :: proc(m: ^Lfm3VisionModel, rgb: []u8, w, h: int) -> (embeds: []f32, n_tokens: int, ok: bool) {
	if !m.loaded || len(rgb) < w * h * 3 do return
	patches, gh, gw, pok := lfm3_vision_preprocess(m, rgb, w, h)
	if !pok do return
	defer delete(patches)
	N := gh * gw
	H := m.hidden
	F := m.ffn_dim
	hd := m.head_dim
	kvd := m.n_kv_heads * hd
	wb := gw / m.merge

	x := make([]f32, N * H)
	defer delete(x)
	xn := make([]f32, N * H)
	defer delete(xn)
	tmp := make([]f32, N * H)
	defer delete(tmp)
	big := make([]f32, N * max(3 * H, F))
	defer delete(big)
	big2 := make([]f32, N * max(F, H))
	defer delete(big2)

	vbuf := make([]f32, N * kvd)
	defer delete(vbuf)
	prof := os.get_env("GOJO_VISION_PROF", context.temp_allocator) == "1"
	sw: time.Stopwatch
	t_lin, t_attn, t_conv, t_other: f64
	if prof do time.stopwatch_start(&sw)

	// patch embed + embedding norm
	pw := Qweight {
		data      = slice.to_bytes(m.patch_w),
		type      = .F32,
		in_dim    = 3 * m.patch * m.patch,
		out_dim   = H,
		row_bytes = 3 * m.patch * m.patch * 4,
	}
	linear(&pw, patches, N, tmp)
	rmsnorm_rows(tmp, x, m.embed_norm, N, H, m.eps)

	// 2D RoPE tables: cos/sin [N][hd/2]; first quarter = row freqs, second quarter = col freqs
	half := hd / 2
	cs := make([]f32, N * half)
	sn := make([]f32, N * half)
	defer delete(cs)
	defer delete(sn)
	nf := half / 2
	inv := make([]f32, nf)
	defer delete(inv)
	for j in 0 ..< nf do inv[j] = f32(1.0 / math.pow(m.rope_theta, f64(2 * j) / f64(half)))
	for s in 0 ..< N {
		blk := s / 4
		py := (blk / wb) * 2 + ((s >> 1) & 1)
		px := (blk % wb) * 2 + (s & 1)
		for j in 0 ..< nf {
			a := f32(py) * inv[j]
			b := f32(px) * inv[j]
			cs[s * half + j] = math.cos(a)
			sn[s * half + j] = math.sin(a)
			cs[s * half + nf + j] = math.cos(b)
			sn[s * half + nf + j] = math.sin(b)
		}
	}

	for li in 0 ..< m.n_layers {
		L := &m.layers[li]
		rmsnorm_rows(x, xn, L.ln1, N, H, m.eps)
		if L.is_attn {
			q := big[:N * H]
			k := big2[:N * kvd]
			linear(&L.wq, xn, N, q)
			linear(&L.wk, xn, N, k)
			linear(&L.wv, xn, N, vbuf)
			prof_lap(prof, &sw, &t_lin)
			qc := Qkn_Ctx{q, L.q_norm, cs, sn, m.n_heads, hd, m.eps}
			parallel_range(N, 16, &qc, qk_norm_rope_range)
			kc := Qkn_Ctx{k, L.k_norm, cs, sn, m.n_kv_heads, hd, m.eps}
			parallel_range(N, 16, &kc, qk_norm_rope_range)
			prof_lap(prof, &sw, &t_other)
			ao := xn // normed input no longer needed
			ac := Attn_Ctx{q, k, vbuf, ao, N, m.n_heads, m.n_kv_heads, hd, 1.0 / math.sqrt(f32(hd))}
			parallel_for(m.n_heads * N, 8, &ac, attn_worker)
			prof_lap(prof, &sw, &t_attn)
			linear(&L.wo, ao, N, tmp)
			prof_lap(prof, &sw, &t_lin)
		} else {
			proj := big[:N * 3 * H]
			linear(&L.conv_in, xn, N, proj)
			prof_lap(prof, &sw, &t_lin)
			cc := Conv_Ctx {
				proj   = proj,
				gated  = big2[:N * H],
				out    = xn,
				w      = L.conv_spatial,
				hidden = H,
				wb     = wb,
				grid_h = gh,
			}
			parallel_range(N, 16, &cc, gate_range)
			parallel_range(N, 8, &cc, dwconv_range)
			prof_lap(prof, &sw, &t_conv)
			linear(&L.conv_out, xn, N, tmp)
		}
		ec := Ew_Ctx{tmp[:N * H], nil, x}
		parallel_range(N * H, 4096, &ec, add_range)

		// SwiGLU FFN
		rmsnorm_rows(x, xn, L.ln2, N, H, m.eps)
		gbuf := big[:N * F]
		ubuf := big2[:N * F]
		linear(&L.ffn_gate, xn, N, gbuf)
		linear(&L.ffn_up, xn, N, ubuf)
		sc := Ew_Ctx{gbuf, ubuf, gbuf}
		parallel_range(N * F, 4096, &sc, swiglu_range)
		prof_lap(prof, &sw, &t_lin)
		linear(&L.ffn_down, gbuf, N, tmp)
		prof_lap(prof, &sw, &t_lin)
		ec2 := Ew_Ctx{tmp[:N * H], nil, x}
		parallel_range(N * H, 4096, &ec2, add_range)
	}

	// projector: LayerNorm -> concat 2x2 block (4 consecutive tokens) -> Linear, GELU, Linear
	layernorm_rows(x, xn, m.in_norm_w, m.in_norm_b, N, H, m.proj_eps)
	nt := N / (m.merge * m.merge)
	m4 := H * m.merge * m.merge
	h1 := big[:nt * m4]
	linear(&m.mm0, xn, nt, h1, m.mm0_b)
	gc := Ew_Ctx{h1, nil, h1}
	parallel_range(nt * m4, 4096, &gc, gelu_range)
	embeds = make([]f32, nt * m.proj_dim)
	linear(&m.mm2, h1, nt, embeds, m.mm2_b)
	if prof {
		prof_lap(prof, &sw, &t_other)
		fmt.eprintfln("lfm3 vision prof (N=%d): linear %.2fs attn %.2fs dwconv %.2fs other %.2fs", N, t_lin, t_attn, t_conv, t_other)
	}
	return embeds, nt, true
}

// Decodes an image file (PNG/JPEG/BMP/GIF/TGA/PSD/HDR/PIC/PNM via stb_image), encodes it, and
// returns the embeddings plus the prompt segments:
//   "<|vision_start|>", image(N rows), "<|vision_end|>"
// Free with `delete(embeds)` and `vision_segments_destroy(segments)`.
lfm3_vision_encode_bytes :: proc(m: ^Lfm3VisionModel, img_bytes: []u8) -> (embeds: []f32, segments: []VisionSegment, ok: bool) {
	if len(img_bytes) == 0 || len(img_bytes) > int(max(i32)) do return
	x, y, comp: i32
	pix := stbi.load_from_memory(raw_data(img_bytes), i32(len(img_bytes)), &x, &y, &comp, 3)
	if pix == nil {
		fmt.eprintln("lfm3 vision: image decode failed:", stbi.failure_reason())
		return
	}
	defer stbi.image_free(pix)
	rgb := pix[:int(x) * int(y) * 3]
	e, nt, eok := lfm3_vision_encode_rgb(m, rgb, int(x), int(y))
	if !eok do return
	segs := make([]VisionSegment, 3)
	segs[0] = {text = VISION_START_TOKEN}
	segs[1] = {is_image = true, emb_off = 0, emb_len = nt}
	segs[2] = {text = VISION_END_TOKEN}
	return e, segs, true
}

// ───────────────────────────── self test ─────────────────────────────

// Builds a w*h RGB gradient + checkerboard test image.
synthetic_image :: proc(w, h: int) -> []u8 {
	img := make([]u8, w * h * 3)
	for y in 0 ..< h {
		for x in 0 ..< w {
			o := (y * w + x) * 3
			chk := ((x / 16) + (y / 16)) % 2 == 0
			img[o] = u8(x * 255 / max(w - 1, 1))
			img[o + 1] = u8(y * 255 / max(h - 1, 1))
			img[o + 2] = 220 if chk else 30
		}
	}
	return img
}

lfm3_vision_self_test :: proc(mmproj_path: string) -> bool {
	m, ok := lfm3_vision_load(mmproj_path)
	if !ok {
		fmt.eprintln("self-test: load failed")
		return false
	}
	defer lfm3_vision_destroy(&m)

	// 192x128 synthetic image, round-tripped through BMP-free path: raw -> encode_rgb, plus a
	// real decode through stb (PNM, which needs no encoder) for the bytes API.
	w, h := 192, 128
	rgb := synthetic_image(w, h)
	defer delete(rgb)
	pnm := make([dynamic]u8)
	defer delete(pnm)
	header := fmt.tprintf("P6\n%d %d\n255\n", w, h)
	append(&pnm, header)
	append(&pnm, ..rgb)

	embeds, segs, eok := lfm3_vision_encode_bytes(&m, pnm[:])
	if !eok {
		fmt.eprintln("self-test: encode failed")
		return false
	}
	defer delete(embeds)
	defer vision_segments_destroy(segs)

	// 192x128 -> 65536 min pixels already (24576 < 65536) so it is upscaled
	nh, nw, _ := lfm3_smart_resize(h, w, 32, m.min_pixels, m.max_pixels)
	expect := (nh / 16) * (nw / 16) / 4
	if len(segs) != 3 || segs[1].emb_len != expect || len(embeds) != expect * m.proj_dim {
		fmt.eprintfln("self-test: bad shape tokens=%d expect=%d", segs[1].emb_len, expect)
		return false
	}
	nz := 0
	for v in embeds {
		if math.is_nan(v) || math.is_inf(v) {
			fmt.eprintln("self-test: non-finite embedding")
			return false
		}
		if v != 0 do nz += 1
	}
	if nz < len(embeds) / 2 {
		fmt.eprintln("self-test: embeddings mostly zero")
		return false
	}
	return true
}

_ :: mem
