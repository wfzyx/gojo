package mm_audio

// LFM3-Omni audio *input* encoder ("lfm3a" projector in mmproj-LFM3-Omni-2B-*.gguf).
//
// Pipeline (mirrors modeling_lfm3_omni.py / feature_extraction_lfm3_omni.py):
//   WAV -> mono 16 kHz f32 -> log-mel (128 x frames)
//       -> Downsampler (3 stride-2 convs; GGUF a.conv1d.{0,2,3,5,6}.* + a.pre_encode.out.*)
//       -> 17-layer LFM2 hybrid encoder (a.blk.N.*): gated short-conv layers + GQA attention
//          layers (QK-RMSNorm, RoPE, causal sliding window of 32) + SwiGLU FFN
//       -> a.post_ln (RMSNorm)  -> projector mm.a.mlp.* (LayerNorm, Linear, GELU, Linear)
//       -> [n_tokens, 2048], one token per 8 mel frames (80 ms).
//
// `a.gen.*` (TTS audio-output head / detokenizer) and `v.*`/`mm.0`/`mm.2` (vision) are ignored.
//
// Weights stay mmapped in their GGUF quantization (F32 / Q4_K / Q6_K here, plus the other
// ggml types in `dequant_into`); rows are dequantized on the fly inside the matmul.

import core "../../core"
import "core:fmt"
import "core:math"
import "core:os"
import "core:strings"
import "core:thread"

// ---------------------------------------------------------------------------------------------
// Constants taken from config.json / processor_config.json
// ---------------------------------------------------------------------------------------------

LFM3_SAMPLE_RATE :: 16000
LFM3_N_FFT :: 400
LFM3_HOP :: 160
LFM3_WIN :: 400
LFM3_N_MELS :: 128
LFM3_LOG_FLOOR :: f32(-12.0)
LFM3_NORM_OFFSET :: f32(4.0)
LFM3_NORM_DIV :: f32(4.0)
LFM3_ENCODER_STRIDE :: 8
LFM3_NORM_EPS :: f32(1e-5) // text_config.norm_eps of the audio encoder
LFM3_ROPE_THETA :: f32(1000000.0)
LFM3_PROJ_LN_EPS :: f32(1e-5) // nn.LayerNorm default (projector_layer_norm_eps is unused by the reference)
LFM3_MAX_IN_DIM :: 4096

// Prompt formatting (processing_lfm3_omni.py / chat_template.jinja):
// each audio clip is `<|vision_start|>` + `<|audio|>` * n_tokens + `<|vision_end|>`.
LFM3_AUDIO_TOKEN :: "<|audio|>" // id 125031
LFM3_AUDIO_START_MARKER :: "<|vision_start|>"
LFM3_AUDIO_END_MARKER :: "<|vision_end|>"
LFM3_AUDIO_TOKEN_ID :: 125031

// ---------------------------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------------------------

Lfm3_Weight :: struct {
	data:    []u8, // mmapped GGUF bytes
	type:    core.GGML_Type,
	in_dim:  int, // ne0 (contiguous)
	out_dim: int, // ne1 (rows)
}

Lfm3_Conv2d :: struct {
	w: []f32, // [cout][cin][kh][kw]
	b: []f32,
}

Lfm3_Layer :: struct {
	is_attn:   bool,
	ln1, ln2:  []f32, // operator_norm / ffn_norm
	// short-conv layer
	conv_dw:   []f32, // [768][3]
	conv_pw1:  Lfm3_Weight, // in_proj  768 -> 2304 (B, C, x)
	conv_pw2:  Lfm3_Weight, // out_proj 768 -> 768
	// attention layer
	attn_q:    Lfm3_Weight,
	attn_k:    Lfm3_Weight,
	attn_v:    Lfm3_Weight,
	attn_out:  Lfm3_Weight,
	q_norm:    []f32, // [96]
	k_norm:    []f32, // [96]
	// SwiGLU
	ffn_gate:  Lfm3_Weight,
	ffn_up:    Lfm3_Weight,
	ffn_down:  Lfm3_Weight,
}

Lfm3AudioModel :: struct {
	gguf:        core.GGUF_File,
	loaded:      bool,
	n_embd:      int, // 768
	n_layer:     int, // 17
	n_head:      int, // 8
	n_head_kv:   int, // 4
	head_dim:    int, // 96
	n_ff:        int, // 1792
	n_mel:       int, // 128
	window:      int, // 32 (sliding attention window, incl. current token)
	proj_dim:    int, // 2048
	conv_ch:     int, // 256
	conv_k:      int, // 3 (short-conv kernel)
	// downsampler: a.conv1d.{0,2,3,5,6}
	conv_in:     Lfm3_Conv2d, // 3x3 s2, 1 -> 256
	conv_mid:    Lfm3_Conv2d, // 3x3 s2 depthwise
	lin_mid:     Lfm3_Conv2d, // 1x1
	conv_end:    Lfm3_Conv2d, // 3x3 s2 depthwise
	lin_end:     Lfm3_Conv2d, // 1x1
	pre_out:     Lfm3_Weight, // a.pre_encode.out.weight 4096 -> 768
	pre_out_b:   []f32,
	layers:      []Lfm3_Layer,
	post_ln:     []f32, // a.post_ln.weight (lfm.embedding_norm, RMSNorm)
	mlp_ln_w:    []f32, // mm.a.mlp.0 LayerNorm
	mlp_ln_b:    []f32,
	mlp1:        Lfm3_Weight, // 768 -> 2048
	mlp1_b:      []f32,
	mlp3:        Lfm3_Weight, // 2048 -> 2048
	mlp3_b:      []f32,
}

@(private = "file")
find_tensor :: proc(g: ^core.GGUF_File, name: string) -> (t: ^core.GGUF_Tensor, ok: bool) {
	p, found := &g.tensors[name]
	if !found {
		fmt.eprintfln("lfm3a: missing tensor %s", name)
		return nil, false
	}
	return p, true
}

@(private = "file")
load_f32 :: proc(g: ^core.GGUF_File, name: string, n: int) -> (out: []f32, ok: bool) {
	t := find_tensor(g, name) or_return
	count := int(t.dims[0] * t.dims[1] * t.dims[2] * t.dims[3])
	if count != n {
		fmt.eprintfln("lfm3a: tensor %s has %d elements, expected %d", name, count, n)
		return
	}
	out = make([]f32, n)
	dequant_into(t.type, t.data, n, out)
	return out, true
}

@(private = "file")
load_weight :: proc(g: ^core.GGUF_File, name: string, in_dim, out_dim: int) -> (w: Lfm3_Weight, ok: bool) {
	t := find_tensor(g, name) or_return
	if int(t.dims[0]) != in_dim || int(t.dims[1]) != out_dim || t.dims[2] != 1 || t.dims[3] != 1 {
		fmt.eprintfln("lfm3a: tensor %s dims (%d,%d,%d,%d), expected (%d,%d)", name, t.dims[0], t.dims[1], t.dims[2], t.dims[3], in_dim, out_dim)
		return
	}
	be, _ := core.ggml_block_size(t.type)
	if in_dim % be != 0 || in_dim > LFM3_MAX_IN_DIM {
		fmt.eprintfln("lfm3a: tensor %s unsupported in_dim %d for type %v", name, in_dim, t.type)
		return
	}
	return Lfm3_Weight{data = t.data, type = t.type, in_dim = in_dim, out_dim = out_dim}, true
}

@(private = "file")
load_conv2d :: proc(g: ^core.GGUF_File, idx, cout, cin, k: int) -> (c: Lfm3_Conv2d, ok: bool) {
	c.w = load_f32(g, fmt.tprintf("a.conv1d.%d.weight", idx), cout * cin * k * k) or_return
	c.b = load_f32(g, fmt.tprintf("a.conv1d.%d.bias", idx), cout) or_return
	return c, true
}

@(private = "file")
kv_int :: proc(g: ^core.GGUF_File, key: string, want: int) -> bool {
	v, found := g.kv[key]
	if !found {
		fmt.eprintfln("lfm3a: missing gguf key %s", key)
		return false
	}
	got := int(core.gv_int(v))
	if got != want {
		fmt.eprintfln("lfm3a: %s = %d, this encoder implements %d", key, got, want)
		return false
	}
	return true
}

lfm3_audio_load :: proc(mmproj_path: string) -> (m: Lfm3AudioModel, ok: bool) {
	g, gok := core.gguf_open(mmproj_path)
	if !gok do return
	m.gguf = g
	defer if !ok do lfm3_audio_destroy(&m)

	if pt, found := m.gguf.kv["clip.audio.projector_type"]; !found || (pt.(string) or_else "") != "lfm3a" {
		fmt.eprintln("lfm3a: clip.audio.projector_type is not lfm3a")
		return
	}
	kv_int(&m.gguf, "clip.audio.embedding_length", 768) or_return
	kv_int(&m.gguf, "clip.audio.block_count", 17) or_return
	kv_int(&m.gguf, "clip.audio.attention.head_count", 8) or_return
	kv_int(&m.gguf, "clip.audio.attention.head_count_kv", 4) or_return
	kv_int(&m.gguf, "clip.audio.feed_forward_length", 1792) or_return
	kv_int(&m.gguf, "clip.audio.num_mel_bins", LFM3_N_MELS) or_return
	kv_int(&m.gguf, "clip.audio.window_size", 32) or_return
	kv_int(&m.gguf, "clip.audio.projection_dim", 2048) or_return
	m.n_embd, m.n_layer, m.n_head, m.n_head_kv = 768, 17, 8, 4
	m.head_dim = m.n_embd / m.n_head
	m.n_ff, m.n_mel, m.window, m.proj_dim, m.conv_ch, m.conv_k = 1792, LFM3_N_MELS, 32, 2048, 256, 3

	g_ := &m.gguf
	m.conv_in = load_conv2d(g_, 0, 256, 1, 3) or_return
	m.conv_mid = load_conv2d(g_, 2, 256, 1, 3) or_return // depthwise: [256][1][3][3]
	m.lin_mid = load_conv2d(g_, 3, 256, 256, 1) or_return
	m.conv_end = load_conv2d(g_, 5, 256, 1, 3) or_return
	m.lin_end = load_conv2d(g_, 6, 256, 256, 1) or_return
	m.pre_out = load_weight(g_, "a.pre_encode.out.weight", 256 * (LFM3_N_MELS / 8), m.n_embd) or_return
	m.pre_out_b = load_f32(g_, "a.pre_encode.out.bias", m.n_embd) or_return

	m.layers = make([]Lfm3_Layer, m.n_layer)
	d, kvd := m.n_embd, m.n_head_kv * m.head_dim
	for i in 0 ..< m.n_layer {
		l := &m.layers[i]
		p := fmt.tprintf("a.blk.%d.", i)
		nm :: proc(p, s: string) -> string {return strings.concatenate({p, s}, context.temp_allocator)}
		_, l.is_attn = &m.gguf.tensors[nm(p, "attn_q.weight")]
		l.ln1 = load_f32(g_, nm(p, "ln1.weight"), d) or_return
		l.ln2 = load_f32(g_, nm(p, "ln2.weight"), d) or_return
		if l.is_attn {
			l.attn_q = load_weight(g_, nm(p, "attn_q.weight"), d, d) or_return
			l.attn_k = load_weight(g_, nm(p, "attn_k.weight"), d, kvd) or_return
			l.attn_v = load_weight(g_, nm(p, "attn_v.weight"), d, kvd) or_return
			l.attn_out = load_weight(g_, nm(p, "attn_out.weight"), d, d) or_return
			l.q_norm = load_f32(g_, nm(p, "attn_q_norm.weight"), m.head_dim) or_return
			l.k_norm = load_f32(g_, nm(p, "attn_k_norm.weight"), m.head_dim) or_return
		} else {
			l.conv_dw = load_f32(g_, nm(p, "conv_dw.weight"), d * m.conv_k) or_return
			l.conv_pw1 = load_weight(g_, nm(p, "conv_pw1.weight"), d, 3 * d) or_return
			l.conv_pw2 = load_weight(g_, nm(p, "conv_pw2.weight"), d, d) or_return
		}
		l.ffn_gate = load_weight(g_, nm(p, "ffn_gate.weight"), d, m.n_ff) or_return
		l.ffn_up = load_weight(g_, nm(p, "ffn_up.weight"), d, m.n_ff) or_return
		l.ffn_down = load_weight(g_, nm(p, "ffn_down.weight"), m.n_ff, d) or_return
		free_all(context.temp_allocator)
	}
	m.post_ln = load_f32(g_, "a.post_ln.weight", d) or_return
	m.mlp_ln_w = load_f32(g_, "mm.a.mlp.0.weight", d) or_return
	m.mlp_ln_b = load_f32(g_, "mm.a.mlp.0.bias", d) or_return
	m.mlp1 = load_weight(g_, "mm.a.mlp.1.weight", d, m.proj_dim) or_return
	m.mlp1_b = load_f32(g_, "mm.a.mlp.1.bias", m.proj_dim) or_return
	m.mlp3 = load_weight(g_, "mm.a.mlp.3.weight", m.proj_dim, m.proj_dim) or_return
	m.mlp3_b = load_f32(g_, "mm.a.mlp.3.bias", m.proj_dim) or_return
	m.loaded = true
	ok = true
	return
}

@(private = "file")
free_gguf_value :: proc(v: core.GGUF_Value) {
	if arr, is_arr := v.([]core.GGUF_Value); is_arr {
		for e in arr do free_gguf_value(e)
		delete(arr)
	}
}

lfm3_audio_destroy :: proc(m: ^Lfm3AudioModel) {
	for c in ([?]Lfm3_Conv2d{m.conv_in, m.conv_mid, m.lin_mid, m.conv_end, m.lin_end}) {
		delete(c.w)
		delete(c.b)
	}
	delete(m.pre_out_b)
	for &l in m.layers {
		delete(l.ln1)
		delete(l.ln2)
		delete(l.conv_dw)
		delete(l.q_norm)
		delete(l.k_norm)
	}
	delete(m.layers)
	delete(m.post_ln)
	delete(m.mlp_ln_w)
	delete(m.mlp_ln_b)
	delete(m.mlp1_b)
	delete(m.mlp3_b)
	if m.gguf.mapping != nil {
		core.gguf_close(&m.gguf)
	}
	for _, v in m.gguf.kv do free_gguf_value(v)
	delete(m.gguf.kv)
	delete(m.gguf.tensors)
	m^ = {}
}

// ---------------------------------------------------------------------------------------------
// Dequantization (ggml reference formulas)
// ---------------------------------------------------------------------------------------------

@(private = "file")
f16_at :: #force_inline proc(b: []u8, i: int) -> f32 {
	return f32(transmute(f16)(u16(b[i]) | u16(b[i + 1]) << 8))
}

@(private = "file")
u32_at :: #force_inline proc(b: []u8, i: int) -> u32 {
	return u32(b[i]) | u32(b[i + 1]) << 8 | u32(b[i + 2]) << 16 | u32(b[i + 3]) << 24
}

@(private = "file")
scale_min_k4 :: #force_inline proc(j: int, q: []u8) -> (sc, mn: u8) {
	if j < 4 {
		return q[j] & 63, q[j + 4] & 63
	}
	return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)
}

// Dequantize `n` contiguous elements (a whole row, n a multiple of the block size) into `out`.
dequant_into :: proc(type: core.GGML_Type, src: []u8, n: int, out: []f32) {
	#partial switch type {
	case .F32:
		for i in 0 ..< n do out[i] = transmute(f32)u32_at(src, i * 4)
	case .F16:
		for i in 0 ..< n do out[i] = f16_at(src, i * 2)
	case .BF16:
		for i in 0 ..< n do out[i] = transmute(f32)(u32(src[i * 2]) << 16 | u32(src[i * 2 + 1]) << 24)
	case .Q8_0:
		for b in 0 ..< n / 32 {
			p := src[b * 34:]
			d := f16_at(p, 0)
			for j in 0 ..< 32 do out[b * 32 + j] = d * f32(i8(p[2 + j]))
		}
	case .Q4_0:
		for b in 0 ..< n / 32 {
			p := src[b * 18:]
			d := f16_at(p, 0)
			for j in 0 ..< 16 {
				out[b * 32 + j] = d * f32(int(p[2 + j] & 0xF) - 8)
				out[b * 32 + j + 16] = d * f32(int(p[2 + j] >> 4) - 8)
			}
		}
	case .Q4_1:
		for b in 0 ..< n / 32 {
			p := src[b * 20:]
			d, mn := f16_at(p, 0), f16_at(p, 2)
			for j in 0 ..< 16 {
				out[b * 32 + j] = d * f32(p[4 + j] & 0xF) + mn
				out[b * 32 + j + 16] = d * f32(p[4 + j] >> 4) + mn
			}
		}
	case .Q5_0:
		for b in 0 ..< n / 32 {
			p := src[b * 22:]
			d := f16_at(p, 0)
			qh := u32_at(p, 2)
			for j in 0 ..< 16 {
				x0 := int(p[6 + j] & 0xF) | int(((qh >> u32(j)) << 4) & 0x10)
				x1 := int(p[6 + j] >> 4) | int((qh >> u32(j + 12)) & 0x10)
				out[b * 32 + j] = d * f32(x0 - 16)
				out[b * 32 + j + 16] = d * f32(x1 - 16)
			}
		}
	case .Q5_1:
		for b in 0 ..< n / 32 {
			p := src[b * 24:]
			d, mn := f16_at(p, 0), f16_at(p, 2)
			qh := u32_at(p, 4)
			for j in 0 ..< 16 {
				x0 := int(p[8 + j] & 0xF) | int(((qh >> u32(j)) << 4) & 0x10)
				x1 := int(p[8 + j] >> 4) | int((qh >> u32(j + 12)) & 0x10)
				out[b * 32 + j] = d * f32(x0) + mn
				out[b * 32 + j + 16] = d * f32(x1) + mn
			}
		}
	case .Q4_K:
		for b in 0 ..< n / 256 {
			p := src[b * 144:]
			d, dmin := f16_at(p, 0), f16_at(p, 2)
			sc := p[4:16]
			qs := p[16:144]
			y := out[b * 256:]
			is := 0
			for j in 0 ..< 4 {
				s1, m1 := scale_min_k4(is, sc)
				s2, m2 := scale_min_k4(is + 1, sc)
				d1, mm1 := d * f32(s1), dmin * f32(m1)
				d2, mm2 := d * f32(s2), dmin * f32(m2)
				q := qs[j * 32:]
				for l in 0 ..< 32 {
					y[j * 64 + l] = d1 * f32(q[l] & 0xF) - mm1
					y[j * 64 + 32 + l] = d2 * f32(q[l] >> 4) - mm2
				}
				is += 2
			}
		}
	case .Q5_K:
		for b in 0 ..< n / 256 {
			p := src[b * 176:]
			d, dmin := f16_at(p, 0), f16_at(p, 2)
			sc := p[4:16]
			qh := p[16:48]
			qs := p[48:176]
			y := out[b * 256:]
			is := 0
			u1, u2 := u8(1), u8(2)
			for j in 0 ..< 4 {
				s1, m1 := scale_min_k4(is, sc)
				s2, m2 := scale_min_k4(is + 1, sc)
				d1, mm1 := d * f32(s1), dmin * f32(m1)
				d2, mm2 := d * f32(s2), dmin * f32(m2)
				q := qs[j * 32:]
				for l in 0 ..< 32 {
					h1 := f32(16) if qh[l] & u1 != 0 else 0
					h2 := f32(16) if qh[l] & u2 != 0 else 0
					y[j * 64 + l] = d1 * (f32(q[l] & 0xF) + h1) - mm1
					y[j * 64 + 32 + l] = d2 * (f32(q[l] >> 4) + h2) - mm2
				}
				is += 2
				u1 <<= 2
				u2 <<= 2
			}
		}
	case .Q6_K:
		for b in 0 ..< n / 256 {
			p := src[b * 210:]
			ql := p[0:128]
			qh := p[128:192]
			sc := p[192:208]
			d := f16_at(p, 208)
			y := out[b * 256:]
			for h in 0 ..< 2 {
				qlh := ql[h * 64:]
				qhh := qh[h * 32:]
				sch := sc[h * 8:]
				yh := y[h * 128:]
				for l in 0 ..< 32 {
					is := l / 16
					q1 := int((qlh[l] & 0xF) | (((qhh[l] >> 0) & 3) << 4)) - 32
					q2 := int((qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4)) - 32
					q3 := int((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32
					q4 := int((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32
					yh[l] = d * f32(i8(sch[is])) * f32(q1)
					yh[l + 32] = d * f32(i8(sch[is + 2])) * f32(q2)
					yh[l + 64] = d * f32(i8(sch[is + 4])) * f32(q3)
					yh[l + 96] = d * f32(i8(sch[is + 6])) * f32(q4)
				}
			}
		}
	case:
		fmt.panicf("lfm3a: unsupported ggml type %v", type)
	}
}

// ---------------------------------------------------------------------------------------------
// Parallel helpers + linear algebra
// ---------------------------------------------------------------------------------------------

@(private = "file")
Par_Job :: struct {
	fn:     proc(ctx: rawptr, lo, hi: int),
	ctx:    rawptr,
	lo, hi: int,
}

@(private = "file")
par_worker :: proc(t: ^thread.Thread) {
	j := (^Par_Job)(t.data)
	j.fn(j.ctx, j.lo, j.hi)
}

// Runs fn over [0,n) split into contiguous chunks on up to ncpu threads (caller runs chunk 0).
@(private = "file")
par_for :: proc(n: int, ctx: rawptr, fn: proc(ctx: rawptr, lo, hi: int), min_chunk := 1) {
	if n <= 0 do return
	nt := min(min(os.get_processor_core_count(), 32), (n + min_chunk - 1) / min_chunk)
	if nt <= 1 {
		fn(ctx, 0, n)
		return
	}
	jobs: [32]Par_Job
	threads: [32]^thread.Thread
	for i in 0 ..< nt {
		jobs[i] = Par_Job{fn, ctx, n * i / nt, n * (i + 1) / nt}
	}
	for i in 1 ..< nt {
		t := thread.create(par_worker)
		t.data = &jobs[i]
		thread.start(t)
		threads[i] = t
	}
	fn(ctx, jobs[0].lo, jobs[0].hi)
	for i in 1 ..< nt {
		thread.join(threads[i])
		thread.destroy(threads[i])
	}
}

@(private = "file")
dot :: #force_inline proc(a, b: []f32, n: int) -> f32 {
	acc: [8]f32
	i := 0
	for ; i + 8 <= n; i += 8 {
		av := (^[8]f32)(&a[i])^
		bv := (^[8]f32)(&b[i])^
		acc += av * bv
	}
	s := ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
	for ; i < n; i += 1 do s += a[i] * b[i]
	return s
}

@(private = "file")
Lin_Ctx :: struct {
	w:    ^Lfm3_Weight,
	x:    []f32, // [T][in]
	out:  []f32, // [T][out]
	bias: []f32,
	T:    int,
}

@(private = "file")
lin_range :: proc(raw: rawptr, lo, hi: int) {
	c := (^Lin_Ctx)(raw)
	in_d, out_d := c.w.in_dim, c.w.out_dim
	be, bb := core.ggml_block_size(c.w.type)
	row_bytes := in_d / be * bb
	buf: [LFM3_MAX_IN_DIM]f32
	for o in lo ..< hi {
		dequant_into(c.w.type, c.w.data[o * row_bytes:(o + 1) * row_bytes], in_d, buf[:])
		bias := c.bias[o] if c.bias != nil else 0
		for t in 0 ..< c.T {
			c.out[t * out_d + o] = dot(buf[:], c.x[t * in_d:], in_d) + bias
		}
	}
}

// out[T][out_dim] = x[T][in_dim] @ W^T (+ bias)
@(private = "file")
linear :: proc(w: ^Lfm3_Weight, x: []f32, T: int, bias: []f32 = nil) -> []f32 {
	out := make([]f32, T * w.out_dim)
	ctx := Lin_Ctx{w, x, out, bias, T}
	par_for(w.out_dim, &ctx, lin_range, 16)
	return out
}

@(private = "file")
rmsnorm_rows :: proc(x: []f32, T, d: int, w: []f32, eps: f32) -> []f32 {
	out := make([]f32, T * d)
	for t in 0 ..< T {
		row := x[t * d:][:d]
		ss: f32
		for v in row do ss += v * v
		inv := 1.0 / math.sqrt(ss / f32(d) + eps)
		for i in 0 ..< d do out[t * d + i] = row[i] * inv * w[i]
	}
	return out
}

@(private = "file")
silu :: #force_inline proc(x: f32) -> f32 {
	return x / (1 + math.exp(-x))
}

// ---------------------------------------------------------------------------------------------
// WAV decoding + resampling
// ---------------------------------------------------------------------------------------------

Lfm3_Resample :: enum {
	Sinc, // Hann-windowed sinc, band-limited when downsampling
	Linear,
}

@(private = "file")
le16 :: #force_inline proc(b: []u8, i: int) -> int {return int(b[i]) | int(b[i + 1]) << 8}
@(private = "file")
le32 :: #force_inline proc(b: []u8, i: int) -> int {return int(b[i]) | int(b[i + 1]) << 8 | int(b[i + 2]) << 16 | int(b[i + 3]) << 24}

// Decodes RIFF/WAVE (PCM 8/16/24/32-bit int, IEEE float 32/64, WAVE_FORMAT_EXTENSIBLE), downmixes to mono
// and resamples to `target_rate`. Returned slice is owned by the caller.
lfm3_audio_decode_wav :: proc(wav: []u8, target_rate := LFM3_SAMPLE_RATE, mode := Lfm3_Resample.Sinc) -> (pcm: []f32, ok: bool) {
	if len(wav) < 12 || string(wav[0:4]) != "RIFF" || string(wav[8:12]) != "WAVE" {
		fmt.eprintln("lfm3a: not a RIFF/WAVE file")
		return
	}
	fmt_tag, channels, rate, bits, block_align := 0, 0, 0, 0, 0
	have_fmt := false
	data: []u8
	pos := 12
	for pos + 8 <= len(wav) {
		id := string(wav[pos:pos + 4])
		sz := le32(wav, pos + 4)
		body := pos + 8
		end := min(body + sz, len(wav)) // tolerate truncated / streamed (size 0xFFFFFFFF) files
		if id == "fmt " && end - body >= 16 {
			fmt_tag = le16(wav, body)
			channels = le16(wav, body + 2)
			rate = le32(wav, body + 4)
			block_align = le16(wav, body + 12)
			bits = le16(wav, body + 14)
			if fmt_tag == 0xFFFE && end - body >= 26 do fmt_tag = le16(wav, body + 24) // extensible: sub-format GUID head
			have_fmt = true
		} else if id == "data" {
			data = wav[body:end]
			break
		}
		pos = body + sz + (sz & 1)
		if sz < 0 do break
	}
	if !have_fmt || data == nil {
		fmt.eprintln("lfm3a: WAV missing fmt or data chunk")
		return
	}
	if channels < 1 || rate < 1 || bits % 8 != 0 || bits < 8 {
		fmt.eprintln("lfm3a: unsupported WAV header")
		return
	}
	bps := bits / 8
	if block_align < bps * channels do block_align = bps * channels
	is_float := fmt_tag == 3
	if !(fmt_tag == 1 || fmt_tag == 3) {
		fmt.eprintfln("lfm3a: unsupported WAV format tag %d", fmt_tag)
		return
	}
	if is_float && !(bits == 32 || bits == 64) || !is_float && !(bits == 8 || bits == 16 || bits == 24 || bits == 32) {
		fmt.eprintfln("lfm3a: unsupported WAV sample format (%d-bit, float=%v)", bits, is_float)
		return
	}
	frames := len(data) / block_align
	mono := make([]f32, frames)
	defer if !ok do delete(mono)
	for f in 0 ..< frames {
		acc: f32
		for c in 0 ..< channels {
			o := f * block_align + c * bps
			v: f32
			switch {
			case is_float && bits == 32: v = transmute(f32)u32(le32(data, o))
			case is_float:
				lo := u64(u32(le32(data, o)))
				hi := u64(u32(le32(data, o + 4)))
				v = f32(transmute(f64)(hi << 32 | lo))
			case bits == 8: v = (f32(data[o]) - 128) / 128
			case bits == 16: v = f32(i16(le16(data, o))) / 32768
			case bits == 24: v = f32(i32(u32(le16(data, o)) << 8 | u32(data[o + 2]) << 24) >> 8) / 8388608
			case: v = f32(i32(u32(le32(data, o)))) / 2147483648
			}
			acc += v
		}
		mono[f] = acc / f32(channels)
	}
	if rate == target_rate {
		return mono, true
	}
	pcm = lfm3_audio_resample(mono, rate, target_rate, mode)
	delete(mono)
	ok = pcm != nil
	return
}

@(private = "file")
Sinc_Ctx :: struct {
	x, out: []f32,
	step:   f64, // input samples per output sample
	cutoff: f64,
}

@(private = "file")
sinc_range :: proc(raw: rawptr, lo, hi: int) {
	c := (^Sinc_Ctx)(raw)
	n := len(c.x)
	zc := 16.0 // zero crossings per side of the (stretched) kernel
	hw := zc / c.cutoff
	for i in lo ..< hi {
		t := f64(i) * c.step
		j0 := int(math.ceil(t - hw))
		j1 := int(math.floor(t + hw))
		acc, wsum: f64
		for j in j0 ..= j1 {
			dx := f64(j) - t
			a := dx * c.cutoff
			s := 1.0 if a == 0 else math.sin(math.PI * a) / (math.PI * a)
			win := 0.5 + 0.5 * math.cos(math.PI * dx / hw)
			w := s * win
			wsum += w
			if j >= 0 && j < n do acc += w * f64(c.x[j])
		}
		c.out[i] = f32(acc / wsum) // normalise => unity DC gain, edges treated as zero-padded
	}
}

// Resamples mono audio from src_rate to dst_rate. Returned slice is owned by the caller.
lfm3_audio_resample :: proc(x: []f32, src_rate, dst_rate: int, mode := Lfm3_Resample.Sinc) -> []f32 {
	if len(x) == 0 || src_rate <= 0 || dst_rate <= 0 do return nil
	n_out := int(u64(len(x)) * u64(dst_rate) / u64(src_rate))
	if n_out < 1 do n_out = 1
	out := make([]f32, n_out)
	step := f64(src_rate) / f64(dst_rate) // input samples per output sample
	n := len(x)
	if mode == .Linear {
		for i in 0 ..< n_out {
			t := f64(i) * step
			i0 := int(t)
			fr := f32(t - f64(i0))
			a := x[min(i0, n - 1)]
			b := x[min(i0 + 1, n - 1)]
			out[i] = a + (b - a) * fr
		}
		return out
	}
	ctx := Sinc_Ctx{x, out, step, min(1.0, f64(dst_rate) / f64(src_rate))} // cutoff: anti-alias when downsampling
	par_for(n_out, &ctx, sinc_range, 1024)
	return out
}

// ---------------------------------------------------------------------------------------------
// Log-mel front end (Lfm3OmniFeatureExtractor)
// ---------------------------------------------------------------------------------------------

@(private = "file")
slaney_hz_to_mel :: proc(f: f64) -> f64 {
	min_log_hz :: 1000.0
	min_log_mel :: 15.0
	logstep := math.ln(f64(6.4)) / 27.0
	if f >= min_log_hz do return min_log_mel + math.ln(f / min_log_hz) / logstep
	return 3.0 * f / 200.0
}

@(private = "file")
slaney_mel_to_hz :: proc(m: f64) -> f64 {
	logstep := math.ln(f64(6.4)) / 27.0
	if m >= 15.0 do return 1000.0 * math.exp(logstep * (m - 15.0))
	return 200.0 * m / 3.0
}

// transformers.audio_utils.mel_filter_bank(201, 128, 0, 8000, 16000, norm="slaney", mel_scale="slaney")
// returned as [n_mels][n_freq] (already transposed for mel @ power).
lfm3_mel_filter_bank :: proc() -> []f32 {
	n_freq :: LFM3_N_FFT / 2 + 1
	mel_lo, mel_hi := slaney_hz_to_mel(0), slaney_hz_to_mel(f64(LFM3_SAMPLE_RATE) / 2)
	filt_f: [LFM3_N_MELS + 2]f64
	for i in 0 ..< LFM3_N_MELS + 2 {
		filt_f[i] = slaney_mel_to_hz(mel_lo + (mel_hi - mel_lo) * f64(i) / f64(LFM3_N_MELS + 1))
	}
	out := make([]f32, LFM3_N_MELS * n_freq)
	for m in 0 ..< LFM3_N_MELS {
		enorm := 2.0 / (filt_f[m + 2] - filt_f[m])
		for k in 0 ..< n_freq {
			fk := f64(LFM3_SAMPLE_RATE / 2) * f64(k) / f64(n_freq - 1)
			down := -(filt_f[m] - fk) / (filt_f[m + 1] - filt_f[m])
			up := (filt_f[m + 2] - fk) / (filt_f[m + 2] - filt_f[m + 1])
			out[m * n_freq + k] = f32(max(0.0, min(down, up)) * enorm)
		}
	}
	return out
}

lfm3_pad_length :: proc(n: int) -> int {
	if n < LFM3_N_FFT do return LFM3_N_FFT
	return n + ((LFM3_HOP - (n - LFM3_N_FFT) % LFM3_HOP) % LFM3_HOP)
}

lfm3_num_frames :: proc(n_samples: int) -> int {
	return 1 + (lfm3_pad_length(n_samples) - LFM3_N_FFT) / LFM3_HOP
}

lfm3_num_tokens :: proc(n_frames: int) -> int {
	return (n_frames + LFM3_ENCODER_STRIDE - 1) / LFM3_ENCODER_STRIDE
}

@(private = "file")
Mel_Ctx :: struct {
	x:     []f32, // padded signal
	win:   []f64,
	cs, sn: []f64,
	power: []f32, // [frames][201]
}

@(private = "file")
mel_power_range :: proc(raw: rawptr, lo, hi: int) {
	c := (^Mel_Ctx)(raw)
	n_freq :: LFM3_N_FFT / 2 + 1
	xw: [LFM3_N_FFT]f64
	for f in lo ..< hi {
		base := f * LFM3_HOP
		for n in 0 ..< LFM3_N_FFT do xw[n] = f64(c.x[base + n]) * c.win[n]
		for k in 0 ..< n_freq {
			re, im: f64
			idx := 0
			for n in 0 ..< LFM3_N_FFT {
				re += xw[n] * c.cs[idx]
				im += xw[n] * c.sn[idx]
				idx += k
				if idx >= LFM3_N_FFT do idx -= LFM3_N_FFT
			}
			c.power[f * n_freq + k] = f32(re * re + im * im)
		}
	}
}

// Log-mel features exactly as Lfm3OmniFeatureExtractor.__call__: zero-pad to whole frames, periodic Hann
// window, un-centered STFT (n_fft 400, hop 160), power spectrum, Slaney mel (128), log10 clamped at -12,
// then (x + 4) / 4. Layout [n_mels][n_frames] (same as HF `input_features[0]`). Caller owns `mel`.
lfm3_audio_log_mel :: proc(pcm: []f32) -> (mel: []f32, n_frames: int) {
	n_freq :: LFM3_N_FFT / 2 + 1
	padded := lfm3_pad_length(len(pcm))
	n_frames = 1 + (padded - LFM3_N_FFT) / LFM3_HOP
	x := make([]f32, padded)
	defer delete(x)
	copy(x, pcm)
	win := make([]f64, LFM3_WIN)
	cs := make([]f64, LFM3_N_FFT)
	sn := make([]f64, LFM3_N_FFT)
	defer {delete(win); delete(cs); delete(sn)}
	for n in 0 ..< LFM3_WIN do win[n] = 0.5 - 0.5 * math.cos(2 * math.PI * f64(n) / f64(LFM3_WIN)) // torch.hann_window (periodic)
	for n in 0 ..< LFM3_N_FFT {
		a := 2 * math.PI * f64(n) / f64(LFM3_N_FFT)
		cs[n] = math.cos(a)
		sn[n] = -math.sin(a)
	}
	power := make([]f32, n_frames * n_freq)
	defer delete(power)
	ctx := Mel_Ctx{x, win, cs, sn, power}
	par_for(n_frames, &ctx, mel_power_range, 8)

	fb := lfm3_mel_filter_bank()
	defer delete(fb)
	mel = make([]f32, LFM3_N_MELS * n_frames)
	for m in 0 ..< LFM3_N_MELS {
		row := fb[m * n_freq:][:n_freq]
		k0, k1 := n_freq, 0
		for k in 0 ..< n_freq do if row[k] != 0 {
			k0 = min(k0, k)
			k1 = max(k1, k + 1)
		}
		for f in 0 ..< n_frames {
			acc: f32
			for k in k0 ..< k1 do acc += row[k] * power[f * n_freq + k]
			v := LFM3_LOG_FLOOR
			if acc > 0 do v = max(math.log10(acc), LFM3_LOG_FLOOR)
			mel[m * n_frames + f] = (v + LFM3_NORM_OFFSET) / LFM3_NORM_DIV
		}
	}
	return
}

// ---------------------------------------------------------------------------------------------
// Downsampler (Lfm3OmniDownsampler): [128 mel, T] -> [ceil(T/8), 768]
// ---------------------------------------------------------------------------------------------

@(private = "file")
Conv_Ctx :: struct {
	c:        ^Lfm3_Conv2d,
	in_, out: []f32, // [C][H][W]
	cin, cout, H, W, Ho, Wo: int,
	kind:     int, // 0 = dense (cin from 1ch), 1 = depthwise 3x3 s2, 2 = 1x1
	act:      bool,
}

@(private = "file")
conv_range :: proc(raw: rawptr, lo, hi: int) {
	c := (^Conv_Ctx)(raw)
	switch c.kind {
	case 0, 1: // 3x3 stride 2 pad 1; kind 0 has cin==1 (fed channel-less), kind 1 is depthwise
		for co in lo ..< hi {
			wk := c.c.w[co * 9:][:9]
			src := c.in_[(0 if c.kind == 0 else co) * c.H * c.W:][:c.H * c.W]
			dst := c.out[co * c.Ho * c.Wo:][:c.Ho * c.Wo]
			b := c.c.b[co]
			for ho in 0 ..< c.Ho {
				for wo in 0 ..< c.Wo {
					s := b
					for kh in 0 ..< 3 {
						h := 2 * ho - 1 + kh
						if h < 0 || h >= c.H do continue
						for kw in 0 ..< 3 {
							w := 2 * wo - 1 + kw
							if w < 0 || w >= c.W do continue
							s += wk[kh * 3 + kw] * src[h * c.W + w]
						}
					}
					dst[ho * c.Wo + wo] = silu(s) if c.act else s
				}
			}
		}
	case 2: // 1x1: out[co][p] = b + sum_ci w[co][ci] * in[ci][p]
		P := c.H * c.W
		for co in lo ..< hi {
			dst := c.out[co * P:][:P]
			for p in 0 ..< P do dst[p] = c.c.b[co]
			for ci in 0 ..< c.cin {
				wv := c.c.w[co * c.cin + ci]
				src := c.in_[ci * P:][:P]
				for p in 0 ..< P do dst[p] += wv * src[p]
			}
			if c.act do for p in 0 ..< P do dst[p] = silu(dst[p])
		}
	}
}

@(private = "file")
run_conv :: proc(c: ^Lfm3_Conv2d, in_: []f32, cin, cout, H, W, kind: int, act: bool) -> (out: []f32, Ho, Wo: int) {
	if kind == 2 {
		Ho, Wo = H, W
	} else {
		Ho, Wo = (H - 1) / 2 + 1, (W - 1) / 2 + 1
	}
	out = make([]f32, cout * Ho * Wo)
	ctx := Conv_Ctx{c, in_, out, cin, cout, H, W, Ho, Wo, kind, act}
	par_for(cout, &ctx, conv_range, 4)
	return
}

@(private = "file")
downsample :: proc(m: ^Lfm3AudioModel, mel: []f32, T: int) -> (out: []f32, n_tok: int) {
	H := m.n_mel
	a, h1, w1 := run_conv(&m.conv_in, mel, 1, m.conv_ch, H, T, 0, true)
	b, h2, w2 := run_conv(&m.conv_mid, a, m.conv_ch, m.conv_ch, h1, w1, 1, false)
	delete(a)
	c, _, _ := run_conv(&m.lin_mid, b, m.conv_ch, m.conv_ch, h2, w2, 2, true)
	delete(b)
	d, h3, w3 := run_conv(&m.conv_end, c, m.conv_ch, m.conv_ch, h2, w2, 1, false)
	delete(c)
	e, _, _ := run_conv(&m.lin_end, d, m.conv_ch, m.conv_ch, h3, w3, 2, true)
	delete(d)
	defer delete(e)
	// flatten(1, 2): feature index = channel * h3 + freq, token = time
	n_tok = w3
	fdim := m.conv_ch * h3
	if fdim != m.pre_out.in_dim {
		fmt.eprintfln("lfm3a: downsampler feature dim %d != pre_encode.out in_dim %d", fdim, m.pre_out.in_dim)
		return nil, 0
	}
	feat := make([]f32, n_tok * fdim)
	defer delete(feat)
	for ch in 0 ..< m.conv_ch {
		for f in 0 ..< h3 {
			for t in 0 ..< n_tok {
				feat[t * fdim + ch * h3 + f] = e[(ch * h3 + f) * w3 + t]
			}
		}
	}
	out = linear(&m.pre_out, feat, n_tok, m.pre_out_b)
	return
}

// ---------------------------------------------------------------------------------------------
// LFM2 encoder layers
// ---------------------------------------------------------------------------------------------

@(private = "file")
Attn_Ctx :: struct {
	q, k, v, out: []f32,
	T, n_head, n_head_kv, hd, window: int,
}

@(private = "file")
attn_range :: proc(raw: rawptr, lo, hi: int) {
	c := (^Attn_Ctx)(raw)
	d, kvd := c.n_head * c.hd, c.n_head_kv * c.hd
	group := c.n_head / c.n_head_kv
	scale := 1.0 / math.sqrt(f32(c.hd))
	scores := make([]f32, c.window)
	defer delete(scores)
	for t in lo ..< hi { // token index
		j0 := max(0, t - c.window + 1) // kv_idx > q_idx - sliding_window
		for h in 0 ..< c.n_head {
			kh := h / group
			q := c.q[t * d + h * c.hd:][:c.hd]
			mx := min(f32)
			for j in j0 ..= t {
				s := dot(q, c.k[j * kvd + kh * c.hd:], c.hd) * scale
				scores[j - j0] = s
				mx = max(mx, s)
			}
			sum: f32
			for j in j0 ..= t {
				e := math.exp(scores[j - j0] - mx)
				scores[j - j0] = e
				sum += e
			}
			o := c.out[t * d + h * c.hd:][:c.hd]
			for i in 0 ..< c.hd do o[i] = 0
			for j in j0 ..= t {
				p := scores[j - j0] / sum
				v := c.v[j * kvd + kh * c.hd:][:c.hd]
				for i in 0 ..< c.hd do o[i] += p * v[i]
			}
		}
	}
}

// Per-head RMSNorm (weight shared across heads) followed by RoPE (rotate_half layout, theta 1e6).
@(private = "file")
head_norm_rope :: proc(x: []f32, T, n_heads, hd: int, w: []f32, rope: bool) {
	half := hd / 2
	for t in 0 ..< T {
		for h in 0 ..< n_heads {
			v := x[(t * n_heads + h) * hd:][:hd]
			ss: f32
			for e in v do ss += e * e
			inv := 1.0 / math.sqrt(ss / f32(hd) + LFM3_NORM_EPS)
			for i in 0 ..< hd do v[i] = v[i] * inv * w[i]
			if rope {
				for i in 0 ..< half {
					freq := math.pow(LFM3_ROPE_THETA, -f32(2 * i) / f32(hd))
					ang := f32(t) * freq
					cs, sn := math.cos(ang), math.sin(ang)
					a, b := v[i], v[i + half]
					v[i] = a * cs - b * sn
					v[i + half] = b * cs + a * sn
				}
			}
		}
	}
}

@(private = "file")
layer_forward :: proc(m: ^Lfm3AudioModel, l: ^Lfm3_Layer, x: []f32, T: int) {
	d := m.n_embd
	n1 := rmsnorm_rows(x, T, d, l.ln1, LFM3_NORM_EPS)
	defer delete(n1)
	op: []f32
	if l.is_attn {
		q := linear(&l.attn_q, n1, T)
		k := linear(&l.attn_k, n1, T)
		v := linear(&l.attn_v, n1, T)
		head_norm_rope(q, T, m.n_head, m.head_dim, l.q_norm, true)
		head_norm_rope(k, T, m.n_head_kv, m.head_dim, l.k_norm, true)
		ao := make([]f32, T * d)
		ctx := Attn_Ctx{q, k, v, ao, T, m.n_head, m.n_head_kv, m.head_dim, m.window}
		par_for(T, &ctx, attn_range, 8)
		delete(q)
		delete(k)
		delete(v)
		op = linear(&l.attn_out, ao, T)
		delete(ao)
	} else {
		bcx := linear(&l.conv_pw1, n1, T) // [T][3d] = (B, C, x)
		bx := make([]f32, T * d)
		for t in 0 ..< T {
			for i in 0 ..< d do bx[t * d + i] = bcx[t * 3 * d + i] * bcx[t * 3 * d + 2 * d + i]
		}
		y := make([]f32, T * d)
		K := m.conv_k
		for t in 0 ..< T {
			for ch in 0 ..< d {
				s: f32
				for kk in 0 ..< K {
					tt := t - (K - 1) + kk // causal depthwise conv, left zero padding K-1
					if tt >= 0 do s += l.conv_dw[ch * K + kk] * bx[tt * d + ch]
				}
				y[t * d + ch] = bcx[t * 3 * d + d + ch] * s // C * conv(B*x)
			}
		}
		delete(bcx)
		delete(bx)
		op = linear(&l.conv_pw2, y, T)
		delete(y)
	}
	for i in 0 ..< T * d do x[i] += op[i]
	delete(op)

	n2 := rmsnorm_rows(x, T, d, l.ln2, LFM3_NORM_EPS)
	g := linear(&l.ffn_gate, n2, T)
	u := linear(&l.ffn_up, n2, T)
	delete(n2)
	for i in 0 ..< len(g) do g[i] = silu(g[i]) * u[i]
	delete(u)
	dn := linear(&l.ffn_down, g, T)
	delete(g)
	for i in 0 ..< T * d do x[i] += dn[i]
	delete(dn)
}

// ---------------------------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------------------------

// Encodes 16 kHz mono f32 PCM (-1..1) into projector embeddings [n_tokens][2048] (row-major).
// n_tokens = ceil(num_mel_frames / 8) where num_mel_frames = 1 + (pad_length(n) - 400) / 160.
// The caller owns `embeds` (allocated with context.allocator).
lfm3_audio_encode_pcm :: proc(m: ^Lfm3AudioModel, pcm_16k: []f32) -> (embeds: []f32, n_tokens: int, ok: bool) {
	if m == nil || !m.loaded || len(pcm_16k) == 0 do return
	mel, n_frames := lfm3_audio_log_mel(pcm_16k)
	defer delete(mel)
	x, T := downsample(m, mel, n_frames)
	if x == nil do return
	defer delete(x)
	d := m.n_embd
	if T != lfm3_num_tokens(n_frames) {
		fmt.eprintfln("lfm3a: internal token count mismatch %d vs %d", T, lfm3_num_tokens(n_frames))
		return
	}
	for &l in m.layers do layer_forward(m, &l, x, T)

	h := rmsnorm_rows(x, T, d, m.post_ln, LFM3_NORM_EPS) // lfm.embedding_norm
	defer delete(h)
	// projector: LayerNorm -> Linear -> GELU -> Linear
	for t in 0 ..< T {
		row := h[t * d:][:d]
		mean: f32
		for v in row do mean += v
		mean /= f32(d)
		var: f32
		for v in row do var += (v - mean) * (v - mean)
		inv := 1.0 / math.sqrt(var / f32(d) + LFM3_PROJ_LN_EPS)
		for i in 0 ..< d do row[i] = (row[i] - mean) * inv * m.mlp_ln_w[i] + m.mlp_ln_b[i]
	}
	a := linear(&m.mlp1, h, T, m.mlp1_b)
	defer delete(a)
	for i in 0 ..< len(a) do a[i] = 0.5 * a[i] * (1 + math.erf(a[i] * (1.0 / math.SQRT_TWO)))
	embeds = linear(&m.mlp3, a, T, m.mlp3_b)
	return embeds, T, true
}

// Decodes a WAV file image (resampling to 16 kHz mono) and encodes it.
lfm3_audio_encode_wav :: proc(m: ^Lfm3AudioModel, wav_bytes: []u8) -> (embeds: []f32, n_tokens: int, ok: bool) {
	pcm := lfm3_audio_decode_wav(wav_bytes, LFM3_SAMPLE_RATE) or_return
	defer delete(pcm)
	return lfm3_audio_encode_pcm(m, pcm)
}

// Builds a 16-bit mono PCM WAV image of a sine wave (test helper). Caller owns the result.
lfm3_audio_make_sine_wav :: proc(freq_hz: f64, seconds: f64, sample_rate := 16000, amp := 0.5, channels := 1) -> []u8 {
	n := int(seconds * f64(sample_rate))
	out := make([]u8, 44 + n * 2 * channels)
	put32 :: proc(b: []u8, o: int, v: int) {
		for i in 0 ..< 4 do b[o + i] = u8((v >> uint(8 * i)) & 0xFF)
	}
	put16 :: proc(b: []u8, o: int, v: int) {
		b[o] = u8(v & 0xFF)
		b[o + 1] = u8((v >> 8) & 0xFF)
	}
	copy(out[0:4], "RIFF")
	put32(out, 4, 36 + n * 2 * channels)
	copy(out[8:12], "WAVE")
	copy(out[12:16], "fmt ")
	put32(out, 16, 16)
	put16(out, 20, 1)
	put16(out, 22, channels)
	put32(out, 24, sample_rate)
	put32(out, 28, sample_rate * 2 * channels)
	put16(out, 32, 2 * channels)
	put16(out, 34, 16)
	copy(out[36:40], "data")
	put32(out, 40, n * 2 * channels)
	for i in 0 ..< n {
		s := i16(math.round(amp * math.sin(2 * math.PI * freq_hz * f64(i) / f64(sample_rate)) * 32767))
		for c in 0 ..< channels do put16(out, 44 + (i * channels + c) * 2, int(u16(transmute(u16)s)))
	}
	return out
}

// Loads the mmproj, encodes a synthetic 1 s 440 Hz tone and validates shape / finiteness.
lfm3_audio_self_test :: proc(mmproj_path: string) -> bool {
	m, ok := lfm3_audio_load(mmproj_path)
	if !ok do return false
	defer lfm3_audio_destroy(&m)
	wav := lfm3_audio_make_sine_wav(440, 1.0)
	defer delete(wav)
	emb, n, eok := lfm3_audio_encode_wav(&m, wav)
	if !eok {
		fmt.eprintln("lfm3a self-test: encode failed")
		return false
	}
	defer delete(emb)
	want := lfm3_num_tokens(lfm3_num_frames(16000))
	if n != want || len(emb) != n * m.proj_dim {
		fmt.eprintfln("lfm3a self-test: shape [%d, %d] (len %d), expected [%d, %d]", n, m.proj_dim, len(emb), want, m.proj_dim)
		return false
	}
	nonzero := false
	for v in emb {
		if math.is_nan(v) || math.is_inf(v) {
			fmt.eprintln("lfm3a self-test: non-finite output")
			return false
		}
		if v != 0 do nonzero = true
	}
	if !nonzero {
		fmt.eprintln("lfm3a self-test: all-zero output")
		return false
	}
	fmt.printfln("lfm3a self-test OK: [%d, %d]", n, m.proj_dim)
	return true
}
