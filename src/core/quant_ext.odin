package gojo_core

// GPTQ (INT4 group-wise) and NanoQuant (sub-1-bit low-rank binary) weights.
//
// Each quantised matrix is ONE GGUF tensor of the private type GPTQ_4 (10200) / NANOQUANT (10201), dims = [K, N]
// (ne0 = K inputs, ne1 = N outputs), whose data is a self-describing little-endian blob:
//
//   u32 header[16]   0 magic  1 version(1)  2 total_bytes  3 K  4 N  5 G (GPTQ) | rank r (NanoQuant)  6 flags
//                    7..11 payload byte offsets (all 16-byte aligned, relative to the blob start)  12..15 reserved
//   GPTQ_4     7 qweight [K/8][N] u32 | 8 qzeros [K/G][N/8] u32 (0 when SYM) | 9 scales [K/G][N] f16 / f32
//              | 10 g_idx [K] i32 (0 unless GIDX)               -- AutoGPTQ / ExLlamaV2 layouts, copied unchanged
//   NANOQUANT  7 V [r][ceil(K/32)] u32 | 8 U [N][ceil(r/32)] u32 | 9 s_pre [K] f32 | 10 s_mid [r] f32 (0 unless MID)
//              | 11 s_post [N] f32                               -- bit j of word w = column 32 w + j, 0 -> +1, 1 -> -1
//
// The blob is uploaded verbatim (generic.odin gen_pk_raw) and read in place by shaders/gptq_mv.comp and
// shaders/nanoquant_mv.comp through a 64-bit device address.

import "core:fmt"
import "core:math"
import vk "vendor:vulkan"

QX_GPTQ_MAGIC :: 0x51545047 // "GPTQ"
QX_NQ_MAGIC   :: 0x54514e4e // "NNQT"

QX_F_GIDX       :: 1 // GPTQ: g_idx present (desc_act)
QX_F_SYM        :: 2 // GPTQ: symmetric, no qzeros, zero point 8
QX_F_SCALES_F32 :: 4 // GPTQ: scales are f32 (else f16)
QX_F_ZP1        :: 8 // GPTQ: stored qzeros are (zero - 1), AutoGPTQ checkpoint_format v1; add 1 on use
QX_F_MID        :: 1 // NanoQuant: s_mid present

QX_Kind :: enum {
	None,
	GPTQ,
	NanoQuant,
}

QX_Info :: struct {
	kind:        QX_Kind,
	K, N:        int,
	group, rank: int, // GPTQ group size | NanoQuant rank
	flags:       u32,
	bytes:       int,
	hdr:         [16]u32,
}

qx_is_ext :: proc(t: GGML_Type) -> bool {return t == .GPTQ_4 || t == .NANOQUANT}

@(private = "file")
qx_hdr :: proc(b: []u8) -> (h: [16]u32, ok: bool) {
	if len(b) < 64 do return
	for i in 0 ..< 16 do h[i] = (cast(^u32)&b[i * 4])^
	return h, true
}

// total size of the blob that starts at b[0] (gguf_open uses this: the tensor has no fixed block size)
qx_blob_bytes :: proc(b: []u8) -> int {
	h, ok := qx_hdr(b)
	if !ok || (h[0] != QX_GPTQ_MAGIC && h[0] != QX_NQ_MAGIC) || h[1] != 1 || int(h[2]) > len(b) {
		fmt.panicf("quant_ext: bad blob header (len %d)", len(b))
	}
	return int(h[2])
}

qx_info :: proc(t: ^GGUF_Tensor) -> (inf: QX_Info, ok: bool) {
	h, hok := qx_hdr(t.data)
	if !hok || h[1] != 1 || int(h[2]) != len(t.data) do return
	inf.hdr = h
	inf.K, inf.N, inf.flags, inf.bytes = int(h[3]), int(h[4]), h[6], int(h[2])
	switch {
	case t.type == .GPTQ_4 && h[0] == QX_GPTQ_MAGIC:
		inf.kind = .GPTQ
		inf.group = int(h[5])
		if inf.K % 8 != 0 || inf.N % 8 != 0 || inf.group < 32 || inf.group % 32 != 0 || inf.K % inf.group != 0 do return
	case t.type == .NANOQUANT && h[0] == QX_NQ_MAGIC:
		inf.kind = .NanoQuant
		inf.rank = int(h[5])
		if inf.rank < 1 || inf.rank > 4096 do return // nanoquant_mv.comp keeps t[] in LDS (T_MAX)
	case: return
	}
	if int(t.dims[0]) != inf.K || int(t.dims[1]) != inf.N do return
	for i in 7 ..< 12 do if h[i] % 16 != 0 || int(h[i]) > inf.bytes do return
	return inf, true
}

// Largest NanoQuant rank among the tensors of a GGUF (0 when none): sizes the [M, r] scratch the two-stage kernel needs.
qx_scan :: proc(g: ^GGUF_File) -> (n_gptq, n_nq, max_rank: int) {
	for _, &t in g.tensors {
		if !qx_is_ext(t.type) do continue
		inf, ok := qx_info(&t)
		if !ok do fmt.panicf("quant_ext: tensor %s has an invalid %v blob", t.name, t.type)
		if inf.kind == .GPTQ do n_gptq += 1
		else {
			n_nq += 1
			max_rank = max(max_rank, inf.rank)
		}
	}
	return
}

// ------------------------------------------------------------------------------------------------ packing

GPTQ_Src :: struct {
	K, N, G: int,
	qweight: []u32, // [K/8][N]
	qzeros:  []u32, // [K/G][N/8]; nil when sym
	scales:  []f32, // [K/G][N] (stored as f16 unless scales_f32)
	gidx:    []i32, // [K] or nil
	sym, scales_f32, zp1: bool,
}

@(private = "file")
put_u32 :: proc(b: []u8, off: int, v: u32) {(cast(^u32)&b[off])^ = v}

@(private = "file")
put_hdr :: proc(b: []u8, magic: u32, K, N, g: int, flags: u32, offs: [5]int) {
	put_u32(b, 0, magic)
	put_u32(b, 4, 1)
	put_u32(b, 8, u32(len(b)))
	put_u32(b, 12, u32(K))
	put_u32(b, 16, u32(N))
	put_u32(b, 20, u32(g))
	put_u32(b, 24, flags)
	for o, i in offs do put_u32(b, 28 + i * 4, u32(o))
}

qx_gptq_pack :: proc(s: GPTQ_Src) -> []u8 {
	assert(s.K % 8 == 0 && s.N % 8 == 0 && s.G % 32 == 0 && s.K % s.G == 0)
	ng := s.K / s.G
	o := 64
	o_qw := o; o = align_up(o + (s.K / 8) * s.N * 4, 16)
	o_qz := 0
	if !s.sym {o_qz = o; o = align_up(o + ng * (s.N / 8) * 4, 16)}
	o_sc := o; o = align_up(o + ng * s.N * (s.scales_f32 ? 4 : 2), 16)
	o_gi := 0
	if s.gidx != nil {o_gi = o; o = align_up(o + s.K * 4, 16)}
	b := make([]u8, o)
	flags: u32
	if s.gidx != nil do flags |= QX_F_GIDX
	if s.sym do flags |= QX_F_SYM
	if s.scales_f32 do flags |= QX_F_SCALES_F32
	if s.zp1 do flags |= QX_F_ZP1
	put_hdr(b, QX_GPTQ_MAGIC, s.K, s.N, s.G, flags, {o_qw, o_qz, o_sc, o_gi, 0})
	copy(b[o_qw:], ([^]u8)(raw_data(s.qweight))[:len(s.qweight) * 4])
	if !s.sym do copy(b[o_qz:], ([^]u8)(raw_data(s.qzeros))[:len(s.qzeros) * 4])
	for v, i in s.scales {
		if s.scales_f32 do (cast(^f32)&b[o_sc + i * 4])^ = v
		else do (cast(^u16)&b[o_sc + i * 2])^ = transmute(u16)f16(v)
	}
	if s.gidx != nil do copy(b[o_gi:], ([^]u8)(raw_data(s.gidx))[:len(s.gidx) * 4])
	return b
}

NQ_Src :: struct {
	K, N, R: int,
	V:       []u32, // [R][ceil(K/32)]
	U:       []u32, // [N][ceil(R/32)]
	pre:     []f32, // [K]
	mid:     []f32, // [R] or nil
	post:    []f32, // [N]
}

qx_nq_pack :: proc(s: NQ_Src) -> []u8 {
	wk, wr := (s.K + 31) / 32, (s.R + 31) / 32
	o := 64
	o_v := o; o = align_up(o + s.R * wk * 4, 16)
	o_u := o; o = align_up(o + s.N * wr * 4, 16)
	o_pre := o; o = align_up(o + s.K * 4, 16)
	o_mid := 0
	if s.mid != nil {o_mid = o; o = align_up(o + s.R * 4, 16)}
	o_post := o; o = align_up(o + s.N * 4, 16)
	b := make([]u8, o)
	put_hdr(b, QX_NQ_MAGIC, s.K, s.N, s.R, s.mid != nil ? QX_F_MID : 0, {o_v, o_u, o_pre, o_mid, o_post})
	copy(b[o_v:], ([^]u8)(raw_data(s.V))[:len(s.V) * 4])
	copy(b[o_u:], ([^]u8)(raw_data(s.U))[:len(s.U) * 4])
	copy(b[o_pre:], ([^]u8)(raw_data(s.pre))[:len(s.pre) * 4])
	if s.mid != nil do copy(b[o_mid:], ([^]u8)(raw_data(s.mid))[:len(s.mid) * 4])
	copy(b[o_post:], ([^]u8)(raw_data(s.post))[:len(s.post) * 4])
	return b
}

// ------------------------------------------------------------------------------------------------ CPU references

@(private = "file")
rd32 :: proc(b: []u8, byte_off, idx: int) -> u32 {return (cast(^u32)&b[byte_off + idx * 4])^}

// w[n, k] of a GPTQ blob, in f32: (q - zero) * scale (the exact arithmetic the shader uses)
qx_gptq_weight :: proc(b: []u8, n, k: int) -> f32 {
	h, _ := qx_hdr(b)
	K, N, G, flags := int(h[3]), int(h[4]), int(h[5]), h[6]
	g := (flags & QX_F_GIDX) != 0 ? int(i32(rd32(b, int(h[10]), k))) : k / G
	q := (rd32(b, int(h[7]), (k / 8) * N + n) >> u32(4 * (k % 8))) & 15
	z: f32 = 8
	if (flags & QX_F_SYM) == 0 {
		z = f32(((rd32(b, int(h[8]), g * (N / 8) + n / 8) >> u32(4 * (n % 8))) & 15) + ((flags & QX_F_ZP1) != 0 ? 1 : 0))
	}
	s: f32
	if (flags & QX_F_SCALES_F32) != 0 {
		s = transmute(f32)rd32(b, int(h[9]), g * N + n)
	} else {
		s = f32(transmute(f16)(cast(^u16)&b[int(h[9]) + (g * N + n) * 2])^)
	}
	return (f32(q) - z) * s
}

// y = scale * W x, accumulated in f64 over the f32 weights (x: [K], y: [N])
qx_gptq_ref_mv :: proc(b: []u8, x, y: []f32, scale: f32 = 1) {
	h, _ := qx_hdr(b)
	K, N := int(h[3]), int(h[4])
	for n in 0 ..< N {
		acc: f64
		for k in 0 ..< K do acc += f64(qx_gptq_weight(b, n, k) * x[k])
		y[n] = f32(acc * f64(scale))
	}
}

// y = scale * s_post (.) U (s_mid (.) V (s_pre (.) x)), f64 accumulation (x: [K], y: [N])
qx_nq_ref_mv :: proc(b: []u8, x, y: []f32, scale: f32 = 1) {
	h, _ := qx_hdr(b)
	K, N, R, flags := int(h[3]), int(h[4]), int(h[5]), h[6]
	wk, wr := (K + 31) / 32, (R + 31) / 32
	xs := make([]f32, K)
	defer delete(xs)
	for k in 0 ..< K do xs[k] = x[k] * transmute(f32)rd32(b, int(h[9]), k)
	t := make([]f32, R)
	defer delete(t)
	for j in 0 ..< R {
		acc: f64
		for k in 0 ..< K {
			bit := (rd32(b, int(h[7]), j * wk + k / 32) >> u32(k % 32)) & 1
			acc += f64(xs[k]) * (1.0 - 2.0 * f64(bit))
		}
		t[j] = f32(acc)
		if (flags & QX_F_MID) != 0 do t[j] *= transmute(f32)rd32(b, int(h[10]), j)
	}
	for n in 0 ..< N {
		acc: f64
		for j in 0 ..< R {
			bit := (rd32(b, int(h[8]), n * wr + j / 32) >> u32(j % 32)) & 1
			acc += f64(t[j]) * (1.0 - 2.0 * f64(bit))
		}
		y[n] = f32(acc * f64(transmute(f32)rd32(b, int(h[11]), n)) * f64(scale))
	}
}

// bits per weight of a NanoQuant matrix: r (K + N) / (K N) for the binary factors alone
qx_nq_bpw :: proc(K, N, R: int) -> f64 {return f64(R) * f64(K + N) / (f64(K) * f64(N))}

_ :: math

// ------------------------------------------------------------------------------------------------ GPU dispatch

// Records y[t] (+)= scale * W x[t] (t < M) for a GPTQ_4 / NANOQUANT blob at device address `addr`, followed by a barrier.
// x_off / y_off / t_off are f32 offsets in the activation buffer (binding 1); t_off needs M * rank floats (NanoQuant only).
QX_KSPLIT_MAX :: 8 // NanoQuant stage-0 K splits: the scratch needs M * rank * QX_KSPLIT_MAX floats

qx_nq_ksplit :: proc(K, rank: u32) -> u32 {
	// aim for >= 256 stage-0 workgroups (the GPU has ~84 CUs), at least 512 k per split
	rows := (rank + 3) / 4
	s := (256 + rows - 1) / rows
	return clamp(min(s, K / 512), 1, QX_KSPLIT_MAX)
}

qx_dbg_stage := -1 // quant-test diagnosis (env GOJO_QX_STAGE=0|1): record only that NanoQuant stage

qx_dispatch :: proc(ctx: ^VkCtx, cb: vk.CommandBuffer, p_gptq, p_nq: Pipeline, type: GGML_Type, addr: u64,
	N, K, rank, x_off, y_off, t_off, M, mode: u32, scale: f32, bias_off: u32 = 0xFFFFFFFF) {
	push := [12]u32{u32(addr), u32(addr >> 32), x_off, y_off, mode, f32w(scale), bias_off, t_off, 0, 0, 0, 1}
	if type == .GPTQ_4 {
		cmd_dispatch(cb, ctx, p_gptq, (N + 31) / 32, M, 1, push[:])
	} else {
		S := qx_nq_ksplit(K, rank)
		push[11] = S
		if qx_dbg_stage != 1 do cmd_dispatch(cb, ctx, p_nq, (rank + 3) / 4, M, S, push[:])
		if qx_dbg_stage < 0 do cmd_barrier(cb)
		push[8] = 1
		if qx_dbg_stage != 0 do cmd_dispatch(cb, ctx, p_nq, (N + 31) / 32, M, 1, push[:])
	}
	cmd_barrier(cb)
}
