package gojo_models

// Magnitude Elastic quantisation (EQ1..EQ8) for the qwen4exp backend.
//
// GGUF block (256 weights; see ggml/src/lib.rs in the Magnitude engine):
//   [UE4M3 scale 1 B | ceil(10 p / 8) B init states | plane 0 .. p-1, 32 B each (8 LE u32 words, 8 MSB-first 4-bit
//   symbols a word) | EQ6 / EQ8 only: UE4M3 relative scale 1 B | 128 B of 4-bit residual codes]
// The weight of element 4 s + l of packet g (32 weights, s in 0..8) is S * (code + rel * q) with
//   code = sum_k 2^(p-1-k) u_k - 0, u_k = LUT[low10 of the 14-bit window] byte l (sign-swapped by window bit 10 + l)
//   window = ((carry_k << 32 | word(g, k)) >> (28 - 4 s)) & 0x3fff, carry_k = init state k (g = 0) or word(g-1, k) & 0x3ff
//   rel = UE4M3(byte) / 16, q = 2 c - 15 (c the 4-bit residual code, element 2 i in the low nibble of byte i).
// All Elastic weights are stored in the RHT256 basis: every projection reads the input vector rotated by
// R = (1/16) D H_256 per 256-element block (D from RHT256_NEG_MASK), its result is scaled by the per-tensor (or per-expert)
// `<stem>.scale` (F32) and the per-row `<stem>.row_scale` (F16), folded here into one F32 factor per row.
//
// Resident layout (repacked at load, packet-interleaved so one lane reads its 64 weights without a gather):
//   block of 8 + 32 p (+ 128) bytes: u32 h0 = s0 | s1 << 10 | s2 << 20; u32 h1 = scale | rel << 8 | s3 << 16;
//   u32 words[g][k] (g 0..7, k 0..p-1) at 8 + 4 (g p + k); EQ6 / EQ8: 32 u32 of residual after the words.

import "core:fmt"
import core "../core"

// internal type codes the shaders switch on (spec constant TYPE): 64 + planes, + 16 with the residual
QX_T_EQ_BASE :: 64

eq_type_code :: proc(t: core.GGML_Type) -> u32 {
	p := core.elastic_planes(t)
	if p == 0 do return 0
	return u32(QX_T_EQ_BASE + p + (core.elastic_residual(t) ? 16 : 0))
}

qx_is_eq_code :: proc(code: u32) -> bool {return code >= QX_T_EQ_BASE && code < QX_T_EQ_BASE + 32}

// resident bytes of one 256-weight block of internal type `code`
eq_block_bytes :: proc(code: u32) -> int {
	p := int(code & 7)
	return 8 + 32 * p + ((code & 16) != 0 ? 128 : 0)
}

// the LUT lives in the weights buffer right after the IQ grids (4352 words); see qx_load_dense
QX_EQ_LUT_WORD :: 4352

// bytes of `nrows` rows of K weights
eq_rows_bytes :: proc(code: u32, nrows, K: int) -> int {return nrows * (K / 256) * eq_block_bytes(code)}

// Repack nblk GGUF blocks of type t into the resident layout.
eq_repack :: proc(t: core.GGML_Type, src: []u8, dst: []u8, nblk: int) {
	p := core.elastic_planes(t)
	res := core.elastic_residual(t)
	_, sb := core.ggml_block_size(t)
	ib := (10 * p + 7) / 8
	code := eq_type_code(t)
	ob := eq_block_bytes(code)
	for b in 0 ..< nblk {
		s := src[b * sb:][:sb]
		d := dst[b * ob:][:ob]
		st: [4]u32
		for k in 0 ..< p {
			v: u32
			for bit in 0 ..< 10 {
				pos := 10 * k + bit
				v |= u32((s[1 + pos / 8] >> u32(pos % 8)) & 1) << u32(bit)
			}
			st[k] = v
		}
		scale := u32(s[0])
		rel: u32 = res ? u32(s[1 + ib + 32 * p]) : 0
		h0 := st[0] | st[1] << 10 | st[2] << 20
		h1 := scale | rel << 8 | st[3] << 16
		put32 :: proc(d: []u8, o: int, v: u32) {
			d[o] = u8(v); d[o + 1] = u8(v >> 8); d[o + 2] = u8(v >> 16); d[o + 3] = u8(v >> 24)
		}
		put32(d, 0, h0)
		put32(d, 4, h1)
		for g in 0 ..< 8 {
			for k in 0 ..< p {
				copy(d[8 + 4 * (g * p + k):][:4], s[1 + ib + 32 * k + 4 * g:][:4])
			}
		}
		if res do copy(d[8 + 32 * p:][:128], s[1 + ib + 32 * p + 1:][:128])
	}
}

// F32 factor of one tensor row: per-tensor scale (or the scale of the row's expert) * the F16 row scale
eq_f16 :: proc(p: [^]u8, i: int) -> f32 {
	v := u16(p[2 * i]) | u16(p[2 * i + 1]) << 8
	return f32(transmute(f16)v)
}

// the companion tensors of `<stem>.weight`: `<stem>.scale` (F32, [1] or [stack]) and `<stem>.row_scale` (F16, [rows] or
// [rows, stack]); the folded F32 factors, row-major [stack][rows]
eq_factors :: proc(m: ^QxModel, w: ^core.GGUF_Tensor, stack, rows: int) -> []f32 {
	stem := w.name[:len(w.name) - len(".weight")]
	sc, ok1 := qt_find(m, fmt.tprintf("%s.scale", stem))
	rs, ok2 := qt_find(m, fmt.tprintf("%s.row_scale", stem))
	if !ok1 || !ok2 do fmt.panicf("Elastic tensor %s has no %s.scale / %s.row_scale companion", w.name, stem, stem)
	if sc.type != .F32 || rs.type != .F16 do fmt.panicf("%s: companion scales must be F32 / F16", w.name)
	f := make([]f32, stack * rows)
	scp := ([^]f32)(raw_data(sc.data))
	nsc := len(sc.data) / 4
	assert(nsc == 1 || nsc == stack, w.name)
	assert(len(rs.data) / 2 == stack * rows, w.name)
	for e in 0 ..< stack do for r in 0 ..< rows {
		f[e * rows + r] = scp[nsc == 1 ? 0 : e] * eq_f16(raw_data(rs.data), e * rows + r)
	}
	return f
}

// Repack the rows of an expert (nrows x K) from the GGUF blocks of expert `e` of tensor `t` into dst.
eq_pack_expert :: proc(t: ^core.GGUF_Tensor, e, nrows, K: int, dst: []u8) {
	_, sb := core.ggml_block_size(t.type)
	nblk := nrows * K / 256
	eq_repack(t.type, t.data[e * nblk * sb:][:nblk * sb], dst, nblk)
}
