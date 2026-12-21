package pulsar

// Pulsar MT12 — lossless 4-bit weight compression ("sign + magnitude-triple" codec).
//
// Derived from the Glimmer/betelgeuse MT12 reference (scripts/glimmer/g02e/mt_codec.cuh):
//   * every 4-bit weight is split into a SIGN bit and a 3-bit MAGNITUDE, centred on the middle of the nibble range
//   * the 1-bit signs are incompressible and are stored as a raw bitplane (256 bits per 256-weight block)
//   * the 3-bit magnitudes are heavily skewed towards 0, so three consecutive magnitudes form a "triple"
//     (9 bits, 512 symbols) that is coded with a length-limited (<= 12 bit) canonical prefix code. Decoding is a
//     single 4096-entry u16 lookup per triple (8 KiB, fits in shared memory):
//        entry = len | m0<<4 | m1<<8 | m2<<12      (nibble aligned, so unpacking needs no bit shuffling)
//   * 256 weights = 85 triples + 1 tail weight; the tail magnitude is stored raw (3 bits) at the start of the block stream.
//   * block scales/mins (Q4_K: f16 d, f16 dmin, 12 bytes of 6-bit scales/mins) are carried over byte-for-byte.
//
// ---------------------------------------------------------------------------------------------------------------
// NIBBLE <-> (sign, magnitude) mapping  (the exact bijection; this is what makes the codec lossless)
//
//   qr  = unsigned nibble 0..15
//   s   = qr >= 8
//   mag = s ? qr - 8 : 7 - qr                  mag in 0..7, symmetric about 7.5
//   qr  = s ? 8 + mag : 7 - mag                (inverse)
//
//   Signed INT4 (Q4_0 / FQ4_G256-style, v in [-8,7], stored value v = qr - 8):
//        qr = v + 8  =>  s = (v >= 0),  mag = (v >= 0) ? v : -v - 1
//   Q4_K (unsigned nibble q in 0..15, value = d*sc*q - dmin*m):
//        the nibble is used directly as qr (equivalently v = q - 8 in [-8,7]); no shift, no clamping, no bit is lost.
//        q=7,8 -> mag 0;  q=6,9 -> mag 1; ... ; q=0,15 -> mag 7.
//   Because the map is a bijection on 0..15 and every one of the 512 triples owns a code, there is no escape stream:
//   `n_escapes` is always 0.
//   (A per-sub-block zero-point rotation was measured on LFM3-1.7B-Q4_K_M: only -0.05 bit/weight, and it needs
//    float math in the decoder, which would risk GPU/CPU divergence. It is intentionally not used.)
//
// Q4_K logical weight order inside a 256-block (as ggml dequantize_row_q4_K):
//   chunk j=w>>6, r=w&63 : byte = qs[32*j + (r&31)], nibble = r<32 ? low : high ; sub-block (scale/min index) = w>>5
//
// ---------------------------------------------------------------------------------------------------------------
// Stream layout (per tensor)
//   meta     [nb*16]  u8   Q4_K block header (d, dmin, scales[12]) verbatim            (Q4_K only)
//   signs    [nb*8]   u32  bit w of block b = sign of weight w
//   stream   [...]    u32  LSB-first bits. Per block: tail mag (3 bits) then 85 prefix codes. Blocks are grouped in
//                          segments of 32; each segment starts on a u32 boundary.
//   offs     [nb]     u16  bit offset of the block inside its segment (<= 32*1023 < 65536)
//   seg_base [ceil(nb/32)] u32  word index of each segment in `stream`
//   code_len [512]    u8   code length per triple symbol; the canonical code + LUT are rebuilt from this
//
// Cost: signs 1.000 bpw + magnitude stream + index 0.066 bpw + (Q4_K) 0.5 bpw block metadata.

import "base:runtime"
import "core:fmt"
import core "../core"
import vk "vendor:vulkan"

MT12_BLOCK      :: 256
MT12_TRIPLES    :: 85         // 85*3 + 1 tail = 256
MT12_TBITS      :: 12
MT12_LUT_SIZE   :: 1 << MT12_TBITS
MT12_SEG_BLOCKS :: 32
MT12_Q4K_BYTES  :: 144
MT12_Q4K_META   :: 16

MT12_Kind :: enum {
	I4,  // signed int4 nibbles, no block metadata
	Q4K, // ggml Q4_K tensor (rows x cols, cols % 256 == 0)
}

MT12_Tensor :: struct {
	kind:       MT12_Kind,
	rows, cols: int,        // Q4_K: matrix shape. I4: rows = 1, cols = n_weights
	n_weights:  int,        // real weights (I4 may be padded to a 256 multiple internally)
	n_blocks:   int,

	code_len:   [512]u8,    // canonical prefix-code lengths per triple symbol (m0<<6 | m1<<3 | m2)
	meta:       []u8,       // Q4_K block headers, 16 B per block
	signs:      []u32,      // 8 words per block
	stream:     []u32,      // magnitude bitstream (+ zero padding words at the end)
	offs:       []u16,      // per block, relative to its segment (padded to an even count for GPU u32 reads)
	seg_base:   []u32,      // per segment of 32 blocks
	n_escapes:  int,        // always 0: every triple has a code (kept for layout compatibility)

	// stats
	raw_bytes:    int,
	packed_bytes: int,
	bpw:          f64,      // packed bits per weight (everything included)
	raw_bpw:      f64,      // original bits per weight
	payload_bpw:  f64,      // signs + magnitude stream + index only (excl. block metadata): compare with 4.0
}

// ---------------------------------------------------------------------------------------------------------------
// nibble <-> sign/magnitude

@(private)
nib_split :: #force_inline proc "contextless" (qr: u8) -> (s: u8, mag: u8) {
	if qr >= 8 do return 1, qr - 8
	return 0, 7 - qr
}

@(private)
nib_join :: #force_inline proc "contextless" (s: u8, mag: u8) -> u8 {
	return s != 0 ? 8 + mag : 7 - mag
}

// ---------------------------------------------------------------------------------------------------------------
// prefix code construction

// Length-limited (<= 12) Huffman code lengths for the 512 triple symbols. Every symbol gets a code (count >= 1),
// so the code is complete (Kraft sum == 1) and the 4096-entry LUT is fully populated.
@(private)
build_code_lengths :: proc(hist: ^[512]u64, lens: ^[512]u8) {
	cnt: [512]u64
	for i in 0 ..< 512 do cnt[i] = max(hist[i], 1)
	for {
		weight: [1024]u64
		parent: [1024]i32
		alive: [1024]bool
		for i in 0 ..< 512 {
			weight[i] = cnt[i]
			alive[i] = true
		}
		next := 512
		for _ in 0 ..< 511 {
			a, b := -1, -1
			for i in 0 ..< next {
				if !alive[i] do continue
				if a < 0 || weight[i] < weight[a] {
					b = a
					a = i
				} else if b < 0 || weight[i] < weight[b] {
					b = i
				}
			}
			alive[a] = false
			alive[b] = false
			weight[next] = weight[a] + weight[b]
			parent[a] = i32(next)
			parent[b] = i32(next)
			alive[next] = true
			next += 1
		}
		root := next - 1
		maxlen := 0
		for i in 0 ..< 512 {
			d := 0
			for n := i; n != root; n = int(parent[n]) do d += 1
			lens[i] = u8(d)
			maxlen = max(maxlen, d)
		}
		if maxlen <= MT12_TBITS do break
		for i in 0 ..< 512 do cnt[i] = max(cnt[i] >> 1, 1) // flatten and retry
	}
}

// Canonical code from lengths -> LSB-first emission codes and the decode LUT.
@(private)
build_code_tables :: proc(lens: ^[512]u8, code: ^[512]u16, lut: []u16) -> bool {
	assert(len(lut) == MT12_LUT_SIZE)
	for &e in lut do e = 0
	bl_count: [MT12_TBITS + 2]int
	for i in 0 ..< 512 {
		if lens[i] == 0 || lens[i] > MT12_TBITS do return false
		bl_count[lens[i]] += 1
	}
	next_code: [MT12_TBITS + 2]u32
	c: u32 = 0
	for L in 1 ..= MT12_TBITS {
		c = (c + u32(bl_count[L - 1] if L > 1 else 0)) << 1
		next_code[L] = c
	}
	for sym in 0 ..< 512 {
		L := uint(lens[sym])
		v := next_code[L]
		next_code[L] += 1
		if v >= (1 << L) do return false // over-subscribed
		rev: u32 = 0
		for k in 0 ..< L do if v & (1 << k) != 0 do rev |= 1 << (L - 1 - k)
		code[sym] = u16(rev)
		m0, m1, m2 := u16(sym >> 6), u16((sym >> 3) & 7), u16(sym & 7)
		entry := u16(L) | m0 << 4 | m1 << 8 | m2 << 12
		for i := int(rev); i < MT12_LUT_SIZE; i += 1 << L do lut[i] = entry
	}
	for e in lut do if e & 15 == 0 do return false // incomplete code
	return true
}

// Build the decode LUT for a tensor (also used for GPU upload). Caller owns the result.
mt12_build_lut :: proc(t: ^MT12_Tensor, allocator := context.allocator) -> []u16 {
	lut := make([]u16, MT12_LUT_SIZE, allocator)
	code: [512]u16
	ok := build_code_tables(&t.code_len, &code, lut)
	assert(ok, "corrupt MT12 code table")
	return lut
}

// ---------------------------------------------------------------------------------------------------------------
// bit writer / reader (LSB-first)

@(private)
Bit_Writer :: struct {
	words: [dynamic]u32,
	acc:   u64,
	nacc:  uint,
}

@(private)
bw_put :: #force_inline proc(w: ^Bit_Writer, v: u32, n: uint) {
	w.acc |= u64(v) << w.nacc
	w.nacc += n
	if w.nacc >= 32 {
		append(&w.words, u32(w.acc))
		w.acc >>= 32
		w.nacc -= 32
	}
}

@(private)
bw_align :: proc(w: ^Bit_Writer) {
	if w.nacc > 0 do append(&w.words, u32(w.acc))
	w.acc = 0
	w.nacc = 0
}

@(private)
peek_bits :: #force_inline proc "contextless" (stream: []u32, pos: u32) -> u32 {
	w := pos >> 5
	o := pos & 31
	v := u64(stream[w]) | u64(stream[w + 1]) << 32
	return u32(v >> o)
}

// ---------------------------------------------------------------------------------------------------------------
// core codec: qr[] (0..15 per weight, len = n_blocks*256) <-> packed streams

@(private)
pack_nibbles :: proc(t: ^MT12_Tensor, qr: []u8) {
	nb := t.n_blocks
	assert(len(qr) == nb * MT12_BLOCK)

	// pass 1: histogram of triples
	hist: [512]u64
	for b in 0 ..< nb {
		base := b * MT12_BLOCK
		for k in 0 ..< MT12_TRIPLES {
			_, m0 := nib_split(qr[base + 3 * k])
			_, m1 := nib_split(qr[base + 3 * k + 1])
			_, m2 := nib_split(qr[base + 3 * k + 2])
			hist[int(m0) << 6 | int(m1) << 3 | int(m2)] += 1
		}
	}
	build_code_lengths(&hist, &t.code_len)
	code: [512]u16
	lut := make([]u16, MT12_LUT_SIZE, context.temp_allocator)
	ok := build_code_tables(&t.code_len, &code, lut)
	assert(ok)

	// pass 2: emit
	n_seg := (nb + MT12_SEG_BLOCKS - 1) / MT12_SEG_BLOCKS
	t.signs = make([]u32, nb * 8)
	t.seg_base = make([]u32, n_seg)
	offs := make([]u16, (nb + 1) & ~int(1))
	bw := Bit_Writer {
		words = make([dynamic]u32, 0, nb * 24 + 16),
	}
	for b in 0 ..< nb {
		if b % MT12_SEG_BLOCKS == 0 {
			bw_align(&bw)
			t.seg_base[b / MT12_SEG_BLOCKS] = u32(len(bw.words))
		}
		seg_start := int(t.seg_base[b / MT12_SEG_BLOCKS])
		off := (len(bw.words) - seg_start) * 32 + int(bw.nacc)
		assert(off < 65536)
		offs[b] = u16(off)

		base := b * MT12_BLOCK
		mags: [MT12_BLOCK]u8
		for w in 0 ..< MT12_BLOCK {
			s, m := nib_split(qr[base + w])
			mags[w] = m
			if s != 0 do t.signs[b * 8 + w >> 5] |= 1 << uint(w & 31)
		}
		bw_put(&bw, u32(mags[255]), 3)
		for k in 0 ..< MT12_TRIPLES {
			sym := int(mags[3 * k]) << 6 | int(mags[3 * k + 1]) << 3 | int(mags[3 * k + 2])
			bw_put(&bw, u32(code[sym]), uint(t.code_len[sym]))
		}
	}
	bw_align(&bw)
	for _ in 0 ..< 4 do append(&bw.words, 0) // read-ahead padding for the decoders
	t.stream = make([]u32, len(bw.words))
	copy(t.stream, bw.words[:])
	delete(bw.words)
	t.offs = offs
}

@(private)
unpack_nibbles :: proc(t: ^MT12_Tensor, qr: []u8) {
	nb := t.n_blocks
	assert(len(qr) == nb * MT12_BLOCK)
	lut := make([]u16, MT12_LUT_SIZE, context.temp_allocator)
	code: [512]u16
	ok := build_code_tables(&t.code_len, &code, lut)
	assert(ok, "corrupt MT12 code table")
	for b in 0 ..< nb {
		pos := t.seg_base[b / MT12_SEG_BLOCKS] * 32 + u32(t.offs[b])
		base := b * MT12_BLOCK
		tail := u8(peek_bits(t.stream, pos) & 7)
		pos += 3
		sg := t.signs[b * 8:b * 8 + 8]
		for k in 0 ..< MT12_TRIPLES {
			e := lut[peek_bits(t.stream, pos) & (MT12_LUT_SIZE - 1)]
			pos += u32(e & 15)
			for j in 0 ..< 3 {
				w := 3 * k + j
				m := u8((e >> uint(4 + 4 * j)) & 15)
				qr[base + w] = nib_join(u8((sg[w >> 5] >> uint(w & 31)) & 1), m)
			}
		}
		qr[base + 255] = nib_join(u8((sg[7] >> 31) & 1), tail)
	}
}

@(private)
finish_stats :: proc(t: ^MT12_Tensor, raw_bytes: int, raw_bpw: f64) {
	core_bytes := len(t.signs) * 4 + len(t.stream) * 4 + len(t.offs) * 2 + len(t.seg_base) * 4 + len(t.code_len)
	t.raw_bytes = raw_bytes
	t.packed_bytes = core_bytes + len(t.meta)
	t.bpw = f64(t.packed_bytes) * 8 / f64(t.n_weights)
	t.raw_bpw = raw_bpw
	t.payload_bpw = f64(core_bytes) * 8 / f64(t.n_weights)
}

// ---------------------------------------------------------------------------------------------------------------
// signed INT4

// nibbles: one signed 4-bit value per element, each in [-8, 7]. The tail block is zero-padded internally.
mt12_encode_i4 :: proc(nibbles: []i8) -> MT12_Tensor {
	n := len(nibbles)
	t: MT12_Tensor
	t.kind = .I4
	t.rows, t.cols, t.n_weights = 1, n, n
	t.n_blocks = (n + MT12_BLOCK - 1) / MT12_BLOCK
	qr := make([]u8, t.n_blocks * MT12_BLOCK)
	defer delete(qr)
	for i in 0 ..< len(qr) {
		v: i8 = i < n ? nibbles[i] : 0
		assert(v >= -8 && v <= 7, "mt12_encode_i4: value out of int4 range")
		qr[i] = u8(int(v) + 8)
	}
	pack_nibbles(&t, qr)
	finish_stats(&t, (n + 1) / 2, 4.0)
	return t
}

// Returns n_weights signed values in [-8, 7].
mt12_decode_i4 :: proc(t: ^MT12_Tensor) -> []i8 {
	assert(t.kind == .I4)
	qr := make([]u8, t.n_blocks * MT12_BLOCK)
	defer delete(qr)
	unpack_nibbles(t, qr)
	out := make([]i8, t.n_weights)
	for i in 0 ..< t.n_weights do out[i] = i8(int(qr[i]) - 8)
	return out
}

// ---------------------------------------------------------------------------------------------------------------
// Q4_K

@(private)
q4k_nibble :: #force_inline proc "contextless" (qs: []u8, w: int) -> u8 {
	r := w & 63
	b := qs[32 * (w >> 6) + (r & 31)]
	return r < 32 ? b & 15 : b >> 4
}

// raw: rows * (cols/256) ggml block_q4_K (144 B each). Bit-exact lossless.
mt12_encode_q4k :: proc(raw: []u8, rows, cols: int) -> MT12_Tensor {
	assert(cols % MT12_BLOCK == 0 && rows > 0, "Q4_K needs cols % 256 == 0")
	nb := rows * (cols / MT12_BLOCK)
	assert(len(raw) == nb * MT12_Q4K_BYTES, "Q4_K raw size mismatch")
	t: MT12_Tensor
	t.kind = .Q4K
	t.rows, t.cols, t.n_weights, t.n_blocks = rows, cols, rows * cols, nb
	t.meta = make([]u8, nb * MT12_Q4K_META)
	qr := make([]u8, nb * MT12_BLOCK)
	defer delete(qr)
	for b in 0 ..< nb {
		blk := raw[b * MT12_Q4K_BYTES:(b + 1) * MT12_Q4K_BYTES]
		copy(t.meta[b * MT12_Q4K_META:(b + 1) * MT12_Q4K_META], blk[:MT12_Q4K_META])
		qs := blk[MT12_Q4K_META:]
		for w in 0 ..< MT12_BLOCK do qr[b * MT12_BLOCK + w] = q4k_nibble(qs, w)
	}
	pack_nibbles(&t, qr)
	finish_stats(&t, len(raw), 4.5)
	return t
}

// Reconstructs the original ggml Q4_K bytes exactly.
mt12_decode_q4k :: proc(t: ^MT12_Tensor) -> []u8 {
	assert(t.kind == .Q4K)
	nb := t.n_blocks
	qr := make([]u8, nb * MT12_BLOCK)
	defer delete(qr)
	unpack_nibbles(t, qr)
	out := make([]u8, nb * MT12_Q4K_BYTES)
	for b in 0 ..< nb {
		blk := out[b * MT12_Q4K_BYTES:(b + 1) * MT12_Q4K_BYTES]
		copy(blk[:MT12_Q4K_META], t.meta[b * MT12_Q4K_META:(b + 1) * MT12_Q4K_META])
		for j in 0 ..< 4 {
			for l in 0 ..< 32 {
				lo := qr[b * MT12_BLOCK + 64 * j + l]
				hi := qr[b * MT12_BLOCK + 64 * j + 32 + l]
				blk[MT12_Q4K_META + 32 * j + l] = lo | hi << 4
			}
		}
	}
	return out
}

mt12_destroy :: proc(t: ^MT12_Tensor) {
	delete(t.meta)
	delete(t.signs)
	delete(t.stream)
	delete(t.offs)
	delete(t.seg_base)
	t^ = {}
}

// Exact CPU reference matvec on raw ggml Q4_K bytes: y[r] = sum_k dequant(W[r,k]) * x[k] (f64 accumulation).
mt12_cpu_matvec_q4k :: proc(raw: []u8, rows, cols: int, x: []f32, y: []f32) {
	bpr := cols / MT12_BLOCK
	for r in 0 ..< rows {
		acc: f64
		for bi in 0 ..< bpr {
			blk := raw[(r * bpr + bi) * MT12_Q4K_BYTES:][:MT12_Q4K_BYTES]
			d := f64(f16_from_bytes(blk[0:2]))
			dmin := f64(f16_from_bytes(blk[2:4]))
			sc := blk[4:16]
			qs := blk[16:]
			for sb in 0 ..< 8 {
				s, m: u8
				if sb < 4 {
					s = sc[sb] & 63
					m = sc[sb + 4] & 63
				} else {
					s = (sc[sb + 4] & 15) | ((sc[sb - 4] >> 6) << 4)
					m = (sc[sb + 4] >> 4) | ((sc[sb] >> 6) << 4)
				}
				dsc := d * f64(s)
				dmn := dmin * f64(m)
				for i in 0 ..< 32 {
					w := sb * 32 + i
					q := f64(q4k_nibble(qs, w))
					acc += (dsc * q - dmn) * f64(x[bi * MT12_BLOCK + w])
				}
			}
		}
		y[r] = f32(acc)
	}
}

@(private)
f16_from_bytes :: proc "contextless" (b: []u8) -> f16 {
	bits := u16(b[0]) | u16(b[1]) << 8
	return transmute(f16)bits
}

// ---------------------------------------------------------------------------------------------------------------
// GPU: fused reconstruction + matvec

MT12_SPV :: #load("../../build/shaders/pulsar_mt12_mv.spv")

MT12_GPU_ROWS_PER_WG :: 16

MT12_Gpu_Ctx :: struct {
	vkc:    ^core.VkCtx,
	module: vk.ShaderModule,
	layout: vk.PipelineLayout,
	pipe:   vk.Pipeline,
	qpool:  vk.QueryPool,
	cb:     vk.CommandBuffer,
}

// One MT12 tensor resident in VRAM (packed form only; x/y are small host-visible vectors).
MT12_Gpu_Tensor :: struct {
	rows, cols, bpr: int,
	meta, signs, stream, offs, seg, lut: core.Buffer,
	x, y:            core.Buffer,
	vram_bytes:      int, // packed weight bytes resident on the device (excl. x/y)
}

@(private)
Push :: struct {
	meta, signs, stream, offs, seg, lut, x, y: u64,
	rows, bpr:                                 u32,
}
#assert(size_of(Push) == 72)

@(private)
gcheck :: proc(r: vk.Result, loc := #caller_location) {
	if r != .SUCCESS do fmt.panicf("vulkan error %v at %v", r, loc)
}

mt12_gpu_init :: proc(vkc: ^core.VkCtx) -> (g: MT12_Gpu_Ctx) {
	g.vkc = vkc
	smci := vk.ShaderModuleCreateInfo {
		sType    = .SHADER_MODULE_CREATE_INFO,
		codeSize = len(MT12_SPV),
		pCode    = cast(^u32)raw_data(MT12_SPV),
	}
	gcheck(vk.CreateShaderModule(vkc.device, &smci, nil, &g.module))
	pcr := vk.PushConstantRange {
		stageFlags = {.COMPUTE},
		size       = size_of(Push),
	}
	pli := vk.PipelineLayoutCreateInfo {
		sType                  = .PIPELINE_LAYOUT_CREATE_INFO,
		pushConstantRangeCount = 1,
		pPushConstantRanges    = &pcr,
	}
	gcheck(vk.CreatePipelineLayout(vkc.device, &pli, nil, &g.layout))
	cpci := vk.ComputePipelineCreateInfo {
		sType  = .COMPUTE_PIPELINE_CREATE_INFO,
		stage  = {sType = .PIPELINE_SHADER_STAGE_CREATE_INFO, stage = {.COMPUTE}, module = g.module, pName = "main"},
		layout = g.layout,
	}
	gcheck(vk.CreateComputePipelines(vkc.device, 0, 1, &cpci, nil, &g.pipe))
	qpi := vk.QueryPoolCreateInfo {
		sType      = .QUERY_POOL_CREATE_INFO,
		queryType  = .TIMESTAMP,
		queryCount = 2,
	}
	gcheck(vk.CreateQueryPool(vkc.device, &qpi, nil, &g.qpool))
	g.cb = core.cmd_alloc(vkc)
	return
}

@(private)
upload_bytes :: proc(g: ^MT12_Gpu_Ctx, dst: ^core.Buffer, src: rawptr, n: int) {
	vkc := g.vkc
	dst^ = core.buffer_create(vkc, n, .Device, bda = true)
	stg := core.buffer_create(vkc, n, .Host)
	defer core.buffer_destroy(vkc, &stg)
	runtime.mem_copy(stg.mapped, src, n)
	bi := vk.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
		flags = {.ONE_TIME_SUBMIT},
	}
	vk.ResetCommandBuffer(g.cb, {})
	gcheck(vk.BeginCommandBuffer(g.cb, &bi))
	cp := vk.BufferCopy {
		size = vk.DeviceSize(n),
	}
	vk.CmdCopyBuffer(g.cb, stg.buf, dst.buf, 1, &cp)
	gcheck(vk.EndCommandBuffer(g.cb))
	core.submit_wait(vkc, g.cb)
}

// Upload the packed MT12 form of a Q4_K tensor to VRAM. No decompressed copy is ever created.
mt12_gpu_upload :: proc(g: ^MT12_Gpu_Ctx, t: ^MT12_Tensor) -> (gt: MT12_Gpu_Tensor) {
	assert(t.kind == .Q4K, "GPU path supports Q4_K tensors")
	gt.rows, gt.cols, gt.bpr = t.rows, t.cols, t.cols / MT12_BLOCK
	upload_bytes(g, &gt.meta, raw_data(t.meta), len(t.meta))
	upload_bytes(g, &gt.signs, raw_data(t.signs), len(t.signs) * 4)
	upload_bytes(g, &gt.stream, raw_data(t.stream), len(t.stream) * 4)
	upload_bytes(g, &gt.offs, raw_data(t.offs), len(t.offs) * 2)
	upload_bytes(g, &gt.seg, raw_data(t.seg_base), len(t.seg_base) * 4)
	lut := mt12_build_lut(t, context.temp_allocator)
	upload_bytes(g, &gt.lut, raw_data(lut), len(lut) * 2)
	gt.x = core.buffer_create(g.vkc, t.cols * 4, .Host, bda = true)
	gt.y = core.buffer_create(g.vkc, t.rows * 4, .Host, bda = true)
	gt.vram_bytes = len(t.meta) + len(t.signs) * 4 + len(t.stream) * 4 + len(t.offs) * 2 + len(t.seg_base) * 4 + len(lut) * 2
	return
}

// y = W x on the GPU straight from the packed buffers. Returns the average kernel time in ms (timestamp
// queries; `iters` back-to-back dispatches after one warm-up).
mt12_gpu_matvec :: proc(g: ^MT12_Gpu_Ctx, gt: ^MT12_Gpu_Tensor, x: []f32, y: []f32, iters := 1) -> f64 {
	vkc := g.vkc
	assert(len(x) == gt.cols && len(y) == gt.rows && iters >= 1)
	runtime.mem_copy(gt.x.mapped, raw_data(x), len(x) * 4)
	pc := Push {
		meta   = core.buffer_address(vkc, gt.meta),
		signs  = core.buffer_address(vkc, gt.signs),
		stream = core.buffer_address(vkc, gt.stream),
		offs   = core.buffer_address(vkc, gt.offs),
		seg    = core.buffer_address(vkc, gt.seg),
		lut    = core.buffer_address(vkc, gt.lut),
		x      = core.buffer_address(vkc, gt.x),
		y      = core.buffer_address(vkc, gt.y),
		rows   = u32(gt.rows),
		bpr    = u32(gt.bpr),
	}
	groups := u32((gt.rows + MT12_GPU_ROWS_PER_WG - 1) / MT12_GPU_ROWS_PER_WG)

	record :: proc(g: ^MT12_Gpu_Ctx, pc: ^Push, groups: u32, n: int) {
		bi := vk.CommandBufferBeginInfo {
			sType = .COMMAND_BUFFER_BEGIN_INFO,
			flags = {.ONE_TIME_SUBMIT},
		}
		vk.ResetCommandBuffer(g.cb, {})
		gcheck(vk.BeginCommandBuffer(g.cb, &bi))
		vk.CmdResetQueryPool(g.cb, g.qpool, 0, 2)
		vk.CmdBindPipeline(g.cb, .COMPUTE, g.pipe)
		vk.CmdPushConstants(g.cb, g.layout, {.COMPUTE}, 0, size_of(Push), pc)
		vk.CmdWriteTimestamp(g.cb, {.TOP_OF_PIPE}, g.qpool, 0)
		for _ in 0 ..< n {
			vk.CmdDispatch(g.cb, groups, 1, 1)
			core.cmd_barrier(g.cb)
		}
		vk.CmdWriteTimestamp(g.cb, {.BOTTOM_OF_PIPE}, g.qpool, 1)
		gcheck(vk.EndCommandBuffer(g.cb))
		core.submit_wait(g.vkc, g.cb)
	}
	record(g, &pc, groups, 1) // warm-up (pipeline / cache)
	record(g, &pc, groups, iters)

	ts: [2]u64
	gcheck(vk.GetQueryPoolResults(vkc.device, g.qpool, 0, 2, size_of(ts), &ts[0], 8, {._64, .WAIT}))
	runtime.mem_copy(raw_data(y), gt.y.mapped, len(y) * 4)
	return f64(ts[1] - ts[0]) * vkc.timestamp_ns / 1e6 / f64(iters)
}

// Records y = W x for M tokens into an existing command buffer (one fused kernel dispatch per token + a barrier).
// x_addr / y_addr are device addresses of contiguous f32 rows ([M, cols] / [M, rows]); x must be 16-byte aligned.
mt12_gpu_record :: proc(g: ^MT12_Gpu_Ctx, cb: vk.CommandBuffer, gt: ^MT12_Gpu_Tensor, x_addr, y_addr: u64, M: u32) {
	vkc := g.vkc
	pc := Push {
		meta   = core.buffer_address(vkc, gt.meta),
		signs  = core.buffer_address(vkc, gt.signs),
		stream = core.buffer_address(vkc, gt.stream),
		offs   = core.buffer_address(vkc, gt.offs),
		seg    = core.buffer_address(vkc, gt.seg),
		lut    = core.buffer_address(vkc, gt.lut),
		rows   = u32(gt.rows),
		bpr    = u32(gt.bpr),
	}
	groups := u32((gt.rows + MT12_GPU_ROWS_PER_WG - 1) / MT12_GPU_ROWS_PER_WG)
	vk.CmdBindPipeline(cb, .COMPUTE, g.pipe)
	for t in 0 ..< M {
		pc.x = x_addr + u64(t) * u64(gt.cols) * 4
		pc.y = y_addr + u64(t) * u64(gt.rows) * 4
		vk.CmdPushConstants(cb, g.layout, {.COMPUTE}, 0, size_of(Push), &pc)
		vk.CmdDispatch(cb, groups, 1, 1)
	}
}

// Packed-only upload for graph use (no host-visible x/y vectors).
mt12_gpu_upload_graph :: proc(g: ^MT12_Gpu_Ctx, t: ^MT12_Tensor) -> MT12_Gpu_Tensor {
	gt := mt12_gpu_upload(g, t)
	core.buffer_destroy(g.vkc, &gt.x)
	core.buffer_destroy(g.vkc, &gt.y)
	return gt
}

mt12_gpu_free :: proc(g: ^MT12_Gpu_Ctx, gt: ^MT12_Gpu_Tensor) {
	vkc := g.vkc
	core.buffer_destroy(vkc, &gt.meta)
	core.buffer_destroy(vkc, &gt.signs)
	core.buffer_destroy(vkc, &gt.stream)
	core.buffer_destroy(vkc, &gt.offs)
	core.buffer_destroy(vkc, &gt.seg)
	core.buffer_destroy(vkc, &gt.lut)
	core.buffer_destroy(vkc, &gt.x)
	core.buffer_destroy(vkc, &gt.y)
	gt^ = {}
}

mt12_gpu_destroy :: proc(g: ^MT12_Gpu_Ctx) {
	vkc := g.vkc
	vk.DeviceWaitIdle(vkc.device)
	vk.FreeCommandBuffers(vkc.device, vkc.cmd_pool, 1, &g.cb)
	vk.DestroyQueryPool(vkc.device, g.qpool, nil)
	vk.DestroyPipeline(vkc.device, g.pipe, nil)
	vk.DestroyPipelineLayout(vkc.device, g.layout, nil)
	vk.DestroyShaderModule(vkc.device, g.module, nil)
	g^ = {}
}
