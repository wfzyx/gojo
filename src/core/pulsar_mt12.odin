package gojo_core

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

import "base:intrinsics"
import "base:runtime"
import "core:fmt"
import "core:os"
import "core:thread"
import "core:time"
import vk "vendor:vulkan"

// ---------------------------------------------------------------------------------------------------------------
// Opt-out switch (mirrors freeweights_disabled): Pulsar MT12 is ON by default for Q4_0 projections.
//   pulsar_disabled   : --disable-pulsar / GOJO_DISABLE_PULSAR=1 -> never use MT12
//   pulsar_force_q4k  : --pulsar -> also compress Q4_K projections (only ~1.3% VRAM saving there, so not the default)
pulsar_disabled: bool
pulsar_force_q4k: bool

pulsar_enabled :: proc() -> bool {
	if pulsar_disabled do return false
	return os.get_env("GOJO_DISABLE_PULSAR", context.temp_allocator) != "1"
}

MT12_BLOCK      :: 256
MT12_TRIPLES    :: 85         // 85*3 + 1 tail = 256
MT12_TBITS      :: 12
MT12_LUT_SIZE   :: 1 << MT12_TBITS
MT12_SEG_BLOCKS :: 32
MT12_Q4K_BYTES  :: 144
MT12_Q4K_META   :: 16

MT12_Q4_0_BYTES :: 18   // ggml block_q4_0: f16 d + 16 nibble bytes (32 weights); 8 of them == one MT12 super-block

MT12_Kind :: enum {
	I4,  // signed int4 nibbles, no block metadata
	Q4K, // ggml Q4_K tensor (rows x cols, cols % 256 == 0)
	Q4_0, // ggml Q4_0 tensor (rows x cols, cols % 256 == 0): meta = 8 x f16 scales (16 B per 256 weights)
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

// Fixed-capacity writer into a caller-provided word slice (so worker threads never allocate).
@(private)
Bit_Writer :: struct {
	words: []u32,
	n:     int,
	acc:   u64,
	nacc:  uint,
}

@(private)
bw_put :: #force_inline proc "contextless" (w: ^Bit_Writer, v: u32, n: uint) {
	w.acc |= u64(v) << w.nacc
	w.nacc += n
	if w.nacc >= 32 {
		w.words[w.n] = u32(w.acc)
		w.n += 1
		w.acc >>= 32
		w.nacc -= 32
	}
}

@(private)
bw_align :: proc "contextless" (w: ^Bit_Writer) {
	if w.nacc > 0 {
		w.words[w.n] = u32(w.acc)
		w.n += 1
	}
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
// tiny work-stealing parallel-for on core:thread. fn(user, lo, hi) is called on disjoint [lo, hi) chunks.

@(private)
Par_Job :: struct {
	n, chunk: int,
	next:     int,
	user:     rawptr,
	fn:       proc(user: rawptr, lo, hi: int),
}

@(private)
par_worker :: proc(th: ^thread.Thread) {
	job := cast(^Par_Job)th.data
	for {
		lo := intrinsics.atomic_add(&job.next, job.chunk)
		if lo >= job.n do break
		job.fn(job.user, lo, min(lo + job.chunk, job.n))
	}
}

mt12_threads :: proc() -> int {
	if v := os.get_env("GOJO_THREADS", context.temp_allocator); v != "" {
		if n := atoi(v); n > 0 do return n
	}
	return clamp(os.get_processor_core_count(), 1, 32)
}

@(private)
par_for :: proc(n, chunk: int, user: rawptr, fn: proc(user: rawptr, lo, hi: int)) {
	if n <= 0 do return
	job := Par_Job{n = n, chunk = max(chunk, 1), user = user, fn = fn}
	nth := min(mt12_threads(), (n + job.chunk - 1) / job.chunk)
	if nth <= 1 {
		fn(user, 0, n)
		return
	}
	ths := make([]^thread.Thread, nth - 1, context.temp_allocator)
	for i in 0 ..< nth - 1 {
		ths[i] = thread.create(par_worker)
		ths[i].data = &job
		ths[i].init_context = context
		thread.start(ths[i])
	}
	main_th := thread.Thread{data = &job}
	par_worker(&main_th)
	for t in ths {
		thread.join(t)
		thread.destroy(t)
	}
}

// ---------------------------------------------------------------------------------------------------------------
// core codec: qr[] (0..15 per weight, len = n_blocks*256) <-> packed streams

@(private)
Hist_Job :: struct {
	qr:    []u8,
	hists: [][512]u64,
	chunk: int,
}

@(private)
Emit_Job :: struct {
	t:       ^MT12_Tensor,
	qr:      []u8,
	code:    ^[512]u16,
	scratch: []u32, // MT12_SEG_SCRATCH words per segment
	seg_len: []u32, // words used per segment
	offs:    []u16,
}

MT12_SEG_SCRATCH :: MT12_SEG_BLOCKS * 33 // 32 blocks * (3 + 85*12 bits = 1023 bits <= 32 words) + slack

@(private)
pack_nibbles :: proc(t: ^MT12_Tensor, qr: []u8) {
	nb := t.n_blocks
	assert(len(qr) == nb * MT12_BLOCK)

	// pass 1: histogram of triples (per-chunk histograms, merged in the caller)
	HCHUNK :: 256
	n_hc := (nb + HCHUNK - 1) / HCHUNK
	hj := Hist_Job{qr = qr, hists = make([][512]u64, max(n_hc, 1)), chunk = HCHUNK}
	defer delete(hj.hists)
	par_for(nb, HCHUNK, &hj, proc(user: rawptr, lo, hi: int) {
		j := cast(^Hist_Job)user
		h := &j.hists[lo / j.chunk]
		for b in lo ..< hi {
			base := b * MT12_BLOCK
			for k in 0 ..< MT12_TRIPLES {
				_, m0 := nib_split(j.qr[base + 3 * k])
				_, m1 := nib_split(j.qr[base + 3 * k + 1])
				_, m2 := nib_split(j.qr[base + 3 * k + 2])
				h[int(m0) << 6 | int(m1) << 3 | int(m2)] += 1
			}
		}
	})
	hist: [512]u64
	for &h in hj.hists do for i in 0 ..< 512 do hist[i] += h[i]
	build_code_lengths(&hist, &t.code_len)
	code: [512]u16
	lut := make([]u16, MT12_LUT_SIZE, context.temp_allocator)
	ok := build_code_tables(&t.code_len, &code, lut)
	assert(ok)

	// pass 2: emit. Segments (32 blocks, u32 aligned) are independent -> one job per segment.
	n_seg := (nb + MT12_SEG_BLOCKS - 1) / MT12_SEG_BLOCKS
	t.signs = make([]u32, nb * 8)
	t.seg_base = make([]u32, n_seg)
	t.offs = make([]u16, (nb + 1) & ~int(1))
	ej := Emit_Job {
		t       = t,
		qr      = qr,
		code    = &code,
		scratch = make([]u32, n_seg * MT12_SEG_SCRATCH),
		seg_len = make([]u32, n_seg),
		offs    = t.offs,
	}
	defer delete(ej.scratch)
	defer delete(ej.seg_len)
	par_for(n_seg, 8, &ej, proc(user: rawptr, lo, hi: int) {
		j := cast(^Emit_Job)user
		t := j.t
		for sg in lo ..< hi {
			bw := Bit_Writer{words = j.scratch[sg * MT12_SEG_SCRATCH:(sg + 1) * MT12_SEG_SCRATCH]}
			b0 := sg * MT12_SEG_BLOCKS
			b1 := min(b0 + MT12_SEG_BLOCKS, t.n_blocks)
			for b in b0 ..< b1 {
				off := bw.n * 32 + int(bw.nacc)
				assert(off < 65536)
				j.offs[b] = u16(off)
				base := b * MT12_BLOCK
				mags: [MT12_BLOCK]u8
				for w in 0 ..< MT12_BLOCK {
					s, m := nib_split(j.qr[base + w])
					mags[w] = m
					if s != 0 do t.signs[b * 8 + w >> 5] |= 1 << uint(w & 31)
				}
				bw_put(&bw, u32(mags[255]), 3)
				for k in 0 ..< MT12_TRIPLES {
					sym := int(mags[3 * k]) << 6 | int(mags[3 * k + 1]) << 3 | int(mags[3 * k + 2])
					bw_put(&bw, u32(j.code[sym]), uint(t.code_len[sym]))
				}
			}
			bw_align(&bw)
			j.seg_len[sg] = u32(bw.n)
		}
	})
	total := 0
	for sg in 0 ..< n_seg {
		t.seg_base[sg] = u32(total)
		total += int(ej.seg_len[sg])
	}
	t.stream = make([]u32, total + 4) // +4 zero words: read-ahead padding for the decoders
	for sg in 0 ..< n_seg {
		copy(t.stream[t.seg_base[sg]:], ej.scratch[sg * MT12_SEG_SCRATCH:][:ej.seg_len[sg]])
	}
}

@(private)
Unpack_Job :: struct {
	t:    ^MT12_Tensor,
	qr:   []u8,
	lut:  []u16,
}

@(private)
unpack_nibbles :: proc(t: ^MT12_Tensor, qr: []u8) {
	nb := t.n_blocks
	assert(len(qr) == nb * MT12_BLOCK)
	lut := make([]u16, MT12_LUT_SIZE, context.temp_allocator)
	code: [512]u16
	ok := build_code_tables(&t.code_len, &code, lut)
	assert(ok, "corrupt MT12 code table")
	uj := Unpack_Job{t = t, qr = qr, lut = lut}
	par_for(nb, 256, &uj, proc(user: rawptr, lo, hi: int) {
		j := cast(^Unpack_Job)user
		t, qr, lut := j.t, j.qr, j.lut
		for b in lo ..< hi {
			pos := t.seg_base[b / MT12_SEG_BLOCKS] * 32 + u32(t.offs[b])
			base := b * MT12_BLOCK
			tail := u8(peek_bits(t.stream, pos) & 7)
			pos += 3
			sg := t.signs[b * 8:b * 8 + 8]
			for k in 0 ..< MT12_TRIPLES {
				e := lut[peek_bits(t.stream, pos) & (MT12_LUT_SIZE - 1)]
				pos += u32(e & 15)
				for jj in 0 ..< 3 {
					w := 3 * k + jj
					m := u8((e >> uint(4 + 4 * jj)) & 15)
					qr[base + w] = nib_join(u8((sg[w >> 5] >> uint(w & 31)) & 1), m)
				}
			}
			qr[base + 255] = nib_join(u8((sg[7] >> 31) & 1), tail)
		}
	})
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

@(private)
Fill_Job :: struct {
	raw:  []u8,
	qr:   []u8,
	meta: []u8,
	kind: MT12_Kind,
}

@(private)
fill_qr :: proc(j: ^Fill_Job, lo, hi: int) {
	for b in lo ..< hi {
		blk := j.raw[b * MT12_Q4K_BYTES:(b + 1) * MT12_Q4K_BYTES]
		q := j.qr[b * MT12_BLOCK:(b + 1) * MT12_BLOCK]
		meta := j.meta[b * MT12_Q4K_META:(b + 1) * MT12_Q4K_META]
		if j.kind == .Q4K {
			copy(meta, blk[:MT12_Q4K_META])
			qs := blk[MT12_Q4K_META:]
			for w in 0 ..< MT12_BLOCK do q[w] = q4k_nibble(qs, w)
		} else { // Q4_0: 8 x (f16 d, qs[16]); low nibbles = weights 0..15, high nibbles = weights 16..31
			for s in 0 ..< 8 {
				sub := blk[s * MT12_Q4_0_BYTES:(s + 1) * MT12_Q4_0_BYTES]
				meta[2 * s] = sub[0]
				meta[2 * s + 1] = sub[1]
				for i in 0 ..< 16 {
					q[32 * s + i] = sub[2 + i] & 15
					q[32 * s + 16 + i] = sub[2 + i] >> 4
				}
			}
		}
	}
}

@(private)
encode_blocks :: proc(raw: []u8, rows, cols: int, kind: MT12_Kind, raw_bpw: f64) -> MT12_Tensor {
	nb := rows * (cols / MT12_BLOCK)
	t: MT12_Tensor
	t.kind = kind
	t.rows, t.cols, t.n_weights, t.n_blocks = rows, cols, rows * cols, nb
	t.meta = make([]u8, nb * MT12_Q4K_META)
	qr := make([]u8, nb * MT12_BLOCK)
	defer delete(qr)
	fj := Fill_Job{raw = raw, qr = qr, meta = t.meta, kind = kind}
	par_for(nb, 512, &fj, proc(user: rawptr, lo, hi: int) {fill_qr(cast(^Fill_Job)user, lo, hi)})
	pack_nibbles(&t, qr)
	finish_stats(&t, len(raw), raw_bpw)
	return t
}

// raw: rows * (cols/256) ggml block_q4_K (144 B each). Bit-exact lossless. Multi-threaded.
mt12_encode_q4k :: proc(raw: []u8, rows, cols: int) -> MT12_Tensor {
	assert(cols % MT12_BLOCK == 0 && rows > 0, "Q4_K needs cols % 256 == 0")
	assert(len(raw) == rows * (cols / MT12_BLOCK) * MT12_Q4K_BYTES, "Q4_K raw size mismatch")
	return encode_blocks(raw, rows, cols, .Q4K, 4.5)
}

// raw: rows * (cols/32) ggml block_q4_0 (18 B each; 8 consecutive blocks == one MT12 super-block). Bit-exact lossless.
mt12_encode_q4_0 :: proc(raw: []u8, rows, cols: int) -> MT12_Tensor {
	assert(cols % MT12_BLOCK == 0 && rows > 0, "Q4_0 needs cols % 256 == 0")
	assert(len(raw) == rows * (cols / 32) * MT12_Q4_0_BYTES, "Q4_0 raw size mismatch")
	return encode_blocks(raw, rows, cols, .Q4_0, 4.5)
}

// Reconstructs the original ggml Q4_K / Q4_0 bytes exactly.
@(private)
decode_blocks :: proc(t: ^MT12_Tensor) -> []u8 {
	nb := t.n_blocks
	qr := make([]u8, nb * MT12_BLOCK)
	defer delete(qr)
	unpack_nibbles(t, qr)
	out := make([]u8, nb * MT12_Q4K_BYTES)
	for b in 0 ..< nb {
		blk := out[b * MT12_Q4K_BYTES:(b + 1) * MT12_Q4K_BYTES]
		q := qr[b * MT12_BLOCK:(b + 1) * MT12_BLOCK]
		meta := t.meta[b * MT12_Q4K_META:(b + 1) * MT12_Q4K_META]
		if t.kind == .Q4K {
			copy(blk[:MT12_Q4K_META], meta)
			for j in 0 ..< 4 {
				for l in 0 ..< 32 {
					blk[MT12_Q4K_META + 32 * j + l] = q[64 * j + l] | q[64 * j + 32 + l] << 4
				}
			}
		} else {
			for s in 0 ..< 8 {
				sub := blk[s * MT12_Q4_0_BYTES:(s + 1) * MT12_Q4_0_BYTES]
				sub[0] = meta[2 * s]
				sub[1] = meta[2 * s + 1]
				for i in 0 ..< 16 do sub[2 + i] = q[32 * s + i] | q[32 * s + 16 + i] << 4
			}
		}
	}
	return out
}

mt12_decode_q4k :: proc(t: ^MT12_Tensor) -> []u8 {
	assert(t.kind == .Q4K)
	return decode_blocks(t)
}

mt12_decode_q4_0 :: proc(t: ^MT12_Tensor) -> []u8 {
	assert(t.kind == .Q4_0)
	return decode_blocks(t)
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

// Exact CPU reference matvec on raw ggml Q4_0 bytes (f64 accumulation).
mt12_cpu_matvec_q4_0 :: proc(raw: []u8, rows, cols: int, x: []f32, y: []f32) {
	nbr := cols / 32
	for r in 0 ..< rows {
		acc: f64
		for bi in 0 ..< nbr {
			blk := raw[(r * nbr + bi) * MT12_Q4_0_BYTES:][:MT12_Q4_0_BYTES]
			d := f64(f16_from_bytes(blk[0:2]))
			for i in 0 ..< 32 {
				b := blk[2 + (i & 15)]
				q := f64(i < 16 ? b & 15 : b >> 4)
				acc += d * (q - 8) * f64(x[bi * 32 + i])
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
// GPU: fused reconstruction + matvec (M == 1: pulsar_mt12_mv) / batched matmul (M > 1: pulsar_mt12_mm)

MT12_MV_SPV :: #load("../../build/shaders/pulsar_mt12_mv.spv")
MT12_MM_SPV :: #load("../../build/shaders/pulsar_mt12_mm.spv")

MT12_GPU_ROWS_PER_WG :: 16
MT12_MM_BN           :: 8 // tokens per workgroup tile in pulsar_mt12_mm

MT12_Gpu_Ctx :: struct {
	vkc:     ^VkCtx,
	mod_mv:  vk.ShaderModule,
	mod_mm:  vk.ShaderModule,
	layout:  vk.PipelineLayout,
	pipe_mv: vk.Pipeline,
	pipe_mm: vk.Pipeline,
	qpool:   vk.QueryPool,
	cb:      vk.CommandBuffer,
}

// One MT12 tensor resident in VRAM: every stream lives in ONE device buffer (packed form only; the raw tensor is
// never uploaded). x/y are optional small host-visible vectors used by the self-tests.
MT12_Gpu_Tensor :: struct {
	kind:            MT12_Kind,
	rows, cols, bpr: int,
	buf:             Buffer,
	o_signs, o_stream, o_offs, o_seg, o_lut: int, // byte offsets inside `buf` (meta is at 0)
	x, y:            Buffer,
	vram_bytes:      int, // packed weight bytes resident on the device (excl. x/y)
}

@(private)
MT12_Push :: struct {
	meta, signs, stream, offs, seg, lut, x, y: u64,
	rows, bpr, kind, M, tpr, pad0, pad1, pad2: u32,
}
#assert(size_of(MT12_Push) == 96)

@(private)
mt12_gcheck :: proc(r: vk.Result, loc := #caller_location) {
	if r != .SUCCESS do fmt.panicf("vulkan error %v at %v", r, loc)
}

mt12_gpu_init :: proc(vkc: ^VkCtx) -> (g: MT12_Gpu_Ctx) {
	g.vkc = vkc
	mk :: proc(vkc: ^VkCtx, spv: []u8) -> vk.ShaderModule {
		smci := vk.ShaderModuleCreateInfo {
			sType    = .SHADER_MODULE_CREATE_INFO,
			codeSize = len(spv),
			pCode    = cast(^u32)raw_data(spv),
		}
		m: vk.ShaderModule
		mt12_gcheck(vk.CreateShaderModule(vkc.device, &smci, nil, &m))
		return m
	}
	g.mod_mv = mk(vkc, MT12_MV_SPV)
	g.mod_mm = mk(vkc, MT12_MM_SPV)
	pcr := vk.PushConstantRange {
		stageFlags = {.COMPUTE},
		size       = size_of(MT12_Push),
	}
	pli := vk.PipelineLayoutCreateInfo {
		sType                  = .PIPELINE_LAYOUT_CREATE_INFO,
		pushConstantRangeCount = 1,
		pPushConstantRanges    = &pcr,
	}
	mt12_gcheck(vk.CreatePipelineLayout(vkc.device, &pli, nil, &g.layout))
	cpci := vk.ComputePipelineCreateInfo {
		sType  = .COMPUTE_PIPELINE_CREATE_INFO,
		stage  = {sType = .PIPELINE_SHADER_STAGE_CREATE_INFO, stage = {.COMPUTE}, module = g.mod_mv, pName = "main"},
		layout = g.layout,
	}
	mt12_gcheck(vk.CreateComputePipelines(vkc.device, 0, 1, &cpci, nil, &g.pipe_mv))
	cpci.stage.module = g.mod_mm
	mt12_gcheck(vk.CreateComputePipelines(vkc.device, 0, 1, &cpci, nil, &g.pipe_mm))
	qpi := vk.QueryPoolCreateInfo {
		sType      = .QUERY_POOL_CREATE_INFO,
		queryType  = .TIMESTAMP,
		queryCount = 2,
	}
	mt12_gcheck(vk.CreateQueryPool(vkc.device, &qpi, nil, &g.qpool))
	g.cb = cmd_alloc(vkc)
	return
}

// Upload the packed MT12 form of a Q4_0 / Q4_K tensor to VRAM as one buffer. No decompressed copy is ever created.
mt12_gpu_upload :: proc(g: ^MT12_Gpu_Ctx, t: ^MT12_Tensor, with_xy := true) -> (gt: MT12_Gpu_Tensor) {
	assert(t.kind == .Q4K || t.kind == .Q4_0, "GPU path supports Q4_0 / Q4_K tensors")
	vkc := g.vkc
	gt.kind = t.kind
	gt.rows, gt.cols, gt.bpr = t.rows, t.cols, t.cols / MT12_BLOCK
	lut := mt12_build_lut(t, context.temp_allocator)
	o := 0
	seg :: proc(o: ^int, n: int) -> int {
		r := o^
		o^ += (n + 15) &~ 15
		return r
	}
	_ = seg(&o, len(t.meta))
	gt.o_signs = seg(&o, len(t.signs) * 4)
	gt.o_stream = seg(&o, len(t.stream) * 4)
	gt.o_offs = seg(&o, len(t.offs) * 2)
	gt.o_seg = seg(&o, len(t.seg_base) * 4)
	gt.o_lut = seg(&o, len(lut) * 2)
	total := o
	gt.vram_bytes = total
	stg := buffer_create(vkc, total, .Host)
	defer buffer_destroy(vkc, &stg)
	base := cast([^]u8)stg.mapped
	runtime.mem_copy(base, raw_data(t.meta), len(t.meta))
	runtime.mem_copy(base[gt.o_signs:], raw_data(t.signs), len(t.signs) * 4)
	runtime.mem_copy(base[gt.o_stream:], raw_data(t.stream), len(t.stream) * 4)
	runtime.mem_copy(base[gt.o_offs:], raw_data(t.offs), len(t.offs) * 2)
	runtime.mem_copy(base[gt.o_seg:], raw_data(t.seg_base), len(t.seg_base) * 4)
	runtime.mem_copy(base[gt.o_lut:], raw_data(lut), len(lut) * 2)
	gt.buf = buffer_create(vkc, total, .Device, bda = true)
	bi := vk.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
		flags = {.ONE_TIME_SUBMIT},
	}
	vk.ResetCommandBuffer(g.cb, {})
	mt12_gcheck(vk.BeginCommandBuffer(g.cb, &bi))
	cp := vk.BufferCopy {
		size = vk.DeviceSize(total),
	}
	vk.CmdCopyBuffer(g.cb, stg.buf, gt.buf.buf, 1, &cp)
	mt12_gcheck(vk.EndCommandBuffer(g.cb))
	submit_wait(vkc, g.cb)
	if with_xy {
		gt.x = buffer_create(vkc, t.cols * 4 * 64, .Host, bda = true)
		gt.y = buffer_create(vkc, t.rows * 4 * 64, .Host, bda = true)
	}
	return
}

@(private)
mt12_push :: proc(g: ^MT12_Gpu_Ctx, gt: ^MT12_Gpu_Tensor) -> MT12_Push {
	a := buffer_address(g.vkc, gt.buf)
	return MT12_Push {
		meta   = a,
		signs  = a + u64(gt.o_signs),
		stream = a + u64(gt.o_stream),
		offs   = a + u64(gt.o_offs),
		seg    = a + u64(gt.o_seg),
		lut    = a + u64(gt.o_lut),
		rows   = u32(gt.rows),
		bpr    = u32(gt.bpr),
		kind   = gt.kind == .Q4_0 ? 0 : 1,
		tpr    = 8,
	}
}

// Records Y[M, rows] = X[M, cols] @ W^T into an existing command buffer (x_addr / y_addr: device addresses of
// contiguous f32 rows, x 16-byte aligned). M == 1 -> fused matvec; M > 1 -> tiled matmul (each block decoded once
// per MT12_MM_BN tokens). The caller adds the barrier.
mt12_gpu_record :: proc(g: ^MT12_Gpu_Ctx, cb: vk.CommandBuffer, gt: ^MT12_Gpu_Tensor, x_addr, y_addr: u64, M: u32) {
	pc := mt12_push(g, gt)
	pc.x, pc.y, pc.M = x_addr, y_addr, M
	gx := u32((gt.rows + MT12_GPU_ROWS_PER_WG - 1) / MT12_GPU_ROWS_PER_WG)
	if M == 1 {
		// lanes per row from the row length: every lane owns <= 1-2 blocks (32 lanes == one NVIDIA subgroup)
		tpr: u32 = gt.bpr >= 24 ? 32 : (gt.bpr >= 12 ? 16 : 8)
		pc.tpr = tpr
		gx = u32((gt.rows * int(tpr) + 127) / 128)
		vk.CmdBindPipeline(cb, .COMPUTE, g.pipe_mv)
		vk.CmdPushConstants(cb, g.layout, {.COMPUTE}, 0, size_of(MT12_Push), &pc)
		vk.CmdDispatch(cb, gx, 1, 1)
	} else {
		vk.CmdBindPipeline(cb, .COMPUTE, g.pipe_mm)
		vk.CmdPushConstants(cb, g.layout, {.COMPUTE}, 0, size_of(MT12_Push), &pc)
		vk.CmdDispatch(cb, gx, (M + MT12_MM_BN - 1) / MT12_MM_BN, 1)
	}
}

// Y = X W^T for M tokens (x: [M, cols], y: [M, rows]) using the self-test x/y buffers (M <= 64). Returns the
// average kernel time in ms over `iters` back-to-back dispatches after one warm-up.
mt12_gpu_matmul :: proc(g: ^MT12_Gpu_Ctx, gt: ^MT12_Gpu_Tensor, x: []f32, y: []f32, M: int, iters := 1) -> f64 {
	vkc := g.vkc
	assert(len(x) == gt.cols * M && len(y) == gt.rows * M && iters >= 1 && M <= 64)
	runtime.mem_copy(gt.x.mapped, raw_data(x), len(x) * 4)
	xa, ya := buffer_address(vkc, gt.x), buffer_address(vkc, gt.y)
	record :: proc(g: ^MT12_Gpu_Ctx, gt: ^MT12_Gpu_Tensor, xa, ya: u64, M: u32, n: int) {
		bi := vk.CommandBufferBeginInfo {
			sType = .COMMAND_BUFFER_BEGIN_INFO,
			flags = {.ONE_TIME_SUBMIT},
		}
		vk.ResetCommandBuffer(g.cb, {})
		mt12_gcheck(vk.BeginCommandBuffer(g.cb, &bi))
		vk.CmdResetQueryPool(g.cb, g.qpool, 0, 2)
		vk.CmdWriteTimestamp(g.cb, {.TOP_OF_PIPE}, g.qpool, 0)
		for _ in 0 ..< n {
			mt12_gpu_record(g, g.cb, gt, xa, ya, M)
			cmd_barrier(g.cb)
		}
		vk.CmdWriteTimestamp(g.cb, {.BOTTOM_OF_PIPE}, g.qpool, 1)
		mt12_gcheck(vk.EndCommandBuffer(g.cb))
		submit_wait(g.vkc, g.cb)
	}
	record(g, gt, xa, ya, u32(M), 300) // warm-up (also lets the GPU clocks ramp)
	record(g, gt, xa, ya, u32(M), iters)
	ts: [2]u64
	mt12_gcheck(vk.GetQueryPoolResults(vkc.device, g.qpool, 0, 2, size_of(ts), &ts[0], 8, {._64, .WAIT}))
	runtime.mem_copy(raw_data(y), gt.y.mapped, len(y) * 4)
	return f64(ts[1] - ts[0]) * vkc.timestamp_ns / 1e6 / f64(iters)
}

mt12_gpu_matvec :: proc(g: ^MT12_Gpu_Ctx, gt: ^MT12_Gpu_Tensor, x: []f32, y: []f32, iters := 1) -> f64 {
	return mt12_gpu_matmul(g, gt, x, y, 1, iters)
}

mt12_gpu_free :: proc(g: ^MT12_Gpu_Ctx, gt: ^MT12_Gpu_Tensor) {
	buffer_destroy(g.vkc, &gt.buf)
	if gt.x.buf != 0 do buffer_destroy(g.vkc, &gt.x)
	if gt.y.buf != 0 do buffer_destroy(g.vkc, &gt.y)
	gt^ = {}
}

mt12_gpu_destroy :: proc(g: ^MT12_Gpu_Ctx) {
	vkc := g.vkc
	vk.DeviceWaitIdle(vkc.device)
	vk.FreeCommandBuffers(vkc.device, vkc.cmd_pool, 1, &g.cb)
	vk.DestroyQueryPool(vkc.device, g.qpool, nil)
	vk.DestroyPipeline(vkc.device, g.pipe_mv, nil)
	vk.DestroyPipeline(vkc.device, g.pipe_mm, nil)
	vk.DestroyPipelineLayout(vkc.device, g.layout, nil)
	vk.DestroyShaderModule(vkc.device, g.mod_mv, nil)
	vk.DestroyShaderModule(vkc.device, g.mod_mm, nil)
	g^ = {}
}

// ---------------------------------------------------------------------------------------------------------------
// GemmMT12: the table attached to GemmCtx. A GenMat with `mt12 != 0` lives ONLY in packed form (index mt12-1 in
// `tensors`); gemm_mat / gen_mv route it to the fused kernels and no raw copy exists in the weights buffer.

GemmMT12 :: struct {
	active:     bool,
	gctx:       MT12_Gpu_Ctx,
	tensors:    [dynamic]MT12_Gpu_Tensor,
	acts_addr:  u64, // device address of the activation buffer that gemm_mat x_off / y_off index (f32 units)
	// stats
	raw_bytes, packed_bytes, n_weights: int,
	pack_secs:  f64,
	n_dispatch: int, // matmul records served by MT12 (counted at record time)
}

// Should a layer projection of this raw type / shape be MT12-packed? (Q4_0 by default, Q4_K only with --pulsar.)
mt12_wants :: proc(g: ^GemmMT12, type: GGML_Type, N, K: u32) -> bool {
	if !g.active || N == 0 || K % MT12_BLOCK != 0 do return false
	#partial switch type {
	case .Q4_0: return true
	case .Q4_K: return pulsar_force_q4k
	}
	return false
}

gemm_mt12_init :: proc(g: ^GemmMT12, ctx: ^VkCtx) {
	g.active = true
	g.gctx = mt12_gpu_init(ctx)
}

// Encode (multi-threaded) + upload one raw GGUF projection; returns the 1-based table index for GenMat.mt12.
gemm_mt12_add :: proc(g: ^GemmMT12, type: GGML_Type, raw: []u8, N, K: u32) -> u32 {
	t0 := time.now()
	mt: MT12_Tensor
	if type == .Q4_0 do mt = mt12_encode_q4_0(raw, int(N), int(K))
	else do mt = mt12_encode_q4k(raw, int(N), int(K))
	defer mt12_destroy(&mt)
	gt := mt12_gpu_upload(&g.gctx, &mt, false)
	g.raw_bytes += mt.raw_bytes
	g.packed_bytes += mt.packed_bytes
	g.n_weights += int(N) * int(K)
	g.pack_secs += time.duration_seconds(time.since(t0))
	append(&g.tensors, gt)
	return u32(len(g.tensors))
}

gemm_mt12_record :: proc(g: ^GemmMT12, cb: vk.CommandBuffer, W: GenMat, x_off, y_off, M: u32) {
	mt12_gpu_record(&g.gctx, cb, &g.tensors[W.mt12 - 1], g.acts_addr + u64(x_off) * 4, g.acts_addr + u64(y_off) * 4, M)
	g.n_dispatch += 1
}

gemm_mt12_report :: proc(g: ^GemmMT12) {
	if !g.active || len(g.tensors) == 0 do return
	fmt.eprintfln("pulsar MT12: %d projections lossless-packed: %.1f MiB -> %.1f MiB (%.3f -> %.3f BPW, %.1f%% of raw, saved %.1f MiB) in %.2fs [%d threads]",
		len(g.tensors), f64(g.raw_bytes) / (1 << 20), f64(g.packed_bytes) / (1 << 20),
		f64(g.raw_bytes) * 8 / f64(max(g.n_weights, 1)), f64(g.packed_bytes) * 8 / f64(max(g.n_weights, 1)),
		100 * f64(g.packed_bytes) / f64(max(g.raw_bytes, 1)), f64(g.raw_bytes - g.packed_bytes) / (1 << 20),
		g.pack_secs, mt12_threads())
}

gemm_mt12_destroy :: proc(g: ^GemmMT12) {
	if !g.active do return
	for &t in g.tensors do mt12_gpu_free(&g.gctx, &t)
	delete(g.tensors)
	mt12_gpu_destroy(&g.gctx)
	g^ = {}
}
