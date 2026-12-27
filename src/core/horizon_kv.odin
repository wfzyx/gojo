package gojo_core

// HorizonKV (opt-in, --horizon-kv): constant-VRAM tiered KV cache for the --generic backend.
//
//   GPU (per full-attention layer, `budget` token slots, independent of -c):
//     [0, n_sink)                        pinned attention sinks (never evicted)
//     [n_sink, n_sink + n_recall)        cold blocks recalled by DC-Box pruning (refreshed every `refresh` steps)
//     [n_sink + n_recall, budget)        recent ring; the oldest B=16 block is spilled when the ring wraps
//   Cold tier: int8 B=16 blocks (symmetric per block+head scale for K and V) in Host RAM, or in an NVMe file
//   (--horizon-kv-dir, page-aligned pread/pwrite + POSIX_FADV_DONTNEED).
//   DC-Box index per (layer, kv_head, block): bmin/bmax int8 + outward-rounded f16 scale.  A block is scored two ways
//     UB(q,b)  = s * sum_d (max(q_d,0)*bmax_d + min(q_d,0)*bmin_d)   (isolated needle tokens)
//     Mid(q,b) = s * dot(q, (bmin + bmax) / 2)                       (high-variance noise-block bias)
//   and the recalled set is the union of both top-K rankings.
//
// This is approximate attention (the default mode stays exact full-KV).  With context <= budget nothing is evicted and the
// result is bit-identical to the full-KV path.

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:slice"
import "core:strings"
import "core:time"
import vk "vendor:vulkan"

SPV_HKV_ATTN :: #load("../../build/shaders/hkv_attn.spv")

HKV_B :: 16
HKV_PAGE :: 4096

foreign import hkv_libc "system:c"
@(default_calling_convention = "c")
foreign hkv_libc {
	open :: proc(path: cstring, flags: i32, #c_vararg args: ..any) -> i32 ---
	close :: proc(fd: i32) -> i32 ---
	pread :: proc(fd: i32, buf: rawptr, n: uint, off: i64) -> int ---
	pwrite :: proc(fd: i32, buf: rawptr, n: uint, off: i64) -> int ---
	fdatasync :: proc(fd: i32) -> i32 ---
	posix_fadvise :: proc(fd: i32, off: i64, len: i64, advice: i32) -> i32 ---
}
HKV_O_RDWR :: 2
HKV_O_CREAT :: 0o100
HKV_O_TRUNC :: 0o1000
HKV_FADV_DONTNEED :: 4

HkvReq :: struct {
	enabled: bool,
	budget:  int,
	refresh: int,
	dir:     string,
}
hkv_req: HkvReq // set by main from --horizon-kv / --horizon-kv-budget / --horizon-kv-refresh / --horizon-kv-dir

HkvCfg :: struct {
	budget, n_sink, n_recall, n_recent, refresh: int,
	dir: string,
}

// budget = n_sink + n_recall + n_recent, every part a multiple of B.  1024 -> 64 sinks + 448 recall + 512 recent.
hkv_make_cfg :: proc(budget_req, refresh: int, dir: string) -> HkvCfg {
	budget := max(budget_req, 4 * HKV_B) / HKV_B * HKV_B
	n_sink := clamp(budget / 16 / HKV_B * HKV_B, HKV_B, 64)
	rem := budget - n_sink
	n_recall := rem * 7 / 15 / HKV_B * HKV_B
	n_recent := rem - n_recall
	return {budget = budget, n_sink = n_sink, n_recall = n_recall, n_recent = n_recent, refresh = max(refresh, 1), dir = dir}
}

// ------------------------------------------------------------------------------------------------ cold store

HkvStore :: struct {
	n_kv, hd:       int,
	n_blocks:       int,
	payload:        int, // bytes of K/V int8 per block (all kv heads)
	stride:         int, // payload rounded up to a page (file records)
	ram:            [dynamic]u8,
	fd:             i32,
	path:           string,
	synced_blocks:  int,
	sk, sv:         [dynamic]f32, // [block * n_kv + h]
	bmin, bmax:     [dynamic]i8,  // [(block * n_kv + h) * hd + d]
	bscale:         [dynamic]f32, // [block * n_kv + h]  (exactly representable in f16, rounded outward)
	scratch:        []u8,         // page-aligned record buffer (file mode)
	// stats
	io_write_ns, io_read_ns: i64,
	n_reads:        int,
}

hkv_store_init :: proc(s: ^HkvStore, n_kv, hd: int, dir: string, tag: string) -> bool {
	s^ = {}
	s.n_kv, s.hd = n_kv, hd
	s.payload = 2 * n_kv * HKV_B * hd
	s.stride = (s.payload + HKV_PAGE - 1) / HKV_PAGE * HKV_PAGE
	s.fd = -1
	if dir != "" {
		os.make_directory(dir)
		s.path = fmt.aprintf("%s/hkv_%s.cold", strings.trim_right(dir, "/"), tag)
		cpath := strings.clone_to_cstring(s.path, context.temp_allocator)
		s.fd = open(cpath, HKV_O_RDWR | HKV_O_CREAT | HKV_O_TRUNC, 0o600)
		if s.fd < 0 {fmt.eprintfln("hkv: cannot open %s", s.path); return false}
		buf, err := mem.make_aligned([]u8, s.stride, HKV_PAGE)
		if err != nil do return false
		s.scratch = buf
	}
	return true
}

hkv_store_destroy :: proc(s: ^HkvStore) {
	if s.fd >= 0 {
		close(s.fd)
		os.remove(s.path)
	}
	if s.scratch != nil do delete(s.scratch)
	delete(s.ram); delete(s.sk); delete(s.sv); delete(s.bmin); delete(s.bmax); delete(s.bscale)
	delete(s.path)
	s^ = {}
}

hkv_store_clear :: proc(s: ^HkvStore) {
	s.n_blocks = 0
	s.synced_blocks = 0
	clear(&s.ram); clear(&s.sk); clear(&s.sv); clear(&s.bmin); clear(&s.bmax); clear(&s.bscale)
}

// Smallest f16-representable value >= x (outward rounding of the box scale).
hkv_f16_up :: proc(x: f32) -> f32 {
	h := f16(x)
	if f32(h) < x do h = transmute(f16)(transmute(u16)h + 1)
	return f32(h)
}

// Append one cold block. k, v: [B][n_kv * hd] rows in the GPU KV layout (f16).
hkv_store_append :: proc(s: ^HkvStore, k, v: []f16) {
	n_kv, hd := s.n_kv, s.hd
	row := n_kv * hd
	rec: []u8
	if s.fd >= 0 {
		rec = s.scratch
		mem.zero_slice(rec)
	} else {
		old := len(s.ram)
		resize(&s.ram, old + s.payload)
		rec = s.ram[old:old + s.payload]
	}
	id := s.n_blocks
	for h in 0 ..< n_kv {
		base := h * 2 * HKV_B * hd
		kq := slice.reinterpret([]i8, rec[base:base + HKV_B * hd])
		vq := slice.reinterpret([]i8, rec[base + HKV_B * hd:base + 2 * HKV_B * hd])
		ka, va: f32
		xmin := make([]f32, hd, context.temp_allocator)
		xmax := make([]f32, hd, context.temp_allocator)
		for d in 0 ..< hd {xmin[d] = math.F32_MAX; xmax[d] = -math.F32_MAX}
		for t in 0 ..< HKV_B {
			for d in 0 ..< hd {
				kx := f32(k[t * row + h * hd + d])
				vx := f32(v[t * row + h * hd + d])
				ka = max(ka, abs(kx)); va = max(va, abs(vx))
				xmin[d] = min(xmin[d], kx); xmax[d] = max(xmax[d], kx)
			}
		}
		ks := ka > 0 ? ka / 127 : 1
		vs := va > 0 ? va / 127 : 1
		for t in 0 ..< HKV_B {
			for d in 0 ..< hd {
				kq[t * hd + d] = i8(clamp(math.round(f32(k[t * row + h * hd + d]) / ks), -127, 127))
				vq[t * hd + d] = i8(clamp(math.round(f32(v[t * row + h * hd + d]) / vs), -127, 127))
			}
		}
		append(&s.sk, ks); append(&s.sv, vs)
		// DC-Box over the float K: bmin*s <= xmin, bmax*s >= xmax (outward rounded), scale rounded up to f16.
		bs := hkv_f16_up(max(ka, 1e-30) / 127)
		append(&s.bscale, bs)
		for d in 0 ..< hd {
			lo := i8(clamp(math.floor(xmin[d] / bs), -127, 127))
			hi := i8(clamp(math.ceil(xmax[d] / bs), -127, 127))
			append(&s.bmin, lo); append(&s.bmax, hi)
		}
	}
	if s.fd >= 0 {
		t0 := time.tick_now()
		n := pwrite(s.fd, raw_data(rec), uint(s.stride), i64(id) * i64(s.stride))
		if n != s.stride do fmt.eprintln("hkv: short pwrite")
		s.io_write_ns += time.duration_nanoseconds(time.tick_since(t0))
	}
	s.n_blocks += 1
}

// Flush newly written file blocks and drop them from the page cache (no-op in RAM mode).
hkv_store_sync :: proc(s: ^HkvStore) {
	if s.fd < 0 || s.synced_blocks == s.n_blocks do return
	t0 := time.tick_now()
	fdatasync(s.fd)
	off := i64(s.synced_blocks) * i64(s.stride)
	posix_fadvise(s.fd, off, i64(s.n_blocks - s.synced_blocks) * i64(s.stride), HKV_FADV_DONTNEED)
	s.synced_blocks = s.n_blocks
	s.io_write_ns += time.duration_nanoseconds(time.tick_since(t0))
}

// Raw int8 payload of block `id` (all heads). File mode reads into scratch (valid until the next call).
hkv_store_record :: proc(s: ^HkvStore, id: int) -> []u8 {
	if s.fd < 0 do return s.ram[id * s.payload:(id + 1) * s.payload]
	t0 := time.tick_now()
	off := i64(id) * i64(s.stride)
	n := pread(s.fd, raw_data(s.scratch), uint(s.stride), off)
	if n != s.stride do fmt.eprintln("hkv: short pread")
	posix_fadvise(s.fd, off, i64(s.stride), HKV_FADV_DONTNEED)
	s.io_read_ns += time.duration_nanoseconds(time.tick_since(t0))
	s.n_reads += 1
	return s.scratch[:s.payload]
}

// Dequantize head `h` of block `id` into f16 rows: dst_k/dst_v[(slot0 + t) * n_kv * hd + h * hd + d], t in [0, B).
hkv_store_fetch :: proc(s: ^HkvStore, id, h: int, dst_k, dst_v: []f16, row0: int) {
	rec := hkv_store_record(s, id)
	n_kv, hd := s.n_kv, s.hd
	base := h * 2 * HKV_B * hd
	ks, vs := s.sk[id * n_kv + h], s.sv[id * n_kv + h]
	kq := slice.reinterpret([]i8, rec[base:base + HKV_B * hd])
	vq := slice.reinterpret([]i8, rec[base + HKV_B * hd:base + 2 * HKV_B * hd])
	for t in 0 ..< HKV_B {
		o := (row0 + t) * n_kv * hd + h * hd
		for d in 0 ..< hd {
			dst_k[o + d] = f16(f32(kq[t * hd + d]) * ks)
			dst_v[o + d] = f16(f32(vq[t * hd + d]) * vs)
		}
	}
}

// Fill `dst_*` rows [0, n_blocks_out * B) for ALL heads from per-head block lists (one record read per distinct block).
hkv_store_load_rows :: proc(s: ^HkvStore, sel: [][]int, dst_k, dst_v: []f16) {
	for h in 0 ..< s.n_kv {
		for id, i in sel[h] do hkv_store_fetch(s, id, h, dst_k, dst_v, i * HKV_B)
	}
}

// Top-`nsel` cold blocks for kv head `h`: union of the UB and Midpoint rankings (interleaved by rank).
// q: [n_head * hd] queries of one token (post-RoPE); the group's query heads share the kv head (score = max over the group).
// mode: 0 = UB ∪ Midpoint (default), 1 = UB only, 2 = Midpoint only (ablations used by hkv-test).
hkv_select :: proc(s: ^HkvStore, q: []f32, n_head, h, nsel: int, out: ^[dynamic]int, mode := 0) {
	clear(out)
	nb := s.n_blocks
	if nb == 0 || nsel <= 0 do return
	if nsel >= nb {
		for i in 0 ..< nb do append(out, i)
		return
	}
	hd, n_kv := s.hd, s.n_kv
	ub := make([]f32, nb, context.temp_allocator)
	mid := make([]f32, nb, context.temp_allocator)
	for i in 0 ..< nb {ub[i] = -math.F32_MAX; mid[i] = -math.F32_MAX}
	for hq in 0 ..< n_head {
		if hq * n_kv / n_head != h do continue
		qh := q[hq * hd:(hq + 1) * hd]
		for b in 0 ..< nb {
			o := (b * n_kv + h) * hd
			u, md: f32
			for d in 0 ..< hd {
				qd := qh[d]
				lo, hi := f32(s.bmin[o + d]), f32(s.bmax[o + d])
				u += max(qd, 0) * hi + min(qd, 0) * lo
				md += qd * (lo + hi) * 0.5
			}
			sc := s.bscale[b * n_kv + h]
			ub[b] = max(ub[b], u * sc)
			mid[b] = max(mid[b], md * sc)
		}
	}
	by_ub := make([]int, nsel, context.temp_allocator)
	by_mid := make([]int, nsel, context.temp_allocator)
	hkv_topk(ub, by_ub)
	hkv_topk(mid, by_mid)
	seen := make([]bool, nb, context.temp_allocator)
	for r in 0 ..< nsel {
		if len(out) >= nsel do break
		if mode != 2 && !seen[by_ub[r]] {seen[by_ub[r]] = true; append(out, by_ub[r])}
		if len(out) >= nsel do break
		if mode != 1 && !seen[by_mid[r]] {seen[by_mid[r]] = true; append(out, by_mid[r])}
	}
	// the union can fall short when one ranking is disabled or the rankings overlap: top up from the used ranking(s)
	for r in 0 ..< nsel {
		if len(out) >= nsel do break
		for cand in ([2]int{by_ub[r], by_mid[r]}) {
			if len(out) < nsel && !seen[cand] && !(mode == 1 && cand == by_mid[r] && cand != by_ub[r]) && !(mode == 2 && cand == by_ub[r] && cand != by_mid[r]) {
				seen[cand] = true; append(out, cand)
			}
		}
	}
}

// Indices of the len(out) largest scores, descending (ties: lower index first). O(n) typical, O(n*k) worst.
@(private = "file")
hkv_topk :: proc(score: []f32, out: []int) {
	k := len(out)
	n := 0
	for i in 0 ..< len(score) {
		sc := score[i]
		if n == k && sc <= score[out[k - 1]] do continue
		j := n < k ? n : k - 1
		for j > 0 && score[out[j - 1]] < sc {
			out[j] = out[j - 1]
			j -= 1
		}
		out[j] = i
		if n < k do n += 1
	}
}

// ------------------------------------------------------------------------------------------------ GenModel integration

HkvState :: struct {
	cfg:               HkvCfg,
	layers:            [dynamic]int, // model layer index per horizon layer
	stores:            []HkvStore,
	row:               int,          // n_kv * hd
	qbuf, stage:       Buffer,
	p_attn:            Pipeline,
	cold_blocks:       int,
	recall_blocks:     int,
	steps_since:       int,
	last_refresh_cold: int,
	have_q:            bool,
	prev_n:            int,
	in_chunk:          bool,
	cs, sink_v, ring_v: u32,
	slots:             [HKV_B]u32,
	logits_all:        [dynamic]f32,
	loaded:            [][]int,      // [layer][kv_head * n_recall/B + slot-block] -> cold block id (-1 = empty)
	mirror_k, mirror_v: [][]f16,     // host copy of each layer's recall region
	n_uploaded:        int,
	n_refresh, n_evict: int,
	refresh_ns, evict_ns: i64,
	vram_bytes, full_bytes: int,
}

// Decide whether HorizonKV can run on this model; prints the reason when not. Called by generic_load before KV allocation.
hkv_eligible :: proc(m: ^GenModel, n_ctx: u32) -> bool {
	if m.has_mla || m.has_gdn || m.quirks.is_bidirectional {
		fmt.eprintln("hkv: --horizon-kv needs a plain causal attention model (no MLA / GDN / bidirectional); using full KV")
		return false
	}
	n_full := 0
	for &L in m.layers {
		if !L.is_attn do continue
		if !L.on_gpu {fmt.eprintln("hkv: --horizon-kv needs every attention layer on the GPU (-ngl); using full KV"); return false}
		if !(L.is_swa && m.swa_window > 0) do n_full += 1
	}
	if n_full == 0 {fmt.eprintln("hkv: no full-attention layers; using full KV"); return false}
	if int(m.hd) > 512 do return false
	if int(n_ctx) <= m.hkv_cfg.budget {
		fmt.eprintfln("hkv: context %d <= budget %d, full KV already fits; using full KV", n_ctx, m.hkv_cfg.budget)
		return false
	}
	return true
}

hkv_init :: proc(m: ^GenModel) {
	h := new(HkvState)
	h.cfg = m.hkv_cfg
	h.row = int(m.n_kv * m.hd)
	for &L, il in m.layers do if L.hkv_on {L.hkv_idx = len(h.layers); append(&h.layers, il)}
	h.stores = make([]HkvStore, len(h.layers))
	h.loaded = make([][]int, len(h.layers))
	h.mirror_k = make([][]f16, len(h.layers))
	h.mirror_v = make([][]f16, len(h.layers))
	for i in 0 ..< len(h.layers) {
		h.loaded[i] = make([]int, int(m.n_kv) * h.cfg.n_recall / HKV_B)
		slice.fill(h.loaded[i], -1)
		h.mirror_k[i] = make([]f16, h.cfg.n_recall * h.row)
		h.mirror_v[i] = make([]f16, h.cfg.n_recall * h.row)
	}
	for il, i in h.layers do hkv_store_init(&h.stores[i], int(m.n_kv), int(m.hd), h.cfg.dir, fmt.tprintf("L%d", il))
	nl := len(h.layers)
	blk_bytes := 2 * HKV_B * h.row * 2
	rec_bytes := 2 * h.cfg.n_recall * h.row * 2
	h.qbuf = buffer_create(m.ctx, nl * int(m.n_head * m.hd) * 4, .Host)
	h.stage = buffer_create(m.ctx, nl * max(blk_bytes, rec_bytes), .Host)
	h.p_attn = pipeline_create(m.ctx, "hkv_attn", SPV_HKV_ATTN)
	h.vram_bytes = nl * 2 * h.cfg.budget * h.row * 2
	h.full_bytes = nl * 2 * int(m.n_ctx) * h.row * 2
	m.hkv = h
	fmt.eprintfln("hkv: HorizonKV on | %d full-attn layers x %d slots (%d sink + %d recall + %d recent) | GPU KV %.1f MiB vs %.1f MiB full (%.1fx) | cold tier: %s | refresh every %d steps",
		nl, h.cfg.budget, h.cfg.n_sink, h.cfg.n_recall, h.cfg.n_recent, f64(h.vram_bytes) / (1 << 20), f64(h.full_bytes) / (1 << 20),
		f64(h.full_bytes) / f64(max(h.vram_bytes, 1)), h.cfg.dir != "" ? h.cfg.dir : "Host RAM int8", h.cfg.refresh)
}

hkv_reset :: proc(m: ^GenModel) {
	h := m.hkv
	if h == nil do return
	for &s in h.stores do hkv_store_clear(&s)
	for l in h.loaded do slice.fill(l, -1)
	h.cold_blocks, h.recall_blocks, h.steps_since, h.last_refresh_cold = 0, 0, 0, 0
	h.have_q = false
	h.prev_n = 0
}

hkv_destroy :: proc(m: ^GenModel) {
	h := m.hkv
	if h == nil do return
	for &s in h.stores do hkv_store_destroy(&s)
	for i in 0 ..< len(h.layers) {delete(h.loaded[i]); delete(h.mirror_k[i]); delete(h.mirror_v[i])}
	delete(h.loaded); delete(h.mirror_k); delete(h.mirror_v)
	delete(h.stores); delete(h.layers); delete(h.logits_all)
	buffer_destroy(m.ctx, &h.qbuf)
	buffer_destroy(m.ctx, &h.stage)
	free(h)
	m.hkv = nil
}

hkv_slot_of :: proc(c: HkvCfg, pos: int) -> int {
	if pos < c.n_sink do return pos
	return c.n_sink + c.n_recall + (pos - c.n_sink) % c.n_recent
}

// Splits `toks` at B-aligned block boundaries and runs the regular forward once per chunk (never > B tokens).
hkv_forward :: proc(m: ^GenModel, toks: []i32, all_logits: bool) -> []f32 {
	h := m.hkv
	h.in_chunk = true
	defer h.in_chunk = false
	if all_logits do clear(&h.logits_all)
	out: []f32
	i := 0
	for i < len(toks) {
		pos := int(m.pos)
		n := min(len(toks) - i, HKV_B - pos % HKV_B, int(m.ubatch))
		hkv_prepare_chunk(m, pos, n)
		out = generic_forward(m, toks[i:i + n], all_logits)
		if all_logits do append(&h.logits_all, ..out)
		h.have_q = true
		i += n
	}
	return all_logits ? h.logits_all[:] : out
}

// Called from generic_forward after the token ids are written: explicit KV slots for op 5 (p_tokens[32 + t]).
hkv_write_slots :: proc(m: ^GenModel, pt: [^]i32, M: int) {
	for t in 0 ..< M do pt[32 + t] = i32(m.hkv.slots[t])
}

hkv_prepare_chunk :: proc(m: ^GenModel, pos, n: int) {
	h := m.hkv
	c := h.cfg
	rbase := c.n_sink + c.n_recall
	r := pos - c.n_sink
	// 1. the chunk starts a block that overwrites the oldest ring block: spill it to the cold tier first
	if r >= c.n_recent && r % HKV_B == 0 {
		t0 := time.tick_now()
		slot0 := rbase + r % c.n_recent
		blk := HKV_B * h.row * 2
		cb := m.work_cb
		cmd_begin(m.ctx, cb, true)
		for il, li in h.layers {
			L := &m.layers[il]
			ks := vk.BufferCopy{srcOffset = vk.DeviceSize((int(L.k_off) + slot0 * h.row) * 2), dstOffset = vk.DeviceSize(li * 2 * blk), size = vk.DeviceSize(blk)}
			vs := vk.BufferCopy{srcOffset = vk.DeviceSize((int(L.v_off) + slot0 * h.row) * 2), dstOffset = vk.DeviceSize(li * 2 * blk + blk), size = vk.DeviceSize(blk)}
			vk.CmdCopyBuffer(cb, m.kvbuf.buf, h.stage.buf, 1, &ks)
			vk.CmdCopyBuffer(cb, m.kvbuf.buf, h.stage.buf, 1, &vs)
		}
		hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
		cmd_end(cb)
		submit_wait(m.ctx, cb)
		for _, li in h.layers {
			base := li * 2 * blk
			hkv_store_append(&h.stores[li], slice.reinterpret([]f16, h.stage.mapped[base:base + blk]), slice.reinterpret([]f16, h.stage.mapped[base + blk:base + 2 * blk]))
		}
		h.cold_blocks += 1
		h.n_evict += 1
		h.evict_ns += time.duration_nanoseconds(time.tick_since(t0))
	}
	// 2. refresh the recall region from the cold tier
	if h.cold_blocks > 0 && h.have_q && (h.steps_since >= c.refresh || h.last_refresh_cold == 0) do hkv_refresh(m)
	h.steps_since += 1
	// 3. chunk plan
	for t in 0 ..< n do h.slots[t] = u32(hkv_slot_of(c, pos + t))
	h.cs = h.slots[0]
	h.sink_v = u32(min(c.n_sink, pos + n))
	h.ring_v = u32(min(c.n_recent, max(0, pos + n - c.n_sink)))
}

// DC-Box select (UB ∪ Midpoint) per (layer, kv_head) with the newest saved query; only the (block, head) pieces whose
// selection changed since the last refresh are dequantized, then the touched recall slot-blocks are uploaded.
hkv_refresh :: proc(m: ^GenModel) {
	h := m.hkv
	c := h.cfg
	t0 := time.tick_now()
	nsel := c.n_recall / HKV_B
	n_use := min(nsel, h.cold_blocks)
	n_head, hd, n_kv := int(m.n_head), int(m.hd), int(m.n_kv)
	rec_bytes := 2 * c.n_recall * h.row * 2
	blk := HKV_B * h.row * 2
	cb := m.work_cb
	qall := slice.reinterpret([]f32, h.qbuf.mapped[:len(h.layers) * n_head * hd * 4])
	tmp: [dynamic]int
	defer delete(tmp)
	regions := make([dynamic]vk.BufferCopy, context.temp_allocator)
	dirty := make([]bool, nsel, context.temp_allocator)
	for &s, li in h.stores {
		q := qall[li * n_head * hd:(li + 1) * n_head * hd]
		mk, mv := h.mirror_k[li], h.mirror_v[li]
		for i in 0 ..< nsel do dirty[i] = false
		for kh in 0 ..< n_kv {
			hkv_select(&s, q, n_head, kh, n_use, &tmp)
			cur := h.loaded[li][kh * nsel:(kh + 1) * nsel]
			used := make([]bool, nsel, context.temp_allocator)
			todo := make([dynamic]int, context.temp_allocator)
			for id in tmp {
				kept := false
				for j in 0 ..< n_use do if cur[j] == id && !used[j] {used[j] = true; kept = true; break}
				if !kept do append(&todo, id)
			}
			j := 0
			for id in todo {
				for used[j] do j += 1
				used[j] = true
				cur[j] = id
				hkv_store_fetch(&s, id, kh, mk, mv, j * HKV_B)
				dirty[j] = true
			}
		}
		hkv_store_sync(&s)
		for j in 0 ..< n_use {
			if !dirty[j] do continue
			base := li * rec_bytes
			kb := slice.to_bytes(mk[j * HKV_B * h.row:(j + 1) * HKV_B * h.row])
			vb := slice.to_bytes(mv[j * HKV_B * h.row:(j + 1) * HKV_B * h.row])
			copy(h.stage.mapped[base + j * blk:][:blk], kb)
			copy(h.stage.mapped[base + c.n_recall * h.row * 2 + j * blk:][:blk], vb)
			L := &m.layers[h.layers[li]]
			append(&regions, vk.BufferCopy{srcOffset = vk.DeviceSize(base + j * blk), dstOffset = vk.DeviceSize((int(L.k_off) + (c.n_sink + j * HKV_B) * h.row) * 2), size = vk.DeviceSize(blk)})
			append(&regions, vk.BufferCopy{srcOffset = vk.DeviceSize(base + c.n_recall * h.row * 2 + j * blk), dstOffset = vk.DeviceSize((int(L.v_off) + (c.n_sink + j * HKV_B) * h.row) * 2), size = vk.DeviceSize(blk)})
		}
	}
	if len(regions) > 0 {
		cmd_begin(m.ctx, cb, true)
		vk.CmdCopyBuffer(cb, h.stage.buf, m.kvbuf.buf, u32(len(regions)), raw_data(regions))
		cmd_barrier(cb)
		cmd_end(cb)
		submit_wait(m.ctx, cb)
	}
	h.recall_blocks = n_use
	h.steps_since = 0
	h.last_refresh_cold = h.cold_blocks
	h.n_refresh += 1
	h.n_uploaded += len(regions) / 2
	h.refresh_ns += time.duration_nanoseconds(time.tick_since(t0))
}

// Records query save + HorizonKV attention for one layer (K/V already written to explicit slots).
hkv_record_attn :: proc(m: ^GenModel, cb: vk.CommandBuffer, L: ^GenLayer, M: u32, head_gate: bool) {
	h := m.hkv
	a := &m.act
	qrow := vk.DeviceSize(m.n_head * m.hd * 4)
	qc := vk.BufferCopy{srcOffset = vk.DeviceSize(a.q + (M - 1) * m.n_head * m.hd) * 4, dstOffset = vk.DeviceSize(L.hkv_idx) * qrow, size = qrow}
	vk.CmdCopyBuffer(cb, m.acts.buf, h.qbuf.buf, 1, &qc)
	pa := [18]u32{
		a.q, m.n_head * m.hd, L.k_off, L.v_off, a.mid, head_gate ? a.agate : 0xFFFFFFFF, m.n_head,
		m.n_head, m.n_kv, m.hd, u32(h.cfg.n_sink), h.sink_v, u32(h.recall_blocks * HKV_B), u32(h.cfg.n_sink + h.cfg.n_recall), h.ring_v, h.cs,
		f32w(1.0 / math.sqrt(f32(m.hd))), f32w(m.quirks.attn_softcap),
	}
	cmd_dispatch(cb, m.ctx, h.p_attn, m.n_head, M, 1, pa[:])
	cmd_barrier(cb)
}
