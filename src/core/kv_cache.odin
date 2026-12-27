package gojo_core

// Disk-backed prompt KV cache (`gojo serve --kv-cache-dir DIR`, alias --slot-save-path).
//
// File format "GJKV0001" (little endian, written atomically via <name>.tmp + rename):
//   [8]  magic "GJKV0001"
//   u64  model fingerprint  (FNV-1a over arch, n_layer, n_embd, n_head, n_kv, hd, GGUF file size)
//   u64  n_toks
//   u64  payload bytes
//   i32  tokens[n_toks]
//   u8   payload[]          (per-backend raw KV rows + recurrent state; layout owned by the backend)
//
// A snapshot is only valid for the exact token list it stores: serve loads the longest snapshot whose tokens are a strict
// prefix of the new prompt and prefills only the remaining suffix.

import "core:fmt"
import "core:os"
import "core:slice"
import "core:strings"
import vk "vendor:vulkan"

KV_MAGIC :: "GJKV0001"
KV_MIN_TOKS :: 64 // prompts shorter than this are never saved / looked up

serve_kv_cache_dir: string // set by main from --kv-cache-dir / --slot-save-path
serve_parallel: int = 1    // set by main from --parallel

KV_Header :: struct #packed {
	magic:   [8]u8,
	fp:      u64,
	n_toks:  u64,
	payload: u64,
}
KV_HDR_SIZE :: size_of(KV_Header)

kv_fingerprint :: proc(arch: string, n_layer, n_embd, n_head, n_kv, hd: u32, file_size: u64) -> u64 {
	h: u64 = 0xcbf29ce484222325
	mix :: proc(h: ^u64, b: u8) {h^ = (h^ ~ u64(b)) * 0x100000001b3}
	for c in transmute([]u8)arch do mix(&h, c)
	mix(&h, 0)
	vals := [7]u64{u64(n_layer), u64(n_embd), u64(n_head), u64(n_kv), u64(hd), file_size, 1}
	for v in vals {
		for i in 0 ..< 8 do mix(&h, u8(v >> u64(i * 8)))
	}
	return h
}

kv_tokens_hash :: proc(toks: []i32) -> u64 {
	h: u64 = 0xcbf29ce484222325
	for t in toks {
		for i in 0 ..< 4 do h = (h ~ u64(u8(u32(t) >> u32(i * 8)))) * 0x100000001b3
	}
	return h
}

kv_cache_path :: proc(dir: string, fp: u64, toks: []i32) -> string {
	return fmt.tprintf("%s/%016x-%d-%016x.gjkv", strings.trim_right(dir, "/"), fp, len(toks), kv_tokens_hash(toks))
}

// ------------------------------------------------------------------------------------------------ writer / reader

KV_Writer :: struct {
	f:       ^os.File,
	tmp:     string,
	path:    string,
	n_toks:  int,
	fp:      u64,
	written: u64,
}

kv_begin_write :: proc(path: string, fp: u64, toks: []i32) -> (w: KV_Writer, ok: bool) {
	if i := strings.last_index_byte(path, '/'); i > 0 do _ = os.make_directory_all(path[:i])
	w.path = path
	w.tmp = fmt.tprintf("%s.tmp", path)
	w.fp = fp
	w.n_toks = len(toks)
	f, err := os.open(w.tmp, {.Write, .Create, .Trunc}, {.Read_User, .Write_User, .Read_Group, .Read_Other})
	if err != nil do return
	w.f = f
	hdr := KV_Header{fp = fp, n_toks = u64(len(toks))}
	copy(hdr.magic[:], KV_MAGIC)
	if _, e := os.write(f, slice.bytes_from_ptr(&hdr, size_of(hdr))); e != nil {kv_abort(&w); return}
	if _, e := os.write(f, slice.to_bytes(toks)); e != nil {kv_abort(&w); return}
	return w, true
}

kv_write :: proc(w: ^KV_Writer, data: []u8) -> bool {
	if len(data) == 0 do return true
	_, e := os.write(w.f, data)
	w.written += u64(len(data))
	return e == nil
}

kv_abort :: proc(w: ^KV_Writer) {
	if w.f != nil {os.close(w.f); w.f = nil}
	_ = os.remove(w.tmp)
}

// Patch the payload size into the header, close, and atomically publish.
kv_commit :: proc(w: ^KV_Writer) -> bool {
	pl := w.written
	if _, e := os.write_at(w.f, slice.bytes_from_ptr(&pl, 8), 24); e != nil {kv_abort(w); return false}
	os.close(w.f)
	w.f = nil
	if os.rename(w.tmp, w.path) != nil {_ = os.remove(w.tmp); return false}
	return true
}

KV_Reader :: struct {
	f:       ^os.File,
	n_toks:  int,
	payload: u64,
	off:     i64,
}

// Opens `path`, checks magic, fingerprint, sizes and that the stored tokens are a strict prefix of `toks`.
kv_begin_read :: proc(path: string, fp: u64, toks: []i32) -> (r: KV_Reader, ok: bool) {
	f, err := os.open(path)
	if err != nil do return
	hdr: KV_Header
	if n, e := os.read_at(f, slice.bytes_from_ptr(&hdr, size_of(hdr)), 0); e != nil || n != size_of(hdr) {os.close(f); return}
	n := int(hdr.n_toks)
	sz, serr := os.file_size(f)
	if serr != nil || string(hdr.magic[:]) != KV_MAGIC || hdr.fp != fp || n <= 0 || n >= len(toks) ||
	   i64(KV_HDR_SIZE + n * 4) + i64(hdr.payload) != sz {
		os.close(f)
		return
	}
	stored := make([]i32, n, context.temp_allocator)
	if rn, e := os.read_at(f, slice.to_bytes(stored), KV_HDR_SIZE); e != nil || rn != n * 4 || !slice.equal(stored, toks[:n]) {
		os.close(f)
		return
	}
	return KV_Reader{f = f, n_toks = n, payload = hdr.payload, off = i64(KV_HDR_SIZE + n * 4)}, true
}

kv_read :: proc(r: ^KV_Reader, dst: []u8) -> bool {
	if len(dst) == 0 do return true
	n, e := os.read_at(r.f, dst, r.off)
	r.off += i64(len(dst))
	return e == nil && n == len(dst)
}

kv_end_read :: proc(r: ^KV_Reader) {
	if r.f != nil {os.close(r.f); r.f = nil}
}

// ------------------------------------------------------------------------------------------------ directory scan

KV_Cand :: struct {
	path:   string,
	n_toks: int,
}

// All snapshots in `dir` whose stored tokens are a strict prefix of `toks`, longest first (strings in temp allocator).
// Model fingerprints are NOT checked here (the backend's kv_load rejects foreign files).
kv_find_candidates :: proc(dir: string, toks: []i32) -> []KV_Cand {
	cands := make([dynamic]KV_Cand, context.temp_allocator)
	hd, err := os.open(dir)
	if err != nil do return nil
	defer os.close(hd)
	entries, rerr := os.read_dir(hd, -1, context.temp_allocator)
	if rerr != nil do return nil
	for e in entries {
		if e.type == .Directory || !strings.has_suffix(e.name, ".gjkv") do continue
		full := fmt.tprintf("%s/%s", strings.trim_right(dir, "/"), e.name)
		f, oerr := os.open(full)
		if oerr != nil do continue
		hdr: KV_Header
		n, rerr2 := os.read_at(f, slice.bytes_from_ptr(&hdr, size_of(hdr)), 0)
		if rerr2 != nil || n != size_of(hdr) || string(hdr.magic[:]) != KV_MAGIC || hdr.n_toks == 0 || int(hdr.n_toks) >= len(toks) {
			os.close(f)
			continue
		}
		nt := int(hdr.n_toks)
		stored := make([]i32, nt, context.temp_allocator)
		rn, rerr3 := os.read_at(f, slice.to_bytes(stored), KV_HDR_SIZE)
		os.close(f)
		if rerr3 == nil && rn == nt * 4 && slice.equal(stored, toks[:nt]) do append(&cands, KV_Cand{path = full, n_toks = nt})
	}
	slice.sort_by(cands[:], proc(a, b: KV_Cand) -> bool {return a.n_toks > b.n_toks})
	return cands[:]
}

// ------------------------------------------------------------------------------------------------ GenModel backend

generic_kv_fingerprint :: proc(m: ^GenModel) -> u64 {
	return kv_fingerprint(m.arch, m.n_layer, m.n_embd, m.n_head, m.n_kv, m.hd, u64(len(m.gguf.mapping)))
}

@(private = "file")
gkv_supported :: proc(m: ^GenModel) -> bool {
	return m.dory == nil && !m.has_mla && !m.engram.enabled
}

// Device -> host copy of `n` bytes of `src` starting at `src_off`, staged through the host `io` buffer.
gen_gpu_read :: proc(m: ^GenModel, src: vk.Buffer, src_off: int, dst: []u8) {
	chunk := min(m.io.size, 16 << 20) & ~int(3)
	for done := 0; done < len(dst); done += chunk {
		n := min(chunk, len(dst) - done)
		cb := m.work_cb
		cmd_begin(m.ctx, cb, true)
		rg := vk.BufferCopy{srcOffset = vk.DeviceSize(src_off + done), dstOffset = 0, size = vk.DeviceSize(n)}
		vk.CmdCopyBuffer(cb, src, m.io.buf, 1, &rg)
		hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
		cmd_end(cb)
		submit_wait(m.ctx, cb)
		copy(dst[done:done + n], m.io.mapped[:n])
	}
}

// Host -> device copy into `dst` at `dst_off`, staged through the host `io` buffer.
gen_gpu_write :: proc(m: ^GenModel, dst: vk.Buffer, dst_off: int, src: []u8) {
	chunk := min(m.io.size, 16 << 20) & ~int(3)
	for done := 0; done < len(src); done += chunk {
		n := min(chunk, len(src) - done)
		copy(m.io.mapped[:n], src[done:done + n])
		cb := m.work_cb
		cmd_begin(m.ctx, cb, true)
		rg := vk.BufferCopy{srcOffset = 0, dstOffset = vk.DeviceSize(dst_off + done), size = vk.DeviceSize(n)}
		vk.CmdCopyBuffer(cb, m.io.buf, dst, 1, &rg)
		cmd_end(cb)
		submit_wait(m.ctx, cb)
	}
}

// Saves the model's current state, which must hold exactly `toks`, to `path`.
generic_kv_save :: proc(ud: rawptr, path: string, toks: []i32) -> bool {
	m := (^GenModel)(ud)
	n := len(toks)
	if !gkv_supported(m) || n == 0 || int(m.pos) != n do return false
	row := int(m.n_kv * m.hd)
	w, ok := kv_begin_write(path, generic_kv_fingerprint(m), toks)
	if !ok do return false
	raw_buf := make([]u8, n * row * 2)
	defer delete(raw_buf)
	for &L in m.layers {
		if L.is_attn {
			// raw ring/rows: the first min(n, kv_cap) slots (a wrapped SWA ring is stored whole, slot order preserved)
			rows := min(n, int(L.kv_cap))
			buf := raw_buf[:rows * row * 2]
			rows_u32 := u32(rows)
			if !kv_write(&w, slice.bytes_from_ptr(&rows_u32, 4)) {kv_abort(&w); return false}
			if L.on_gpu {
				gen_gpu_read(m, m.kvbuf.buf, int(L.k_off) * 2, buf)
				if !kv_write(&w, buf) {kv_abort(&w); return false}
				gen_gpu_read(m, m.kvbuf.buf, int(L.v_off) * 2, buf)
				if !kv_write(&w, buf) {kv_abort(&w); return false}
			} else {
				if !kv_write(&w, slice.to_bytes(L.h_k_cache[:rows * row])) || !kv_write(&w, slice.to_bytes(L.h_v_cache[:rows * row])) {kv_abort(&w); return false}
			}
		} else if L.is_gdn {
			if !kv_write(&w, slice.to_bytes(L.gdn.conv_buf)) || !kv_write(&w, slice.to_bytes(L.gdn.state)) {kv_abort(&w); return false}
		} else if m.l_cache > 1 {
			sz := int(m.n_embd * (m.l_cache - 1)) * 4
			if L.on_gpu {
				tmp := make([]u8, sz, context.temp_allocator)
				gen_gpu_read(m, m.acts.buf, int(L.state_off) * 4, tmp)
				if !kv_write(&w, tmp) {kv_abort(&w); return false}
			} else if !kv_write(&w, slice.to_bytes(L.h_sc_state)) {kv_abort(&w); return false}
		}
	}
	return kv_commit(&w)
}

// Resets the model and restores the snapshot at `path` if its tokens are a strict prefix of `toks`.
generic_kv_load :: proc(ud: rawptr, path: string, toks: []i32) -> (loaded_len: int, ok: bool) {
	m := (^GenModel)(ud)
	if !gkv_supported(m) do return 0, false
	r, rok := kv_begin_read(path, generic_kv_fingerprint(m), toks)
	if !rok do return 0, false
	defer kv_end_read(&r)
	n := r.n_toks
	row := int(m.n_kv * m.hd)
	generic_reset(m)
	raw_buf := make([]u8, n * row * 2)
	defer delete(raw_buf)
	for &L in m.layers {
		if L.is_attn {
			rows := min(n, int(L.kv_cap))
			rows_u32: u32
			if !kv_read(&r, slice.bytes_from_ptr(&rows_u32, 4)) || int(rows_u32) != rows do return 0, false // different context size => different ring
			buf := raw_buf[:rows * row * 2]
			if !kv_read(&r, buf) do return 0, false
			if L.on_gpu do gen_gpu_write(m, m.kvbuf.buf, int(L.k_off) * 2, buf)
			else do copy(slice.to_bytes(L.h_k_cache[:rows * row]), buf)
			if !kv_read(&r, buf) do return 0, false
			if L.on_gpu do gen_gpu_write(m, m.kvbuf.buf, int(L.v_off) * 2, buf)
			else do copy(slice.to_bytes(L.h_v_cache[:rows * row]), buf)
		} else if L.is_gdn {
			if !kv_read(&r, slice.to_bytes(L.gdn.conv_buf)) || !kv_read(&r, slice.to_bytes(L.gdn.state)) do return 0, false
		} else if m.l_cache > 1 {
			sz := int(m.n_embd * (m.l_cache - 1)) * 4
			if L.on_gpu {
				tmp := make([]u8, sz, context.temp_allocator)
				if !kv_read(&r, tmp) do return 0, false
				gen_gpu_write(m, m.acts.buf, int(L.state_off) * 4, tmp)
			} else if !kv_read(&r, slice.to_bytes(L.h_sc_state)) do return 0, false
		}
	}
	if r.off != i64(KV_HDR_SIZE + n * 4) + i64(r.payload) do return 0, false
	m.pos = u32(n)
	return n, true
}
