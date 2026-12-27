package gojo_core

import vk "vendor:vulkan"

// In-memory prefix checkpoint for the serve prefix cache (ServeBackend.snap_save / snap_restore).
// A backend lists the regions of its `acts` / `kvbuf` buffers that carry state which later tokens overwrite
// (recurrent conv / DeltaNet state, sliding-window KV rings, pooled keys). Save copies them into one device
// buffer; restore copies them back. Flat per-position KV below the checkpoint position is never touched, so it is not copied.
SnapRegion :: struct {
	in_kv: bool, // false: `acts`, true: `kvbuf`
	off:   u64,  // byte offset in the source buffer
	size:  u64,  // bytes
}

SnapBuf :: struct {
	buf:     Buffer, // lazily allocated device buffer (sum of region sizes)
	regions: [dynamic]SnapRegion,
	pos:     u32,
	ok:      bool,
}

snap_add_acts :: proc(s: ^SnapBuf, off_f32, n_f32: u32) {
	if n_f32 > 0 do append(&s.regions, SnapRegion{false, u64(off_f32) * 4, u64(n_f32) * 4})
}

snap_add_kv_f16 :: proc(s: ^SnapBuf, off_f16, n_f16: u64) {
	if n_f16 > 0 do append(&s.regions, SnapRegion{true, off_f16 * 2, n_f16 * 2})
}

snap_total :: proc(s: ^SnapBuf) -> (t: u64) {
	for r in s.regions do t += r.size
	return
}

@(private = "file")
snap_copy :: proc(ctx: ^VkCtx, cb: vk.CommandBuffer, s: ^SnapBuf, acts, kv: vk.Buffer, to_snap: bool) {
	cmd_begin(ctx, cb, true)
	cmd_barrier(cb) // earlier work (the prefill) must be visible; submit_wait already guarantees it, this is belt and braces
	at: u64 = 0
	for r in s.regions {
		src := r.in_kv ? kv : acts
		region := vk.BufferCopy{srcOffset = vk.DeviceSize(r.off), dstOffset = vk.DeviceSize(at), size = vk.DeviceSize(r.size)}
		if to_snap {
			vk.CmdCopyBuffer(cb, src, s.buf.buf, 1, &region)
		} else {
			region.srcOffset, region.dstOffset = region.dstOffset, region.srcOffset
			vk.CmdCopyBuffer(cb, s.buf.buf, src, 1, &region)
		}
		at += r.size
	}
	cmd_barrier(cb)
	cmd_end(cb)
	submit_wait(ctx, cb)
}

// Copy every region to the snapshot buffer. Records `pos` for the caller.
snap_save_regions :: proc(ctx: ^VkCtx, cb: vk.CommandBuffer, s: ^SnapBuf, acts, kv: ^Buffer, pos: u32) -> bool {
	total := snap_total(s)
	if total == 0 do return false
	if s.buf.size == 0 do s.buf = buffer_create(ctx, int(total), .Device)
	snap_copy(ctx, cb, s, acts.buf, kv.buf, true)
	s.pos = pos
	s.ok = true
	return true
}

snap_restore_regions :: proc(ctx: ^VkCtx, cb: vk.CommandBuffer, s: ^SnapBuf, acts, kv: ^Buffer) -> (pos: u32, ok: bool) {
	if !s.ok || s.buf.size == 0 do return 0, false
	snap_copy(ctx, cb, s, acts.buf, kv.buf, false)
	return s.pos, true
}

snap_invalidate :: proc(s: ^SnapBuf) {s.ok = false}

snap_destroy :: proc(ctx: ^VkCtx, s: ^SnapBuf) {
	buffer_destroy(ctx, &s.buf)
	delete(s.regions)
	s.ok = false
}
