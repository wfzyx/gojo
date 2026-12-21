package gojo_core

import "core:fmt"
import "core:time"
import vk "vendor:vulkan"

// debug: host -> VRAM bandwidth, copy engine (main and transfer queue) vs shader reads through a device address
cmd_pcieprobe :: proc(ctx: ^VkCtx) {
	SZ :: 1 << 30
	host := buffer_create(ctx, SZ, .Host, true, true)
	dev := buffer_create(ctx, SZ, .Device, true, true)
	dummy := buffer_create(ctx, 4096, .Device)
	vk_bind_buffers(ctx, {&dummy, &dev, &dummy, &dummy, &dummy})
	hb := ([^]u8)(host.mapped)
	for i in 0 ..< SZ do hb[i] = u8(i)
	p := pipeline_create(ctx, "pcieprobe", #load("../../build/shaders/pcieprobe.spv"))
	cb := cmd_alloc(ctx)
	for q in 0 ..< 2 {
		queue := q == 0 ? ctx.queue : ctx.xfer_queue
		xcb := cb
		if q == 1 {
			cbai := vk.CommandBufferAllocateInfo{sType = .COMMAND_BUFFER_ALLOCATE_INFO, commandPool = ctx.xfer_pool, level = .PRIMARY, commandBufferCount = 1}
			vk.AllocateCommandBuffers(ctx.device, &cbai, &xcb)
		}
		for rep in 0 ..< 3 {
			cmd_begin(ctx, xcb, true)
			region := vk.BufferCopy{size = SZ}
			vk.CmdCopyBuffer(xcb, host.buf, dev.buf, 1, &region)
			cmd_end(xcb)
			cbv := xcb
			si := vk.SubmitInfo{sType = .SUBMIT_INFO, commandBufferCount = 1, pCommandBuffers = &cbv}
			t0 := time.tick_now()
			vk.QueueSubmit(queue, 1, &si, ctx.fence)
			vk.WaitForFences(ctx.device, 1, &ctx.fence, true, 30_000_000_000)
			vk.ResetFences(ctx.device, 1, &ctx.fence)
			s := time.duration_seconds(time.tick_since(t0))
			if rep == 2 do fmt.printfln("copy %s queue: %.2f GB/s", q == 0 ? "main" : "transfer", SZ / s / 1e9)
		}
	}
	for src in 0 ..< 2 {
		addr := buffer_address(ctx, src == 0 ? host : dev)
		for wgs in ([]u32{64, 256, 1024, 4096}) {
			s: f64
			for rep in 0 ..< 3 {
				cmd_begin(ctx, cb, true)
				pc := [4]u32{u32(addr), u32(addr >> 32), SZ / 16, 0}
				cmd_dispatch(cb, ctx, p, wgs, 1, 1, pc[:])
				cmd_end(cb)
				t0 := time.tick_now()
				submit_wait(ctx, cb)
				s = time.duration_seconds(time.tick_since(t0))
			}
			fmt.printfln("shader read from %s, %d WGs: %.2f GB/s", src == 0 ? "pinned host" : "VRAM", wgs, SZ / s / 1e9)
		}
	}
}
