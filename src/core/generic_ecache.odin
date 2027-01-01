package gojo_core

// Hot-expert VRAM cache for routed MoE layers whose fused expert tensors do not fit in VRAM (InfiX-V1 MXFP4 121 GB on 20 GB
// VRAM, IQ2 in RAM).  The experts stay zero-copy in the mmap'd GGUF (pinned by the page cache / streamed from NVMe); every such
// layer owns a slab of `slots` expert slots in VRAM.  Per layer and forward step:
//   1. record router + top-K on the GPU, read the chosen expert ids back (one submit)
//   2. look the unique experts up in the slab; copy the misses (gate / up / down rows) from the mmap into victim slots
//      (decayed hit score, experts needed by this step are never evicted)
//   3. write the remapped slot ids to mo.ids and run the GPU expert FFN + shared expert + combine on the slab
// If one step needs more unique experts than the slab has slots (long prefill batch) the layer falls back to the CPU worker
// path for that step.  Exact by construction: the same kernels run on the same bytes as the fully-resident GPU MoE path.

import "core:fmt"
import "core:os"
import "core:slice"
import vk "vendor:vulkan"

GEN_ECACHE_DECAY :: f32(0.95)

@(private = "file")
tn_ :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}

GenECache :: struct {
	slots:    u32,
	slab:     Buffer,
	bda:      u64,
	src:      [3]^GGUF_Tensor, // gate / up / down fused tensors (mmap)
	stride:   [3]u32,          // bytes per expert
	map_:     []i32,           // expert -> slot (-1 = not resident)
	owner:    []i32,           // slot -> expert (-1 = free)
	score:    []f32,
	hits, misses, fallbacks: u64,
}

@(private = "file")
ecache_expert_bytes :: proc(m: ^GenModel, il: int) -> (eb, small: int, ok: bool) {
	g := &m.gguf
	cost, cok := gen_moe_gpu_cost(m, il)
	if !cok do return 0, 0, false
	gt, ut, dt := gguf_tensor(g, tn_(il, "ffn_gate_exps.weight")), gguf_tensor(g, tn_(il, "ffn_up_exps.weight")), gguf_tensor(g, tn_(il, "ffn_down_exps.weight"))
	ne := int(m.n_expert)
	eb = (len(gt.data) + len(ut.data) + len(dt.data)) / ne
	small = cost - (len(gt.data) + len(ut.data) + len(dt.data))
	return eb, small, true
}

// Called at the end of gen_gpu_plan: layers whose MoE did not fit become cached layers with as many slots as the left-over VRAM holds.
gen_ecache_plan :: proc(m: ^GenModel, budget: int, used: ^int) {
	if gen_env_on("GOJO_GEN_NO_ECACHE") || m.n_expert == 0 do return
	cand: [dynamic]int
	defer delete(cand)
	eb_max, small_tot := 0, 0
	for il in 0 ..< int(m.n_layer) {
		L := &m.layers[il]
		if !L.on_gpu || !L.is_moe || L.moe_gpu do continue
		eb, small, ok := ecache_expert_bytes(m, il)
		if !ok do continue
		append(&cand, il)
		eb_max = max(eb_max, eb)
		small_tot += small
	}
	if len(cand) == 0 do return
	scratch := m.gpu_moe ? 0 : int(m.ubatch * m.n_expert_used) * int(m.n_ff_exp * 3 + m.n_embd) * 4
	left := budget - used^ - small_tot - scratch
	slots := 0
	if left > 0 do slots = left / (len(cand) * eb_max)
	if v := os.get_env("GOJO_EXPERT_CACHE_SLOTS", context.temp_allocator); v != "" do slots = atoi(v)
	slots = min(slots, int(m.n_expert))
	if slots < 1 do return
	for il in cand {
		L := &m.layers[il]
		L.moe_cache = true
		L.ec = new(GenECache)
		L.ec.slots = u32(slots)
	}
	used^ += scratch + small_tot + slots * len(cand) * eb_max
	m.gpu_moe = true
	fmt.eprintfln("generic: hot-expert cache on %d MoE layers: %d/%d experts resident per layer (%.1f MiB slabs)",
		len(cand), slots, m.n_expert, f64(slots * len(cand) * eb_max) / (1 << 20))
}

gen_ecache_init :: proc(m: ^GenModel, il: int, L: ^GenLayer) {
	ec := L.ec
	g := &m.gguf
	ec.src = {gguf_tensor(g, tn_(il, "ffn_gate_exps.weight")), gguf_tensor(g, tn_(il, "ffn_up_exps.weight")), gguf_tensor(g, tn_(il, "ffn_down_exps.weight"))}
	ne := int(m.n_expert)
	tot := 0
	for i in 0 ..< 3 {
		ec.stride[i] = u32(len(ec.src[i].data) / ne)
		tot += int(ec.stride[i]) * int(ec.slots)
	}
	ec.slab = buffer_create(m.ctx, max(tot, 256), .Device, bda = true)
	ec.bda = buffer_address(m.ctx, ec.slab)
	ec.map_ = make([]i32, ne)
	ec.owner = make([]i32, ec.slots)
	ec.score = make([]f32, ec.slots)
	for i in 0 ..< ne do ec.map_[i] = -1
	for i in 0 ..< int(ec.slots) do ec.owner[i] = -1
	L.g_e_stride = ec.stride
	// GenMat.byte_off is relative to the weights buffer; gen_moe_mv adds m.w_bda back (wrapping u64 arithmetic is exact)
	base := ec.bda - m.w_bda
	L.g_e_gate.byte_off = base
	L.g_e_up.byte_off = base + u64(ec.stride[0]) * u64(ec.slots)
	L.g_e_down.byte_off = base + (u64(ec.stride[0]) + u64(ec.stride[1])) * u64(ec.slots)
	if m.ec_up.staging.size == 0 do uploader_init(m.ctx, &m.ec_up, 32 << 20)
}

gen_ecache_destroy :: proc(m: ^GenModel) {
	for &L in m.layers {
		if L.ec == nil do continue
		if L.ec.slab.size > 0 do buffer_destroy(m.ctx, &L.ec.slab)
		delete(L.ec.map_); delete(L.ec.owner); delete(L.ec.score)
		free(L.ec)
		L.ec = nil
	}
	if m.ec_up.staging.size > 0 do uploader_destroy(m.ctx, &m.ec_up)
}

// Routed MoE of a cached layer on the GPU. Returns false (cb re-begun, a.xn intact) when the step needs more unique experts than
// slots so the caller runs the CPU path instead.  On true the result is in a.op_out and cb is in the recording state.
gen_ecache_layer :: proc(m: ^GenModel, cb: vk.CommandBuffer, L: ^GenLayer, M: u32) -> bool {
	ec := L.ec
	c := m.ctx
	mo := &m.moe_act
	J := int(M * m.n_expert_used)
	// 1. route on the GPU, read the ids back
	gen_gpu_moe_route(m, cb, L, M)
	rd := vk.BufferCopy{srcOffset = vk.DeviceSize(mo.ids * 4), dstOffset = 0, size = vk.DeviceSize(J * 4)}
	vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &rd)
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	cmd_end(cb)
	submit_wait(c, cb)
	ids := slice.clone(([^]u32)(m.io.mapped)[:J], context.temp_allocator)

	// 2. residency
	ne := int(m.n_expert)
	need := make([]bool, ne, context.temp_allocator)
	uniq := 0
	for e in ids {
		if int(e) >= ne do continue
		if !need[e] {need[e] = true; uniq += 1}
	}
	if uniq > int(ec.slots) {
		ec.fallbacks += 1
		cmd_begin(c, cb, true)
		return false
	}
	for s in 0 ..< int(ec.slots) do ec.score[s] *= GEN_ECACHE_DECAY
	for e in 0 ..< ne {
		if !need[e] do continue
		if ec.map_[e] >= 0 {
			ec.hits += 1
			ec.score[ec.map_[e]] += 1
			continue
		}
		ec.misses += 1
		victim := -1
		for s in 0 ..< int(ec.slots) {
			if ec.owner[s] < 0 {victim = s; break}
			if need[ec.owner[s]] do continue
			if victim < 0 || ec.score[s] < ec.score[victim] do victim = s
		}
		assert(victim >= 0)
		if ec.owner[victim] >= 0 do ec.map_[ec.owner[victim]] = -1
		ec.owner[victim] = i32(e)
		ec.map_[e] = i32(victim)
		ec.score[victim] = 1
		off := 0
		for i in 0 ..< 3 {
			n := int(ec.stride[i])
			dst := uploader_alloc(c, &m.ec_up, &ec.slab, off + victim * n, n)
			copy(dst, ec.src[i].data[e * n:][:n])
			off += n * int(ec.slots)
		}
	}
	uploader_flush(c, &m.ec_up)

	// 3. remap ids -> slots, run the experts from the slab
	out := ([^]u32)(m.io.mapped)
	for i in 0 ..< J do out[i] = int(ids[i]) < ne ? u32(ec.map_[ids[i]]) : 0
	cmd_begin(c, cb, true)
	ru := vk.BufferCopy{srcOffset = 0, dstOffset = vk.DeviceSize(mo.ids * 4), size = vk.DeviceSize(J * 4)}
	vk.CmdCopyBuffer(cb, m.io.buf, m.acts.buf, 1, &ru)
	ub := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.SHADER_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &ub, 0, nil, 0, nil)
	gen_gpu_moe_rest(m, cb, L, M)
	return true
}
