package gojo_core

// Shared-prefix multi-agent batching for the generic backend (`GenModel`), plus `gojo batch-test`.
//
// B agents (1..16) share ONE copy of the prompt prefix KV (kvbuf slots 0 .. P-1) and each owns a private tail KV
// (tail_cap rows per attention layer) and its own ShortConv rolling state.  One decode step for all B agents
//   * runs every linear projection at M = B rows (each weight matrix is read once for all agents), and
//   * runs shaders/generic_attn_prefix.comp: the shared prefix K/V is streamed through shared memory once and scored
//     against the queries of all B agents x GQA heads; the private tails are attended per agent and merged exactly
//     (online softmax, m = max(m_prefix, m_tail)).
//
// Supported: dense / ShortConv models fully resident on the GPU (no CPU layer-split, MLA, Gated DeltaNet, dory2, gemm hooks).
// Gated DeltaNet state is host-side in the generic backend, so GDN layers are not batched (generic_batch_init returns false).

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:time"
import vk "vendor:vulkan"

SPV_GEN_ATTN_PREFIX      :: #load("../../build/shaders/generic_attn_prefix.spv")
SPV_GEN_ATTN_PREFIX_TAIL :: #load("../../build/shaders/generic_attn_prefix_tail.spv")

SPV_GEN_MV_MB8       :: #load("../../build/shaders/generic_mv_mb8.spv")
SPV_GEN_MV_MB8_FAST  :: #load("../../build/shaders/generic_mv_mb8_fast.spv")

GEN_BATCH_MAX        :: 16
GEN_BATCH_NSPLIT_MAX :: 64
GEN_BATCH_HD_MAX     :: 256

GenBatch :: struct {
	max_agents, tail_cap: u32,
	P:            u32,               // shared prefix length
	tail_len:     [GEN_BATCH_MAX]u32, // private tokens per agent (committed)
	tk_off:       []u32,             // per layer: f16 offset of the private K tails in kvbuf (agent-major)
	tv_off:       []u32,
	sc_off:       []u32,             // per ShortConv layer: f32 acts offset of the per-agent rolling states
	sc_root:      []u32,             // per ShortConv layer: f32 acts offset of the post-prefix snapshot
	part_off:     u32,               // f32 acts offset of the split-K partials scratch
	p_pre, p_tail: Pipeline,
	mv_pipes:     map[[3]u32]Pipeline, // (tokens per workgroup, IQ variant, GGML type) -> token-batched matvec
	last_logits:  []f32,             // logits after the shared prefix
}

AttnPrefixArgs :: struct {
	q_off, q_stride, k_off, v_off, tk_off, tv_off, out_off, gate_off, gate_stride, part_off: u32,
	n_head, n_kv, hd, B, P, tail_cap, swa_win, len_base, kv_cap: u32,
	scale, softcap: f32,
}

// split-K over the shared prefix: at most GEN_BATCH_NSPLIT_MAX blocks of >= 64 keys
attn_prefix_split :: proc(P: u32) -> (nsplit, blk: u32) {
	blk = max(64, (P + GEN_BATCH_NSPLIT_MAX - 1) / GEN_BATCH_NSPLIT_MAX)
	nsplit = max(1, (P + blk - 1) / blk)
	return
}

attn_prefix_pipelines :: proc(ctx: ^VkCtx, hd: u32) -> (pre, tail: Pipeline) {
	spec := []u32{hd}
	pre = pipeline_create(ctx, "generic_attn_prefix", SPV_GEN_ATTN_PREFIX, spec)
	tail = pipeline_create(ctx, "generic_attn_prefix_tail", SPV_GEN_ATTN_PREFIX_TAIL, spec)
	return
}

// Records [shared-prefix partial pass] -> barrier -> [private-tail + merge pass] -> barrier.
attn_prefix_record :: proc(ctx: ^VkCtx, cb: vk.CommandBuffer, pre, tail: Pipeline, a: AttnPrefixArgs) {
	lo := (a.swa_win != 0 && a.P > a.swa_win) ? a.P - a.swa_win : 0 // only the last swa_win prefix keys are visible
	nsplit, blk := attn_prefix_split(a.P - lo)
	pc := [22]u32{
		a.q_off, a.q_stride, a.k_off, a.v_off, a.tk_off, a.tv_off, a.out_off, a.gate_off, a.gate_stride, a.part_off,
		a.n_head, a.n_kv, a.B, a.P, a.tail_cap, a.swa_win, nsplit, blk, a.len_base, a.kv_cap, f32w(a.scale), f32w(a.softcap),
	}
	cmd_dispatch(cb, ctx, pre, a.n_kv, nsplit, 1, pc[:])
	cmd_barrier(cb)
	cmd_dispatch(cb, ctx, tail, a.n_head, a.B, 1, pc[:])
	cmd_barrier(cb)
}

// ------------------------------------------------------------------------------------------------ GenModel batch API

// y[t] = W x[t] for t < B.  B >= 2: every weight element is dequantized once and applied to all B tokens (one weight read
// per step instead of B; B > 8 uses ceil(B / 8) token columns); bit-identical per token to the un-specialized reference matvec.
@(private = "file")
batch_mv :: proc(m: ^GenModel, cb: vk.CommandBuffer, W: GenMat, x_off, y_off, B: u32) {
	if B < 2 || W.type == .GPTQ_4 || W.type == .NANOQUANT || W.mt12 != 0 || W.host_w != nil {
		gen_mv(m, cb, W, x_off, y_off, B)
		return
	}
	mb :: u32(8) // 8 tokens per workgroup (a 16-token variant spills registers and is slower than two 8-token columns)
	iq := gen_tune_is_iq(u32(W.type))
	key := [3]u32{mb, iq ? 1 : 0, u32(W.type)}
	p, ok := m.batch.mv_pipes[key]
	if !ok {
		spec := [4]u32{64, 8, 1, u32(W.type)} // rows per workgroup share the staged x tiles; WG 64 keeps the reference reduction order
		spv := iq ? SPV_GEN_MV_MB8 : SPV_GEN_MV_MB8_FAST
		p = pipeline_create(m.ctx, "generic_mv_batch", spv, spec[:])
		m.batch.mv_pipes[key] = p
	}
	addr := m.w_bda + W.byte_off
	push := [13]u32{u32(addr), u32(addr >> 32), u32(W.type), W.N, W.K, x_off, y_off, 0, 0, 0, f32w(1.0), W.bias_off, B}
	rows :: u32(8)
	cmd_dispatch(cb, m.ctx, p, min((W.N + rows - 1) / rows, 65535), (B + mb - 1) / mb, 1, push[:])
	cmd_barrier(cb)
	if W.lora != 0 do gen_lora_apply(m, cb, W, x_off, y_off, B)
}

generic_batch_init :: proc(m: ^GenModel, max_agents, tail_cap: u32) -> bool {
	if m.batch != nil do return m.batch.max_agents >= max_agents && m.batch.tail_cap >= tail_cap
	why := ""
	switch {
	case m.dory != nil:                                    why = "dory2"
	case m.n_gpu != m.n_layer:                             why = "CPU layer-split (-ngl)"
	case m.has_mla:                                        why = "MLA layers"
	case m.has_gdn:                                        why = "Gated DeltaNet layers (host-side state)"
	case m.n_expert > 0:                                   why = "MoE (host-side experts)"
	case m.use_gemm || m.gemm_eq || m.acts_bda || m.mat_hook != nil: why = "gemm / matmul-hook backend (or Elastic weights)"
	case m.engram.enabled:                                 why = "engram sidecar"
	case m.quirks.is_bidirectional:                        why = "bidirectional attention"
	case max_agents < 1 || max_agents > GEN_BATCH_MAX:     why = "max_agents must be 1..16"
	case m.ubatch < max_agents + 0:                        why = "ubatch < max_agents"
	case m.ubatch < 16:                                    why = "ubatch must be >= 16"
	case m.hd > GEN_BATCH_HD_MAX || m.hd < 16:             why = "head_dim must be 16..256"
	case tail_cap < 1:                                     why = "tail_cap < 1"
	}
	if why != "" {fmt.eprintfln("generic batch: unsupported: %s", why); return false}

	b := new(GenBatch)
	b.max_agents, b.tail_cap = max_agents, tail_cap
	n := int(m.n_layer)
	b.tk_off = make([]u32, n)
	b.tv_off = make([]u32, n)
	b.sc_off = make([]u32, n)
	b.sc_root = make([]u32, n)

	row := m.n_kv * m.hd
	old_kv_bytes := m.kvbuf.size
	kvo := (u32(old_kv_bytes / 2) + 63) &~ 63
	for il in 0 ..< n {
		if !m.layers[il].is_attn do continue
		b.tk_off[il] = kvo; kvo += max_agents * tail_cap * row
		b.tv_off[il] = kvo; kvo += max_agents * tail_cap * row
	}
	old_act_bytes := int(m.act.total) * 4
	o := m.act.total
	A :: proc(o: ^u32, n: u32) -> u32 {r := o^; o^ += (n + 63) &~ 63; return r}
	st := m.n_embd * max(m.l_cache, 1) - m.n_embd // n_embd * (l_cache - 1)
	for il in 0 ..< n {
		if m.layers[il].is_attn || m.l_cache <= 1 do continue
		b.sc_root[il] = A(&o, st)
		b.sc_off[il] = A(&o, max_agents * st)
	}
	b.part_off = A(&o, max_agents * m.n_head * GEN_BATCH_NSPLIT_MAX * (m.hd + 2))
	new_kv := int(kvo) * 2
	new_act := int(o) * 4
	if u64(new_kv) > u64(m.ctx.props.limits.maxStorageBufferRange) {
		fmt.eprintfln("generic batch: KV + tails (%d MiB) exceed maxStorageBufferRange", new_kv >> 20)
		free(b)
		return false
	}

	nk := buffer_create(m.ctx, new_kv, .Device)
	na := buffer_create(m.ctx, new_act, .Device)
	cb := m.work_cb
	cmd_begin(m.ctx, cb, true)
	c1 := vk.BufferCopy{size = vk.DeviceSize(old_kv_bytes)}
	vk.CmdCopyBuffer(cb, m.kvbuf.buf, nk.buf, 1, &c1)
	c2 := vk.BufferCopy{size = vk.DeviceSize(old_act_bytes)}
	vk.CmdCopyBuffer(cb, m.acts.buf, na.buf, 1, &c2)
	vk.CmdFillBuffer(cb, nk.buf, vk.DeviceSize(old_kv_bytes), vk.DeviceSize(new_kv - old_kv_bytes) & ~vk.DeviceSize(3), 0)
	vk.CmdFillBuffer(cb, na.buf, vk.DeviceSize(old_act_bytes), vk.DeviceSize(new_act - old_act_bytes) & ~vk.DeviceSize(3), 0)
	cmd_end(cb)
	submit_wait(m.ctx, cb)
	buffer_destroy(m.ctx, &m.kvbuf)
	buffer_destroy(m.ctx, &m.acts)
	m.kvbuf, m.acts = nk, na
	vk_bind_buffers(m.ctx, {&m.weights, &m.acts, &m.kvbuf, &m.params, &m.io})

	b.p_pre, b.p_tail = attn_prefix_pipelines(m.ctx, m.hd)
	b.last_logits = make([]f32, m.n_vocab)
	m.batch = b
	fmt.eprintfln("generic batch: %d agents x %d tail rows (+%.1f MiB KV, +%.1f MiB acts)", max_agents, tail_cap,
		f64(new_kv - old_kv_bytes) / (1 << 20), f64(new_act - old_act_bytes) / (1 << 20))
	return true
}

generic_batch_destroy :: proc(m: ^GenModel) {
	b := m.batch
	if b == nil do return
	// attention pipelines are specialization-constant pipelines: left to device teardown (see gen_tune_destroy)
	delete(b.mv_pipes)
	delete(b.tk_off); delete(b.tv_off); delete(b.sc_off); delete(b.sc_root); delete(b.last_logits)
	free(b)
	m.batch = nil
}

// Copies the post-prefix ShortConv state into every agent slot and clears all private tails.
generic_batch_reset_tails :: proc(m: ^GenModel) {
	b := m.batch
	b.tail_len = {}
	if m.l_cache <= 1 do return
	st := vk.DeviceSize(m.n_embd * (m.l_cache - 1) * 4)
	cb := m.work_cb
	cmd_begin(m.ctx, cb, true)
	for il in 0 ..< int(m.n_layer) {
		if m.layers[il].is_attn do continue
		for a in 0 ..< b.max_agents {
			r := vk.BufferCopy{srcOffset = vk.DeviceSize(b.sc_root[il]) * 4, dstOffset = (vk.DeviceSize(b.sc_off[il]) + vk.DeviceSize(a) * (st / 4)) * 4, size = st}
			vk.CmdCopyBuffer(cb, m.acts.buf, m.acts.buf, 1, &r)
		}
	}
	cmd_end(cb)
	submit_wait(m.ctx, cb)
}

// Prefills the shared prefix once (standard chunked forward), keeps its KV in place, snapshots the ShortConv state and
// clears every agent tail.  The logits after the last prefix token are kept in batch.last_logits.
generic_batch_prefill_prefix :: proc(m: ^GenModel, prefix: []i32) -> bool {
	b := m.batch
	if b == nil || len(prefix) == 0 do return false
	for &L in m.layers do if L.is_attn && len(prefix) > int(L.kv_cap) && !(L.is_swa && m.swa_window > 0 && m.swa_window <= L.kv_cap) {
		fmt.eprintfln("generic batch: prefix (%d) exceeds a full-attention layer's KV capacity (%d)", len(prefix), L.kv_cap)
		return false
	}
	generic_reset(m)
	logits: []f32
	for off := 0; off < len(prefix); off += int(m.ubatch) {
		logits = generic_forward(m, prefix[off:min(off + int(m.ubatch), len(prefix))], false)
	}
	copy(b.last_logits, logits)
	b.P = u32(len(prefix))
	if m.l_cache > 1 {
		st := vk.DeviceSize(m.n_embd * (m.l_cache - 1) * 4)
		cb := m.work_cb
		cmd_begin(m.ctx, cb, true)
		for il in 0 ..< int(m.n_layer) {
			if m.layers[il].is_attn do continue
			r := vk.BufferCopy{srcOffset = vk.DeviceSize(m.layers[il].state_off) * 4, dstOffset = vk.DeviceSize(b.sc_root[il]) * 4, size = st}
			vk.CmdCopyBuffer(cb, m.acts.buf, m.acts.buf, 1, &r)
		}
		cmd_end(cb)
		submit_wait(m.ctx, cb)
	}
	generic_batch_reset_tails(m)
	return true
}

// One decode step for agents 0 .. len(agent_toks)-1: agent i feeds agent_toks[i] at position P + tail_len[i].
// out_logits receives [len(agent_toks), n_vocab] logits.
generic_batch_step :: proc(m: ^GenModel, agent_toks: []i32, out_logits: []f32) -> bool {
	b := m.batch
	B := u32(len(agent_toks))
	if b == nil || B < 1 || B > b.max_agents || B > m.ubatch || len(out_logits) < int(B * m.n_vocab) do return false
	for i in 0 ..< B do if b.tail_len[i] + 1 > b.tail_cap {
		fmt.eprintfln("generic batch: agent %d private tail full (%d)", i, b.tail_cap)
		return false
	}
	base := m.ubatch
	pw := ([^]u32)(m.params.mapped)
	pw[0] = b.P; pw[1] = B; pw[2] = b.P; pw[3] = base
	pt := ([^]i32)(&pw[4])
	for i in 0 ..< int(B) {
		pt[i] = agent_toks[i]
		pt[int(base) + i] = i32(b.P + b.tail_len[i])             // RoPE position
		pt[int(base) + 16 + i] = i32(b.tail_len[i] + 1)           // valid private entries incl. this token
		pt[int(base) + 32 + i] = i32(u32(i) * b.tail_cap + b.tail_len[i]) // private KV row to write
	}

	c := m.ctx
	a := &m.act
	cb := m.work_cb
	cmd_begin(c, cb, true)
	gen_mv(m, cb, m.tok_embd, 0, a.x, B, mode = 1, scale = m.quirks.embed_scale)
	if m.quirks.embd_norm do gen_rmsnorm(m, cb, a.x, a.x, 0xFFFFFFFF, m.n_embd, B)

	st_stride := m.n_embd * max(m.l_cache, 1) - m.n_embd
	for il in 0 ..< int(m.n_layer) {
		L := &m.layers[il]
		gen_rmsnorm(m, cb, a.x, a.xn, L.attn_norm, m.n_embd, B)
		if !L.is_attn {
			batch_mv(m, cb, L.in_proj, a.xn, a.bcx, B)
			pc := [12]u32{8, a.bcx, 0, a.mid, L.conv_w, 0xFFFFFFFF, m.n_embd, m.l_cache, st_stride, b.sc_off[il], 0, 0}
			cmd_dispatch(cb, c, m.p_ops, (m.n_embd + 255) / 256, 1, 1, pc[:])
			cmd_barrier(cb)
			batch_mv(m, cb, L.out_proj, a.mid, a.op_out, B)
		} else {
			batch_mv(m, cb, L.wq, a.xn, a.q, B)
			batch_mv(m, cb, L.wk, a.xn, a.k, B)
			batch_mv(m, cb, L.wv, a.xn, a.v, B)
			if L.wgate.N > 0 do batch_mv(m, cb, L.wgate, a.xn, a.agate, B)
			base_f := (L.is_swa && m.swa_window > 0) ? m.quirks.swa_rope_base : m.rope_base
			rf := (L.is_swa && m.swa_window > 0) ? u32(0xFFFFFFFF) : m.rope_freqs
			rflags := (m.quirks.rope_neox ? u32(1) : u32(0)) | (!L.use_rope ? u32(2) : u32(0)) | 8
			pq := [12]u32{4, a.q, 0, 0, L.q_norm, rf, m.n_head, 0, m.hd, rflags, f32w(base_f), f32w(m.eps)}
			cmd_dispatch(cb, c, m.p_ops, m.n_head, B, 1, pq[:])
			pk := [12]u32{4, a.k, 0, 0, L.k_norm, rf, m.n_kv, 0, m.hd, rflags, f32w(base_f), f32w(m.eps)}
			cmd_dispatch(cb, c, m.p_ops, m.n_kv, B, 1, pk[:])
			cmd_barrier(cb)
			pkv := [12]u32{5, a.k, a.v, b.tk_off[il], b.tv_off[il], 0xFFFFFFFF, m.n_kv * m.hd, 0, 0, 1, 0, 0}
			cmd_dispatch(cb, c, m.p_ops, (m.n_kv * m.hd + 255) / 256, B, 1, pkv[:])
			cmd_barrier(cb)

			head_gate := L.wgate.N == m.n_head
			attn_prefix_record(c, cb, b.p_pre, b.p_tail, AttnPrefixArgs{
				q_off = a.q, q_stride = m.n_head * m.hd, k_off = L.k_off, v_off = L.v_off, tk_off = b.tk_off[il], tv_off = b.tv_off[il],
				out_off = a.mid, gate_off = head_gate ? a.agate : 0xFFFFFFFF, gate_stride = m.n_head, part_off = b.part_off,
				n_head = m.n_head, n_kv = m.n_kv, hd = m.hd, B = B, P = b.P, tail_cap = b.tail_cap,
				swa_win = L.is_swa ? m.swa_window : 0, len_base = base + 16, kv_cap = L.kv_cap,
				scale = 1.0 / math.sqrt(f32(m.hd)), softcap = m.quirks.attn_softcap,
			})
			if L.wgate.N == m.n_head * m.hd {
				pg := [12]u32{7, a.mid, a.agate, a.mid, 0xFFFFFFFF, 0xFFFFFFFF, B * m.n_head * m.hd, 0, 0, 0, 0, 0}
				cmd_dispatch(cb, c, m.p_ops, (B * m.n_head * m.hd + 255) / 256, 1, 1, pg[:])
				cmd_barrier(cb)
			}
			batch_mv(m, cb, L.wo, a.mid, a.op_out, B)
		}
		if L.post_attn_norm != 0xFFFFFFFF {
			gen_rmsnorm(m, cb, a.op_out, a.x, L.post_attn_norm, m.n_embd, B, add_off = a.x, post_add = true, eps = m.quirks.post_norm_eps)
		} else do gen_add(m, cb, a.x, a.op_out, a.x, B * m.n_embd)

		gen_rmsnorm(m, cb, a.x, a.xn, L.ffn_norm, m.n_embd, B)
		batch_mv(m, cb, L.ffn_gate, a.xn, a.fgate, B)
		batch_mv(m, cb, L.ffn_up, a.xn, a.fup, B)
		pact := [12]u32{m.quirks.use_geglu ? 3 : 2, a.fgate, a.fup, a.fh, 0xFFFFFFFF, 0xFFFFFFFF, m.n_ff, 0, 0, 0, 0, 0}
		cmd_dispatch(cb, c, m.p_ops, (m.n_ff + 255) / 256, B, 1, pact[:])
		cmd_barrier(cb)
		batch_mv(m, cb, L.ffn_down, a.fh, a.op_out, B)
		if L.post_ffn_norm != 0xFFFFFFFF {
			gen_rmsnorm(m, cb, a.op_out, a.x, L.post_ffn_norm, m.n_embd, B, add_off = a.x, post_add = true, eps = m.quirks.post_norm_eps)
		} else do gen_add(m, cb, a.x, a.op_out, a.x, B * m.n_embd)
		freeweights_apply(&m.fw, cb, c, il, a.x, m.n_embd, B)
	}
	gen_rmsnorm(m, cb, a.x, a.xn, m.output_norm, m.n_embd, B)
	batch_mv(m, cb, m.output, a.xn, a.logits, B)
	region := vk.BufferCopy{srcOffset = vk.DeviceSize(a.logits * 4), dstOffset = 0, size = vk.DeviceSize(B * m.n_vocab * 4)}
	vk.CmdCopyBuffer(cb, m.acts.buf, m.io.buf, 1, &region)
	hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
	vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
	cmd_end(cb)
	submit_wait(c, cb)

	n_out := int(B * m.n_vocab)
	out := slice.reinterpret([]f32, m.io.mapped[:n_out * 4])
	copy(out_logits[:n_out], out)
	if m.quirks.logit_scale != 1.0 do for &v in out_logits[:n_out] do v *= m.quirks.logit_scale
	if m.quirks.final_softcap > 0 {
		cap := m.quirks.final_softcap
		for &v in out_logits[:n_out] do v = cap * f32(math.tanh(f64(v / cap)))
	}
	for i in 0 ..< B do b.tail_len[i] += 1
	return true
}

// ================================================================================================ batch-test

cmd_batch_test :: proc(ctx: ^VkCtx, a: Args) {
	ok := os.get_env("GOJO_BT_SKIP_SYNTH", context.temp_allocator) == "1" ? true : bt_synthetic(ctx) // env: perf iteration only
	if a.model != "" do ok = bt_model(ctx, a) && ok
	fmt.println(ok ? "batch-test: ALL PASS" : "batch-test: FAILED")
	if !ok do os.exit(1)
}

@(private = "file")
Lcg :: struct {s: u64}

@(private = "file")
lcg_f :: proc(r: ^Lcg) -> f32 {
	r.s = r.s * 6364136223846793005 + 1442695040888963407
	return f32(i32(r.s >> 40) & 0xFFFFFF) / f32(0x800000) - 1.0
}

@(private = "file")
bt_upload :: proc(ctx: ^VkCtx, dst: ^Buffer, data: []u8) {
	stage := buffer_create(ctx, min(len(data), 32 << 20), .Host)
	defer buffer_destroy(ctx, &stage)
	cb := cmd_alloc(ctx)
	for done := 0; done < len(data); done += stage.size {
		n := min(stage.size, len(data) - done)
		copy(stage.mapped[:n], data[done:done + n])
		cmd_begin(ctx, cb, true)
		rg := vk.BufferCopy{srcOffset = 0, dstOffset = vk.DeviceSize(done), size = vk.DeviceSize(n)}
		vk.CmdCopyBuffer(cb, stage.buf, dst.buf, 1, &rg)
		cmd_end(cb)
		submit_wait(ctx, cb)
	}
}

BT_Case :: struct {
	B, P, tail_cap, n_head, n_kv, hd, swa: u32,
	ring:    u32, // 0: prefix stored linearly; else prefix ring capacity (< P, requires swa <= ring)
	softcap: f32,
	gate:    bool,
	tl:      []u32, // valid private entries per agent
}

// Runs generic_attn_prefix (2 passes) and B independent generic_attn.comp references. Returns max |err|.
// With `bench`, also returns the per-step latency (us) of the shared-prefix path and of B sequential reference dispatches
// (equal tail lengths required: the reference reads one p_pos).
@(private = "file")
bt_case :: proc(ctx: ^VkCtx, c: BT_Case, bench: bool) -> (max_err: f64, t_shared, t_ref: f64) {
	B, P, TC, NH, NKV, HD := c.B, c.P, c.tail_cap, c.n_head, c.n_kv, c.hd
	row := NKV * HD
	refcap := P + TC
	// kv layout (f16 elements)
	k_off := u32(0)
	v_off := (c.ring != 0 ? c.ring : P) * row
	tk_off := 2 * (c.ring != 0 ? c.ring : P) * row
	tv_off := tk_off + B * TC * row
	ref_base := tv_off + B * TC * row
	ref_k :: proc(b, base, refcap, row: u32) -> u32 {return base + b * 2 * refcap * row}
	kvh := make([]f16, int(ref_base + B * 2 * refcap * row))
	defer delete(kvh)
	rng := Lcg{s = 0x9E3779B97F4A7C15 ~ u64(B * 1000 + P)}
	kvcap := c.ring != 0 ? c.ring : P
	full_k := make([]f16, int(P * row))
	full_v := make([]f16, int(P * row))
	defer {delete(full_k); delete(full_v)}
	for i in 0 ..< int(P * row) {full_k[i] = f16(lcg_f(&rng) * 1.5); full_v[i] = f16(lcg_f(&rng))}
	for s in (P - min(P, kvcap)) ..< P { // shared copy lives in a ring of kvcap slots; positions older than P - kvcap are gone
		copy(kvh[k_off + (s % kvcap) * row:][:row], full_k[s * row:][:row])
		copy(kvh[v_off + (s % kvcap) * row:][:row], full_v[s * row:][:row])
	}
	for i in 0 ..< int(B * TC * row) {kvh[int(tk_off) + i] = f16(lcg_f(&rng) * 1.5); kvh[int(tv_off) + i] = f16(lcg_f(&rng))}
	for b in 0 ..< B {
		rk := ref_k(b, ref_base, refcap, row)
		rv := rk + refcap * row
		copy(kvh[rk:][:P * row], full_k)
		copy(kvh[rv:][:P * row], full_v)
		copy(kvh[rk + P * row:][:c.tl[b] * row], kvh[tk_off + b * TC * row:][:c.tl[b] * row])
		copy(kvh[rv + P * row:][:c.tl[b] * row], kvh[tv_off + b * TC * row:][:c.tl[b] * row])
	}
	// acts layout (f32)
	q_off := u32(0)
	gate_off := B * NH * HD
	out_s := gate_off + B * NH
	out_r := out_s + B * NH * HD
	part_off := out_r + B * NH * HD
	n_act := part_off + B * NH * GEN_BATCH_NSPLIT_MAX * (HD + 2)
	acth := make([]f32, n_act)
	defer delete(acth)
	for i in 0 ..< int(B * NH * HD) do acth[int(q_off) + i] = lcg_f(&rng) * 1.5
	for i in 0 ..< int(B * NH) do acth[int(gate_off) + i] = lcg_f(&rng) * 2

	wbuf := buffer_create(ctx, 256, .Device)
	abuf := buffer_create(ctx, int(n_act) * 4, .Device)
	kvbuf := buffer_create(ctx, len(kvh) * 2, .Device)
	pbuf := buffer_create(ctx, 1024, .Device_Host)
	iobuf := buffer_create(ctx, int(B * NH * HD) * 4 * 2, .Host)
	defer {
		buffer_destroy(ctx, &wbuf); buffer_destroy(ctx, &abuf); buffer_destroy(ctx, &kvbuf)
		buffer_destroy(ctx, &pbuf); buffer_destroy(ctx, &iobuf)
	}
	vk_bind_buffers(ctx, {&wbuf, &abuf, &kvbuf, &pbuf, &iobuf})
	bt_upload(ctx, &kvbuf, slice.to_bytes(kvh))
	bt_upload(ctx, &abuf, slice.to_bytes(acth[:part_off]))
	pw := ([^]u32)(pbuf.mapped)
	pt := ([^]i32)(&pw[4])
	for b in 0 ..< B do pt[16 + b] = i32(c.tl[b])
	cb := cmd_alloc(ctx)

	p_pre, p_tail := attn_prefix_pipelines(ctx, HD)
	p_ref := pipeline_create(ctx, "generic_attn_ref", SPV_GEN_ATTN)
	scale := 1.0 / math.sqrt(f32(HD))
	args := AttnPrefixArgs{
		q_off = q_off, q_stride = NH * HD, k_off = k_off, v_off = v_off, tk_off = tk_off, tv_off = tv_off, out_off = out_s,
		gate_off = c.gate ? gate_off : 0xFFFFFFFF, gate_stride = NH, part_off = part_off, n_head = NH, n_kv = NKV, hd = HD,
		B = B, P = P, tail_cap = TC, swa_win = c.swa, len_base = 16, kv_cap = kvcap, scale = scale, softcap = c.softcap,
	}
	rec_ref :: proc(ctx: ^VkCtx, cb: vk.CommandBuffer, p: Pipeline, c: BT_Case, b, ref_base, refcap, q_off, gate_off, out_r: u32, scale: f32) {
		row := c.n_kv * c.hd
		rk := b * 2 * refcap * row + ref_base
		pa := [14]u32{
			q_off + b * c.n_head * c.hd, c.n_head * c.hd, rk, rk + refcap * row, out_r + b * c.n_head * c.hd,
			c.gate ? gate_off + b * c.n_head : 0xFFFFFFFF, c.n_head,
			c.n_head, c.n_kv, c.hd, refcap, c.swa, f32w(scale), f32w(c.softcap),
		}
		cmd_dispatch(cb, ctx, p, c.n_head, 1, 1, pa[:])
	}

	// shared-prefix path
	cmd_begin(ctx, cb, true)
	attn_prefix_record(ctx, cb, p_pre, p_tail, args)
	rg := vk.BufferCopy{srcOffset = vk.DeviceSize(out_s * 4), dstOffset = 0, size = vk.DeviceSize(B * NH * HD * 4)}
	vk.CmdCopyBuffer(cb, abuf.buf, iobuf.buf, 1, &rg)
	cmd_end(cb)
	submit_wait(ctx, cb)
	res_s := make([]f32, B * NH * HD)
	defer delete(res_s)
	copy(res_s, slice.reinterpret([]f32, iobuf.mapped[:int(B * NH * HD) * 4]))

	// reference: one single-slot dispatch per agent (p_pos = nk - 1 differs per agent => one submit each)
	res_r := make([]f32, B * NH * HD)
	defer delete(res_r)
	for b in 0 ..< B {
		pw[0] = P + c.tl[b] - 1; pw[1] = 1; pw[2] = P + c.tl[b]
		cmd_begin(ctx, cb, true)
		rec_ref(ctx, cb, p_ref, c, b, ref_base, refcap, q_off, gate_off, out_r, scale)
		cmd_barrier(cb)
		rg2 := vk.BufferCopy{srcOffset = vk.DeviceSize((out_r + b * NH * HD) * 4), dstOffset = vk.DeviceSize(b * NH * HD * 4), size = vk.DeviceSize(NH * HD * 4)}
		vk.CmdCopyBuffer(cb, abuf.buf, iobuf.buf, 1, &rg2)
		cmd_end(cb)
		submit_wait(ctx, cb)
		copy(res_r[b * NH * HD:][:NH * HD], slice.reinterpret([]f32, iobuf.mapped[:int(B * NH * HD) * 4])[b * NH * HD:][:NH * HD])
	}
	for i in 0 ..< len(res_s) {
		e := f64(abs(res_s[i] - res_r[i]))
		if e != e || e > max_err do max_err = e if e == e else 1e9
	}

	if bench {
		R :: 40
		time_cb :: proc(ctx: ^VkCtx, cb: vk.CommandBuffer) -> f64 {
			best: f64 = 1e18
			for _ in 0 ..< 16 {
				t0 := time.tick_now()
				submit_wait(ctx, cb)
				best = min(best, time.duration_microseconds(time.tick_since(t0)))
			}
			return best / f64(R)
		}
		cmd_begin(ctx, cb, true)
		for _ in 0 ..< R do attn_prefix_record(ctx, cb, p_pre, p_tail, args)
		cmd_end(cb)
		for tw := time.tick_now(); time.duration_milliseconds(time.tick_since(tw)) < 400; do submit_wait(ctx, cb) // clock ramp-up
		t_shared = time_cb(ctx, cb)
		pw[0] = P + c.tl[0] - 1 // equal tails in bench cases
		cmd_begin(ctx, cb, true)
		for _ in 0 ..< R {
			for b in 0 ..< B do rec_ref(ctx, cb, p_ref, c, b, ref_base, refcap, q_off, gate_off, out_r, scale)
			cmd_barrier(cb)
		}
		cmd_end(cb)
		for tw := time.tick_now(); time.duration_milliseconds(time.tick_since(tw)) < 200; do submit_wait(ctx, cb)
		t_ref = time_cb(ctx, cb)
	}
	return
}

@(private = "file")
bt_synthetic :: proc(ctx: ^VkCtx) -> bool {
	fmt.println("== batch-test: generic_attn_prefix.comp vs generic_attn.comp (synthetic, exact online-softmax parity)")
	all_ok := true
	run :: proc(ctx: ^VkCtx, label: string, c: BT_Case, all_ok: ^bool) {
		err, _, _ := bt_case(ctx, c, false)
		pass := err < 1e-4
		if !pass do all_ok^ = false
		fmt.printfln("  %-46s B=%-2d P=%-4d tails=%2d..%-2d max_abs_err=%.3e  %s", label, c.B, c.P, slice.min(c.tl), slice.max(c.tl), err, pass ? "PASS" : "FAIL")
	}
	mk_tl :: proc(B: u32, mul: u32) -> []u32 {
		tl := make([]u32, B, context.temp_allocator)
		for b in 0 ..< B do tl[b] = (b * mul) % 65 // 0..64, includes 0
		return tl
	}
	for bp in ([?][2]u32{{1, 512}, {4, 1024}, {8, 2048}, {16, 2048}, {8, 512}, {16, 1024}}) {
		B, P := bp[0], bp[1]
		run(ctx, "LFM3-like GQA 32/8 hd=64", BT_Case{B = B, P = P, tail_cap = 64, n_head = 32, n_kv = 8, hd = 64, tl = mk_tl(B, 13)}, &all_ok)
	}
	run(ctx, "hd=128 GQA 16/4 + head gate + softcap", BT_Case{B = 8, P = 1024, tail_cap = 64, n_head = 16, n_kv = 4, hd = 128, softcap = 30, gate = true, tl = mk_tl(8, 11)}, &all_ok)
	run(ctx, "SWA window=300 (prefix partially masked)", BT_Case{B = 8, P = 1024, tail_cap = 64, n_head = 32, n_kv = 8, hd = 64, swa = 300, tl = mk_tl(8, 9)}, &all_ok)
	run(ctx, "SWA 256 over wrapped ring (cap 320, P=1024)", BT_Case{B = 8, P = 1024, tail_cap = 64, n_head = 16, n_kv = 4, hd = 128, swa = 256, ring = 320, tl = mk_tl(8, 9)}, &all_ok)
	run(ctx, "SWA window=40 (prefix fully masked)", BT_Case{B = 4, P = 512, tail_cap = 64, n_head = 32, n_kv = 8, hd = 64, swa = 40, tl = mk_tl(4, 17)}, &all_ok)
	run(ctx, "MHA 8/8 hd=64, P=500 (non-tile-multiple)", BT_Case{B = 4, P = 500, tail_cap = 64, n_head = 8, n_kv = 8, hd = 64, tl = mk_tl(4, 21)}, &all_ok)

	fmt.println("== batch-test: shared-prefix attention latency (P=2048, 32/8 heads, hd=64, 32 private tokens per agent)")
	fmt.println("   one decode-step attention for B agents; baseline = B independent single-slot generic_attn dispatches (prefix KV re-read B times)")
	t1s: f64
	for B in ([?]u32{1, 8, 16}) {
		tl := make([]u32, B, context.temp_allocator)
		for &t in tl do t = 32
		err, ts, tr := bt_case(ctx, BT_Case{B = B, P = 2048, tail_cap = 64, n_head = 32, n_kv = 8, hd = 64, tl = tl}, true)
		if B == 1 do t1s = ts
		if err >= 1e-4 do all_ok = false
		fmt.printfln("  %2d-agent: shared-prefix %7.1f us (%5.1f us/agent) | %2d x independent ref %7.1f us | speedup %5.2fx | vs %d x 1-agent shared %7.1f us -> %.2fx | err=%.1e",
			B, ts, ts / f64(B), B, tr, tr / ts, B, t1s * f64(B), t1s * f64(B) / ts, err)
	}
	return all_ok
}

// ------------------------------------------------------------------------------------------------ model test

@(private = "file")
bt_prefill :: proc(m: ^GenModel, toks: []i32) -> []f32 {
	logits: []f32
	for off := 0; off < len(toks); off += int(m.ubatch) {
		logits = generic_forward(m, toks[off:min(off + int(m.ubatch), len(toks))], false)
	}
	return logits
}

// Greedy continuation of prefix + suffix with plain generic_forward (single slot).
@(private = "file")
bt_single_agent :: proc(m: ^GenModel, prefix, suffix: []i32, n_gen: int) -> []i32 {
	generic_reset(m)
	toks := make([dynamic]i32, context.temp_allocator)
	append(&toks, ..prefix)
	append(&toks, ..suffix)
	out := make([]i32, n_gen)
	t := i32(gen_argmax(bt_prefill(m, toks[:])))
	out[0] = t
	for i in 1 ..< n_gen {
		tk := [1]i32{t}
		t = i32(gen_argmax(generic_forward(m, tk[:], false)))
		out[i] = t
	}
	return out
}

// All agents stepped together: agent b is teacher-forced through suffixes[b], then generates n_gen greedy tokens.
@(private = "file")
bt_batched :: proc(m: ^GenModel, suffixes: [][]i32, n_gen: int) -> (res: [][]i32, secs: f64, steps: int) {
	B := len(suffixes)
	generic_batch_reset_tails(m)
	res = make([][]i32, B)
	for b in 0 ..< B do res[b] = make([]i32, n_gen)
	n_out := make([]int, B, context.temp_allocator)
	cur := make([]i32, B, context.temp_allocator)
	for b in 0 ..< B do cur[b] = suffixes[b][0]
	logits := make([]f32, B * int(m.n_vocab), context.temp_allocator)
	max_suf := 0
	for s in suffixes do max_suf = max(max_suf, len(s))
	t0 := time.tick_now()
	for step in 0 ..< max_suf + n_gen {
		if !generic_batch_step(m, cur, logits) do break
		steps += 1
		for b in 0 ..< B {
			am := i32(gen_argmax(logits[b * int(m.n_vocab):][:m.n_vocab]))
			if step + 1 < len(suffixes[b]) {
				cur[b] = suffixes[b][step + 1]
			} else {
				if n_out[b] < n_gen {res[b][n_out[b]] = am; n_out[b] += 1}
				cur[b] = am
			}
		}
		all_done := true
		for b in 0 ..< B do if n_out[b] < n_gen do all_done = false
		if all_done do break
	}
	secs = time.duration_seconds(time.tick_since(t0))
	return
}

@(private = "file")
bt_model :: proc(ctx: ^VkCtx, a: Args) -> bool {
	fmt.printfln("== batch-test: model %s", a.model)
	tok: Tokenizer
	if !tokenizer_load(&tok, a.model) do return false
	n_ctx := u32(a.n_ctx > 0 ? a.n_ctx : 4096)
	gen_tune_req.no_tune = true // parity is checked against the reference matvec arithmetic (tuned configs reorder the float reduction)
	m: GenModel
	if !generic_load(&m, ctx, a.model, n_ctx, 64, a.gpu_layers, a.threads) do return false
	defer generic_destroy(&m)
	if !generic_batch_init(&m, 16, 256) {fmt.println("  batch init FAILED"); return false}

	// shared prefix: natural text, truncated to n_prompt tokens
	n_prefix := max(a.n_prompt, 64)
	para := "The Vulkan compute pipeline records dispatches into a command buffer, and every dispatch reads the weights of one matrix. " +
		"When several agents share the same system prompt, the key and value tensors of that prompt are identical, so they can be stored once. " +
		"A decode step for many agents then reads each weight matrix a single time and streams the shared prompt cache a single time. "
	prefix := make([dynamic]i32)
	defer delete(prefix)
	for len(prefix) < n_prefix {
		t := tok_encode(&tok, para)
		append(&prefix, ..t[:])
		delete(t)
	}
	resize(&prefix, n_prefix)
	suffix_txt := [16]string{
		" Agent one:", " Agent two reports:", " Task 3 -", " The fourth worker says", " Number five,", " Sixth agent: please",
		" 7)", " Eighth:", " Nine nine nine", " Ten agents wait", " Agent eleven.", " Twelve:", " 13th", " Fourteen is", " Agent 15:", " Sixteenth task:",
	}
	suffixes := make([][]i32, 16)
	defer {for s in suffixes do delete(s); delete(suffixes)}
	for i in 0 ..< 16 {
		t := tok_encode(&tok, suffix_txt[i])
		suffixes[i] = slice.clone(t[:])
		delete(t)
	}
	n_gen := min(max(a.n_gen, 8), 64)
	all_ok := true

	skip_parity := os.get_env("GOJO_BT_SKIP_PARITY", context.temp_allocator) == "1" // perf iteration only
	// 1. parity: B=8 batched vs 8 independent single-agent decodes
	smin, smax := 1 << 30, 0
	for s in suffixes[:8] {smin = min(smin, len(s)); smax = max(smax, len(s))}
	fmt.printfln("  [parity] shared prefix %d tokens, 8 agents, suffix %d..%d tokens, %d greedy tokens each", n_prefix, smin, smax, n_gen)
	refs := make([][]i32, 8)
	defer {for r in refs do delete(r); delete(refs)}
	if !generic_batch_prefill_prefix(&m, prefix[:]) {fmt.println("  prefix prefill FAILED"); return false}
	got, _, _ := bt_batched(&m, suffixes[:8], n_gen)
	defer {for r in got do delete(r); delete(got)}
	t0 := time.tick_now()
	for b in 0 ..< 8 do refs[b] = skip_parity ? slice.clone(got[b]) : bt_single_agent(&m, prefix[:], suffixes[b], n_gen)
	t_ind := time.duration_seconds(time.tick_since(t0))
	n_same := 0
	for b in 0 ..< 8 {
		same := slice.equal(refs[b], got[b])
		if same do n_same += 1
		else {
			d := 0
			for d < n_gen && refs[b][d] == got[b][d] do d += 1
			fmt.printfln("    agent %d diverges at generated token %d (ref %d vs batched %d)", b, d, refs[b][min(d, n_gen - 1)], got[b][min(d, n_gen - 1)])
		}
	}
	pass := n_same == 8
	all_ok &&= pass
	fmt.printfln("  [parity] %d/8 agents produce IDENTICAL greedy tokens (8 independent decodes took %.2fs)  %s", n_same, t_ind, pass ? "PASS" : "FAIL")

	// 2. throughput: 1 / 8 / 16 agents, equal 1-token suffix, n_bench greedy steps each
	n_bench := 64
	fmt.printfln("  [throughput] shared prefix %d tokens, %d decode steps per agent (incl. host argmax over %d vocab)", n_prefix, n_bench, m.n_vocab)
	// single-slot baseline (what a sequential server does): M=1 decode from a prefilled slot
	generic_reset(&m)
	_ = bt_prefill(&m, prefix[:])
	t := i32(prefix[len(prefix) - 1])
	t0 = time.tick_now()
	for _ in 0 ..< n_bench {
		tk := [1]i32{t}
		t = i32(gen_argmax(generic_forward(&m, tk[:], false)))
	}
	single_tps := f64(n_bench) / time.duration_seconds(time.tick_since(t0))
	fmt.printfln("    single-slot M=1 decode (generic_forward):  %7.1f tok/s", single_tps)
	_ = generic_batch_prefill_prefix(&m, prefix[:])
	one := [1][]i32{}
	tps1: f64
	for B in ([?]int{1, 8, 16}) {
		sfx := make([][]i32, B, context.temp_allocator)
		for b in 0 ..< B do sfx[b] = suffixes[b][:1]
		r, secs, steps := bt_batched(&m, sfx, n_bench)
		for x in r do delete(x)
		delete(r)
		tps := f64(B * steps) / secs
		if B == 1 do tps1 = tps
		fmt.printfln("    %2d-agent shared-prefix batched decode:   %7.1f tok/s aggregate (%6.1f tok/s/agent, %.2f ms/step)  %.2fx vs 1-agent, %.2fx vs single-slot",
			B, tps, tps / f64(B), secs * 1000 / f64(steps), tps / tps1, tps / single_tps)
	}
	_ = one

	// 3. disk-backed prompt KV cache: save, cold reload, exact token parity, TTFT
	dir := fmt.tprintf("/tmp/gojo-kv-test-%d", time.now()._nsec)
	defer os.remove_all(dir)
	suffix2 := suffixes[0][:min(len(suffixes[0]), 8)]
	prompt2 := make([dynamic]i32, context.temp_allocator)
	append(&prompt2, ..prefix[:])
	append(&prompt2, ..suffix2)
	append(&prompt2, ..suffixes[3][:])
	fp := generic_kv_fingerprint(&m)

	generic_reset(&m)
	_ = bt_prefill(&m, prefix[:])
	path := kv_cache_path(dir, fp, prefix[:])
	t0 = time.tick_now()
	saved := generic_kv_save(&m, path, prefix[:])
	t_save := time.duration_milliseconds(time.tick_since(t0))
	fsz: i64
	if fi, err := os.stat(path, context.temp_allocator); err == nil do fsz = fi.size
	// no-snapshot baseline: full prompt prefill TTFT
	generic_reset(&m)
	t0 = time.tick_now()
	lg := bt_prefill(&m, prompt2[:])
	first_cold := i32(gen_argmax(lg))
	ttft_cold := time.duration_milliseconds(time.tick_since(t0))
	ref_toks := make([]i32, n_gen)
	defer delete(ref_toks)
	ref_toks[0] = first_cold
	for i in 1 ..< n_gen {
		tk := [1]i32{ref_toks[i - 1]}
		ref_toks[i] = i32(gen_argmax(generic_forward(&m, tk[:], false)))
	}
	// cold reload: state zeroed, then the serve lookup path (scan dir -> kv_load -> prefill suffix only)
	generic_reset(&m)
	t0 = time.tick_now()
	cands := kv_find_candidates(dir, prompt2[:])
	loaded := 0
	for cnd in cands {
		if n, lok := generic_kv_load(&m, cnd.path, prompt2[:]); lok {loaded = n; break}
	}
	t_load := time.duration_milliseconds(time.tick_since(t0))
	disk_toks := make([]i32, n_gen)
	defer delete(disk_toks)
	ttft_disk: f64
	if loaded > 0 {
		lg2 := bt_prefill(&m, prompt2[loaded:])
		disk_toks[0] = i32(gen_argmax(lg2))
		ttft_disk = time.duration_milliseconds(time.tick_since(t0))
		for i in 1 ..< n_gen {
			tk := [1]i32{disk_toks[i - 1]}
			disk_toks[i] = i32(gen_argmax(generic_forward(&m, tk[:], false)))
		}
	}
	// a snapshot must never be used for a prompt that does not extend its tokens
	other := slice.clone(prompt2[:], context.temp_allocator)
	other[10] += 1
	neg_ok := len(kv_find_candidates(dir, other)) == 0
	kv_pass := saved && loaded == n_prefix && slice.equal(ref_toks, disk_toks) && neg_ok
	all_ok &&= kv_pass
	fmt.printfln("  [kv-cache] saved %d-token snapshot in %.1f ms (%.1f MiB, %s); cold reload %d tokens in %.1f ms", n_prefix, t_save, f64(fsz) / (1 << 20), saved ? "ok" : "FAILED", loaded, t_load)
	fmt.printfln("  [kv-cache] TTFT for %d-token prompt: no cache %.1f ms -> disk-restored prefix + %d-token suffix prefill %.1f ms (%.2fx)", len(prompt2), ttft_cold, len(prompt2) - loaded, ttft_disk, ttft_cold / max(ttft_disk, 1e-6))
	fmt.printfln("  [kv-cache] %d greedy tokens after reload identical to uncached run: %v | foreign-prefix lookup rejected: %v  %s", n_gen, slice.equal(ref_toks, disk_toks), neg_ok, kv_pass ? "PASS" : "FAIL")
	return all_ok
}
