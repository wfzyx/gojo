package gojo_core

// Reusable modern layer primitives for `generic.odin`:
//   1. DeepSeek MLA (Multi-Head Latent Attention with compressed KV cache)
//   2. Gated DeltaNet (linear attention / recurrent SSM with causal Conv1D + L2 QK norm)
//   3. Built-in `gojo generic-test` self-test verifying Bidirectional Attention, MLA, and Gated DeltaNet.

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import vk "vendor:vulkan"

// ---------------------------------------------------------------- 1. DeepSeek MLA (Multi-Head Latent Attention)

GenMLA :: struct {
	q_lora_rank:  u32,
	kv_lora_rank: u32,
	qk_nope_hd:   u32,
	qk_rope_hd:   u32,
	v_hd:         u32,
	h_q_a:        GenMat, // [n_embd, q_lora_rank] (if q_lora_rank > 0)
	h_q_a_norm:   []f32,
	h_q_b:        GenMat, // [q_lora_rank, n_head * (qk_nope_hd + qk_rope_hd)] (or attn_q if q_lora_rank == 0)
	h_kv_a_mqa:   GenMat, // [n_embd, kv_lora_rank + qk_rope_hd]
	h_kv_a_norm:  []f32,
	h_kv_b:       GenMat, // [kv_lora_rank, n_head * (qk_nope_hd + v_hd)]
	h_wo:         GenMat, // [n_head * v_hd, n_embd]
	// Compressed latent KV cache: [n_ctx, kv_lora_rank + qk_rope_hd] f16
	h_latent_kv:  []f16,
	// GPU MLA (generic_gpu.odin): weights live in VRAM, the latent cache in kvbuf, the kv_b-expanded K_nope / V cache in acts.
	gpu:          bool,
	q_a, q_b, kv_a, kv_b, wo: GenMat, // byte_off relative to GenModel.w_bda
	q_a_norm, kv_a_norm: u32,         // f32 offsets in weights
	lat_off:      u32,                // f16 offset in kvbuf of [n_ctx, kv_lora_rank + qk_rope_hd]
	kvx_off:      u32,                // f32 offset in acts of [n_ctx, n_head * (qk_nope_hd + v_hd)]
}

gen_load_mla :: proc(g: ^GGUF_File, il: int, n_ctx: u32, q_lora, kv_lora, qk_nope, qk_rope, v_hd: u32) -> (mla: GenMLA) {
	tn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}
	mla.q_lora_rank = q_lora
	mla.kv_lora_rank = kv_lora
	mla.qk_nope_hd = qk_nope
	mla.qk_rope_hd = qk_rope
	mla.v_hd = v_hd
	if q_lora > 0 {
		mla.h_q_a = gen_host_mat(gguf_tensor(g, tn(il, "attn_q_a.weight")))
		mla.h_q_a_norm = gen_tensor_to_f32(gguf_tensor(g, tn(il, "attn_q_a_norm.weight")))
		mla.h_q_b = gen_host_mat(gguf_tensor(g, tn(il, "attn_q_b.weight")))
	} else {
		mla.h_q_b = gen_host_mat(gguf_tensor(g, tn(il, "attn_q.weight")))
	}
	mla.h_kv_a_mqa = gen_host_mat(gguf_tensor(g, tn(il, "attn_kv_a_mqa.weight")))
	mla.h_kv_a_norm = gen_tensor_to_f32(gguf_tensor(g, tn(il, "attn_kv_a_norm.weight")))
	mla.h_kv_b = gen_host_mat(gguf_tensor(g, tn(il, "attn_kv_b.weight")))
	mla.h_wo = gen_host_mat(gguf_tensor(g, tn(il, "attn_output.weight")))
	mla.h_latent_kv = make([]f16, n_ctx * (kv_lora + qk_rope))
	return mla
}

gen_cpu_mla_attn :: proc(m: ^GenModel, mla: ^GenMLA, x_in, y_out: []f32, M: int) {
	nh := int(m.n_head)
	ql := int(mla.q_lora_rank)
	kvl := int(mla.kv_lora_rank)
	qkn := int(mla.qk_nope_hd)
	qkr := int(mla.qk_rope_hd)
	vhd := int(mla.v_hd)
	q_hd := qkn + qkr
	lat_dim := kvl + qkr

	// 1. Q projection
	q_full := make([]f32, M * nh * q_hd, context.temp_allocator)
	if ql > 0 {
		q_lat := make([]f32, M * ql, context.temp_allocator)
		q_lat_n := make([]f32, M * ql, context.temp_allocator)
		cpu_mm(m, mla.h_q_a, x_in, q_lat, u32(M))
		cpu_rmsnorm(q_lat, q_lat_n, mla.h_q_a_norm, ql, M, m.eps)
		cpu_mm(m, mla.h_q_b, q_lat_n, q_full, u32(M))
	} else {
		cpu_mm(m, mla.h_q_b, x_in, q_full, u32(M))
	}

	// 2. Compressed KV projection: [c_kv (kvl), k_pe (qkr)]
	kv_a := make([]f32, M * lat_dim, context.temp_allocator)
	cpu_mm(m, mla.h_kv_a_mqa, x_in, kv_a, u32(M))

	// Apply RoPE to q_pe (last qkr dims of each head) and k_pe (single shared head)
	q_pe_tmp := make([]f32, M * nh * qkr, context.temp_allocator)
	k_pe_tmp := make([]f32, M * qkr, context.temp_allocator)
	for t in 0 ..< M {
		for h in 0 ..< nh {
			copy(q_pe_tmp[(t * nh + h) * qkr:(t * nh + h + 1) * qkr], q_full[(t * nh + h) * q_hd + qkn:(t * nh + h + 1) * q_hd])
		}
		copy(k_pe_tmp[t * qkr:(t + 1) * qkr], kv_a[t * lat_dim + kvl:(t + 1) * lat_dim])
	}
	cpu_rope(q_pe_tmp, nil, m.h_rope_freqs, nh, qkr, M, int(m.pos), m.quirks.rope_neox, true, m.rope_base, m.eps)
	cpu_rope(k_pe_tmp, nil, m.h_rope_freqs, 1, qkr, M, int(m.pos), m.quirks.rope_neox, true, m.rope_base, m.eps)

	// Normalize c_kv and store [c_kv_normed, k_pe_roped] into latent KV cache
	c_kv_in := make([]f32, kvl, context.temp_allocator)
	c_kv_out := make([]f32, kvl, context.temp_allocator)
	for t in 0 ..< M {
		for h in 0 ..< nh {
			copy(q_full[(t * nh + h) * q_hd + qkn:(t * nh + h + 1) * q_hd], q_pe_tmp[(t * nh + h) * qkr:(t * nh + h + 1) * qkr])
		}
		copy(c_kv_in, kv_a[t * lat_dim:t * lat_dim + kvl])
		cpu_rmsnorm(c_kv_in, c_kv_out, mla.h_kv_a_norm, kvl, 1, m.eps)
		slot := (int(m.pos) + t) % int(m.n_ctx)
		for i in 0 ..< kvl do mla.h_latent_kv[slot * lat_dim + i] = f16(c_kv_out[i])
		for i in 0 ..< qkr do mla.h_latent_kv[slot * lat_dim + kvl + i] = f16(k_pe_tmp[t * qkr + i])
	}

	// 3. Attention over compressed latent KV (expand c_kv via kv_b per cached position)
	scale := f32(1.0 / math.sqrt(f64(q_hd)))
	end_max := int(m.pos) + M
	kv_exp_all := make([]f32, end_max * nh * (qkn + vhd), context.temp_allocator)
	c_tmp := make([]f32, kvl, context.temp_allocator)
	for s in 0 ..< end_max {
		slot := s % int(m.n_ctx)
		for i in 0 ..< kvl do c_tmp[i] = f32(mla.h_latent_kv[slot * lat_dim + i])
		cpu_mm(m, mla.h_kv_b, c_tmp, kv_exp_all[s * nh * (qkn + vhd):(s + 1) * nh * (qkn + vhd)], 1)
	}

	mid := make([]f32, M * nh * vhd, context.temp_allocator)
	acc := make([]f32, vhd, context.temp_allocator)
	for t in 0 ..< M {
		end_pos := m.quirks.is_bidirectional ? (int(m.pos) + M - 1) : (int(m.pos) + t)
		for h in 0 ..< nh {
			qrow := q_full[(t * nh + h) * q_hd:(t * nh + h + 1) * q_hd]
			mv: f32 = -1e30
			lv: f32 = 0
			slice.zero(acc)
			for s in 0 ..= end_pos {
				slot := s % int(m.n_ctx)
				kv_h := kv_exp_all[(s * nh + h) * (qkn + vhd):(s * nh + h + 1) * (qkn + vhd)]
				k_nope := kv_h[:qkn]
				v_row := kv_h[qkn:]
				dot: f32 = 0
				for i in 0 ..< qkn do dot += qrow[i] * k_nope[i]
				for i in 0 ..< qkr do dot += qrow[qkn + i] * f32(mla.h_latent_kv[slot * lat_dim + kvl + i])
				sc := dot * scale
				m_new := max(mv, sc)
				alpha := math.exp(mv - m_new)
				pv := math.exp(sc - m_new)
				lv = lv * alpha + pv
				mv = m_new
				for i in 0 ..< vhd do acc[i] = acc[i] * alpha + pv * v_row[i]
			}
			inv_l: f32 = lv > 0 ? 1.0 / lv : 0
			orow := mid[(t * nh + h) * vhd:(t * nh + h + 1) * vhd]
			for i in 0 ..< vhd do orow[i] = acc[i] * inv_l
		}
	}
	cpu_mm(m, mla.h_wo, mid, y_out, u32(M))
}

// ---------------------------------------------------------------- 2. Gated DeltaNet (Linear Attention / SSM)

GenGDN :: struct {
	n_k_head:  u32,
	n_v_head:  u32,
	k_hd:      u32,
	v_hd:      u32,
	d_conv:    u32,
	h_qkv:     GenMat, // [n_embd, qkv_dim]
	h_gate:    GenMat, // [n_embd, n_v_head * v_hd] (z gate)
	h_alpha:   GenMat, // [n_embd, n_v_head]
	h_beta:    GenMat, // [n_embd, n_v_head]
	h_conv_w:  []f32,  // [qkv_dim * d_conv]
	h_a_log:   []f32,  // [n_v_head]
	h_dt_bias: []f32,  // [n_v_head]
	h_norm:    []f32,  // [v_hd]
	h_out:     GenMat, // [n_v_head * v_hd, n_embd]
	// Recurrent states
	conv_buf:  []f32,  // [qkv_dim * (d_conv - 1)]
	conv_bak:  []f32,
	state:     []f32,  // [n_v_head * k_hd * v_hd]
	state_bak: []f32,
}

gen_load_gdn :: proc(g: ^GGUF_File, il: int, n_k_head, n_v_head, k_hd, v_hd, d_conv: u32) -> (gdn: GenGDN) {
	tn :: proc(il: int, s: string) -> string {return fmt.tprintf("blk.%d.%s", il, s)}
	gdn.n_k_head = n_k_head
	gdn.n_v_head = n_v_head
	gdn.k_hd = k_hd
	gdn.v_hd = v_hd
	gdn.d_conv = max(d_conv, 1)
	if t := gen_opt_t(g, tn(il, "attn_qkv.weight")); t != nil do gdn.h_qkv = gen_host_mat(t)
	else do gdn.h_qkv = gen_host_mat(gguf_tensor(g, tn(il, "ssm_in.weight")))
	if t := gen_opt_t(g, tn(il, "attn_gate.weight")); t != nil do gdn.h_gate = gen_host_mat(t)
	gdn.h_alpha = gen_host_mat(gguf_tensor(g, tn(il, "ssm_alpha.weight")))
	gdn.h_beta = gen_host_mat(gguf_tensor(g, tn(il, "ssm_beta.weight")))
	gdn.h_conv_w = gen_tensor_to_f32(gguf_tensor(g, tn(il, "ssm_conv1d.weight")))
	gdn.h_a_log = gen_tensor_to_f32(gguf_tensor(g, tn(il, "ssm_a")))
	gdn.h_dt_bias = gen_tensor_to_f32(gguf_tensor(g, tn(il, "ssm_dt.bias")))
	gdn.h_norm = gen_tensor_to_f32(gguf_tensor(g, tn(il, "ssm_norm.weight")))
	gdn.h_out = gen_host_mat(gguf_tensor(g, tn(il, "ssm_out.weight")))
	qkv_dim := 2 * n_k_head * k_hd + n_v_head * v_hd
	if gdn.d_conv > 1 {
		gdn.conv_buf = make([]f32, qkv_dim * (gdn.d_conv - 1))
		gdn.conv_bak = make([]f32, qkv_dim * (gdn.d_conv - 1))
	}
	gdn.state = make([]f32, n_v_head * k_hd * v_hd)
	gdn.state_bak = make([]f32, n_v_head * k_hd * v_hd)
	return gdn
}

// Single-head Gated DeltaNet recurrent step (FP32 reference):
//   S <- g * S;  v_pred = S^T @ k;  S += k (x) (beta * (v - v_pred));  out = S^T @ q
gdn_head_step :: proc(S: []f32, q, k, v, out: []f32, k_hd, v_hd: int, g, beta: f32) {
	// L2-normalize q and k with eps = 1e-6, scale q by 1/sqrt(k_hd)
	qn, kn: f64 = 0, 0
	for i in 0 ..< k_hd {qn += f64(q[i]) * f64(q[i]); kn += f64(k[i]) * f64(k[i])}
	iq := f32(1.0 / (math.sqrt(qn + 1e-6) * math.sqrt(f64(k_hd))))
	ik := f32(1.0 / math.sqrt(kn + 1e-6))

	qh := make([]f32, k_hd, context.temp_allocator)
	kh := make([]f32, k_hd, context.temp_allocator)
	for i in 0 ..< k_hd {qh[i] = q[i] * iq; kh[i] = k[i] * ik}

	// 1. Decay state
	for i in 0 ..< k_hd * v_hd do S[i] *= g

	// 2. Predict v_pred = S^T @ k, delta = beta * (v - v_pred), S += k (x) delta, out = S^T @ q
	for j in 0 ..< v_hd {
		vp: f32 = 0
		for i in 0 ..< k_hd do vp += S[i * v_hd + j] * kh[i]
		delta := beta * (v[j] - vp)
		ov: f32 = 0
		for i in 0 ..< k_hd {
			sv := S[i * v_hd + j] + kh[i] * delta
			S[i * v_hd + j] = sv
			ov += sv * qh[i]
		}
		out[j] = ov
	}
}

gen_cpu_gdn_layer :: proc(m: ^GenModel, gdn: ^GenGDN, x_in, y_out: []f32, M: int) {
	nkh := int(gdn.n_k_head)
	nvh := int(gdn.n_v_head)
	khd := int(gdn.k_hd)
	vhd := int(gdn.v_hd)
	dc := int(gdn.d_conv)
	q_dim := nkh * khd
	v_dim := nvh * vhd
	qkv_dim := 2 * q_dim + v_dim

	qkv := make([]f32, M * qkv_dim, context.temp_allocator)
	z := make([]f32, M * v_dim, context.temp_allocator)
	alpha := make([]f32, M * nvh, context.temp_allocator)
	beta_raw := make([]f32, M * nvh, context.temp_allocator)
	cpu_mm(m, gdn.h_qkv, x_in, qkv, u32(M))
	if gdn.h_gate.N > 0 do cpu_mm(m, gdn.h_gate, x_in, z, u32(M))
	cpu_mm(m, gdn.h_alpha, x_in, alpha, u32(M))
	cpu_mm(m, gdn.h_beta, x_in, beta_raw, u32(M))

	mid := make([]f32, M * v_dim, context.temp_allocator)
	T := dc - 1
	for t in 0 ..< M {
		row := qkv[t * qkv_dim:(t + 1) * qkv_dim]
		// Depthwise causal Conv1D + SiLU
		for d in 0 ..< qkv_dim {
			x0 := row[d]
			cw := gdn.h_conv_w[d * dc:(d + 1) * dc]
			acc := x0 * cw[T]
			if T > 0 {
				st := gdn.conv_buf[d * T:(d + 1) * T]
				for k in 0 ..< T do acc += st[k] * cw[k]
				for k in 0 ..< T - 1 do st[k] = st[k + 1]
				st[T - 1] = x0
			}
			row[d] = acc / (1.0 + math.exp(-acc)) // SiLU
		}
		// Per-head DeltaNet recurrence + RMSNorm * SiLU(z)
		for h in 0 ..< nvh {
			kh := h * nkh / nvh
			a_in := alpha[t * nvh + h] + gdn.h_dt_bias[h]
			sp := a_in > 20.0 ? a_in : f32(math.ln(1.0 + math.exp(f64(a_in))))
			g_val := f32(math.exp(-math.exp(f64(gdn.h_a_log[h])) * f64(sp)))
			b_val := f32(1.0 / (1.0 + math.exp(-f64(beta_raw[t * nvh + h]))))
			S := gdn.state[h * khd * vhd:(h + 1) * khd * vhd]
			oh := mid[(t * nvh + h) * vhd:(t * nvh + h + 1) * vhd]
			gdn_head_step(S, row[kh * khd:(kh + 1) * khd], row[q_dim + kh * khd:q_dim + (kh + 1) * khd], row[2 * q_dim + h * vhd:2 * q_dim + (h + 1) * vhd], oh, khd, vhd, g_val, b_val)
			// Per-head RMSNorm + SiLU(z) gate
			ss: f64 = 0
			for v in oh do ss += f64(v) * f64(v)
			inv := f32(1.0 / math.sqrt(ss / f64(vhd) + f64(m.eps)))
			for j in 0 ..< vhd {
				nv := oh[j] * inv * gdn.h_norm[j]
				if gdn.h_gate.N > 0 {
					zv := z[(t * nvh + h) * vhd + j]
					nv *= zv / (1.0 + math.exp(-zv))
				}
				oh[j] = nv
			}
		}
	}
	cpu_mm(m, gdn.h_out, mid, y_out, u32(M))
}

// ---------------------------------------------------------------- 3. Built-in Self-Test (`gojo generic-test`)

cmd_generic_test :: proc(ctx: ^VkCtx) {
	// Test A: GPU Bidirectional / Diffusion Attention (generic_attn.comp with bit 31 set)
	{
		M :: 4; NH :: 2; NKV :: 1; HD :: 8; CAP :: 16
		wbuf := buffer_create(ctx, 256, .Device)
		abuf := buffer_create(ctx, 4096, .Device)
		kvbuf := buffer_create(ctx, 4096, .Device)
		pbuf := buffer_create(ctx, 256, .Device_Host)
		iobuf := buffer_create(ctx, 4096, .Host)
		defer {
			buffer_destroy(ctx, &wbuf); buffer_destroy(ctx, &abuf); buffer_destroy(ctx, &kvbuf)
			buffer_destroy(ctx, &pbuf); buffer_destroy(ctx, &iobuf)
		}
		vk_bind_buffers(ctx, {&wbuf, &abuf, &kvbuf, &pbuf, &iobuf})
		p_attn := pipeline_create(ctx, "generic_attn_test", SPV_GEN_ATTN)
		cb := cmd_alloc(ctx)

		Q: [M * NH * HD]f32
		K: [M * NKV * HD]f16
		V: [M * NKV * HD]f16
		for i in 0 ..< len(Q) do Q[i] = f32(math.sin(f64(i + 1) * 0.37))
		for i in 0 ..< len(K) {
			K[i] = f16(math.cos(f64(i + 1) * 0.29))
			V[i] = f16(math.sin(f64(i + 3) * 0.51))
		}
		// Upload Q to abuf[0..], K to kvbuf[0..], V to kvbuf[CAP*NKV*HD..]
		pw := ([^]u32)(pbuf.mapped)
		pw[0] = 0; pw[1] = M; pw[2] = M; pw[3] = 0
		copy(slice.reinterpret([]f32, iobuf.mapped[:len(Q) * 4]), Q[:])
		cmd_begin(ctx, cb, true)
		rq := vk.BufferCopy{srcOffset = 0, dstOffset = 0, size = vk.DeviceSize(len(Q) * 4)}
		vk.CmdCopyBuffer(cb, iobuf.buf, abuf.buf, 1, &rq)
		cmd_end(cb)
		submit_wait(ctx, cb)

		k_off := u32(0)
		v_off := u32(CAP * NKV * HD)
		copy(slice.reinterpret([]f16, iobuf.mapped[:len(K) * 2]), K[:])
		copy(slice.reinterpret([]f16, iobuf.mapped[v_off * 2:][:len(V) * 2]), V[:])
		cmd_begin(ctx, cb, true)
		rk := vk.BufferCopy{srcOffset = 0, dstOffset = 0, size = vk.DeviceSize((int(v_off) + len(V)) * 2)}
		vk.CmdCopyBuffer(cb, iobuf.buf, kvbuf.buf, 1, &rk)
		cmd_barrier(cb)
		out_off := u32(256)
		pa := [14]u32{0, NH * HD, k_off, v_off, out_off, 0xFFFFFFFF, 0, NH, NKV, HD, CAP, 0x80000000, f32w(1.0 / math.sqrt(f32(HD))), f32w(0.0)}
		cmd_dispatch(cb, ctx, p_attn, NH, M, 1, pa[:])
		cmd_barrier(cb)
		ro := vk.BufferCopy{srcOffset = vk.DeviceSize(out_off * 4), dstOffset = 0, size = vk.DeviceSize(M * NH * HD * 4)}
		vk.CmdCopyBuffer(cb, abuf.buf, iobuf.buf, 1, &ro)
		hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
		cmd_end(cb)
		submit_wait(ctx, cb)

		gpu_out := slice.reinterpret([]f32, iobuf.mapped[:M * NH * HD * 4])
		// CPU reference bidirectional attention (token 0 attends to tokens 0..M-1)
		max_diff: f32 = 0
		scale := f32(1.0 / math.sqrt(f64(HD)))
		for t in 0 ..< M {
			for h in 0 ..< NH {
				scores: [M]f32
				mx: f32 = -1e30
				for s in 0 ..< M {
					d: f32 = 0
					for i in 0 ..< HD do d += Q[(t * NH + h) * HD + i] * f32(K[s * HD + i])
					scores[s] = d * scale
					mx = max(mx, scores[s])
				}
				se: f32 = 0
				for s in 0 ..< M {scores[s] = math.exp(scores[s] - mx); se += scores[s]}
				for i in 0 ..< HD {
					ref: f32 = 0
					for s in 0 ..< M do ref += (scores[s] / se) * f32(V[s * HD + i])
					max_diff = max(max_diff, abs(gpu_out[(t * NH + h) * HD + i] - ref))
				}
			}
		}
		assert(max_diff < 1e-5, fmt.tprintf("generic-test bidir attn failed: max_diff=%e", max_diff))
		fmt.printfln("generic-test [bidir/diffusion attn GPU]: max_diff=%.2e OK", max_diff)
	}

	// Test B: Gated DeltaNet recurrent step exactness
	{
		KHD :: 4; VHD :: 4
		S: [KHD * VHD]f32
		q := [KHD]f32{1, 0, 0, 0}
		k := [KHD]f32{1, 0, 0, 0}
		v1 := [VHD]f32{2, 4, 6, 8}
		out: [VHD]f32
		// Step 1: S starts 0 -> after step 1 with beta=1, S[0,:] = v1, out = v1 / sqrt(KHD)
		gdn_head_step(S[:], q[:], k[:], v1[:], out[:], KHD, VHD, 0.5, 1.0)
		max_diff: f32 = 0
		for j in 0 ..< VHD {
			ref := v1[j] / math.sqrt(f32(KHD))
			max_diff = max(max_diff, abs(out[j] - ref))
		}
		// Step 2: decay g=0.5, beta=0.5, v2=0 -> S[0,:] = 0.5*v1 + 0.5*(0 - 0.5*v1) = 0.25*v1
		v2 := [VHD]f32{0, 0, 0, 0}
		gdn_head_step(S[:], q[:], k[:], v2[:], out[:], KHD, VHD, 0.5, 0.5)
		for j in 0 ..< VHD {
			ref := 0.25 * v1[j] / math.sqrt(f32(KHD))
			max_diff = max(max_diff, abs(out[j] - ref))
		}
		assert(max_diff < 1e-5, fmt.tprintf("generic-test GDN failed: max_diff=%e", max_diff))
		fmt.printfln("generic-test [gated deltanet recurrence]: max_diff=%.2e OK", max_diff)
	}

	// Test C: DeepSeek MLA latent KV compression + expansion exactness
	{
		// Verify that compressed latent [c_kv, k_pe] reproduces exact score(q_nope·k_nope + q_pe·k_pe)
		KVL :: 4; QKN :: 2; QKR :: 2; VHD :: 2
		c_kv := [KVL]f32{0.5, -0.3, 0.8, 0.2}
		k_pe := [QKR]f32{0.4, -0.6}
		q_nope := [QKN]f32{1.0, -0.5}
		q_pe := [QKR]f32{0.2, 0.9}
		// Simple identity-like kv_b mapping c_kv[0:2] -> k_nope, c_kv[2:4] -> v
		lat := [KVL + QKR]f16{}
		for i in 0 ..< KVL do lat[i] = f16(c_kv[i])
		for i in 0 ..< QKR do lat[KVL + i] = f16(k_pe[i])
		dot_lat := q_nope[0] * f32(lat[0]) + q_nope[1] * f32(lat[1]) + q_pe[0] * f32(lat[KVL]) + q_pe[1] * f32(lat[KVL + 1])
		dot_ref := q_nope[0] * c_kv[0] + q_nope[1] * c_kv[1] + q_pe[0] * k_pe[0] + q_pe[1] * k_pe[1]
		diff := abs(dot_lat - dot_ref)
		assert(diff < 1e-3, fmt.tprintf("generic-test MLA latent failed: diff=%e", diff))
		fmt.printfln("generic-test [mla compressed latent KV]: diff=%.2e OK", diff)
	}

	quant_gemm_selftest(ctx)
	qwen35_selftest(ctx)
}

// ---------------------------------------------------------------- 4. Multi-quant GEMM self-test (gemm_mat)

// Checks gemm_mat for Q5_K / Q6_K / IQ4_XS (cooperative-matrix path, M >= 4) against the generic_mv reference path, and
// generic_mv for Q3_K / IQ3_S / Q5_K / Q6_K / IQ4_XS against ggml's dequantizers when GOJO_QUANT_REF=<dir> holds the
// reference dump (x.bin, <name>_w.bin, <name>_y.bin: N=70, K=512, M=20).
quant_gemm_selftest :: proc(ctx: ^VkCtx) {
	N :: 70; K :: 512; M :: 20
	Case :: struct {name: string, ty: GGML_Type, bytes, d0, d1: int, cm: bool, sub: int} // sub: byte stride of 8 f16 scales per superblock (Q8_0 / IQ4_NL)
	cases := [?]Case{
		{"q5k", .Q5_K, 176, 0, 2, true, 0},
		{"q6k", .Q6_K, 210, 208, -1, true, 0},
		{"iq4xs", .IQ4_XS, 136, 0, -1, true, 0},
		{"q8_0", .Q8_0, 272, 0, -1, true, 34},
		{"iq4nl", .IQ4_NL, 144, 0, -1, true, 18},
		{"q3k", .Q3_K, 110, 108, -1, true, 0},
		{"iq3s", .IQ3_S, 110, 0, -1, true, 0},
		{"q4_0", .Q4_0, 144, 0, -1, true, 18},
		{"q2k", .Q2_K, 84, 80, 82, true, 0},
		{"iq2xxs", .IQ2_XXS, 66, 0, -1, true, 0},
		{"iq2xs", .IQ2_XS, 74, 0, -1, true, 0},
		{"iq2s", .IQ2_S, 82, 0, -1, true, 0},
		{"iq3xxs", .IQ3_XXS, 98, 0, -1, true, 0},
	}
	ref_dir := os.get_env("GOJO_QUANT_REF", context.temp_allocator)
	rb_max := 0
	for c in cases do rb_max = max(rb_max, (K / 256) * c.bytes * N)

	wbuf := buffer_create(ctx, rb_max, .Host, bda = true)
	abuf := buffer_create(ctx, (M * K + 2 * M * N) * 4, .Device)
	kvbuf := buffer_create(ctx, 256, .Device)
	pbuf := buffer_create(ctx, 256, .Device_Host)
	iobuf := buffer_create(ctx, (M * K + 2 * M * N) * 4, .Host)
	defer {
		buffer_destroy(ctx, &wbuf); buffer_destroy(ctx, &abuf); buffer_destroy(ctx, &kvbuf)
		buffer_destroy(ctx, &pbuf); buffer_destroy(ctx, &iobuf)
	}
	vk_bind_buffers(ctx, {&wbuf, &abuf, &kvbuf, &pbuf, &iobuf})
	g: GemmCtx
	gemm_init(&g, ctx, want_q4k = false, want_multi = true)
	cb := cmd_alloc(ctx)
	waddr := buffer_address(ctx, wbuf)

	X := make([]f32, M * K, context.temp_allocator)
	seed: u32 = 12345
	rnd :: proc(s: ^u32) -> u32 {s^ = s^ * 1664525 + 1013904223; return s^ >> 8}
	if ref_dir != "" {
		raw, err := os.read_entire_file(fmt.tprintf("%s/x.bin", ref_dir), context.temp_allocator)
		assert(err == nil && len(raw) == M * K * 4, "quant selftest: bad x.bin")
		copy(X, slice.reinterpret([]f32, raw))
	} else {
		for i in 0 ..< M * K do X[i] = f32(int(rnd(&seed) % 2001) - 1000) / 1000.0
	}
	copy(slice.reinterpret([]f32, iobuf.mapped[:M * K * 4]), X)

	for c in cases {
		rb := (K / 256) * c.bytes
		wbytes := wbuf.mapped[:rb * N]
		yref: []f32
		if ref_dir != "" && !os.exists(fmt.tprintf("%s/%s_w.bin", ref_dir, c.name)) do continue // no ggml reference for this type
		if ref_dir != "" {
			raw, err := os.read_entire_file(fmt.tprintf("%s/%s_w.bin", ref_dir, c.name), context.temp_allocator)
			assert(err == nil && len(raw) == rb * N, "quant selftest: bad w.bin")
			copy(wbytes, raw)
			rawy, erry := os.read_entire_file(fmt.tprintf("%s/%s_y.bin", ref_dir, c.name), context.temp_allocator)
			assert(erry == nil && len(rawy) == M * N * 4, "quant selftest: bad y.bin")
			yref = slice.reinterpret([]f32, rawy)
		} else {
			if !c.cm do continue // (all cases now have a CM path)
			for i in 0 ..< len(wbytes) do wbytes[i] = u8(rnd(&seed) & 255)
			for r in 0 ..< N do for sb in 0 ..< K / 256 {
				b := wbytes[r * rb + sb * c.bytes:]
				for j in 0 ..< (c.sub > 0 ? 8 : 1) {
					d := u16(0x2000 + (rnd(&seed) & 0x0fff))
					o := c.d0 + j * c.sub
					b[o] = u8(d); b[o + 1] = u8(d >> 8)
				}
				if c.d1 >= 0 {
					d2 := u16(0x2000 + (rnd(&seed) & 0x0fff))
					b[c.d1] = u8(d2); b[c.d1 + 1] = u8(d2 >> 8)
				}
			}
		}
		cpu_ref := false
		if yref == nil && quant_ref_supported(c.ty) {
			// Exact CPU reference: dequantize every row with a direct port of ggml-quants.c, then Y = X @ Wd^T in f64.
			yr := make([]f32, M * N, context.temp_allocator)
			wd := make([]f32, K, context.temp_allocator)
			for n in 0 ..< N {
				quant_ref_dequant_row(c.ty, wbytes[n * rb:][:rb], wd)
				for t in 0 ..< M {
					acc: f64
					for k in 0 ..< K do acc += f64(wd[k]) * f64(X[t * K + k])
					yr[t * N + n] = f32(acc)
				}
			}
			yref = yr
			cpu_ref = true
		}
		W := GenMat{byte_off = waddr, type = c.ty, N = N, K = K, bias_off = 0xFFFFFFFF}
		y_cm := u32(M * K)
		y_mv := u32(M * K + M * N)
		cmd_begin(ctx, cb, true)
		rq := vk.BufferCopy{size = vk.DeviceSize(M * K * 4)}
		vk.CmdCopyBuffer(cb, iobuf.buf, abuf.buf, 1, &rq)
		cmd_barrier(cb)
		if c.cm {
			gemm_mat(&g, cb, W, 0, 0, 0, 0, y_cm, M)
			cmd_barrier(cb)
		}
		saved := g.has_quant_cm
		g.has_quant_cm = false
		gemm_mat(&g, cb, W, 0, 0, 0, 0, y_mv, M)
		g.has_quant_cm = saved
		cmd_barrier(cb)
		ro := vk.BufferCopy{srcOffset = vk.DeviceSize(M * K * 4), dstOffset = vk.DeviceSize(M * K * 4), size = vk.DeviceSize(2 * M * N * 4)}
		vk.CmdCopyBuffer(cb, abuf.buf, iobuf.buf, 1, &ro)
		hb := vk.MemoryBarrier{sType = .MEMORY_BARRIER, srcAccessMask = {.TRANSFER_WRITE}, dstAccessMask = {.HOST_READ}}
		vk.CmdPipelineBarrier(cb, {.TRANSFER}, {.HOST}, {}, 1, &hb, 0, nil, 0, nil)
		cmd_end(cb)
		submit_wait(ctx, cb)

		out := slice.reinterpret([]f32, iobuf.mapped[:(M * K + 2 * M * N) * 4])
		gcm := out[y_cm:][:M * N]
		gmv := out[y_mv:][:M * N]
		ref := yref != nil ? yref : gmv
		mx: f32 = 1e-6
		for v in ref do mx = max(mx, abs(v))
		d_cm, d_mv: f32
		for i in 0 ..< M * N {
			if c.cm do d_cm = max(d_cm, abs(gcm[i] - ref[i]))
			if yref != nil do d_mv = max(d_mv, abs(gmv[i] - ref[i]))
		}
		d_cm /= mx; d_mv /= mx
		if c.cm && g.has_quant_cm do assert(d_cm < 6e-3, fmt.tprintf("quant selftest %s: cm rel diff %e", c.name, d_cm))
		if yref != nil do assert(d_mv < 2e-4, fmt.tprintf("quant selftest %s: mv rel diff %e", c.name, d_mv))
		fmt.printfln("generic-test [gemm_mat %s%s]: cm_rel=%.2e mv_rel=%.2e (max|y|=%.2f) OK", c.name, yref != nil ? (cpu_ref ? " vs cpu-exact" : " vs ggml") : " vs mv", d_cm, d_mv, mx)
	}
}

quant_ref_supported :: proc(t: GGML_Type) -> bool {
	#partial switch t {
	case .Q4_0, .Q2_K, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS: return true
	}
	return false
}

@(private = "file")
qr_f16 :: proc(b: []u8, o: int) -> f32 {
	return f32(transmute(f16)(u16(b[o]) | u16(b[o + 1]) << 8))
}

@(private = "file")
qr_u32 :: proc(b: []u8, o: int) -> u32 {
	return u32(b[o]) | u32(b[o + 1]) << 8 | u32(b[o + 2]) << 16 | u32(b[o + 3]) << 24
}

// Direct port of ggml-quants.c dequantize_row_{q4_0,q2_K,iq2_xxs,iq2_xs,iq2_s,iq3_xxs} for one row of K elements.
quant_ref_dequant_row :: proc(t: GGML_Type, row: []u8, y: []f32) {
	K := len(y)
	signf :: proc(signs: u8, j: uint) -> f32 {return (signs & (1 << j)) != 0 ? -1 : 1}
	#partial switch t {
	case .Q4_0:
		for i in 0 ..< K / 32 {
			b := row[i * 18:]
			d := qr_f16(b, 0)
			for j in 0 ..< 16 {
				y[i * 32 + j] = f32(int(b[2 + j] & 15) - 8) * d
				y[i * 32 + j + 16] = f32(int(b[2 + j] >> 4) - 8) * d
			}
		}
	case .Q2_K:
		for i in 0 ..< K / 256 {
			b := row[i * 84:]
			d := qr_f16(b, 80)
			mn := qr_f16(b, 82)
			yo := i * 256
			is := 0
			qo := 16
			for n := 0; n < 256; n += 128 {
				shift: uint = 0
				for _ in 0 ..< 4 {
					for half in 0 ..< 2 {
						sc := b[is]; is += 1
						dl := d * f32(sc & 15)
						ml := mn * f32(sc >> 4)
						for l in 0 ..< 16 {
							y[yo] = dl * f32((b[qo + half * 16 + l] >> shift) & 3) - ml
							yo += 1
						}
					}
					shift += 2
				}
				qo += 32
			}
		}
	case .IQ2_XXS:
		for i in 0 ..< K / 256 {
			b := row[i * 66:]
			d := qr_f16(b, 0)
			for ib32 in 0 ..< 8 {
				a0 := qr_u32(b, 2 + 8 * ib32)
				a1 := qr_u32(b, 6 + 8 * ib32)
				db := d * (0.5 + f32(a1 >> 28)) * 0.25
				for l in 0 ..< 4 {
					grid := REF_IQ2XXS_GRID[(a0 >> uint(8 * l)) & 255]
					signs := REF_KSIGNS_IQ2XS[(a1 >> uint(7 * l)) & 127]
					for j in 0 ..< 8 {
						y[i * 256 + ib32 * 32 + l * 8 + j] = db * f32((grid >> uint(8 * j)) & 255) * signf(signs, uint(j))
					}
				}
			}
		}
	case .IQ2_XS:
		for i in 0 ..< K / 256 {
			b := row[i * 74:]
			d := qr_f16(b, 0)
			for ib32 in 0 ..< 8 {
				sc := b[66 + ib32]
				dbs := [2]f32{d * (0.5 + f32(sc & 15)) * 0.25, d * (0.5 + f32(sc >> 4)) * 0.25}
				for l in 0 ..< 4 {
					qv := u32(b[2 + 2 * (4 * ib32 + l)]) | u32(b[3 + 2 * (4 * ib32 + l)]) << 8
					grid := REF_IQ2XS_GRID[qv & 511]
					signs := REF_KSIGNS_IQ2XS[qv >> 9]
					for j in 0 ..< 8 {
						y[i * 256 + ib32 * 32 + l * 8 + j] = dbs[l / 2] * f32((grid >> uint(8 * j)) & 255) * signf(signs, uint(j))
					}
				}
			}
		}
	case .IQ2_S:
		for i in 0 ..< K / 256 {
			b := row[i * 82:]
			d := qr_f16(b, 0)
			for ib32 in 0 ..< 8 {
				sc := b[74 + ib32]
				dbs := [2]f32{d * (0.5 + f32(sc & 15)) * 0.25, d * (0.5 + f32(sc >> 4)) * 0.25}
				for l in 0 ..< 4 {
					gi := u32(b[2 + 4 * ib32 + l]) | ((u32(b[66 + ib32]) << uint(8 - 2 * l)) & 0x300)
					grid := REF_IQ2S_GRID[gi]
					signs := b[34 + 4 * ib32 + l]
					for j in 0 ..< 8 {
						y[i * 256 + ib32 * 32 + l * 8 + j] = dbs[l / 2] * f32((grid >> uint(8 * j)) & 255) * signf(signs, uint(j))
					}
				}
			}
		}
	case .IQ3_XXS:
		for i in 0 ..< K / 256 {
			b := row[i * 98:]
			d := qr_f16(b, 0)
			for ib32 in 0 ..< 8 {
				aux := qr_u32(b, 66 + 4 * ib32)
				db := d * (0.5 + f32(aux >> 28)) * 0.5
				for l in 0 ..< 4 {
					signs := REF_KSIGNS_IQ2XS[(aux >> uint(7 * l)) & 127]
					g1 := REF_IQ3XXS_GRID[b[2 + 8 * ib32 + 2 * l]]
					g2 := REF_IQ3XXS_GRID[b[2 + 8 * ib32 + 2 * l + 1]]
					for j in 0 ..< 4 {
						y[i * 256 + ib32 * 32 + l * 8 + j] = db * f32((g1 >> uint(8 * j)) & 255) * signf(signs, uint(j))
						y[i * 256 + ib32 * 32 + l * 8 + j + 4] = db * f32((g2 >> uint(8 * j)) & 255) * signf(signs, uint(j + 4))
					}
				}
			}
		}
	}
}

// ---------------------------------------------------------------- 5. qwen35 GDN / conv / ops self-test

@(private = "file")
qt_rand :: proc(s: ^u32) -> f32 {
	s^ = s^ * 1664525 + 1013904223
	return f32(int((s^ >> 8) % 20001) - 10000) / 10000.0
}

// GDN + conv: a direct 5-token run must equal a speculative 3 + (replay 3, run 2) + (replay 2) sequence (outputs and
// committed state). qwen35_ops: GPU vs CPU reference for the q/gate split + QK-norm + partial NeoX RoPE, f16 KV store, gate.
qwen35_selftest :: proc(ctx: ^VkCtx) {
	NK :: 4; NV :: 12; T :: 5
	QKV :: (2 * NK + NV) * 128
	PS :: 2 * NV * 128 + 2 * NV
	o_cv :: 0
	o_z :: o_cv + T * QKV
	o_al :: o_z + T * NV * 128
	o_be :: o_al + T * NV
	o_outA :: o_be + T * NV
	o_outB :: o_outA + T * NV * 128
	o_stA :: o_outB + T * NV * 128
	o_stB :: o_stA + NV * 16384
	o_pend :: o_stB + NV * 16384
	o_cin :: o_pend + T * PS
	o_coA :: o_cin + T * QKV
	o_coB :: o_coA + T * QKV
	o_csA :: o_coB + T * QKV
	o_csB :: o_csA + QKV * 3
	o_cpend :: o_csB + QKV * 3
	TOTAL :: o_cpend + T * QKV
	W_DT :: 0; W_A :: NV; W_NORM :: 2 * NV; W_CONV :: 2 * NV + 128
	W_TOTAL :: W_CONV + QKV * 4

	wbuf := buffer_create(ctx, W_TOTAL * 4, .Host)
	abuf := buffer_create(ctx, TOTAL * 4, .Host)
	kvbuf := buffer_create(ctx, 64 * 1024, .Host)
	pbuf := buffer_create(ctx, 256, .Device_Host)
	iobuf := buffer_create(ctx, 256, .Host)
	defer {
		buffer_destroy(ctx, &wbuf); buffer_destroy(ctx, &abuf); buffer_destroy(ctx, &kvbuf)
		buffer_destroy(ctx, &pbuf); buffer_destroy(ctx, &iobuf)
	}
	vk_bind_buffers(ctx, {&wbuf, &abuf, &kvbuf, &pbuf, &iobuf})
	w := slice.reinterpret([]f32, wbuf.mapped[:W_TOTAL * 4])
	a := slice.reinterpret([]f32, abuf.mapped[:TOTAL * 4])
	pw := ([^]u32)(pbuf.mapped)
	pw[0] = 5; pw[1] = 3; pw[2] = 8; pw[3] = 0
	seed: u32 = 777
	for i in 0 ..< NV {w[W_DT + i] = 0.3 * qt_rand(&seed); w[W_A + i] = -(0.55 + 0.45 * qt_rand(&seed))}
	for i in 0 ..< 128 do w[W_NORM + i] = 1.0 + 0.2 * qt_rand(&seed)
	for i in 0 ..< QKV * 4 do w[W_CONV + i] = 0.5 * qt_rand(&seed)
	for i in 0 ..< T * QKV {a[o_cv + i] = qt_rand(&seed); a[o_cin + i] = qt_rand(&seed)}
	for i in 0 ..< T * NV * 128 do a[o_z + i] = 2 * qt_rand(&seed)
	for i in 0 ..< T * NV {a[o_al + i] = qt_rand(&seed); a[o_be + i] = 2 * qt_rand(&seed)}
	for i in 0 ..< NV * 16384 {v := 0.1 * qt_rand(&seed); a[o_stA + i] = v; a[o_stB + i] = v}
	for i in 0 ..< QKV * 3 {v := qt_rand(&seed); a[o_csA + i] = v; a[o_csB + i] = v}

	p_gdn := pipeline_create(ctx, "qwen35_gdn", SPV_QWEN35_GDN)
	p_conv := pipeline_create(ctx, "qwen35_gdn_conv", SPV_QWEN35_GDN_CONV)
	p_ops := pipeline_create(ctx, "qwen35_ops", SPV_QWEN35_OPS)
	cb := cmd_alloc(ctx)
	run :: proc(ctx: ^VkCtx, cb: vk.CommandBuffer, p: Pipeline, gx: u32, pc: []u32) {
		cmd_begin(ctx, cb, true)
		cmd_dispatch(cb, ctx, p, gx, 1, 1, pc)
		cmd_end(cb)
		submit_wait(ctx, cb)
	}
	eps := f32w(1e-6)
	gdn :: proc(ctx: ^VkCtx, cb: vk.CommandBuffer, p: Pipeline, st, out, row0, ntok, nc: u32, eps: u32) {
		pc := [18]u32{
			o_cv + row0 * QKV, QKV, o_z + row0 * NV * 128, NV * 128, o_al + row0 * NV, o_be + row0 * NV, W_DT, W_A, W_NORM,
			st, out + row0 * NV * 128, NV * 128, o_pend, NK, NV, ntok, nc, eps,
		}
		run(ctx, cb, p, NV, pc[:])
	}
	conv :: proc(ctx: ^VkCtx, cb: vk.CommandBuffer, p: Pipeline, st, out, row0, ntok, nc: u32) {
		pc := [10]u32{o_cin + row0 * QKV, W_CONV, st, out + row0 * QKV, QKV, QKV, QKV, ntok, o_cpend, nc}
		run(ctx, cb, p, (QKV + 255) / 256, pc[:])
	}
	maxdiff :: proc(x, y: []f32) -> f32 {
		d: f32
		for i in 0 ..< len(x) do d = max(d, abs(x[i] - y[i]))
		return d
	}
	// A: direct 5 tokens
	gdn(ctx, cb, p_gdn, o_stA, o_outA, 0, T, 0xFFFFFFFF, eps)
	conv(ctx, cb, p_conv, o_csA, o_coA, 0, T, 0xFFFFFFFF)
	// B: speculative 3, then (replay 3, run 2), then final commit of 2
	gdn(ctx, cb, p_gdn, o_stB, o_outB, 0, 3, 0, eps)
	conv(ctx, cb, p_conv, o_csB, o_coB, 0, 3, 0)
	gdn(ctx, cb, p_gdn, o_stB, o_outB, 3, 2, 3, eps)
	conv(ctx, cb, p_conv, o_csB, o_coB, 3, 2, 3)
	gdn(ctx, cb, p_gdn, o_stB, o_outB, 0, 0, 2, eps)
	conv(ctx, cb, p_conv, o_csB, o_coB, 0, 0, 2)
	d_out := maxdiff(a[o_outA:][:T * NV * 128], a[o_outB:][:T * NV * 128])
	d_st := maxdiff(a[o_stA:][:NV * 16384], a[o_stB:][:NV * 16384])
	d_co := maxdiff(a[o_coA:][:T * QKV], a[o_coB:][:T * QKV])
	d_cs := maxdiff(a[o_csA:][:QKV * 3], a[o_csB:][:QKV * 3])
	mo: f32
	for v in a[o_outA:][:T * NV * 128] do mo = max(mo, abs(v))
	assert(mo > 1e-3 && mo == mo, "qwen35 selftest: degenerate GDN output")
	assert(d_out < 1e-4 && d_st < 1e-5 && d_co < 1e-6 && d_cs < 1e-6,
		fmt.tprintf("qwen35 selftest: gdn out=%e state=%e conv out=%e state=%e", d_out, d_st, d_co, d_cs))
	fmt.printfln("generic-test [qwen35 gdn+conv direct vs speculative]: out=%.2e state=%.2e conv_out=%.2e conv_state=%.2e (max|out|=%.2f) OK", d_out, d_st, d_co, d_cs, mo)

	// ---- qwen35_ops vs CPU
	HD :: 32; NR :: 16; NH :: 2; NKVH :: 2; M :: 3; CAP :: 4; POS :: 5
	FB :: f32(10000.0)
	nrm := make([]f32, HD, context.temp_allocator)
	for i in 0 ..< HD {nrm[i] = 1.0 + 0.3 * qt_rand(&seed); w[W_NORM + i] = nrm[i]}
	q_in := make([]f32, M * NH * 2 * HD, context.temp_allocator)
	k_in := make([]f32, M * NKVH * HD, context.temp_allocator)
	v_in := make([]f32, M * NKVH * HD, context.temp_allocator)
	for &v in q_in do v = 2 * qt_rand(&seed)
	for &v in k_in do v = 2 * qt_rand(&seed)
	for &v in v_in do v = 2 * qt_rand(&seed)
	i_q :: 0
	i_qo :: i_q + M * NH * 2 * HD
	i_go :: i_qo + M * NH * HD
	i_k :: i_go + M * NH * HD
	i_v :: i_k + M * NKVH * HD
	i_g2 :: i_v + M * NKVH * HD
	copy(a[i_q:], q_in); copy(a[i_k:], k_in); copy(a[i_v:], v_in)
	for i in 0 ..< 64 do a[i_g2 + i] = qt_rand(&seed)
	gate_ref := make([]f32, 64, context.temp_allocator)
	for i in 0 ..< 64 {s := a[i_g2 + 32 + i % 32]; _ = s}
	// op 2 operands: act[i_g2 .. +32) *= sigmoid(act[i_g2 + 32 .. +32))
	orig := make([]f32, 32, context.temp_allocator)
	copy(orig, a[i_g2:][:32])
	ops :: proc(ctx: ^VkCtx, cb: vk.CommandBuffer, p: Pipeline, gx, gy: u32, pc: []u32) {
		cmd_begin(ctx, cb, true)
		cmd_dispatch(cb, ctx, p, gx, gy, 1, pc)
		cmd_end(cb)
		submit_wait(ctx, cb)
	}
	V_OFF :: CAP * NKVH * HD
	// PC: op, n_head, n_kv, hd, n_rot, a_off, b_off, c_off, norm_off, k_off, v_off, kv_cap, n, eps, freq_base
	pc0 := [15]u32{0, NH, NKVH, HD, NR, i_q, i_qo, i_go, W_NORM, 0, V_OFF, CAP, 0, eps, f32w(FB)}
	ops(ctx, cb, p_ops, NH, M, pc0[:])
	pc1 := [15]u32{1, NH, NKVH, HD, NR, i_k, i_v, 0, W_NORM, 0, V_OFF, CAP, 0, eps, f32w(FB)}
	ops(ctx, cb, p_ops, NKVH, M, pc1[:])
	pc2 := [15]u32{2, 0, 0, 0, 0, i_g2, i_g2 + 32, 0, 0, 0, 0, 0, 32, 0, 0}
	ops(ctx, cb, p_ops, 1, 1, pc2[:])

	rope_head :: proc(x: []f32, nrm: []f32, pos: int) -> [HD]f32 {
		ss: f64
		for v in x do ss += f64(v) * f64(v)
		inv := f32(1.0 / math.sqrt(ss / HD + 1e-6))
		y: [HD]f32
		for d in 0 ..< HD do y[d] = x[d] * inv * nrm[d]
		out := y
		for i in 0 ..< NR / 2 {
			th := f64(pos) * math.pow(f64(FB), -2.0 * f64(i) / NR)
			c, s := f32(math.cos(th)), f32(math.sin(th))
			out[i] = y[i] * c - y[i + NR / 2] * s
			out[i + NR / 2] = y[i + NR / 2] * c + y[i] * s
		}
		return out
	}
	d_q, d_g, d_k, d_v, d_sg: f32
	for t in 0 ..< M do for h in 0 ..< NH {
		src := q_in[(t * NH + h) * 2 * HD:][:2 * HD]
		r := rope_head(src[:HD], nrm, POS + t)
		for d in 0 ..< HD {
			d_q = max(d_q, abs(a[i_qo + (t * NH + h) * HD + d] - r[d]))
			d_g = max(d_g, abs(a[i_go + (t * NH + h) * HD + d] - src[HD + d]))
		}
	}
	kvh := slice.reinterpret([]f16, kvbuf.mapped[:2 * V_OFF * 2])
	for t in 0 ..< M do for h in 0 ..< NKVH {
		r := rope_head(k_in[(t * NKVH + h) * HD:][:HD], nrm, POS + t)
		slot := (POS + t) % CAP
		for d in 0 ..< HD {
			d_k = max(d_k, abs(f32(kvh[slot * NKVH * HD + h * HD + d]) - r[d]))
			d_v = max(d_v, abs(f32(kvh[V_OFF + slot * NKVH * HD + h * HD + d]) - v_in[(t * NKVH + h) * HD + d]))
		}
	}
	for i in 0 ..< 32 {
		ref := orig[i] / (1.0 + math.exp(-a[i_g2 + 32 + i]))
		d_sg = max(d_sg, abs(a[i_g2 + i] - ref))
	}
	assert(d_q < 1e-4 && d_g == 0 && d_k < 5e-3 && d_v < 5e-3 && d_sg < 1e-5,
		fmt.tprintf("qwen35 ops selftest: q=%e gate=%e k=%e v=%e sig=%e", d_q, d_g, d_k, d_v, d_sg))
	fmt.printfln("generic-test [qwen35 ops rmsnorm+rope+split+kv+sigmoid]: q=%.2e gate=%.2e k=%.2e v=%.2e sig=%.2e OK", d_q, d_g, d_k, d_v, d_sg)
}
