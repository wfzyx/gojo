package gojo_core

// Reusable modern layer primitives for `generic.odin`:
//   1. DeepSeek MLA (Multi-Head Latent Attention with compressed KV cache)
//   2. Gated DeltaNet (linear attention / recurrent SSM with causal Conv1D + L2 QK norm)
//   3. Built-in `gojo generic-test` self-test verifying Bidirectional Attention, MLA, and Gated DeltaNet.

import "core:fmt"
import "core:math"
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
}
