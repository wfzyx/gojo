package gojo_core

// Serve prefix-cache hooks for GenModel: KV rewind (pure attention) and post-prefill checkpoints (short-conv hybrids).
// Supported: GPU-resident causal attention (+ optional SWA rings) and ShortConv layers. Not supported (hooks stay nil / refuse,
// serve falls back to reset + full prefill): dory2 CPU path, HorizonKV, MLA, GDN, bidirectional models, CPU-offloaded layers.

generic_is_recurrent :: proc(m: ^GenModel) -> bool {
	for L in m.layers do if !L.is_attn do return true
	return false
}

generic_snap_supported :: proc(m: ^GenModel) -> bool {
	if m.dory != nil || m.hkv != nil || m.has_mla || m.has_gdn || m.quirks.is_bidirectional do return false
	if generic_is_recurrent(m) {
		if m.pp != nil do return false // per-stage conv state is not checkpointed
		for L in m.layers do if !L.on_gpu do return false // host-side conv / ring state is not checkpointed
	}
	return true
}

// Truncate the KV position to new_pos. Exact for flat KV (rows >= new_pos are overwritten before they are read) and for
// SWA rings that did not lose a row still needed at new_pos.
generic_rewind :: proc(m: ^GenModel, new_pos: int) -> bool {
	if !generic_snap_supported(m) || generic_is_recurrent(m) do return false
	if new_pos < 0 || new_pos > int(m.pos) do return false
	for L in m.layers {
		if L.is_attn && L.is_swa && m.swa_window > 0 && m.pos > L.kv_cap && int(m.pos) - new_pos > int(m.ubatch) do return false
	}
	if m.engram.enabled {
		if len(m.engram.seq_toks) != int(m.pos) do return false
		resize(&m.engram.seq_toks, new_pos)
	}
	m.pos = u32(new_pos)
	return true
}

generic_snap_save :: proc(m: ^GenModel) -> bool {
	if !generic_snap_supported(m) do return false
	if len(m.snap.regions) == 0 {
		for L in m.layers {
			if !L.is_attn {
				if m.l_cache > 1 do snap_add_acts(&m.snap, L.state_off, m.n_embd * (m.l_cache - 1))
			} else if L.is_swa && m.swa_window > 0 {
				n := u64(L.kv_cap) * u64(m.n_kv) * u64(m.hd)
				snap_add_kv_f16(&m.snap, u64(L.k_off), n)
				snap_add_kv_f16(&m.snap, u64(L.v_off), n)
			}
		}
	}
	if len(m.snap.regions) == 0 do return false
	m.snap_eng = len(m.engram.seq_toks)
	return snap_save_regions(m.ctx, m.work_cb, &m.snap, &m.acts, &m.kvbuf, m.pos)
}

generic_snap_restore :: proc(m: ^GenModel) -> bool {
	pos, ok := snap_restore_regions(m.ctx, m.work_cb, &m.snap, &m.acts, &m.kvbuf)
	if !ok do return false
	m.pos = pos
	if m.engram.enabled && len(m.engram.seq_toks) >= m.snap_eng do resize(&m.engram.seq_toks, m.snap_eng)
	return true
}
