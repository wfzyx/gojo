package gojo_core

// Cross-architecture, cross-tokenizer Conditional Memory (Engram) sidecar (NemoSand-compatible).
//
// Configured via environment variables so it works transparently across lfm3/generic, dory2, and inkling2:
//   GOJO_ENGRAM_FILE    : path to mmap'd DeepSeek-V4.1-Flash Engram table (.gguf_file, IQ4_NL or Q8_0)
//   GOJO_ENGRAM_DONOR   : path to DeepSeek-V4.1-Flash GGUF shard 1 (vocab + engram metadata, ~5.8 MB)
//   GOJO_ENGRAM_ADAPTER : directory containing kv_f16.bin ([2*D, 6144] f16) and gate_f32.bin ([D] f32)
//   GOJO_ENGRAM_LAYER   : 0-based layer index to inject AFTER (default 1)
//   GOJO_ENGRAM_ALPHA   : residual injection scale (default 0.0; 0.0 = bit-exact baseline)
//   GOJO_ENGRAM_TAU     : sparse sentinel gate threshold (default 0.05)
//   GOJO_ENGRAM_SMOOTH  : smooth threshold temperature (default 0.0 = hard ReLU-shift)
//   GOJO_ENGRAM_SHUFFLED: "1" to enable SplitMix64 in-bucket shuffled-hash control
//   GOJO_ENGRAM_SEED    : shuffle seed (default 42)
//   GOJO_ENGRAM_DUMP    : optional output .bin path to record (x_before, x_after, rows_6144, keep) for calibration

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import vk "vendor:vulkan"

SPV_ENGRAM_INJECT :: #load("../../build/shaders/engram_inject.spv")

foreign import engram_cpu "../../build/libengram_sidecar_cpu.a"
@(default_calling_convention = "c")
foreign engram_cpu {
	engram_cpu_open           :: proc(table_path: cstring, data_offset: u64, ggml_type: u32, n_rows: u64, head_dim: u32, n_cols: u32, D: u32, adapter_kv_path: cstring) -> rawptr ---
	engram_cpu_close          :: proc(handle: rawptr) ---
	engram_cpu_gather_project :: proc(handle: rawptr, row_ids: [^]i32, keep: [^]f32, M: u32, kv_out: [^]f32, rows_out_opt: [^]f32) ---
}

ENG_N_GRAM       :: 4
ENG_HEADS_PER_NG :: 8
ENG_N_COLS       :: 24
ENG_HEAD_DIM     :: 256
ENG_ROW_DIM      :: 6144

DS41_BLK1_MULT :: [4]u64{76632096046245, 4839876093313, 35959672319349, 73987337458391}

EngramPC :: struct {
	kv_addr:     u64,
	gate_addr:   u64,
	dump_addr:   u64,
	op:          u32,
	x_off:       u32,
	D:           u32,
	M:           u32,
	dump_slot:   u32,
	alpha:       f32,
	tau:         f32,
	smooth_temp: f32,
	eps:         f32,
	inv_sqrt_d:  f32,
}

EngramSidecar :: struct {
	enabled:      bool,
	ctx:          ^VkCtx,
	cpu:          rawptr,
	pipe:         Pipeline,
	kv_buf:       Buffer, // Host_WC + BDA: [ubatch * (2*D + 1)] f32
	gate_buf:     Buffer, // Host + BDA: [D] f32
	dump_buf:     Buffer, // Host + BDA: [2 * ubatch * D] f32 (only when dump_active)
	kv_addr:      u64,
	gate_addr:    u64,
	dump_addr:    u64,

	D:            u32,
	ubatch:       u32,
	inj_layer:    int,
	alpha:        f32,
	tau:          f32,
	smooth_temp:  f32,
	shuffled:     bool,
	shuffle_seed: u64,

	// Tokenizers & DeepSeek Engram hash metadata
	recip_tok:    Tokenizer,
	donor_tok:    Tokenizer,
	token_map:    []i32,
	pad_mapped:   i32,
	head_primes:  [ENG_N_COLS]u32,
	head_offsets: [ENG_N_COLS]u32,

	// Per-sequence rolling token history
	seq_toks:     [dynamic]i32,
	row_ids:      []i32,  // [ubatch * ENG_N_COLS]
	keep:         []f32,  // [ubatch]

	// Calibration dump mode
	dump_active:  bool,
	dump_fd:      ^os.File,
	dump_rows:    []f32,  // [ubatch * ENG_ROW_DIM]
	dump_count:   int,
}

@(private = "file")
eng_env_f32 :: proc(name: string, def: f32) -> f32 {
	s, ok := os.lookup_env(name, context.temp_allocator)
	if !ok || len(s) == 0 do return def
	v, ok2 := strconv.parse_f64(s)
	return ok2 ? f32(v) : def
}

@(private = "file")
eng_env_int :: proc(name: string, def: int) -> int {
	s, ok := os.lookup_env(name, context.temp_allocator)
	if !ok || len(s) == 0 do return def
	v, ok2 := strconv.parse_int(s)
	return ok2 ? v : def
}

@(private = "file")
eng_is_control_piece :: proc(t: ^Tokenizer, id: i32) -> bool {
	if id < 0 || int(id) >= len(t.tokens) do return true
	if id == t.bos_id || id == t.eos_id || tok_is_stop(t, id) do return true
	s := t.tokens[id]
	if len(s) >= 3 && s[0] == '<' && s[len(s) - 1] == '>' {
		if strings.has_prefix(s, "<|") || s == "<s>" || s == "</s>" || s == "<bos>" || s == "<eos>" ||
		   s == "<think>" || s == "</think>" || s == "<start_of_turn>" || s == "<end_of_turn>" {
			return true
		}
	}
	return false
}

@(private = "file")
eng_is_complete_utf8_end :: proc(raw: []u8) -> bool {
	n := len(raw)
	if n == 0 do return false
	i := n - 1
	for i > 0 && n - i < 4 && (raw[i] & 0xC0) == 0x80 {
		i -= 1
	}
	lead := raw[i]
	if lead < 0x80 do return n - i == 1
	if lead < 0xC2 || lead > 0xF4 do return false
	w := lead < 0xE0 ? 2 : (lead < 0xF0 ? 3 : 4)
	if n - i != w do return false
	if w >= 3 {
		b1 := raw[i + 1]
		if (lead == 0xE0 && b1 < 0xA0) || (lead == 0xED && b1 >= 0xA0) do return false
		if (lead == 0xF0 && b1 < 0x90) || (lead == 0xF4 && b1 > 0x8F) do return false
	}
	return true
}

@(private = "file")
eng_shuffle_in_bucket :: proc(row_id: u32, offset, prime: u32, seed: u64, col: int) -> i32 {
	r := u64(row_id - offset)
	salt := seed * 64 + u64(col) + 1
	x := r + 0x9E3779B97F4A7C15 * salt
	x = (x ~ (x >> 30)) * 0xBF58476D1CE4E5B9
	x = (x ~ (x >> 27)) * 0x94D049BB133111EB
	x = x ~ (x >> 31)
	return i32(u64(offset) + (x % u64(prime)))
}

engram_maybe_init :: proc(es: ^EngramSidecar, ctx: ^VkCtx, recip_model_path: string, D, ubatch: u32) {
	tbl_path, has_tbl := os.lookup_env("GOJO_ENGRAM_FILE", context.temp_allocator)
	donor_path, has_donor := os.lookup_env("GOJO_ENGRAM_DONOR", context.temp_allocator)
	if !has_tbl || len(tbl_path) == 0 || !has_donor || len(donor_path) == 0 do return

	alpha := eng_env_f32("GOJO_ENGRAM_ALPHA", 0.0)
	dump_path, has_dump := os.lookup_env("GOJO_ENGRAM_DUMP", context.temp_allocator)
	dump_active := has_dump && len(dump_path) > 0
	adapter_dir, has_ad := os.lookup_env("GOJO_ENGRAM_ADAPTER", context.temp_allocator)

	// Load recipient tokenizer
	if !tokenizer_load(&es.recip_tok, recip_model_path) {
		fmt.eprintln("engram: failed to load recipient tokenizer")
		return
	}

	// Load donor header GGUF (vocab + engram metadata)
	dg, ok_dg := gguf_open(donor_path)
	if !ok_dg {
		fmt.eprintfln("engram: failed to open donor header %s", donor_path)
		return
	}
	defer gguf_close(&dg)
	if !tokenizer_load_from_gguf(&es.donor_tok, &dg) {
		fmt.eprintln("engram: failed to load donor tokenizer")
		return
	}

	// Read token_map and head_vocab_sizes
	tm_v, has_tm := dg.kv["deepseek41.engram.token_map"].([]GGUF_Value)
	hs_v, has_hs := dg.kv["deepseek41.ple.head_vocab_sizes"].([]GGUF_Value)
	if !has_tm || !has_hs || len(hs_v) < ENG_N_COLS {
		fmt.eprintln("engram: donor GGUF missing deepseek41.engram.token_map or ple.head_vocab_sizes")
		return
	}
	es.token_map = make([]i32, len(tm_v))
	for v, i in tm_v do es.token_map[i] = i32(gv_int(v))
	pad_id := int(gguf_u_opt(&dg, "deepseek41.engram.pad_token_id", 2))
	es.pad_mapped = (pad_id >= 0 && pad_id < len(es.token_map)) ? es.token_map[pad_id] : 2

	acc_off: u32 = 0
	for c in 0 ..< ENG_N_COLS {
		pr := u32(gv_int(hs_v[c]))
		es.head_primes[c] = pr
		es.head_offsets[c] = acc_off
		acc_off += pr
	}

	// Parse Engram table GGUF header to get exact tensor offset, type, and row count
	tg, ok_tg := gguf_open(tbl_path)
	if !ok_tg {
		fmt.eprintfln("engram: failed to open table %s", tbl_path)
		return
	}
	tinfo, has_t := tg.tensors["per_layer_token_embd.weight"]
	if !has_t {
		gguf_close(&tg)
		fmt.eprintln("engram: per_layer_token_embd.weight not found in table GGUF")
		return
	}
	data_off := u64(uintptr(raw_data(tinfo.data)) - uintptr(raw_data(tg.mapping)))
	t_type := u32(tinfo.type)
	n_rows := u64(tinfo.dims[1])
	head_dim := u32(tinfo.dims[0])
	gguf_close(&tg)

	kv_path_c: cstring = nil
	gate_data := make([]f32, D)
	defer delete(gate_data)
	for i in 0 ..< int(D) do gate_data[i] = 1.0

	if has_ad && len(adapter_dir) > 0 {
		kv_p := fmt.tprintf("%s/kv_f16.bin", adapter_dir)
		gt_p := fmt.tprintf("%s/gate_f32.bin", adapter_dir)
		kv_path_c = strings.clone_to_cstring(kv_p, context.temp_allocator)
		if gbytes, gerr := os.read_entire_file_from_path(gt_p, context.temp_allocator); gerr == nil && len(gbytes) == int(D) * 4 {
			copy(gate_data, slice.reinterpret([]f32, gbytes))
		} else {
			fmt.eprintfln("engram: warning: could not read %s (using unit gate)", gt_p)
		}
	}

	tbl_c := strings.clone_to_cstring(tbl_path, context.temp_allocator)
	es.cpu = engram_cpu_open(tbl_c, data_off, t_type, n_rows, head_dim, ENG_N_COLS, D, kv_path_c)
	if es.cpu == nil {
		fmt.eprintln("engram: engram_cpu_open failed")
		return
	}

	es.ctx          = ctx
	es.D            = D
	es.ubatch       = ubatch
	es.inj_layer    = eng_env_int("GOJO_ENGRAM_LAYER", 1)
	es.alpha        = alpha
	es.tau          = eng_env_f32("GOJO_ENGRAM_TAU", 0.05)
	es.smooth_temp  = eng_env_f32("GOJO_ENGRAM_SMOOTH", 0.0)
	es.shuffled     = eng_env_int("GOJO_ENGRAM_SHUFFLED", 0) != 0
	es.shuffle_seed = u64(eng_env_int("GOJO_ENGRAM_SEED", 42))

	es.pipe     = pipeline_create(ctx, "engram_inject", SPV_ENGRAM_INJECT)
	es.kv_buf   = buffer_create(ctx, align_up(int(ubatch) * int(2 * D + 1) * 4, 256), .Host_WC, bda = true)
	es.gate_buf = buffer_create(ctx, align_up(int(D) * 4, 256), .Host, bda = true)
	es.kv_addr  = buffer_address(ctx, es.kv_buf)
	es.gate_addr = buffer_address(ctx, es.gate_buf)
	copy(slice.reinterpret([]f32, es.gate_buf.mapped[:int(D) * 4]), gate_data)

	es.row_ids = make([]i32, int(ubatch) * ENG_N_COLS)
	es.keep    = make([]f32, int(ubatch))

	if dump_active {
		es.dump_buf  = buffer_create(ctx, align_up(2 * int(ubatch) * int(D) * 4, 256), .Host, bda = true)
		es.dump_addr = buffer_address(ctx, es.dump_buf)
		es.dump_rows = make([]f32, int(ubatch) * ENG_ROW_DIM)
		fd, ferr := os.create(dump_path)
		if ferr == nil {
			es.dump_fd = fd
			es.dump_active = true
			// Header: magic "ENGR" (u32), D (u32), row_dim (u32), inj_layer (u32)
			hdr := [4]u32{0x52474E45, D, ENG_ROW_DIM, u32(es.inj_layer)}
			os.write(es.dump_fd, slice.to_bytes(hdr[:]))
		} else {
			fmt.eprintfln("engram: failed to open dump file %s", dump_path)
		}
	}

	es.enabled = true
	fmt.eprintfln("engram sidecar: ACTIVE layer=%d D=%d alpha=%.3f tau=%.3f shuffled=%v type=%d rows=%d dump=%v",
		es.inj_layer, D, es.alpha, es.tau, es.shuffled, t_type, n_rows, es.dump_active)
}

engram_reset :: proc(es: ^EngramSidecar) {
	if !es.enabled do return
	clear(&es.seq_toks)
}

engram_prepare :: proc(es: ^EngramSidecar, toks: []i32) {
	if !es.enabled do return
	M := len(toks)
	base_pos := len(es.seq_toks)
	for tk in toks do append(&es.seq_toks, tk)

	if es.alpha == 0.0 && !es.dump_active {
		for t in 0 ..< M do es.keep[t] = 0.0
		return
	}

	WIN :: 8
	for t in 0 ..< M {
		pos := base_pos + t
		cur := es.seq_toks[pos]
		es.keep[t] = 0.0
		if eng_is_control_piece(&es.recip_tok, cur) do continue

		// Collect up to WIN non-control recipient pieces backwards
		start := pos
		cnt := 0
		for start >= 0 && cnt < WIN {
			if eng_is_control_piece(&es.recip_tok, es.seq_toks[start]) do break
			start -= 1
			cnt += 1
		}
		start += 1
		if start > pos do continue

		raw_b: [dynamic]u8
		defer delete(raw_b)
		for k in start ..= pos {
			pc := tok_decode_piece(&es.recip_tok, es.seq_toks[k], context.temp_allocator)
			append(&raw_b, ..transmute([]u8)pc)
		}
		// Strip leading UTF-8 continuation bytes
		l0 := 0
		for l0 < len(raw_b) && (raw_b[l0] & 0xC0) == 0x80 do l0 += 1
		raw := raw_b[l0:]
		if !eng_is_complete_utf8_end(raw) do continue

		// Re-tokenize UTF-8 suffix with DeepSeek-V4.1-Flash tokenizer
		ds_ids := tok_encode(&es.donor_tok, string(raw), add_bos = false)
		defer delete(ds_ids)
		n_ds := len(ds_ids)
		if n_ds == 0 do continue

		last_id := ds_ids[n_ds - 1]
		if last_id < 0 || int(last_id) >= len(es.token_map) do continue
		t0 := es.token_map[last_id]
		if t0 < 0 do continue

		ng: [ENG_N_GRAM]u64
		ng[0] = u64(t0)
		blocked := false
		for shift in 1 ..< ENG_N_GRAM {
			idx := n_ds - 1 - shift
			c: i32 = -1
			if idx >= 0 && ds_ids[idx] >= 0 && int(ds_ids[idx]) < len(es.token_map) {
				c = es.token_map[ds_ids[idx]]
			}
			if c < 0 do blocked = true
			ng[shift] = u64(blocked ? es.pad_mapped : c)
		}

		rdst := es.row_ids[t * ENG_N_COLS:]
		mult := DS41_BLK1_MULT
		rolling := ng[0] * mult[0]
		for order in 1 ..< ENG_N_GRAM {
			rolling = rolling ~ (ng[order] * mult[order])
			for h in 0 ..< ENG_HEADS_PER_NG {
				col := (order - 1) * ENG_HEADS_PER_NG + h
				pr := es.head_primes[col]
				of := es.head_offsets[col]
				rid := u32(rolling % u64(pr)) + of
				if es.shuffled {
					rdst[col] = eng_shuffle_in_bucket(rid, of, pr, es.shuffle_seed, col)
				} else {
					rdst[col] = i32(rid)
				}
			}
		}
		es.keep[t] = 1.0
	}

	kv_f := slice.reinterpret([]f32, es.kv_buf.mapped[:M * int(2 * es.D + 1) * 4])
	rows_ptr: [^]f32 = es.dump_active ? raw_data(es.dump_rows) : nil
	engram_cpu_gather_project(es.cpu, raw_data(es.row_ids), raw_data(es.keep), u32(M), raw_data(kv_f), rows_ptr)
}

engram_record_inject :: proc(es: ^EngramSidecar, cb: vk.CommandBuffer, x_off: u32, M: u32) {
	if !es.enabled || es.alpha == 0.0 do return
	pc := EngramPC{
		kv_addr     = es.kv_addr,
		gate_addr   = es.gate_addr,
		dump_addr   = es.dump_addr,
		op          = 0,
		x_off       = x_off,
		D           = es.D,
		M           = M,
		dump_slot   = 0,
		alpha       = es.alpha,
		tau         = es.tau,
		smooth_temp = es.smooth_temp,
		eps         = 1e-6,
		inv_sqrt_d  = 1.0 / math.sqrt(f32(es.D)),
	}
	cmd_dispatch(cb, es.ctx, es.pipe, M, 1, 1, slice.reinterpret([]u32, slice.bytes_from_ptr(&pc, size_of(pc))))
	cmd_barrier(cb)
}

engram_record_dump :: proc(es: ^EngramSidecar, cb: vk.CommandBuffer, x_off: u32, M: u32, slot: u32) {
	if !es.enabled || !es.dump_active do return
	pc := EngramPC{
		kv_addr   = es.kv_addr,
		gate_addr = es.gate_addr,
		dump_addr = es.dump_addr,
		op        = 1,
		x_off     = x_off,
		D         = es.D,
		M         = M,
		dump_slot = slot,
	}
	cmd_dispatch(cb, es.ctx, es.pipe, M, 1, 1, slice.reinterpret([]u32, slice.bytes_from_ptr(&pc, size_of(pc))))
	cmd_barrier(cb)
}

engram_flush_dump :: proc(es: ^EngramSidecar, M: u32) {
	if !es.enabled || !es.dump_active do return
	D := int(es.D)
	d_all := slice.reinterpret([]f32, es.dump_buf.mapped[:2 * int(M) * D * 4])
	for t in 0 ..< int(M) {
		if es.keep[t] <= 0.0 do continue
		xb := d_all[t * D : (t + 1) * D]
		xa := d_all[(int(M) + t) * D : (int(M) + t + 1) * D]
		rw := es.dump_rows[t * ENG_ROW_DIM : (t + 1) * ENG_ROW_DIM]
		os.write(es.dump_fd, slice.to_bytes(xb))
		os.write(es.dump_fd, slice.to_bytes(xa))
		os.write(es.dump_fd, slice.to_bytes(rw))
		es.dump_count += 1
	}
}

engram_destroy :: proc(es: ^EngramSidecar) {
	if !es.enabled do return
	if es.dump_active {
		os.close(es.dump_fd)
		fmt.eprintfln("engram dump: wrote %d kept token samples", es.dump_count)
	}
	engram_cpu_close(es.cpu)
	buffer_destroy(es.ctx, &es.kv_buf)
	buffer_destroy(es.ctx, &es.gate_buf)
	if es.dump_active do buffer_destroy(es.ctx, &es.dump_buf)
	delete(es.token_map)
	delete(es.seq_toks)
	delete(es.row_ids)
	delete(es.keep)
	delete(es.dump_rows)
	es.enabled = false
}
