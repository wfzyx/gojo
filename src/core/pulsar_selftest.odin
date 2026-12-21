package gojo_core

// Pulsar MT12 self-tests, shared by `gojo pulsar-test` and `odin test src/core` (pulsar_mt12_test.odin).
// Every check returns the number of failures (0 == pass) and prints its own report.

import "base:runtime"
import "core:fmt"
import "core:math"
import "core:os"
import "core:time"

@(private = "file")
Rng :: struct {
	s: u64,
}

@(private = "file")
rng_next :: proc(r: ^Rng) -> u64 {
	r.s ~= r.s << 13
	r.s ~= r.s >> 7
	r.s ~= r.s << 17
	return r.s
}

@(private = "file")
rng_f32 :: proc(r: ^Rng) -> f32 { // [-1, 1)
	return f32(rng_next(r) >> 40) / f32(1 << 23) - 1
}

@(private = "file")
count_mismatch :: proc(a, b: []u8) -> int {
	if len(a) != len(b) do return max(len(a), len(b))
	n := 0
	for i in 0 ..< len(a) do if a[i] != b[i] do n += 1
	return n
}

@(private = "file")
gaussish :: proc(r: ^Rng, sigma: f32) -> i8 {
	s: f32
	for _ in 0 ..< 6 do s += rng_f32(r)
	return i8(clamp(int(math.round(s * sigma * 0.577)) - 1, -8, 7))
}

@(private = "file")
check :: proc(fails: ^int, ok: bool, format: string, args: ..any) {
	if ok do return
	fails^ += 1
	fmt.printf("  FAIL: ")
	fmt.printfln(format, ..args)
}

// ---------------------------------------------------------------------------------------------------------------

@(private = "file")
roundtrip_i4 :: proc(fails: ^int, name: string, v: []i8) -> f64 {
	enc := mt12_encode_i4(v)
	defer mt12_destroy(&enc)
	dec := mt12_decode_i4(&enc)
	defer delete(dec)
	bad := 0
	if len(dec) != len(v) {
		bad = len(v)
	} else {
		for i in 0 ..< len(v) do if dec[i] != v[i] do bad += 1
	}
	fmt.printfln("  i4   %-28s n=%-8d mismatches=%d  bpw=%.4f (raw 4.0)", name, len(v), bad, enc.bpw)
	check(fails, bad == 0, "%s: %d mismatches", name, bad)
	return enc.bpw
}

pulsar_check_synthetic :: proc() -> (fails: int) {
	fmt.println("[pulsar 1] synthetic round-trips (i4 / Q4_K / Q4_0)")
	r := Rng{0x9E3779B97F4A7C15}
	N :: 256 * 64
	v := make([]i8, N)
	defer delete(v)
	for i in 0 ..< N do v[i] = 0
	roundtrip_i4(&fails, "all zeros", v)
	for i in 0 ..< N do v[i] = -8
	roundtrip_i4(&fails, "all -8 (max mag, neg)", v)
	for i in 0 ..< N do v[i] = 7
	roundtrip_i4(&fails, "all +7 (max mag, pos)", v)
	for i in 0 ..< N do v[i] = i % 2 == 0 ? 7 : -8
	roundtrip_i4(&fails, "alternating +7/-8", v)
	for i in 0 ..< N do v[i] = i8(i % 16) - 8
	roundtrip_i4(&fails, "ramp -8..7", v)
	for i in 0 ..< N do v[i] = i8(int(rng_next(&r) % 16)) - 8
	roundtrip_i4(&fails, "uniform random", v)
	for i in 0 ..< N do v[i] = gaussish(&r, 1.6)
	bpw := roundtrip_i4(&fails, "gaussian-like sigma 1.6", v)
	check(&fails, bpw < 4.0, "gaussian-like INT4 should compress below 4 bpw, got %.4f", bpw)
	for n in ([?]int{1, 2, 3, 255, 256, 257, 1000, 256 * 33 + 17}) {
		small := make([]i8, n)
		defer delete(small)
		for i in 0 ..< n do small[i] = gaussish(&r, 1.4)
		roundtrip_i4(&fails, "odd length", small)
	}
	{
		enc := mt12_encode_i4(nil)
		dec := mt12_decode_i4(&enc)
		check(&fails, len(dec) == 0, "empty i4")
		delete(dec)
		mt12_destroy(&enc)
	}

	ROWS :: 5
	COLS :: 768
	nbytes := ROWS * (COLS / 256) * 144 // Q4_K and Q4_0 super-blocks are both 144 raw bytes
	raw := make([]u8, nbytes)
	defer delete(raw)
	for kind in ([2]MT12_Kind{.Q4K, .Q4_0}) {
		for pat in 0 ..< 5 {
			for i in 0 ..< nbytes {
				hdr: bool
				if kind == .Q4K do hdr = (i % 144) < 16
				else do hdr = (i % 18) < 2
				switch pat {
				case 0: raw[i] = 0x00
				case 1: raw[i] = 0xFF
				case 2: raw[i] = u8(rng_next(&r))
				case 3: raw[i] = hdr ? u8(rng_next(&r)) : 0x78 // nibbles 8/7: mag 0
				case 4: raw[i] = hdr ? u8(rng_next(&r)) : 0x0F // nibbles 15/0: mag 7
				}
			}
			enc: MT12_Tensor
			dec: []u8
			if kind == .Q4K {
				enc = mt12_encode_q4k(raw, ROWS, COLS)
				dec = mt12_decode_q4k(&enc)
			} else {
				enc = mt12_encode_q4_0(raw, ROWS, COLS)
				dec = mt12_decode_q4_0(&enc)
			}
			bad := count_mismatch(raw, dec)
			fmt.printfln("  %-4v pattern %d  bytes=%d mismatches=%d  bpw=%.4f", kind, pat, nbytes, bad, enc.bpw)
			check(&fails, bad == 0, "%v pattern %d: %d byte mismatches", kind, pat, bad)
			delete(dec)
			mt12_destroy(&enc)
		}
	}
	return
}

// ---------------------------------------------------------------------------------------------------------------
// Real model access

@(private = "file")
open_model :: proc(env: string, cands: []string) -> (g: GGUF_File, path: string, ok: bool) {
	// gguf_open allocates metadata with no matching free; keep it off the test leak tracker
	context.allocator = runtime.heap_allocator()
	if p := os.get_env(env, context.temp_allocator); p != "" {
		g, ok = gguf_open(p)
		return g, p, ok
	}
	for p in cands {
		if !os.exists(p) do continue
		g, ok = gguf_open(p)
		if ok do return g, p, true
	}
	return
}

@(private = "file")
Q4K_CANDS := [?]string {
	"/var/home/wfzyx/.local/share/geto/models/LFM3-1.7B-Q4_K_M.gguf",
	"/var/home/wfzyx/.local/share/geto/models/ours/LFM3-1.7B-Q4_K_M.gguf",
	"/var/home/wfzyx/Code/personal/gojo-deps/models/gguf/LFM3-1.7B-Q4_K_M.gguf",
}

@(private = "file")
Q40_CANDS := [?]string{"/var/home/wfzyx/Code/personal/gojo-deps/models/gguf/LFM3-1.7B-QAD-Q4_0.gguf"}

@(private = "file")
open_kind :: proc(kind: MT12_Kind) -> (GGUF_File, string, bool) {
	if kind == .Q4_0 do return open_model("GOJO_PULSAR_MODEL_Q4_0", Q40_CANDS[:])
	return open_model("GOJO_PULSAR_MODEL", Q4K_CANDS[:])
}

// Lossless audit of every 2-D Q4_0 / Q4_K tensor (cols % 256 == 0) of a real model.
pulsar_check_real_audit :: proc(kind: MT12_Kind) -> (fails: int) {
	ty: GGML_Type = kind == .Q4_0 ? .Q4_0 : .Q4_K
	fmt.printfln("[pulsar 2] real %v audit", kind)
	g, path, ok := open_kind(kind)
	if !ok {
		check(&fails, false, "no %v model found (set GOJO_PULSAR_MODEL%s)", kind, kind == .Q4_0 ? "_Q4_0" : "")
		return
	}
	defer gguf_close(&g)
	fmt.printfln("  model: %s", path)

	tot_raw, tot_packed, tot_w, tot_bad, tot_payload_bits, n_tensors: int
	enc_secs, dec_secs: f64
	for name, ti in g.tensors {
		if ti.type != ty || ti.n_dims != 2 do continue
		cols, rows := int(ti.dims[0]), int(ti.dims[1])
		if cols % 256 != 0 do continue
		t0 := time.now()
		enc: MT12_Tensor
		if kind == .Q4_0 do enc = mt12_encode_q4_0(ti.data, rows, cols)
		else do enc = mt12_encode_q4k(ti.data, rows, cols)
		enc_secs += time.duration_seconds(time.since(t0))
		t1 := time.now()
		dec := kind == .Q4_0 ? mt12_decode_q4_0(&enc) : mt12_decode_q4k(&enc)
		dec_secs += time.duration_seconds(time.since(t1))
		bad := count_mismatch(ti.data, dec)
		check(&fails, bad == 0, "%s: %d byte mismatches", name, bad)
		tot_raw += enc.raw_bytes
		tot_packed += enc.packed_bytes
		tot_w += enc.n_weights
		tot_bad += bad
		tot_payload_bits += int(enc.payload_bpw * f64(enc.n_weights))
		n_tensors += 1
		delete(dec)
		mt12_destroy(&enc)
	}
	check(&fails, n_tensors > 0, "no %v tensors found", kind)
	if n_tensors == 0 do return
	MIB :: 1024.0 * 1024.0
	raw_bpw := f64(tot_raw) * 8 / f64(tot_w)
	pk_bpw := f64(tot_packed) * 8 / f64(tot_w)
	fmt.printfln("  %v tensors: %d   weights: %d   bytes audited: %d", kind, n_tensors, tot_w, tot_raw)
	fmt.printfln("  byte mismatches: %d", tot_bad)
	fmt.printfln("  BPW before: %.4f   after: %.4f   (nibble payload only: %.4f vs 4.0000)", raw_bpw, pk_bpw, f64(tot_payload_bits) / f64(tot_w))
	fmt.printfln("  size: %.2f MiB -> %.2f MiB   saved %.2f MiB (%.2f%%)", f64(tot_raw) / MIB, f64(tot_packed) / MIB,
		f64(tot_raw - tot_packed) / MIB, 100 * f64(tot_raw - tot_packed) / f64(tot_raw))
	fmt.printfln("  multi-threaded (%d threads): encode %.2fs   decode %.2fs", mt12_threads(), enc_secs, dec_secs)
	check(&fails, tot_bad == 0, "%d mismatching bytes", tot_bad)
	check(&fails, pk_bpw < raw_bpw, "MT12 must be smaller than raw %v", kind)
	return
}

// GPU fused matvec (M == 1) and batched matmul (M > 1) vs the exact f64 CPU reference on the largest real tensor.
pulsar_check_gpu_parity :: proc(vkc: ^VkCtx, kind: MT12_Kind) -> (fails: int) {
	ty: GGML_Type = kind == .Q4_0 ? .Q4_0 : .Q4_K
	fmt.printfln("[pulsar 3] GPU fused MT12 parity (%v)", kind)
	g, _, ok := open_kind(kind)
	if !ok {
		check(&fails, false, "model not found")
		return
	}
	defer gguf_close(&g)
	best: ^GGUF_Tensor
	best_name: string
	for name, &ti in g.tensors {
		if ti.type != ty || ti.n_dims != 2 || ti.dims[0] % 256 != 0 do continue
		if best == nil || len(ti.data) > len(best.data) || (len(ti.data) == len(best.data) && name < best_name) {
			best = &ti
			best_name = name
		}
	}
	if tn := os.get_env("GOJO_PULSAR_TENSOR", context.temp_allocator); tn != "" { // pick a specific tensor (perf experiments)
		if ti, found := &g.tensors[tn]; found && ti.type == ty {
			best, best_name = ti, tn
		}
	}
	if best == nil {
		check(&fails, false, "no %v tensor", kind)
		return
	}
	cols, rows := int(best.dims[0]), int(best.dims[1])
	fmt.printfln("  tensor %s  rows=%d cols=%d", best_name, rows, cols)
	enc := kind == .Q4_0 ? mt12_encode_q4_0(best.data, rows, cols) : mt12_encode_q4k(best.data, rows, cols)
	defer mt12_destroy(&enc)

	gctx := mt12_gpu_init(vkc)
	gt := mt12_gpu_upload(&gctx, &enc)
	r := Rng{0xD1B54A32D192ED03}
	MAXM :: 16
	x := make([]f32, cols * MAXM)
	defer delete(x)
	for i in 0 ..< len(x) do x[i] = rng_f32(&r)
	y_cpu := make([]f32, rows * MAXM)
	y_gpu := make([]f32, rows * MAXM)
	defer delete(y_cpu)
	defer delete(y_gpu)
	for t in 0 ..< MAXM {
		if kind == .Q4_0 do mt12_cpu_matvec_q4_0(best.data, rows, cols, x[t * cols:][:cols], y_cpu[t * rows:][:rows])
		else do mt12_cpu_matvec_q4k(best.data, rows, cols, x[t * cols:][:cols], y_cpu[t * rows:][:rows])
	}
	GB :: 1.0e9
	for M in ([?]int{1, 3, 8, 11, 16}) {
		ITERS :: 300
		ms := mt12_gpu_matmul(&gctx, &gt, x[:M * cols], y_gpu[:M * rows], M, ITERS)
		max_abs, num, den: f64
		for i in 0 ..< rows * M {
			d := f64(y_gpu[i]) - f64(y_cpu[i])
			max_abs = max(max_abs, abs(d))
			num += d * d
			den += f64(y_cpu[i]) * f64(y_cpu[i])
		}
		rel := math.sqrt(num / max(den, 1e-30))
		fmt.printfln("  %-3s M=%-2d max_abs=%.3e rel=%.3e  %7.1f us  %6.1f GB/s packed (%.1f GB/s raw-equiv)  %s",
			M == 1 ? "mv" : "mm", M, max_abs, rel, ms * 1000, f64(gt.vram_bytes) / (ms / 1000) / GB,
			f64(len(best.data)) / (ms / 1000) / GB, max_abs < 1e-3 ? "OK" : "FAIL")
		check(&fails, max_abs < 1e-3, "M=%d max_abs_diff %.3e >= 1e-3", M, max_abs)
	}
	mt12_gpu_free(&gctx, &gt)
	mt12_gpu_destroy(&gctx)
	return
}

// `gojo pulsar-test`
cmd_pulsar_test :: proc(ctx: ^VkCtx) {
	total := 0
	total += pulsar_check_synthetic()
	total += pulsar_check_real_audit(.Q4_0)
	total += pulsar_check_real_audit(.Q4K)
	total += pulsar_check_gpu_parity(ctx, .Q4_0)
	total += pulsar_check_gpu_parity(ctx, .Q4K)
	if total == 0 {
		fmt.println("pulsar-test: PASS")
	} else {
		fmt.printfln("pulsar-test: FAIL (%d failures)", total)
		os.exit(1)
	}
}
