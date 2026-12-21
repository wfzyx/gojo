package pulsar

import "base:runtime"
import "core:fmt"
import "core:math"
import "core:os"
import "core:testing"
import "core:time"
import core "../core"

// ---------------------------------------------------------------------------------------------------------------
// helpers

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
roundtrip_i4 :: proc(t: ^testing.T, name: string, v: []i8) -> (packed_bpw: f64) {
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
	fmt.printfln("  i4  %-28s n=%-8d mismatches=%d  bpw=%.4f (raw 4.0)", name, len(v), bad, enc.bpw)
	testing.expectf(t, bad == 0, "%s: %d mismatches", name, bad)
	return enc.bpw
}

@(private = "file")
gaussish :: proc(r: ^Rng, sigma: f32) -> i8 {
	s: f32
	for _ in 0 ..< 6 do s += rng_f32(r)
	return i8(clamp(int(math.round(s * sigma * 0.577)) - 1, -8, 7))
}

// ---------------------------------------------------------------------------------------------------------------
// Test 1: synthetic round trips

@(test)
test_synthetic_roundtrip :: proc(t: ^testing.T) {
	fmt.println("[Test 1] synthetic round-trips")
	r := Rng{0x9E3779B97F4A7C15}

	N :: 256 * 64
	v := make([]i8, N)
	defer delete(v)

	// all zeros
	for i in 0 ..< N do v[i] = 0
	roundtrip_i4(t, "all zeros", v)
	// all max magnitudes (mag 7): -8 and +7
	for i in 0 ..< N do v[i] = -8
	roundtrip_i4(t, "all -8 (max mag, neg)", v)
	for i in 0 ..< N do v[i] = 7
	roundtrip_i4(t, "all +7 (max mag, pos)", v)
	// alternating signs / extremes
	for i in 0 ..< N do v[i] = i % 2 == 0 ? 7 : -8
	roundtrip_i4(t, "alternating +7/-8", v)
	for i in 0 ..< N do v[i] = i % 2 == 0 ? 0 : -1
	roundtrip_i4(t, "alternating 0/-1 (mag 0)", v)
	for i in 0 ..< N do v[i] = i8(i % 16) - 8
	roundtrip_i4(t, "ramp -8..7", v)
	// uniform random
	for i in 0 ..< N do v[i] = i8(int(rng_next(&r) % 16)) - 8
	roundtrip_i4(t, "uniform random", v)
	// Gaussian-like (the target distribution)
	for i in 0 ..< N do v[i] = gaussish(&r, 1.6)
	bpw := roundtrip_i4(t, "gaussian-like sigma 1.6", v)
	testing.expectf(t, bpw < 4.0, "gaussian-like INT4 should compress below 4 bpw, got %.4f", bpw)
	for i in 0 ..< N do v[i] = gaussish(&r, 0.8)
	roundtrip_i4(t, "gaussian-like sigma 0.8", v)
	// odd lengths / padding
	for n in ([?]int{1, 2, 3, 255, 256, 257, 1000, 256 * 33 + 17}) {
		small := make([]i8, n)
		defer delete(small)
		for i in 0 ..< n do small[i] = gaussish(&r, 1.4)
		roundtrip_i4(t, "odd length", small)
	}
	// empty
	{
		enc := mt12_encode_i4(nil)
		dec := mt12_decode_i4(&enc)
		testing.expect(t, len(dec) == 0)
		delete(dec)
		mt12_destroy(&enc)
	}

	// Q4_K blocks: all 0x00, all 0xFF, random meta+nibbles, nibble-only skew
	ROWS :: 5
	COLS :: 768
	nbytes := ROWS * (COLS / 256) * 144
	raw := make([]u8, nbytes)
	defer delete(raw)
	for pat in 0 ..< 5 {
		for i in 0 ..< nbytes {
			switch pat {
			case 0: raw[i] = 0x00
			case 1: raw[i] = 0xFF
			case 2: raw[i] = u8(rng_next(&r))
			case 3: raw[i] = (i % 144) < 16 ? u8(rng_next(&r)) : 0x78 // nibbles 8/7: mag 0
			case 4: raw[i] = (i % 144) < 16 ? u8(rng_next(&r)) : 0x0F // nibbles 15/0: mag 7
			}
		}
		enc := mt12_encode_q4k(raw, ROWS, COLS)
		dec := mt12_decode_q4k(&enc)
		bad := count_mismatch(raw, dec)
		fmt.printfln("  q4k pattern %d  bytes=%d mismatches=%d  bpw=%.4f", pat, nbytes, bad, enc.bpw)
		testing.expectf(t, bad == 0, "q4k pattern %d: %d byte mismatches", pat, bad)
		delete(dec)
		mt12_destroy(&enc)
	}
}

// ---------------------------------------------------------------------------------------------------------------
// Real model access

@(private = "file")
MODEL_CANDIDATES := [?]string {
	"/var/home/wfzyx/.local/share/geto/models/LFM3-1.7B-Q4_K_M.gguf",
	"/var/home/wfzyx/.local/share/geto/models/ours/LFM3-1.7B-Q4_K_M.gguf",
	"/var/home/wfzyx/Code/personal/gojo-deps/models/gguf/LFM3-1.7B-Q4_K_M.gguf",
}

@(private = "file")
open_model :: proc() -> (g: core.GGUF_File, path: string, ok: bool) {
	// gguf_open allocates metadata with no matching free; keep it off the test leak tracker
	context.allocator = runtime.heap_allocator()
	if p := os.get_env("GOJO_PULSAR_MODEL", context.temp_allocator); p != "" {
		g, ok = core.gguf_open(p)
		return g, p, ok
	}
	for p in MODEL_CANDIDATES {
		if !os.exists(p) do continue
		g, ok = core.gguf_open(p)
		if ok do return g, p, true
	}
	return
}

// ---------------------------------------------------------------------------------------------------------------
// Test 2: real Q4_K tensors, byte-exact + BPW

@(test)
test_real_q4k_audit :: proc(t: ^testing.T) {
	fmt.println("[Test 2] real Q4_K audit")
	g, path, ok := open_model()
	if !testing.expect(t, ok, "LFM3-1.7B-Q4_K_M.gguf not found") do return
	defer core.gguf_close(&g)
	fmt.printfln("  model: %s", path)

	tot_raw, tot_packed, tot_w, tot_bad, tot_payload_bits: int
	n_tensors := 0
	t0 := time.now()
	for name, ti in g.tensors {
		if ti.type != .Q4_K || ti.n_dims != 2 do continue
		cols, rows := int(ti.dims[0]), int(ti.dims[1])
		if cols % 256 != 0 do continue
		enc := mt12_encode_q4k(ti.data, rows, cols)
		dec := mt12_decode_q4k(&enc)
		bad := count_mismatch(ti.data, dec)
		testing.expectf(t, bad == 0, "%s: %d byte mismatches", name, bad)
		tot_raw += enc.raw_bytes
		tot_packed += enc.packed_bytes
		tot_w += enc.n_weights
		tot_bad += bad
		tot_payload_bits += int(enc.payload_bpw * f64(enc.n_weights))
		n_tensors += 1
		delete(dec)
		mt12_destroy(&enc)
	}
	dt := time.duration_seconds(time.since(t0))
	testing.expect(t, n_tensors > 0, "no Q4_K tensors found")
	MIB :: 1024.0 * 1024.0
	raw_bpw := f64(tot_raw) * 8 / f64(tot_w)
	pk_bpw := f64(tot_packed) * 8 / f64(tot_w)
	payload := f64(tot_payload_bits) / f64(tot_w)
	fmt.printfln("  Q4_K tensors: %d   weights: %d   bytes audited: %d", n_tensors, tot_w, tot_raw)
	fmt.printfln("  byte mismatches: %d", tot_bad)
	fmt.printfln("  BPW before: %.4f   after: %.4f   (nibble payload only: %.4f vs 4.0000)", raw_bpw, pk_bpw, payload)
	fmt.printfln("  size: %.2f MiB -> %.2f MiB   saved %.2f MiB (%.2f%%)   [encode+decode %.1fs]",
		f64(tot_raw) / MIB, f64(tot_packed) / MIB, f64(tot_raw - tot_packed) / MIB,
		100 * f64(tot_raw - tot_packed) / f64(tot_raw), dt)
	testing.expect(t, tot_bad == 0)
	testing.expect(t, pk_bpw < raw_bpw, "MT12 must be smaller than raw Q4_K")
	testing.expect(t, payload < 4.0, "nibble payload must be < 4 bpw")
}

// ---------------------------------------------------------------------------------------------------------------
// Test 3: GPU fused reconstruction parity

@(test)
test_gpu_fused_parity :: proc(t: ^testing.T) {
	fmt.println("[Test 3] GPU fused MT12 matvec parity")
	g, path, ok := open_model()
	if !testing.expect(t, ok, "model not found") do return
	defer core.gguf_close(&g)

	// largest 2-D Q4_K tensor (ties broken by name for determinism)
	best: ^core.GGUF_Tensor
	best_name: string
	for name, &ti in g.tensors {
		if ti.type != .Q4_K || ti.n_dims != 2 || ti.dims[0] % 256 != 0 do continue
		if best == nil || len(ti.data) > len(best.data) || (len(ti.data) == len(best.data) && name < best_name) {
			best = &ti
			best_name = name
		}
	}
	if !testing.expect(t, best != nil, "no Q4_K tensor") do return
	cols, rows := int(best.dims[0]), int(best.dims[1])
	fmt.printfln("  tensor %s  rows=%d cols=%d", best_name, rows, cols)

	enc := mt12_encode_q4k(best.data, rows, cols)
	defer mt12_destroy(&enc)

	r := Rng{0xD1B54A32D192ED03}
	x := make([]f32, cols)
	defer delete(x)
	for i in 0 ..< cols do x[i] = rng_f32(&r)
	y_cpu := make([]f32, rows)
	y_gpu := make([]f32, rows)
	defer delete(y_cpu)
	defer delete(y_gpu)
	mt12_cpu_matvec_q4k(best.data, rows, cols, x, y_cpu)

	{
		context.allocator = runtime.heap_allocator() // vk_init clones the device name; no destroy API in core
		vkc := new(core.VkCtx)
		core.vk_init(vkc)
		fmt.printfln("  device: %s", vkc.device_name)
		gctx := mt12_gpu_init(vkc)
		gt := mt12_gpu_upload(&gctx, &enc)
		ITERS :: 200
		ms := mt12_gpu_matvec(&gctx, &gt, x, y_gpu, ITERS)

		max_abs, num, den: f64
		for i in 0 ..< rows {
			d := f64(y_gpu[i]) - f64(y_cpu[i])
			max_abs = max(max_abs, abs(d))
			num += d * d
			den += f64(y_cpu[i]) * f64(y_cpu[i])
		}
		rel := math.sqrt(num / max(den, 1e-30))
		GB :: 1.0e9
		bytes_read := f64(gt.vram_bytes) + f64(cols * 4)
		fmt.printfln("  max_abs_diff = %.3e   rel_err = %.3e   (|y| rms = %.4f)", max_abs, rel, math.sqrt(den / f64(rows)))
		fmt.printfln("  latency: %.1f us/matvec   packed weights read: %.2f MiB (raw Q4_K %.2f MiB)",
			ms * 1000, f64(gt.vram_bytes) / (1024 * 1024), f64(len(best.data)) / (1024 * 1024))
		fmt.printfln("  effective bandwidth: %.1f GB/s on packed bytes, %.1f GB/s raw-Q4_K-equivalent",
			bytes_read / (ms / 1000) / GB, f64(len(best.data)) / (ms / 1000) / GB)
		testing.expectf(t, max_abs < 1e-3, "max_abs_diff %.3e >= 1e-3", max_abs)

		mt12_gpu_free(&gctx, &gt)
		mt12_gpu_destroy(&gctx)
	}
}
