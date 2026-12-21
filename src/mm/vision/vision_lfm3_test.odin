package mm_vision

import "base:runtime"
import "core:c"
import "core:fmt"
import "core:math"
import "core:os"
import "core:testing"
import stbiw "vendor:stb/image"

MMPROJ_DEFAULT :: "/var/home/wfzyx/.local/share/geto/models/mmproj-LFM3-Omni-2B-Q4_K_M.gguf"
OUT_DIR :: "/tmp/gojo_vision_test"

@(private = "file")
mmproj_path :: proc() -> string {
	if p := os.get_env("GOJO_MMPROJ", context.temp_allocator); p != "" do return p
	return MMPROJ_DEFAULT
}

@(private = "file")
Png_Sink :: struct {
	buf:   [dynamic]u8,
	alloc: runtime.Allocator,
}

@(private = "file")
png_cb :: proc "c" (ctx: rawptr, data: rawptr, size: i32) {
	c := cast(^Png_Sink)ctx
	context = runtime.default_context()
	context.allocator = c.alloc
	append(&c.buf, ..([^]u8)(data)[:size])
}

@(private = "file")
make_png :: proc(rgb: []u8, w, h: int) -> []u8 {
	sink := Png_Sink{alloc = context.allocator}
	stbiw.write_png_to_func(png_cb, &sink, i32(w), i32(h), 3, raw_data(rgb), c.ptrdiff_t(w * 3))
	return sink.buf[:]
}

@(private = "file")
dump_f32 :: proc(path: string, v: []f32) {
	b := (cast([^]u8)raw_data(v))[:len(v) * 4]
	_ = os.write_entire_file(path, b)
}

@(test)
test_smart_resize :: proc(t: ^testing.T) {
	// values computed with the reference python smart_resize(factor=32, min=65536, max=2097152)
	cases := [?][6]int{
		{150, 200, 224, 320, 0, 0},
		{512, 512, 512, 512, 0, 0},
		{2000, 3000, 1152, 1760, 0, 0},
		{100, 100, 256, 256, 0, 0},
		{1080, 1920, 1088, 1920, 0, 0},
	}
	for c in cases {
		h, w, ok := lfm3_smart_resize(c[0], c[1], 32, 65536, 2097152)
		testing.expect(t, ok)
		testing.expectf(t, h == c[2] && w == c[3], "smart_resize(%d,%d) = %d,%d want %d,%d", c[0], c[1], h, w, c[2], c[3])
	}
	_, _, ok := lfm3_smart_resize(10, 3000, 32, 65536, 2097152)
	testing.expect(t, !ok, "aspect > 200 must be rejected")
}

@(test)
test_dequant_roundtrip_shapes :: proc(t: ^testing.T) {
	m, ok := lfm3_vision_load(mmproj_path())
	if !testing.expect(t, ok, "load mmproj") do return
	defer lfm3_vision_destroy(&m)
	testing.expect_value(t, m.n_layers, 14)
	testing.expect_value(t, m.hidden, 1024)
	testing.expect_value(t, m.proj_dim, 2048)
	n_attn := 0
	for L in m.layers do if L.is_attn do n_attn += 1
	testing.expect_value(t, n_attn, 6)
	for v in m.patch_w do if math.is_nan(v) || math.is_inf(v) {
		testing.expect(t, false, "patch_w non-finite")
		break
	}
	// dequantize one row of every quantized weight, must be finite and not all zero
	check :: proc(t: ^testing.T, w: ^Qweight, name: string) {
		buf := make([]f32, w.in_dim)
		defer delete(buf)
		dequant_row(w.type, w.data[:w.row_bytes], buf)
		nz := 0
		for v in buf {
			if math.is_nan(v) || math.is_inf(v) {
				testing.expectf(t, false, "%s non-finite", name)
				return
			}
			if v != 0 do nz += 1
		}
		testing.expectf(t, nz > 0, "%s all zero", name)
	}
	for &L, i in m.layers {
		check(t, &L.ffn_gate, "ffn_gate")
		check(t, &L.ffn_down, "ffn_down")
		if L.is_attn {
			check(t, &L.wq, "wq")
			check(t, &L.wv, "wv")
		} else {
			check(t, &L.conv_in, "conv_in")
		}
		_ = i
	}
	check(t, &m.mm0, "mm0")
	check(t, &m.mm2, "mm2")
}

@(test)
test_encode_png :: proc(t: ^testing.T) {
	m, ok := lfm3_vision_load(mmproj_path())
	if !testing.expect(t, ok, "load mmproj") do return
	defer lfm3_vision_destroy(&m)

	w, h := 200, 150
	rgb := synthetic_image(w, h)
	defer delete(rgb)
	png := make_png(rgb, w, h)
	defer delete(png)
	os.make_directory(OUT_DIR)
	_ = os.write_entire_file(OUT_DIR + "/test.png", png)

	// patches (preprocessing) dump for the python cross-check
	patches, gh, gw, pok := lfm3_vision_preprocess(&m, rgb, w, h)
	testing.expect(t, pok)
	testing.expect_value(t, gh, 14)
	testing.expect_value(t, gw, 20)
	dump_f32(OUT_DIR + "/odin_patches.bin", patches)
	delete(patches)

	embeds, segs, eok := lfm3_vision_encode_bytes(&m, png)
	if !testing.expect(t, eok, "encode_bytes") do return
	defer delete(embeds)
	defer vision_segments_destroy(segs)

	testing.expect_value(t, len(segs), 3)
	testing.expect_value(t, segs[0].text, "<|vision_start|>")
	testing.expect_value(t, segs[2].text, "<|vision_end|>")
	testing.expect(t, segs[1].is_image)
	testing.expect_value(t, segs[1].emb_len, 14 * 20 / 4)
	testing.expect_value(t, len(embeds), 70 * 2048)

	nz := 0
	sum_abs: f64
	for v in embeds {
		if math.is_nan(v) || math.is_inf(v) {
			testing.expect(t, false, "non-finite embedding")
			return
		}
		if v != 0 do nz += 1
		sum_abs += f64(abs(v))
	}
	testing.expect(t, nz > len(embeds) * 9 / 10, "embeddings mostly zero")
	fmt.printfln("embeds: tokens=%d mean|x|=%.4f", segs[1].emb_len, sum_abs / f64(len(embeds)))
	dump_f32(OUT_DIR + "/odin_embeds.bin", embeds)

	// raw-RGB path must equal the decoded-PNG path (PNG is lossless)
	e2, n2, ok2 := lfm3_vision_encode_rgb(&m, rgb, w, h)
	testing.expect(t, ok2)
	defer delete(e2)
	testing.expect_value(t, n2, 70)
	for i in 0 ..< len(e2) {
		if e2[i] != embeds[i] {
			testing.expectf(t, false, "png/raw mismatch at %d", i)
			break
		}
	}
}

@(test)
test_bad_inputs :: proc(t: ^testing.T) {
	m, ok := lfm3_vision_load(mmproj_path())
	if !testing.expect(t, ok) do return
	defer lfm3_vision_destroy(&m)
	junk := []u8{1, 2, 3, 4, 5}
	_, _, eok := lfm3_vision_encode_bytes(&m, junk)
	testing.expect(t, !eok)
	_, _, eok = lfm3_vision_encode_bytes(&m, nil)
	testing.expect(t, !eok)
	_, lok := lfm3_vision_load("/nonexistent/file.gguf")
	testing.expect(t, !lok)
}

@(test)
test_self_test :: proc(t: ^testing.T) {
	testing.expect(t, lfm3_vision_self_test(mmproj_path()))
}

// Downscale path (2000x1500 -> smart_resize shrinks to the 2M pixel budget). Preprocess is always
// dumped for the python cross-check; the full encode (slow, ~thousands of tokens) only runs when
// GOJO_VISION_BIG=1.
@(test)
test_large_image :: proc(t: ^testing.T) {
	m, ok := lfm3_vision_load(mmproj_path())
	if !testing.expect(t, ok, "load mmproj") do return
	defer lfm3_vision_destroy(&m)
	w, h := 1000, 750
	rgb := synthetic_image(w, h)
	defer delete(rgb)
	png := make_png(rgb, w, h)
	defer delete(png)
	os.make_directory(OUT_DIR)
	_ = os.write_entire_file(OUT_DIR + "/big.png", png)
	patches, gh, gw, pok := lfm3_vision_preprocess(&m, rgb, w, h)
	testing.expect(t, pok)
	testing.expect(t, gh * gw * 256 <= m.max_pixels)
	fmt.printfln("big: grid %dx%d", gh, gw)
	dump_f32(OUT_DIR + "/odin_big_patches.bin", patches)
	delete(patches)
	if os.get_env("GOJO_VISION_BIG", context.temp_allocator) == "1" {
		e, n, eok := lfm3_vision_encode_rgb(&m, rgb, w, h)
		testing.expect(t, eok)
		fmt.printfln("big encode: %d tokens", n)
		for v in e do if math.is_nan(v) || math.is_inf(v) {
			testing.expect(t, false, "non-finite")
			break
		}
		delete(e)
	}
}
